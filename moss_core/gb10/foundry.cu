// Fused FP32 RMSNorm for Foundry's single-cast path, not the upstream two-cast derivative.
#include "kernels.cu"

// Nonnegative BF16 values have the same ordering as their unsigned bits.
// Expand the block maximum to FP32 only once, before the global atomic.
__device__ inline unsigned peak_bits(Pack4 z, unsigned peak) {
    #pragma unroll
    for (int j=0; j<4; ++j)
        peak=max(peak,__bfloat16_as_ushort(z.v[j]) & 0x7fffu);
    return peak;
}

template<int NT>
__device__ inline void publish_peak(unsigned bits, float* peak) {
    __shared__ unsigned maxima[NT/32];
    int tid=threadIdx.x;
    bits=__reduce_max_sync(0xffffffff,bits);
    if (tid%32==0) maxima[tid/32]=bits;
    __syncthreads();
    if (tid<32) {
        bits=__reduce_max_sync(0xffffffff,tid<NT/32 ? maxima[tid] : 0u);
        if (!tid) atomicMax(reinterpret_cast<unsigned*>(peak),bits<<16);
    }
}

template<int N, int MODE>
__device__ inline float finish(float a,float g,float inv,float sum) {
    float v = a*inv;
    float num = (MODE&2) ? (float(N)*g - v*sum) : __fmaf_rn(-v,sum,float(N)*g);
    return rnd(num*((1.f/N)*inv));
}

template<int MODE>
__device__ inline float push(float acc,float g,float a,float inv) {
    return (MODE&1) ? acc+(g*a)*inv : __fmaf_rn(g*a,inv,acc);
}

template<bool BACK,int MODE,bool PACKED=false,bool QUANT=false>
__global__ void heads(const Pack4* x,const Pack4* weight,const Pack4* rope,
                       const Pack4* dy,Pack4* out,float* rstd,int stride,
                       const Pack4* dv=nullptr,float* peak=nullptr) {
    int lane=threadIdx.x%32, row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int pos=row/24;
    Pack4 xx=x[pos*stride+(row%24)*32+lane], w=weight[lane];
    Pack4 sn=rope[pos*32+lane%16], cs=rope[pos*32+16+lane%16], d, z;
    if constexpr(BACK) d=dy[row*32+lane];
    float inv=BACK?rstd[row]:0.f;
    float stat=0.f,g[4];
    #pragma unroll
    for (int j=0;j<4;j++) {
        float a=xx.v[j];
        if constexpr(BACK) {
            float u=d.v[j],v=__shfl_xor_sync(0xffffffff,u,16);
            g[j]=mul(add(mul(u,cs.v[j]),mul(lane<16?v:-v,sn.v[j])),w.v[j]);
            stat=push<MODE>(stat,g[j],a,inv);
        } else stat+=a*a;
    }
    stat=warp_sum(stat);
    if constexpr(!BACK) {
        inv=rsqrtf(stat*(1.f/128)+1.e-6f);
        if(lane==0) rstd[row]=inv;
    }
    #pragma unroll
    for (int j=0;j<4;j++) {
        float a=xx.v[j];
        if constexpr(BACK) z.v[j]=finish<128,MODE>(a,g[j],inv,stat);
        else {
            float u=mul(rnd(a*inv),w.v[j]),v=__shfl_xor_sync(0xffffffff,u,16);
            z.v[j]=add(mul(u,cs.v[j]),mul(lane<16?-v:v,sn.v[j]));
        }
    }
    int idx=PACKED ? pos*2304+(row%24)*32+lane : row*32+lane;
    out[idx]=z;
    if constexpr(QUANT) {
        unsigned bits=peak_bits(z,0);
        // Q also scatters dV. K contributes to the same packed amax.
        if (dv) {
            Pack4 v=dv[row*32+lane];
            out[idx+1536]=v;
            bits=peak_bits(v,bits);
        }
        publish_peak<256>(bits,peak);
    }
}

template<bool BACK,int NT,int MODE,bool JOIN=false,bool QUANT=false>
__global__ void affine3072(const Pack4* x,const Pack4* w,const Pack4* shift,const Pack4* scale,
                           const Pack4* dy,Pack4* out,float* rstd,
                           const Pack4* branch=nullptr,const Pack4* gate=nullptr,Pack4* extra=nullptr,
                           float* peak=nullptr) {
    __shared__ float warps[NT/32];
    constexpr int count=768/NT;
    int row=blockIdx.x,tid=threadIdx.x;
    float inv=BACK?rstd[row]:0.f;
    Pack4 xx[count],grad[count];
    float stat=0.f;
    #pragma unroll
    for(int k=0;k<count;k++) {
        int i=k*NT+tid;
        xx[k]=x[row*768+i];
        if constexpr(JOIN && !BACK) {
            Pack4 z=branch[row*768+i],g=gate[i];
            #pragma unroll
            for(int j=0;j<4;j++) xx[k].v[j]=add(xx[k].v[j],mul(z.v[j],g.v[j]));
            extra[row*768+i]=xx[k];
        }
        Pack4 d,gamma,s;
        if constexpr(BACK) { d=dy[row*768+i]; gamma=w[i]; s=scale[i]; }
        #pragma unroll
        for(int j=0;j<4;j++){
            float a=xx[k].v[j];
            if constexpr(BACK) {
                float g=mul(mul(d.v[j],add(1.f,s.v[j])),gamma.v[j]);
                grad[k].v[j]=g;
                stat=push<MODE>(stat,g,a,inv);
            } else stat+=a*a;
        }
    }
    stat=warp_sum(stat);
    if(tid%32==0) warps[tid/32]=stat;
    __syncthreads();
    if(tid<32) {
        float tot=warp_sum(tid<NT/32?warps[tid]:0.f);
        if(tid==0) {
            if constexpr(BACK) warps[0]=tot;
            else {
                float arg=(MODE&4)?tot*(1.f/3072):__fdiv_rn(tot,3072.f);
                warps[0]=rsqrtf(arg+1.e-6f);
                rstd[row]=warps[0];
            }
        }
    }
    __syncthreads();
    if constexpr(BACK) stat=warps[0]; else inv=warps[0];
    unsigned bits=0;
    #pragma unroll
    for(int k=0;k<count;k++) {
        int i=k*NT+tid;
        Pack4 z,gamma,s,h;
        if constexpr(!BACK) {gamma=w[i];s=scale[i];h=shift[i];}
        #pragma unroll
        for(int j=0;j<4;j++) {
            float a=xx[k].v[j];
            if constexpr(BACK) z.v[j]=finish<3072,MODE>(a,grad[k].v[j],inv,stat);
            else z.v[j]=add(mul(mul(rnd(a*inv),gamma.v[j]),add(1.f,s.v[j])),h.v[j]);
        }
        if constexpr(JOIN && BACK) {
            Pack4 ds=branch[row*768+i],g=gate[i],dz;
            #pragma unroll
            for(int j=0;j<4;j++) {
                z.v[j]=add(z.v[j],ds.v[j]);
                dz.v[j]=mul(z.v[j],g.v[j]);
            }
            extra[row*768+i]=dz;
            if constexpr(QUANT) bits=peak_bits(dz,bits);
        } else if constexpr(QUANT) {
            bits=peak_bits(z,bits);
        }
        out[row*768+i]=z;
    }
    if constexpr(QUANT) publish_peak<NT>(bits,peak);
}

extern "C" void foundry_qk(cudaStream_t st,const Pack4* x,const Pack4* weight,const Pack4* rope,
    const Pack4* dy,Pack4* out,float* inv,int m,int stride,int mode) {
    if(!dy) {heads<false,0><<<3*m,256,0,st>>>(x,weight,rope,dy,out,inv,stride/4);return;}
    #define QB(B) case B: heads<true,B><<<3*m,256,0,st>>>(x,weight,rope,dy,out,inv,stride/4);break;
    switch(mode&3){ QB(0) QB(1) QB(2) QB(3) }
}

extern "C" void foundry_mod(cudaStream_t st,const Pack4* x,const Pack4* w,const Pack4* sh,const Pack4* sc,
    const Pack4* dy,Pack4* out,float* inv,int m,int mode) {
    #define AFF(BACK,T,K) affine3072<BACK,T,K><<<m,T,0,st>>>(x,w,sh,sc,dy,out,inv)
    if(!dy) {
        if(mode&8) { if(mode&4) { AFF(false,256,4); } else { AFF(false,256,0); } }
        else { if(mode&4) { AFF(false,128,4); } else { AFF(false,128,0); } }
        return;
    }
    #define MB(B) case B: if(mode&16) { AFF(true,256,B); } else { AFF(true,128,B); } break;
    switch(mode&3) { MB(0) MB(1) MB(2) MB(3) }
}

// Direct dQ/dK scatter into the input of the single packed base GEMM.
extern "C" void packed_grad(cudaStream_t st,const Pack4* x,const Pack4* w,const Pack4* rope,
                            const Pack4* dy,Pack4* out,float* inv,int m) {
    heads<true,2,true><<<3*m,256,0,st>>>(x,w,rope,dy,out,inv,2304);
}

extern "C" void joined(cudaStream_t st,const Pack4* x,const Pack4* w,const Pack4* sh,const Pack4* sc,
    const Pack4* dy,Pack4* out,float* inv,const Pack4* branch,const Pack4* gate,Pack4* extra,int m) {
    if(dy) affine3072<true,128,2,true><<<m,128,0,st>>>(x,w,sh,sc,dy,out,inv,branch,gate,extra);
    else affine3072<false,128,2,true><<<m,128,0,st>>>(x,w,sh,sc,dy,out,inv,branch,gate,extra);
}

extern "C" void packed_grad_fp8(cudaStream_t st,const Pack4* x,const Pack4* w,const Pack4* rope,
    const Pack4* dy,Pack4* out,float* inv,const Pack4* dv,float* peak,int m) {
    heads<true,2,true,true><<<3*m,256,0,st>>>(x,w,rope,dy,out,inv,2304,dv,peak);
}

extern "C" void joined_fp8(cudaStream_t st,const Pack4* x,const Pack4* w,const Pack4* sh,const Pack4* sc,
    const Pack4* dy,Pack4* out,float* inv,const Pack4* branch,const Pack4* gate,Pack4* extra,
    float* peak,int m) {
    if (dy) affine3072<true,128,2,true,true><<<m,128,0,st>>>(
        x,w,sh,sc,dy,out,inv,branch,gate,extra,peak);
    else if (branch) affine3072<false,128,2,true,true><<<m,128,0,st>>>(
        x,w,sh,sc,dy,out,inv,branch,gate,extra,peak);
    else affine3072<false,128,2,false,true><<<m,128,0,st>>>(
        x,w,sh,sc,dy,out,inv,nullptr,nullptr,nullptr,peak);
}
