// Exact-operation kernels for MOSS-Image-Base, BF16 model and frozen modulation.
// All launchers assume row-contiguous storage on one CUDA device. Build without FMA.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
using B = __nv_bfloat16;
__device__ inline float rnd(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ inline float mul(float a,float b) { return rnd(a*b); }
__device__ inline float add(float a,float b) { return rnd(a+b); }

template<bool BACK>
__global__ void situ_kernel(const B* __restrict__ hg, const B* __restrict__ dy,
                            B* __restrict__ y, int count) {
    constexpr int F=8192;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    int j=i+(i/F)*F;
    float h=hg[j],g=hg[j+F];
    float th=rnd(tanhf(rnd(h*(1.f/25.f))));
    float tg=rnd(tanhf(rnd(g*.25f)));
    float sig=rnd(1.f/(1.f+expf(-g)));
    float left=mul(4.f,tg), right=mul(25.f,th), prod=mul(left,sig);
    if constexpr(!BACK) y[i]=prod*right;
    else {
        float d=dy[i], dp=mul(d,right);
        float dh=mul(mul(mul(d,prod),25.f),rnd(1.f-mul(th,th)));
        float dg=mul(mul(mul(dp,sig),4.f),rnd(1.f-mul(tg,tg)));
        float ds=mul(mul(mul(dp,left),rnd(1.f-sig)),sig);
        y[j]=dh*(1.f/25.f);
        y[j+F]=add(rnd(dg*.25f),ds);
    }
}
extern "C" void situ(cudaStream_t st,const B* hg,const B* dy,B* out,int rows) {
    const int n=rows*8192;
    if(dy) situ_kernel<true><<<n/256,256,0,st>>>(hg,dy,out,n);
    else situ_kernel<false><<<n/256,256,0,st>>>(hg,dy,out,n);
}


// Match ATen vectorized mean/sum: 4 contiguous values per lane, lane reduction
// offsets 16,8,4,2,1. A 128-wide head occupies exactly one warp.
__device__ inline float warp_sum(float v) {
    #pragma unroll
    for (int i=16;i>0;i>>=1) v+=__shfl_xor_sync(0xffffffff,v,i);
    return v;
}
__device__ inline float fold4(float *v) { return warp_sum(((v[0]+v[1])+v[2])+v[3]); }
__device__ inline float norm_dx(float x,float g,float r,float dr,float scale) {
    float dm=(-.5f*dr)*((r*r)*r);
    // Two separate x.float() nodes in the reference; round both branches.
    return add(rnd(g*r),rnd((dm*scale)*(2.f*x)));
}
template<bool BACK>
__global__ void qk_kernel(const B* __restrict__ x,const B* __restrict__ w,
                          const B* __restrict__ rope,const B* __restrict__ dy,
                          B* __restrict__ y,int nhead,int row_stride) {
    int head=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(head>=nhead) return;
    const int lane=threadIdx.x&31;
    const int col=lane*4;
    const int pos=head/24;
    const int base=pos*row_stride+(head%24)*128+col;
    const int p=head*128+col;
    float a[4],sq[4],g[4],dot[4],c[4],s[4];
    #pragma unroll
    for(int j=0;j<4;j++){
        a[j]=x[base+j]; sq[j]=a[j]*a[j];
        s[j]=rope[pos*128+(col%64)+j]; c[j]=rope[pos*128+64+(col%64)+j];
    }
    float r=rsqrtf(fold4(sq)*(1.f/128.f)+1e-6f);
    if constexpr(BACK) {
        #pragma unroll
        for(int j=0;j<4;j++){
            float d=dy[p+j];
            float b=__shfl_xor_sync(0xffffffff,d,16);
            g[j]=mul(add(mul(d,c[j]),mul(lane<16?b:-b,s[j])),float(w[col+j]));
            dot[j]=a[j]*g[j];
        }
        float dr=fold4(dot);
        #pragma unroll
        for(int j=0;j<4;j++) y[p+j]=norm_dx(a[j],g[j],r,dr,1.f/128.f);
    } else {
        #pragma unroll
        for(int j=0;j<4;j++){
            float z=mul(rnd(a[j]*r),float(w[col+j]));
            float b=__shfl_xor_sync(0xffffffff,z,16);
            y[p+j]=add(mul(z,c[j]),mul(lane<16?-b:b,s[j]));
        }
    }
}
extern "C" void qk(cudaStream_t st,const B* x,const B* w,const B* rope,const B* dy,
                   B* y,int rows,int stride){
    int h=rows*24;
    if(dy) qk_kernel<true><<<h/8,256,0,st>>>(x,w,rope,dy,y,h,stride);
    else qk_kernel<false><<<h/8,256,0,st>>>(x,w,rope,dy,y,h,stride);
}


// One warp per residual row. Reload through L1 rather than spill the 96 lanes.
// The reverse uses only the frozen scale and gamma; no modulation gradients.
template<bool BACK>
__global__ void mod_kernel(const B* __restrict__ x,const B* __restrict__ w,
                           const B* __restrict__ shift,const B* __restrict__ scale,
                           const B* __restrict__ dy,B* __restrict__ y,int nrow, const B* skip) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(row>=nrow) return;
    constexpr int D=3072;
    int lane=threadIdx.x&31;
    float sq[4]={},dot[4]={};
    #pragma unroll 4
    for(int j=4*lane;j<D;j+=128) {
        #pragma unroll
        for(int k=0;k<4;k++) {
            int p=row*D+j+k;
            float a=x[p];
            sq[k]+=a*a;
            if constexpr(BACK) {
                float g=mul(mul(float(dy[p]),add(1.f,float(scale[j+k]))),float(w[j+k]));
                dot[k]+=a*g;
            }
        }
    }
    float r=rsqrtf(fold4(sq)*(1.f/D)+1e-6f);
    float dr=0.f;
    if constexpr(BACK) dr=fold4(dot);
    #pragma unroll 4
    for(int j=lane;j<D;j+=32) {
        int p=row*D+j;
        float a=x[p],s=add(1.f,float(scale[j])),gamma=w[j];
        if constexpr(BACK) {
            float g=mul(mul(float(dy[p]),s),gamma);
            float dm=(-.5f*dr)*((r*r)*r);
            float variance=rnd((dm*(1.f/D))*(2.f*a));
            // Fanout: upstream autograd accumulates skip, then variance, then direct.
            if (skip) variance=add(float(skip[p]),variance);
            y[p]=add(variance,rnd(g*r));
        }
        else y[p]=add(mul(mul(rnd(a*r),gamma),s),float(shift[j]));
    }
}
extern "C" void mod(cudaStream_t st,const B* x,const B* w,const B* shift,const B* scale,
                    const B* dy,B* y,int rows) {
    if(dy) mod_kernel<true><<<(rows+3)/4,128,0,st>>>(x,w,shift,scale,dy,y,rows,nullptr);
    else mod_kernel<false><<<(rows+3)/4,128,0,st>>>(x,w,shift,scale,dy,y,rows,nullptr);
}

extern "C" void mod_reverse_skip(cudaStream_t st,const B* x,const B* w,const B* shift,
                                 const B* scale,const B* dy,const B* skip,B* y,int rows) {
    mod_kernel<true><<<(rows+3)/4,128,0,st>>>(x,w,shift,scale,dy,y,rows,skip);
}

template<bool BACK>
__global__ void residual_kernel(const B* __restrict__ x,const B* __restrict__ z,
                                const B* __restrict__ gate,B* __restrict__ y,int n) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=n) return;
    float g=gate[p%3072];
    if constexpr(BACK) y[p]=float(x[p])*g;
    else y[p]=float(x[p])+mul(float(z[p]),g);
}
extern "C" void residual(cudaStream_t st,const B* x,const B* z,const B* gate,B* y,int rows) {
    residual_kernel<false><<<rows*12,256,0,st>>>(x,z,gate,y,rows*3072);
}


// PyTorch Flash2 h128 softmax correction: 8 lanes per row, 2 contiguous
// 8-element vectors per lane, then butterfly offsets 4,2,1. A generic sum()
// alters a few dS roundings, which become visible in the 42-block backward.
__global__ void delta_kernel(const B* __restrict__ y,const B* __restrict__ dy,
                             float* __restrict__ delta,int rows){
    const int t=blockIdx.x*blockDim.x+threadIdx.x, row=t>>3;
    if(row>=rows*24) return;
    int base=row*128+8*(t&7);
    float a=0.f;
    #pragma unroll
    for(int i=0;i<2;++i){
        const uint4 vy=*reinterpret_cast<const uint4*>(y+base+i*64);
        const uint4 vd=*reinterpret_cast<const uint4*>(dy+base+i*64);
        const B* o=reinterpret_cast<const B*>(&vy);
        const B* g=reinterpret_cast<const B*>(&vd);
        #pragma unroll
        for(int j=0;j<8;++j) a=fmaf(float(o[j]),float(g[j]),a);
    }
    #pragma unroll
    for(int i=4;i;i>>=1)a+=__shfl_xor_sync(0xffffffff,a,i);
    if(!(t&7)) delta[(row%24)*rows+row/24]=a;
}
extern "C" void delta(cudaStream_t st,const B* y,const B* dy,float* d,int rows) {
    delta_kernel<<<(rows*24+31)/32,256,0,st>>>(y,dy,d,rows);
}

// Merge the gated residual, its fanout and the next block's ada-RMS into
// one launch. A warp owns the 3072 channels and keeps 96 BF16 values/lane.
// Retain every reference rounding point, including the residual product.
struct __align__(8) Pack4 { B v[4]; };
__global__ void resnorm_kernel(const Pack4* __restrict__ x,const Pack4* __restrict__ z,
        const Pack4* __restrict__ gate,const Pack4* __restrict__ weight,
        const Pack4* __restrict__ shift,const Pack4* __restrict__ scale,
        Pack4* __restrict__ residual,Pack4* __restrict__ normed,int rows) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(row>=rows) return;
    int lane=threadIdx.x&31;
    Pack4 local[24];
    float sq[4]={};
    #pragma unroll
    for(int j=0;j<24;j++) {
        int col=lane+j*32,p=row*768+col;
        Pack4 a=x[p],b=z[p],g=gate[col];
        #pragma unroll
        for(int k=0;k<4;k++) {
            float val=add(float(a.v[k]),mul(float(b.v[k]),float(g.v[k])));
            local[j].v[k]=val;
            sq[k]+=val*val;
        }
        residual[p]=local[j];
    }
    float inv=rsqrtf(fold4(sq)*(1.f/3072.f)+1.e-6f);
    #pragma unroll
    for(int j=0;j<24;j++) {
        int col=lane+j*32;
        Pack4 w=weight[col],bias=shift[col],s=scale[col],out;
        #pragma unroll
        for(int k=0;k<4;k++) {
            float a=mul(rnd(float(local[j].v[k])*inv),float(w.v[k]));
            out.v[k]=add(mul(a,add(1.f,float(s.v[k]))),float(bias.v[k]));
        }
        normed[row*768+col]=out;
    }
}
extern "C" void resnorm(cudaStream_t st,const Pack4* x,const Pack4* z,const Pack4* gate,
        const Pack4* w,const Pack4* shift,const Pack4* scale,Pack4* r,Pack4* y,int rows) {
    resnorm_kernel<<<(rows+3)/4,128,0,st>>>(x,z,gate,w,shift,scale,r,y,rows);
}
