// Training reverse fusion: one warp owns a row, produce both activation gradients.
// Mode 0 reloads; 1 retains BF16 values in registers; 2 uses warp-private shared memory.
// Compile using the same flags as kernels.cu. This source extends the same operations.
#include "kernels.cu"

template<int MODE,int WARPS>
__global__ void branch_grad(const Pack4* __restrict__ r,const Pack4* __restrict__ weight,
    const Pack4* __restrict__ scale,const Pack4* __restrict__ dy,const Pack4* __restrict__ skip,
    const Pack4* __restrict__ gate,Pack4* __restrict__ dx,Pack4* __restrict__ dz,int rows) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)>>5;
    if(row>=rows) return;
    int lane=threadIdx.x&31;
    Pack4 xx[24],gg[24];
    __shared__ Pack4 sx[MODE==2?WARPS*768:1],sg[MODE==2?WARPS*768:1];
    float sq[4]={},dot[4]={};
    #pragma unroll
    for(int j=0;j<24;j++) {
        const int col=lane+j*32, p=row*768+col;
        Pack4 x=r[p],d=dy[p],s=scale[col],w=weight[col],g;
        #pragma unroll
        for (int k=0;k<4;k++) {
            float a=x.v[k];
            float grad=mul(mul(float(d.v[k]),add(1.f,float(s.v[k]))),float(w.v[k]));
            g.v[k]=grad;
            sq[k]+=a*a;
            dot[k]+=a*grad;
        }
        if constexpr(MODE==1){xx[j]=x;gg[j]=g;}
        if constexpr(MODE==2){sx[j*WARPS*32+threadIdx.x]=x;sg[j*WARPS*32+threadIdx.x]=g;}
    }
    float inv=rsqrtf(fold4(sq)*(1.f/3072.f)+1.e-6f),dr=fold4(dot);
    float dm=(-.5f*dr)*((inv*inv)*inv);
    #pragma unroll
    for(int j=0;j<24;j++) {
        const int col=lane+j*32,p=row*768+col;
        Pack4 x,g,ds=skip[p],gate_val=gate[col],out,dbranch;
        if constexpr(MODE==0){
            x=r[p];
            Pack4 d=dy[p],s=scale[col],w=weight[col];
            #pragma unroll
            for (int k=0;k<4;k++) g.v[k]=mul(mul(float(d.v[k]),add(1.f,float(s.v[k]))),float(w.v[k]));
        }
        if constexpr(MODE==1){x=xx[j];g=gg[j];}
        if constexpr(MODE==2){x=sx[j*WARPS*32+threadIdx.x];g=sg[j*WARPS*32+threadIdx.x];}
        #pragma unroll
        for(int k=0;k<4;k++) {
            float var=rnd((dm*(1.f/3072.f))*(2.f*float(x.v[k])));
            float grad=add(add(float(ds.v[k]),var),mul(float(g.v[k]),inv));
            out.v[k]=grad;
            dbranch.v[k]=grad*float(gate_val.v[k]);
        }
        dx[p]=out;dz[p]=dbranch;
    }
}
extern "C" void both_grad(cudaStream_t st,const Pack4* r,const Pack4* weight,const Pack4* scale,
    const Pack4* dy,const Pack4* skip,const Pack4* gate,Pack4* dx,Pack4* dz,int rows,int mode) {
    if(mode==0)branch_grad<0,4><<<(rows+3)/4,128,0,st>>>(r,weight,scale,dy,skip,gate,dx,dz,rows);
    if(mode==1)branch_grad<1,4><<<(rows+3)/4,128,0,st>>>(r,weight,scale,dy,skip,gate,dx,dz,rows);
    if(mode==2)branch_grad<2,4><<<(rows+3)/4,128,0,st>>>(r,weight,scale,dy,skip,gate,dx,dz,rows);
    if(mode==3)branch_grad<1,2><<<(rows+1)/2,64,0,st>>>(r,weight,scale,dy,skip,gate,dx,dz,rows);
    if(mode==4)branch_grad<2,2><<<(rows+1)/2,64,0,st>>>(r,weight,scale,dy,skip,gate,dx,dz,rows);
}
