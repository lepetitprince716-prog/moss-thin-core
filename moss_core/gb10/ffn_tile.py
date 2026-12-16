"""Dual up projection with exact BF16 SiTU table and training epilogue."""
import torch
import triton
import triton.language as tl

def tables():
    x=torch.arange(65536,dtype=torch.int32,device='cuda').to(torch.int16).view(torch.bfloat16)
    return (25*torch.tanh(x/25),4*torch.tanh(x/4)*x.sigmoid())

@triton.jit(do_not_specialize=['M'], do_not_specialize_on_alignment=['M'])
def _twin(X,W,T0,T1,Y,M,BM:tl.constexpr,BN:tl.constexpr,
          BK:tl.constexpr,GROUP:tl.constexpr,PAIR:tl.constexpr,
          H,B,SAVE,TRAIN:tl.constexpr):
    pid=tl.program_id(0)
    grid_m=tl.cdiv(M,BM)
    grid_n=8192//BN
    p=pid//(GROUP*grid_n)
    height=tl.minimum(grid_m-p*GROUP,GROUP)
    im=p*GROUP+(pid%(GROUP*grid_n))%height
    jn=(pid%(GROUP*grid_n))//height
    i=im*BM+tl.arange(0,BM)
    j=jn*BN+tl.arange(0,BN)
    k=tl.arange(0,BK)
    if PAIR:
        a=tl.zeros((BM,BN),tl.float32)
        b=tl.zeros((BM,BN),tl.float32)
    else:
        acc=tl.zeros((BM,2*BN),tl.float32)
        col=tl.arange(0,BN*2)
        n=jn*BN+(col%BN)+(col//BN)*8192
    for kk in range(0,3072,BK):
        x=tl.load(X+i[:,None]*3072+k[None,:]+kk,mask=i[:,None]<M,other=0.)
        if PAIR:
            w=tl.load(W+j[:,None]*3072+k[None,:]+kk)
            v=tl.load(W+(8192+j[:,None])*3072+k[None,:]+kk)
            a=tl.dot(x,tl.trans(w),acc=a,out_dtype=tl.float32)
            b=tl.dot(x,tl.trans(v),acc=b,out_dtype=tl.float32)
        else:
            both=tl.load(W+n[:,None]*3072+k[None,:]+kk)
            acc=tl.dot(x,tl.trans(both),acc=acc,out_dtype=tl.float32)
    if not PAIR:
        a,b=tl.split(tl.permute(tl.reshape(acc,(BM,2,BN)),(0,2,1)))
    if TRAIN:
        rk=tl.arange(0,32)
        h=tl.load(H+i[:,None]*32+rk[None,:],mask=i[:,None]<M,other=0.)
        b0=tl.load(B+j[:,None]*32+rk[None,:])
        b1=tl.load(B+(8192+j[:,None])*32+rk[None,:])
        inc0=tl.dot(h,tl.trans(b0),input_precision="ieee",out_dtype=tl.float32).to(tl.bfloat16)
        inc1=tl.dot(h,tl.trans(b1),input_precision="ieee",out_dtype=tl.float32).to(tl.bfloat16)
        a=(a.to(tl.bfloat16).to(tl.float32)+inc0.to(tl.float32)).to(tl.bfloat16)
        b=(b.to(tl.bfloat16).to(tl.float32)+inc1.to(tl.float32)).to(tl.bfloat16)
        save_off=i[:,None]*16384+j[None,:]
        tl.store(SAVE+save_off,a,mask=i[:,None]<M)
        tl.store(SAVE+save_off+8192,b,mask=i[:,None]<M)
    ah=a.to(tl.bfloat16).to(tl.uint16,bitcast=True).to(tl.int32)
    bg=b.to(tl.bfloat16).to(tl.uint16,bitcast=True).to(tl.int32)
    v0=tl.load(T0+ah)
    v1=tl.load(T1+bg)
    tl.store(Y+i[:,None]*8192+j[None,:],(v0.to(tl.float32)*v1.to(tl.float32)).to(tl.bfloat16),
             mask=i[:,None]<M)

def twin(x,w,t,bm=128,bn=64,bk=32,group=8,pair=True,warps=4,stages=3):
    assert x.shape==(1,x.size(1),3072) and w.shape==(16384,3072)
    assert all(a.is_contiguous() and a.is_cuda and a.device==x.device and a.dtype==torch.bfloat16 for a in (x,w,*t))
    m=x.size(1)
    out=x.new_empty((1,m,8192))
    _twin[(triton.cdiv(m,bm)*(8192//bn),)](x,w,*t,out,m,bm,bn,bk,group,pair,None,None,None,False,num_warps=warps,num_stages=stages)
    return out
