"""Three IEEE r32 branches with one read of a shared BF16 operand, preserving
cuBLAS split-K. Screen the A forward and A gradient independently.
"""
import torch
import triton
import triton.language as tl
from .skinny_split import cut_for, skinny

@triton.jit(do_not_specialize=['M', 'R', 'CUT'], do_not_specialize_on_alignment=['M', 'R', 'CUT'])
def _three(X,Q,K,V,P,M,R,XS0:tl.constexpr,XS1:tl.constexpr,
           YS0:tl.constexpr,YS1:tl.constexpr,CUT,BM:tl.constexpr,BK:tl.constexpr):
    split=tl.program_id(1)
    row=tl.program_id(0)*BM+tl.arange(0,BM)
    rk=tl.arange(0,32)
    c=tl.arange(0,BK)
    start=split*CUT
    q=tl.zeros((BM,32),tl.float32)
    k=tl.zeros((BM,32),tl.float32)
    v=tl.zeros((BM,32),tl.float32)
    for step in range(0,tl.cdiv(CUT,BK)):
        local=c+step*BK
        i=start+local
        good=(i<R)&(local<CUT)
        x=tl.load(X+row[:,None]*XS0+i[None,:]*XS1,mask=(row[:,None]<M)&good[None,:],other=0.).to(tl.float32)
        o=i[:,None]*YS0+rk[None,:]*YS1
        a=tl.load(Q+o,mask=good[:,None],other=0.)
        b=tl.load(K+o,mask=good[:,None],other=0.)
        c0=tl.load(V+o,mask=good[:,None],other=0.)
        q=tl.dot(x,a,acc=q,input_precision='ieee',out_dtype=tl.float32)
        k=tl.dot(x,b,acc=k,input_precision='ieee',out_dtype=tl.float32)
        v=tl.dot(x,c0,acc=v,input_precision='ieee',out_dtype=tl.float32)
    pos=(split*3*M+row[:,None])*32+rk[None,:]
    tl.store(P+pos,q,mask=row[:,None]<M)
    tl.store(P+pos+M*32,k,mask=row[:,None]<M)
    tl.store(P+pos+2*M*32,v,mask=row[:,None]<M)

def joint(x,ys,col,bm=32,bk=16,warps=4,stages=3,transpose=False):
    from .skinny_split import merge
    assert col in (0,2) and x.is_cuda and x.dtype==torch.bfloat16
    m,r=x.shape
    tokens=m if col==0 else r
    assert x.stride()==((3072,1) if col==0 else (1,3072))
    assert (r if col==0 else m)==3072
    cut=cut_for(tokens,3072,col)
    if not cut:
        return tuple(skinny(x,y,col,"split") for y in ys)
    assert len(ys)==3 and all(y.device==x.device and y.shape==(r,32) and y.dtype==torch.float32
        and y.stride()==ys[0].stride() for y in ys)
    if transpose:ys=tuple(y.contiguous() for y in ys)
    s=triton.cdiv(r,cut)
    p=torch.empty((s,3*m,32),device=x.device,dtype=torch.float32)
    _three[(triton.cdiv(m,bm),s)](x,*ys,p,m,r,*x.stride(),*ys[0].stride(),cut,bm,bk,
             num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    return merge(p).view(3,m,32).unbind(0)
