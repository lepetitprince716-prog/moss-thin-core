"""Research path: reconstruct Flash deterministic dQ in registers.
No use in the main trainer without exact comparisons incl. gradients.
"""
import triton
import triton.language as tl
import torch
import numpy as np

@triton.jit(do_not_specialize=['M'], do_not_specialize_on_alignment=['M'])
def _tile(q,do,kp,vp,n,di,j,d,l,M, SCALE2:tl.constexpr,
          MATH:tl.constexpr,ROUND_P:tl.constexpr):
    ks=(n+j*64)
    k=tl.load(kp+ks[:,None]*3072+di[None,:],mask=ks[:,None]<M,other=0.)
    v=tl.load(vp+ks[:,None]*3072+di[None,:],mask=ks[:,None]<M,other=0.)
    qk=tl.dot(q,tl.trans(k),out_dtype=tl.float32)
    dp=tl.dot(do,tl.trans(v),out_dtype=tl.float32)
    if MATH==0:
        p=tl.exp2(tl.fma(qk,SCALE2,-l[:,None]*1.4426950408889634))
    elif MATH==1:
        p=tl.exp2(qk*SCALE2-l[:,None]*1.4426950408889634)
    elif MATH==2:
        p=tl.exp2((qk*0.08838834764831845-l[:,None])*1.4426950408889634)
    elif MATH==3:
        p=tl.exp2(tl.fma(-l[:,None],1.4426950408889634,qk*SCALE2))
    elif MATH==4:
        p=tl.exp2(tl.fma(qk,0.08838834764831845,-l[:,None])*1.4426950408889634)
    else:
        p=tl.exp(tl.fma(qk,0.08838834764831845,-l[:,None]))
    p=tl.where(ks[None,:]<M,p,0.)
    if ROUND_P:p=p.to(tl.bfloat16).to(tl.float32)
    ds=(p*(dp-d[:,None])).to(tl.bfloat16)
    partial=tl.dot(ds,k,out_dtype=tl.float32)
    # Prevent a compiler dot+acc rewrite. Flash writes each 64-token partial
    # to FP32 split storage before accumulation, not into the next MMA.
    return tl.inline_asm_elementwise("mov.b32 $0, $1;",constraints="=f,f",args=[partial],
                                      dtype=tl.float32,is_pure=True,pack=1)

def correction(y,grad):
    from .ops import call
    m=y.size(2)
    assert y.shape==grad.shape==(1,24,m,128)
    assert y.stride()[1:]==grad.stride()[1:]==(128,3072,1)
    assert y.dtype==grad.dtype==torch.bfloat16 and y.is_cuda and y.device==grad.device
    delta=y.new_empty((1,24,m),dtype=torch.float32)
    call('delta',[y,grad,delta],m)
    return delta

@triton.jit(do_not_specialize=['M'], do_not_specialize_on_alignment=['M'])
def _dkdv(Q,K,V,G,L,D,DK,DV,M,BN:tl.constexpr,BM:tl.constexpr,REVERSE:tl.constexpr,SCALE2:tl.constexpr):
    h=tl.program_id(1)
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    d=tl.arange(0,128)
    off=n[:,None]*3072+h*128+d[None,:]
    k=tl.load(K+off,mask=n[:,None]<M,other=0.)
    v=tl.load(V+off,mask=n[:,None]<M,other=0.)
    dk=tl.zeros((BN,128),tl.float32)
    dv=tl.zeros((BN,128),tl.float32)
    for j in range(0,tl.cdiv(M,BM)):
        b=tl.cdiv(M,BM)-1-j if REVERSE else j
        r=b*BM+tl.arange(0,BM)
        pos=r[:,None]*3072+h*128+d[None,:]
        q=tl.load(Q+pos,mask=r[:,None]<M,other=0.)
        g=tl.load(G+pos,mask=r[:,None]<M,other=0.)
        lse=tl.load(L+h*M+r,mask=r<M,other=1.e6)
        delta=tl.load(D+h*M+r,mask=r<M,other=0.)
        qk=tl.dot(k,tl.trans(q),out_dtype=tl.float32)
        dp=tl.dot(v,tl.trans(g),out_dtype=tl.float32)
        prob=tl.exp2(qk*SCALE2-lse[None,:]*1.4426950408889634)
        ds=(prob*(dp-delta[None,:])).to(tl.bfloat16)
        dk=tl.dot(ds,q,acc=dk,out_dtype=tl.float32)
        dv=tl.dot(prob.to(tl.bfloat16),g,acc=dv,out_dtype=tl.float32)
    tl.store(DK+off,(dk*0.08838834764831845).to(tl.bfloat16),mask=n[:,None]<M)
    tl.store(DV+off,dv.to(tl.bfloat16),mask=n[:,None]<M)

def kv(grad,q,k,v,y,lse,seed,offs,delta=None,bn=32,bm=64,reverse=True,warps=4,stages=1):
    if delta is None:delta=correction(y,grad)
    m=q.size(2)
    scale=float(np.float32(np.float32(128**-.5)*np.float32(np.log2(np.e))))
    dk,dv=torch.empty_like(k),torch.empty_like(v)
    _dkdv[(triton.cdiv(m,bn),24)](q,k,v,grad,lse,delta,dk,dv,m,bn,bm,reverse,scale,
        num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    return dk,dv


@triton.jit(do_not_specialize=['M'], do_not_specialize_on_alignment=['M'])
def _part(Q,K,V,DO,LSE,DOT,TMP,M,BM:tl.constexpr,SCALE2:tl.constexpr):
    i=tl.program_id(0)*BM+tl.arange(0,BM)
    h=tl.program_id(1)
    parity=tl.program_id(2)
    di=tl.arange(0,128)
    n=tl.arange(0,64)
    off=i[:,None]*3072+h*128+di[None,:]
    q=tl.load(Q+off,mask=i[:,None]<M,other=0.)
    do=tl.load(DO+off,mask=i[:,None]<M,other=0.)
    d=tl.load(DOT+h*M+i,mask=i<M,other=0.)
    l=tl.load(LSE+h*M+i,mask=i<M,other=0.)
    acc=tl.zeros((BM,128),tl.float32)
    for j in range(0,tl.cdiv(M,128)):
        acc+=_tile(q,do,K+h*128,V+h*128,n,di,j*2+parity,d,l,M,SCALE2,1,False)
    tl.store(TMP+parity*M*3072+off,acc,mask=i[:,None]<M)

@triton.jit(do_not_specialize=['N'], do_not_specialize_on_alignment=['N'])
def _combine(TMP,DQ,N):
    i=tl.program_id(0)*1024+tl.arange(0,1024)
    v=(tl.load(TMP+i)+tl.load(TMP+N+i))*0.08838834764831845
    tl.store(DQ+i,v.to(tl.bfloat16))

def part(grad,q,k,v,y,lse,seed,offs,bm=64,warps=8,stages=2,delta=None):
    m=q.size(2)
    if delta is None:delta=correction(y,grad)
    assert q.shape==grad.shape==k.shape==v.shape==(1,24,m,128)
    assert all(t.stride()[1:]==(128,3072,1) and t.dtype==torch.bfloat16 for t in (q,k,v,grad))
    assert lse.shape==delta.shape==(1,24,m) and lse.is_contiguous() and delta.is_contiguous()
    scale=float(np.float32(np.float32(128**-.5)*np.float32(np.log2(np.e))))
    tmp=torch.empty((2,m,3072),dtype=torch.float32,device=q.device)
    _part[(triton.cdiv(m,bm),24,2)](q,k,v,grad,lse,delta,tmp,m,bm,scale,num_warps=warps,
        num_stages=stages,enable_fp_fusion=False)
    out=torch.empty_like(q)
    _combine[(3*m,)](tmp,out,m*3072,num_warps=4)
    return out



def all_grad(grad,q,k,v,y,lse,seed,offs):
    grad=grad.transpose(1,2).contiguous().transpose(1,2)
    delta=correction(y,grad)
    dk,dv=kv(grad,q,k,v,y,lse,seed,offs,delta=delta,bn=64,warps=8,stages=2)
    dq=part(grad,q,k,v,y,lse,seed,offs,warps=4,delta=delta)
    return dq,dk,dv
