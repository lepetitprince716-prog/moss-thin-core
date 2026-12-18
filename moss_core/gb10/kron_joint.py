"""Full-rank f8 W2 GEMM with a rounded W1 epilogue, direct transposed save and optional SiTU.
The inner product is rounded to BF16 before W1. No dense delta or row-major h is stored.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["M"],do_not_specialize_on_alignment=["M"])
def _joint(X,W2,W1,BASE,H,O,ACT,T0,T1,M,K:tl.constexpr,N:tl.constexpr,
           SB:tl.constexpr,R:tl.constexpr,C:tl.constexpr,BK:tl.constexpr,SITU:tl.constexpr,
           SAVE_H: tl.constexpr, H_ONLY: tl.constexpr):
    pid=tl.program_id(0)
    row=tl.arange(0,R)
    i=(pid//(N//C))*R+row
    j=(pid%(N//C))*C+tl.arange(0,C)
    k=tl.arange(0,BK)
    acc=tl.zeros((R,C),tl.float32)
    for kk in range(0,K,BK):
        x=tl.load(X+i[:,None]*K+kk+k[None,:],mask=i[:,None]<M*8,other=0.)
        w=tl.load(W2+j[:,None]*K+kk+k[None,:])
        acc=tl.dot(x,tl.trans(w),acc=acc,out_dtype=tl.float32)
    a=acc.to(tl.bfloat16)
    if SAVE_H:
        tl.store(H+((row%8)*M+i//8)[:,None]*N+j[None,:],a,mask=i[:,None]<M*8)
    # Triton ast_to_ttir visits statements after `if CONSTEXPR: return`; guard with `if not H_ONLY`.
    if not H_ONLY:
        s=tl.arange(0,16)
        w1=tl.load(W1+(s%8)[:,None]*8+(s%8)[None,:],mask=(s//8)[:,None]==(s//8)[None,:],other=0.)
        vec=tl.reshape(tl.permute(tl.reshape(a,(R//16,16,C)),(1,0,2)),(16,R//16*C))
        v=tl.dot(w1,vec,out_dtype=tl.float32).to(tl.bfloat16)
        delta=tl.reshape(tl.permute(tl.reshape(v,(16,R//16,C)),(1,0,2)),(R,C))
        idx=((i//8)*SB+(i%8)*N)[:,None]+j[None,:]
        base=tl.load(BASE+idx,mask=i[:,None]<M*8,other=0.)
        out=(delta.to(tl.float32)+base.to(tl.float32)).to(tl.bfloat16)
        tl.store(O+idx,out,mask=i[:,None]<M*8)
        if SITU:
            h,g=tl.split(tl.permute(tl.reshape(out,(R//8,2,4,C)),(0,2,3,1)))
            left=tl.load(T0+tl.reshape(h,(R//2,C)).to(tl.uint16,bitcast=True).to(tl.int32))
            right=tl.load(T1+tl.reshape(g,(R//2,C)).to(tl.uint16,bitcast=True).to(tl.int32))
            ii=(pid//(N//C))*(R//2)+tl.arange(0,R//2)
            tl.store(ACT+ii[:,None]*N+j[None,:],(left.to(tl.float32)*right.to(tl.float32)).to(tl.bfloat16),mask=ii[:,None]<M*4)


def _tile(n):
    return (64,128,32,4,3) if n==2048 else (64,64,64,4,3)


def replay_h(x, w2):
    """Rebuild linear(X, W2) directly in [1, factor, tokens * N] order.

    The same dot loop, tile and BF16 cast avoid both a second transpose buffer
    and a change in reduction order from switching GEMM implementations.
    """
    m = x.size(1)
    n, k = w2.shape
    r, c, bk, warps, stages = _tile(n)
    h = x.new_empty(1, 8, m * n)
    _joint[(triton.cdiv(m * 8, r) * (n // c),)](
        x, w2, None, None, h, None, None, None, None, m, k, n, 0, r, c, bk,
        SITU=False, SAVE_H=True, H_ONLY=True, num_warps=warps, num_stages=stages,
        enable_fp_fusion=False,
    )
    return h


def fused(x,w1,w2,base,tbl=(None,None),rc=None,out=None,*,save_h=True):
    m=x.size(1)
    n,k=w2.shape
    assert (k,n) in ((384,384),(1024,384),(384,2048))
    assert x.shape==(1,m,8*k) and x.is_contiguous() and w1.shape==(8,8)
    assert w1.is_contiguous() and w2.is_contiguous()
    assert base.shape==(1,m,8*n) and base.stride(-1)==1
    assert base.stride(1) in (8*n,9216) and (tbl[0] is not None)==(n==2048)
    assert all(t.device==x.device and t.dtype==torch.bfloat16 and t.is_cuda
               for t in (x,w1,w2,base,*tbl) if t is not None)
    if rc is None:
        rc=_tile(n)
    r,c,bk,warps,stages=rc
    packed=x.new_empty(1,8,m*n) if save_h else None
    if out is None:
        out=torch.empty_like(base)
    assert out.shape==base.shape and out.stride()[1:]==base.stride()[1:]
    assert out.dtype==x.dtype and out.device==x.device
    active=x.new_empty(1,m,8192) if n==2048 else None
    _joint[(triton.cdiv(m*8,r)*(n//c),)](x,w2,w1,base,packed,out,active,*tbl,m,k,n,
            base.stride(1),r,c,bk,n==2048,SAVE_H=save_h,H_ONLY=False,
            num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    return out,packed,active


