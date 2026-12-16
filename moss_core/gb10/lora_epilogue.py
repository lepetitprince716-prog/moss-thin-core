"""Rank-32 LoRA: fuse low-rank expansion into a BF16 base result, not into W.
Honour the eager round-to-BF16 boundary BEFORE adding the two branches.
Use the same kernel for dX; dA/dB and hidden dH stay with cuBLAS.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit(do_not_specialize=['M'], do_not_specialize_on_alignment=['M'])
def _expand(Y,H,B,Out,M,N:tl.constexpr,STRIDEN:tl.constexpr,STRIDEK:tl.constexpr,
            BM:tl.constexpr,BN:tl.constexpr):
    rid=tl.program_id(0)*BM+tl.arange(0,BM)
    cid=tl.program_id(1)*BN+tl.arange(0,BN)
    rk=tl.arange(0,32)
    h=tl.load(H+rid[:,None]*32+rk[None,:],mask=rid[:,None]<M,other=0.)
    b=tl.load(B+rk[:,None]*STRIDEK+cid[None,:]*STRIDEN)
    off=rid[:,None]*N+cid[None,:]
    y=tl.load(Y+off,mask=rid[:,None]<M,other=0.)
    d=tl.dot(h,b,input_precision='ieee',out_dtype=tl.float32).to(tl.bfloat16)
    tl.store(Out+off,(y.to(tl.float32)+d.to(tl.float32)).to(tl.bfloat16),mask=rid[:,None]<M)

def expand(y,h,b,bm=64,bn=128,warps=4):
    m,n=y.numel()//y.size(-1),y.size(-1)
    assert n%bn==0 and h.is_contiguous() and y.is_contiguous()
    assert b.shape==(n,32) and h.shape==(*y.shape[:-1],32)
    assert y.dtype==torch.bfloat16 and h.dtype==b.dtype and h.dtype in (torch.bfloat16,torch.float32)
    assert y.device==h.device==b.device and y.is_cuda
    out=torch.empty_like(y)
    _expand[(triton.cdiv(m,bm),n//bn)](y,h,b,out,m,n,b.stride(0),b.stride(1),bm,bn,
            num_warps=warps,num_stages=1,enable_fp_fusion=False)
    return out
