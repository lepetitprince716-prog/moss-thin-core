"""Exact decoupled q/k/v adapters, r32 only. Preserve 6-way eager accumulation;
do NOT sum three independent (dX_adapter+dX_base) pairs. No custom base GEMM.
"""
import torch
from torch.nn import functional as F
import triton
import triton.language as tl
from .lora_epilogue import expand

@triton.jit(do_not_specialize=['M'], do_not_specialize_on_alignment=['M'])
def _rank(dh,a,i,j,M):
    rk=tl.arange(0,32)
    d=tl.load(dh+i[:,None]*32+rk[None,:],mask=i[:,None]<M,other=0.)
    w=tl.load(a+rk[:,None]*3072+j[None,:])
    return tl.dot(d,w,input_precision='ieee',out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)

@triton.jit(do_not_specialize=['M'], do_not_specialize_on_alignment=['M'])
def _reverse(XQ,XK,XV,DQ,DK,DV,AQ,AK,AV,OUT,M,BM:tl.constexpr,BN:tl.constexpr):
    i=tl.program_id(0)*BM+tl.arange(0,BM)
    j=tl.program_id(1)*BN+tl.arange(0,BN)
    pos=i[:,None]*3072+j[None,:]
    mv=tl.load(XV+pos,mask=i[:,None]<M,other=0.).to(tl.float32)
    mk=tl.load(XK+pos,mask=i[:,None]<M,other=0.).to(tl.float32)
    mq=tl.load(XQ+pos,mask=i[:,None]<M,other=0.).to(tl.float32)
    x=(mv+_rank(DV,AV,i,j,M)).to(tl.bfloat16).to(tl.float32)
    x=(x+_rank(DK,AK,i,j,M)).to(tl.bfloat16).to(tl.float32)
    x=(x+mk).to(tl.bfloat16).to(tl.float32)
    x=(x+_rank(DQ,AQ,i,j,M)).to(tl.bfloat16).to(tl.float32)
    x=(x+mq).to(tl.bfloat16)
    tl.store(OUT+pos,x,mask=i[:,None]<M)

def reverse(bases,hidden,As,bm=64,bn=64,warps=4):
    m=bases[0].size(0)
    assert all(t.is_cuda and t.is_contiguous() and t.device==bases[0].device for t in (*bases,*hidden,*As))
    assert all(t.shape==(m,3072) and t.dtype==torch.bfloat16 for t in bases)
    assert all(t.shape==(32,3072) and t.dtype==hidden[0].dtype for t in As)
    assert all(t.shape==(m,32) and t.dtype==As[0].dtype for t in hidden)
    assert 3072%bn==0
    dx=torch.empty_like(bases[0])
    _reverse[(triton.cdiv(m,bm),3072//bn)](*bases,*hidden,*As,dx,m,bm,bn,
                                           num_warps=warps,num_stages=1,enable_fp_fusion=False)
    return dx

class QKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,wq,wk,wv,aq,bq,ak,bk,av,bv,compact,triple):
        assert x.ndim==3 and x.size(0)==1 and x.size(-1)==3072 and x.is_contiguous()
        assert x.dtype==torch.bfloat16 and aq.dtype in (torch.bfloat16,torch.float32)
        ws=(wq,wk,wv)
        assert all(not w.requires_grad for w in ws)
        ctx.compact=compact
        ctx.triple=triple
        if triple:
            from .triple_rank import joint
            assert compact=='split' and aq.dtype==torch.float32
            outputs=joint(x[0],(aq.T,ak.T,av.T),0,bm=64,bk=32,warps=8,transpose=True)
            hs=tuple(t.unsqueeze(0) for t in outputs)
        elif compact:
            from .skinny_split import project
            hs=tuple(project(x,a,compact) for a in (aq,ak,av))
        else:
            xx=x.to(aq.dtype)
            hs=tuple(F.linear(xx,a) for a in (aq,ak,av))
        ctx.save_for_backward(x,*ws,aq,bq,ak,bk,av,bv,*hs)
        return tuple(expand(F.linear(x,w),h,b) for w,h,b in zip(ws,hs,(bq,bk,bv)))

    @staticmethod
    def backward(ctx,dq,dk,dv):
        x,wq,wk,wv,aq,bq,ak,bk,av,bv,hq,hk,hv=ctx.saved_tensors
        if not ctx.compact:xx=x.view(-1,3072).to(aq.dtype)
        params=[]
        bases=[]
        hidden=[]
        for d,w,a,b,h in zip((dq,dk,dv),(wq,wk,wv),(aq,ak,av),(bq,bk,bv),(hq,hk,hv)):
            dd=d.reshape(-1,3072)
            if ctx.triple:
                from .skinny_split import skinny
                z=dd.contiguous()
                dh=skinny(z,b,1,'split')
                db=skinny(z.T,h[0],3,'split')
                params.extend([None,db])
            elif ctx.compact:
                from .skinny_split import gradients
                dh,da,db=gradients(x,dd,b,h,ctx.compact)
                params.extend([da,db])
            else:
                z=dd.to(b.dtype)
                dh=z@b
                params.extend([dh.T @ xx, z.T @ h.view(-1, 32)])
            if ctx.needs_input_grad[0]:bases.append(dd@w)
            hidden.append(dh)
        if ctx.triple:
            from .triple_rank import joint
            da=joint(x[0].T,hidden,2,bm=64,bk=16,warps=4)
            params[::2]=[t.T.contiguous() for t in da]
        dx=reverse(bases,hidden,(aq,ak,av)).view_as(x) if ctx.needs_input_grad[0] else None
        return dx,None,None,None,*params,None,None
