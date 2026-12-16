"""Triton split-K, preserving native order. Probe-derived SM121/Torch configuration only."""
import torch
import triton
import triton.language as tl
import json
from functools import lru_cache
from pathlib import Path

@triton.jit(do_not_specialize=['M', 'K', 'CUT', 'S'], do_not_specialize_on_alignment=['M', 'K', 'CUT', 'S'])
def _partial(X,Y,Z,M,K,XS0:tl.constexpr,XS1:tl.constexpr,
             YS0:tl.constexpr,YS1:tl.constexpr,BM:tl.constexpr,BK:tl.constexpr,
             CUT,S):
    split=tl.program_id(1)
    i=tl.program_id(0)*BM+tl.arange(0,BM)
    j=tl.arange(0,32)
    k=tl.arange(0,BK)
    start=split*CUT
    entry=tl.zeros((BM,32),tl.float32)
    for step in range(0,tl.cdiv(CUT,BK)):
        local=k+step*BK
        p=local+start
        good=(p<K)&(local<CUT)
        a=tl.load(X+i[:,None]*XS0+p[None,:]*XS1,mask=(i[:,None]<M)&good[None,:],other=0.)
        b=tl.load(Y+p[:,None]*YS0+j[None,:]*YS1,mask=good[:,None],other=0.)
        entry=tl.dot(a.to(tl.float32),b,acc=entry,input_precision='ieee',out_dtype=tl.float32)
    tl.store(Z+split*M*32+i[:,None]*32+j[None,:],entry,mask=i[:,None]<M)

@triton.jit(do_not_specialize=['S', 'N'], do_not_specialize_on_alignment=['S', 'N'])
def _reduce(Z,OUT,N,S,REVERSE:tl.constexpr):
    i=tl.program_id(0)*256+tl.arange(0,256)
    z=tl.zeros((256,),tl.float32)
    for j in range(0,S):
        s=S-1-j if REVERSE else j
        z+=tl.load(Z+s*N+i,mask=i<N,other=0.)
    tl.store(OUT+i,z,mask=i<N)

def partial(x,y,cut,bm=64,bk=16,warps=4,stages=3):
    m,k=x.shape
    assert y.shape==(k,32) and x.dtype==torch.bfloat16 and y.dtype==torch.float32
    assert x.device==y.device and x.is_cuda
    s=triton.cdiv(k,cut)
    parts=torch.empty((s,m,32),dtype=torch.float32,device=x.device)
    _partial[(triton.cdiv(m,bm),s)](x,y,parts,m,k,*x.stride(),*y.stride(),bm,bk,cut,s,
                      num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    return parts

def merge(parts,rev=False):
    s,m,n=parts.shape
    out=torch.empty_like(parts[0])
    _reduce[(triton.cdiv(m*n,256),)](parts,out,m*n,s,rev,num_warps=4)
    return out


def signature():
    import os
    return dict(torch=str(torch.__version__), triton=triton.__version__,
                gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                precision=torch.get_float32_matmul_precision())


@lru_cache(None)
def plan():
    path=Path(__file__).with_name("split_plan.json")
    if not path.exists():
        return {}
    spec=json.loads(path.read_text())
    return spec['cuts'] if spec['signature']==signature() else {}


def cut_for(m,k,col):
    return plan().get(str(m),{}).get(str(k),[None]*4)[col]


def native(x,y,col):
    # dA's actual ATen operation is [32,M]@[M,in], not its transpose.
    if col==2:
        return (y.T @ x.T.float()).T
    return x.float() @ y


def split_mm(x,y,col,cut):
    if col==0:
        y=y.contiguous()
    bm=32 if col==0 and x.size(1)==8192 else 64
    return merge(partial(x,y,cut,bm=bm,bk=32 if col<2 else 16))


def skinny(x,y,col,mode):
    assert x.ndim==y.ndim==2 and col in range(4)
    assert x.dtype==torch.bfloat16 and y.dtype==torch.float32
    m,k=x.shape if col<2 else x.T.shape
    cut=cut_for(m,k,col) if mode=='split' else None
    if not cut:
        return native(x,y,col)
    assert x.stride()==((k,1) if col<2 else (1,k))
    assert y.stride()==((1,k) if col==0 else (32,1))
    return split_mm(x,y,col,cut)
def project(x,a,mode):
    assert x.is_contiguous() and a.is_contiguous() and x.ndim==3 and x.shape[0]==1
    return skinny(x[0],a.T,0,mode).unsqueeze(0)

def gradients(x,dy,b,h,mode):
    # Inputs are BF16, adapter matrices/outputs and all products are IEEE FP32.
    x2=x.view(-1,x.size(-1))
    z=dy.reshape(-1,b.size(0)).contiguous()
    dh=skinny(z,b,1,mode)
    da=skinny(x2.T,dh,2,mode).T.contiguous()
    db=skinny(z.T,h.view(-1,32),3,mode)
    return dh,da,db

class Compact(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,a,b,mode):
        from .lora_epilogue import expand
        assert not w.requires_grad
        ctx.mode=mode
        h=project(x,a,mode)
        ctx.save_for_backward(x,w,a,b,h)
        return expand(torch.nn.functional.linear(x,w),h,b)
    @staticmethod
    def backward(ctx,dy):
        from .lora_epilogue import expand
        x,w,a,b,h=ctx.saved_tensors
        dh,da,db=gradients(x,dy,b,h,ctx.mode)
        dx=expand(dy.reshape(-1,b.size(0))@w,dh,a.T).view_as(x) if ctx.needs_input_grad[0] else None
        return dx,None,da,db,None
compact=Compact.apply
