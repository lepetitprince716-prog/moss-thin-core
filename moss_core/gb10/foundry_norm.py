"""Fused RMS + conditioning or RoPE for the Foundry (one FP32 cast) graph."""
import ctypes
from functools import lru_cache
import torch

from .build import load_library

# FMA for the dot accumulator, separate multiply and subtract for the numerator.
MODE=2


@lru_cache(None)
def _lib():
    lib = load_library("foundry")
    lib.foundry_qk.restype = lib.foundry_mod.restype = None
    lib.joined.restype = lib.packed_grad.restype = None
    return lib


def invoke(x, w, a, b, dy, inv, mode):
    assert x.is_cuda and x.ndim==3 and x.shape==(1,x.size(1),3072) and x.stride(-1)==1
    m=x.size(1)
    out=x.new_empty(x.shape)
    if b is None:
        assert w.numel()==128 and a.shape==(1,m,128) and x.stride(1) in (3072,9216)
        fn,items,extra = _lib().foundry_qk,(x,w,a,dy,out,inv),(m,x.stride(1),mode)
    else:
        assert x.is_contiguous() and w.numel()==a.numel()==b.numel()==3072
        fn,items,extra = _lib().foundry_mod,(x,w,a,b,dy,out,inv),(m,mode)
    ptr=ctypes.c_void_p
    assert all(z is None or z.device==x.device and z.is_contiguous() and z.dtype==torch.bfloat16
               for z in items[1:-1])
    assert x.dtype==torch.bfloat16 and all(z is None or z.data_ptr()%8==0 for z in items[:-1])
    fn(ptr(torch.cuda.current_stream().cuda_stream),*(ptr(z.data_ptr()) if z is not None else ptr()
          for z in items),*extra)
    return out


class FoundryNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,a,b,mode):
        assert not any(t.requires_grad for t in (w,a,b) if t is not None)
        inv=x.new_empty(x.size(1)*(24 if b is None else 1),dtype=torch.float32)
        ctx.save_for_backward(x,w,a,b,inv)
        ctx.mode=mode
        return invoke(x,w,a,b,None,inv,mode)

    @staticmethod
    def backward(ctx,dy):
        x,w,a,b,inv=ctx.saved_tensors
        return invoke(x,w,a,b,dy.contiguous(),inv,ctx.mode),None,None,None,None


def affine(x,w,shift,scale):
    return FoundryNorm.apply(x,w,shift,scale,MODE)


def rotate(x,w,rope):
    return FoundryNorm.apply(x,w,rope,None,MODE).unflatten(-1,(24,128))


def call(fn,tensors,m):
    ptr = ctypes.c_void_p
    fn(ptr(torch.cuda.current_stream().cuda_stream),
       *(ptr(x.data_ptr()) if x is not None else ptr() for x in tensors),m)


class Joined(torch.autograd.Function):
    """Rounded gated residual + FP32 RMS + modulation, both fan-out derivatives."""
    @staticmethod
    def forward(ctx,x,z,gate,w,shift,scale):
        m=x.size(1)
        assert x.shape==z.shape==(1,m,3072)
        assert all(t.is_contiguous() and t.device==x.device and t.dtype==torch.bfloat16
                   and t.is_cuda and t.data_ptr()%8==0 for t in (x,z,gate,w,shift,scale))
        assert all(t.numel()==3072 and not t.requires_grad for t in (gate,w,shift,scale))
        r,y=torch.empty_like(x),torch.empty_like(x)
        inv=x.new_empty(m,dtype=torch.float32)
        call(_lib().joined,(x,w,shift,scale,None,y,inv,z,gate,r),m)
        ctx.save_for_backward(r,gate,w,shift,scale,inv)
        return r,y

    @staticmethod
    def backward(ctx,skip,dy):
        r,gate,w,shift,scale,inv=ctx.saved_tensors
        dx,dz=torch.empty_like(r),torch.empty_like(r)
        call(_lib().joined,(r,w,shift,scale,dy.contiguous(),dx,inv,skip.contiguous(),gate,dz),r.size(1))
        return dx,dz,None,None,None,None


class Packed(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,wq,wk,rope):
        assert x.shape==(1,x.size(1),9216) and x.is_contiguous()
        assert not any(t.requires_grad for t in (wq,wk,rope))
        m=x.size(1)
        q,k,v=x.chunk(3,-1)
        iq=x.new_empty(24*m,dtype=torch.float32)
        ik=torch.empty_like(iq)
        q=invoke(q,wq,rope,None,None,iq,MODE).view(1,m,24,128)
        k=invoke(k,wk,rope,None,None,ik,MODE).view_as(q)
        ctx.save_for_backward(x,wq,wk,rope,iq,ik)
        return q,k,v.contiguous()

    @staticmethod
    def backward(ctx,dq,dk,dv):
        x,wq,wk,rope,iq,ik=ctx.saved_tensors
        dx=torch.empty_like(x)
        q,k,_=x.chunk(3,-1)
        oq,ok,ov=dx.chunk(3,-1)
        call(_lib().packed_grad,(q,wq,rope,dq.contiguous(),oq,iq),x.size(1))
        call(_lib().packed_grad,(k,wk,rope,dk.contiguous(),ok,ik),x.size(1))
        ov.copy_(dv)
        return dx,None,None,None
