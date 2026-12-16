"""MOSS BF16 fast path. B=1, hidden=3072, heads=24, F=8192, frozen norms.
Lazily compiles kernels.cu via moss_core.gb10.build; no implicit fallback. Capture-safe, current stream.
"""
import os
from ctypes import c_void_p as ptr

import torch
from torch.autograd import Function

from .build import load_library


def _lib():
    return load_library(os.getenv("MOSS_KERNEL", "m4"))


def call(name, tensors, *dims):
    st = ptr(torch.cuda.current_stream().cuda_stream)
    tensors = [ptr(t.data_ptr()) if t is not None else ptr() for t in tensors]
    getattr(_lib(), name)(st, *tensors, *dims)

def check(x,width):
    if not (x.is_cuda and x.dtype==torch.bfloat16 and x.shape[0]==1 and x.ndim==3
            and x.size(-1)==width and x.is_contiguous()): raise ValueError('Expected contiguous B1 MOSS BF16')

class SiTU(Function):
    @staticmethod
    def forward(ctx,hg):
        check(hg,16384)
        y=hg.new_empty((*hg.shape[:-1],8192))
        call('situ',[hg,None,y],hg.shape[1])
        ctx.save_for_backward(hg)
        return y
    @staticmethod
    def backward(ctx,dy):
        hg,=ctx.saved_tensors
        dx=torch.empty_like(hg)
        call('situ',[hg,dy.contiguous(),dx],hg.shape[1])
        return dx

class QK(Function):
    @staticmethod
    def forward(ctx,x,w,rope):
        if not (x.ndim==3 and x.shape[0]==1 and x.shape[-1]==3072 and x.stride(-1)==1
                and rope.shape==(1,x.shape[1],128) and rope.is_contiguous() and w.numel()==128
                and w.is_contiguous() and not w.requires_grad and not rope.requires_grad
                and x.dtype==w.dtype==rope.dtype==torch.bfloat16 and x.is_cuda and x.device==rope.device==w.device):
            raise ValueError('Expected B1 MH128 frozen weights, true sequence RoPE and BF16')
        y=x.new_empty((1,x.size(1),24,128))
        call('qk',[x,w,rope,None,y],x.size(1),x.stride(1))
        ctx.save_for_backward(x,w,rope)
        return y
    @staticmethod
    def backward(ctx,dy):
        x,w,rope=ctx.saved_tensors
        dx=x.new_empty(x.shape)
        call('qk',[x,w,rope,dy.contiguous(),dx],x.size(1),x.stride(1))
        return dx,None,None

class Mod(Function):
    @staticmethod
    def forward(ctx,x,w,shift,scale):
        check(x,3072)
        for p in (w,shift,scale):
            if p.numel()!=3072 or not p.is_contiguous() or p.requires_grad or p.dtype!=x.dtype or p.device!=x.device:
                raise ValueError('Only frozen modulation is supported')
        y=torch.empty_like(x)
        call('mod',[x,w,shift,scale,None,y],x.size(1))
        ctx.save_for_backward(x,w,shift,scale)
        return y
    @staticmethod
    def backward(ctx,dy):
        x,w,shift,scale=ctx.saved_tensors
        dx=torch.empty_like(x)
        call('mod',[x,w,shift,scale,dy.contiguous(),dx],x.size(1))
        return dx,None,None,None

class FanoutMod(Function):
    """Expose the residual as a separate output to preserve autograd's addition order."""
    @staticmethod
    def forward(ctx,x,w,shift,scale):
        return x,Mod.forward(ctx,x,w,shift,scale)
    @staticmethod
    def backward(ctx,skip,dy):
        x,w,shift,scale=ctx.saved_tensors
        dx=torch.empty_like(x)
        call('mod_reverse_skip',[x,w,shift,scale,dy.contiguous(),skip.contiguous(),dx],x.size(1))
        return dx,None,None,None

class Residual(Function):
    @staticmethod
    def forward(ctx,x,z,gate):
        check(x,3072)
        check(z,3072)
        assert x.shape==z.shape and gate.numel()==3072 and not gate.requires_grad and gate.is_contiguous()
        assert x.dtype==gate.dtype and x.device==gate.device==z.device
        y=torch.empty_like(x)
        call('residual',[x,z,gate,y],x.size(1))
        ctx.save_for_backward(gate)
        return y
    @staticmethod
    def backward(ctx,dy):
        g,=ctx.saved_tensors
        return dy,dy*g,None

situ=SiTU.apply
qk=QK.apply
mod=Mod.apply
fanout_mod=FanoutMod.apply
residual=Residual.apply


class ResidualNorm(Function):
    @staticmethod
    def forward(ctx,x,z,gate,w,shift,scale):
        check(x,3072)
        check(z,3072)
        assert x.shape==z.shape and x.device==z.device
        for p in (gate,w,shift,scale):
            assert p.numel()==3072 and not p.requires_grad and p.device==x.device
            assert p.dtype==x.dtype and p.is_contiguous() and p.data_ptr()%8==0
        assert x.data_ptr()%8==z.data_ptr()%8==0
        r=torch.empty_like(x)
        y=torch.empty_like(x)
        call('resnorm',[x,z,gate,w,shift,scale,r,y],x.shape[1])
        ctx.save_for_backward(r,gate,w,shift,scale)
        return r,y
    @staticmethod
    def backward(ctx,skip,dy):
        r,g,w,shift,scale=ctx.saved_tensors
        dx=torch.empty_like(r)
        call('mod_reverse_skip',[r,w,shift,scale,dy.contiguous(),skip.contiguous(),dx],r.size(1))
        return dx,dx*g,None,None,None,None
resnorm=ResidualNorm.apply

