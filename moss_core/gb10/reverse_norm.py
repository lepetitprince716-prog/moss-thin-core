"""Reverse branch fusion, tested against ordered fanout and the original gate."""
import ctypes
from functools import lru_cache
import torch
from . import ops
from .build import load_library

@lru_cache(None)
def library(tag):
    if tag not in ('rev1','rev2','revcheck'):raise ValueError('Unrecognized reverse build')
    lib=load_library(tag)
    lib.both_grad.restype=None
    return lib

def joint(r,w,scale,dy,skip,gate,mode,tag):
    m=r.size(1)
    assert mode in range(5) and r.shape==dy.shape==skip.shape==(1,m,3072)
    if tag=='rev2' and mode not in (0,2,4):raise ValueError('rev2 supports only modes 0, 2 and 4')
    assert w.numel()==scale.numel()==gate.numel()==3072
    t=(r,w,scale,dy,skip,gate)
    assert all(z.dtype==torch.bfloat16 and z.is_cuda and z.device==r.device and
               z.is_contiguous() and z.data_ptr()%8==0 for z in t)
    dx,dz=torch.empty_like(r),torch.empty_like(r)
    ptr=ctypes.c_void_p
    library(tag).both_grad(ptr(torch.cuda.current_stream().cuda_stream),
        *(ptr(z.data_ptr()) for z in (*t,dx,dz)),m,mode)
    return dx,dz

class ReverseNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,z,gate,w,shift,scale,mode,tag):
        ctx.which=mode,tag
        return ops.ResidualNorm.forward(ctx,x,z,gate,w,shift,scale)
    @staticmethod
    def backward(ctx,skip,dy):
        r,gate,w,shift,scale=ctx.saved_tensors
        dx,dz=joint(r,w,scale,dy.contiguous(),skip.contiguous(),gate,*ctx.which)
        return dx,dz,None,None,None,None,None,None
