"""Training variant: materialize only the rounded SiTU input needed by backward."""
import torch
D=torch.bfloat16
import triton
from .ffn_tile import _twin,tables
from torch.nn import functional as F
from . import ops


def forward_up(x,w,h,b,t,warps=4,bm=128,bn=64,stages=3,pair=True):
    assert x.is_contiguous() and x.shape==(1,x.size(1),3072) and x.dtype==D
    assert w.shape==(16384,3072) and w.is_contiguous() and w.dtype==D
    assert h.dtype==b.dtype and h.dtype in (D,torch.float32)
    assert h.shape==(1,x.size(1),32) and b.shape==(16384,32)
    assert h.is_contiguous() and b.is_contiguous()
    assert all(v.is_cuda and v.device==x.device for v in (w,h,b,*t))
    m=x.size(1)
    out=x.new_empty((1,m,8192))
    saved=x.new_empty((1,m,16384))
    _twin[(triton.cdiv(m,bm)*(8192//bn),)](x,w,*t,out,m,bm,bn,32,8,pair,h,b,saved,True,
                num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    return out,saved
