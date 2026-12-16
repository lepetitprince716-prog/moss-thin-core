"""Flash forward; exact even/odd dQ and reverse dK/dV. Never change global determinism."""
import torch
from torch.autograd import Function
from .dq_triton import all_grad
fw=torch.ops.aten._scaled_dot_product_flash_attention.default
def flash(q,k,v):
    y,lse,cq,ck,m,n,seed,offs,_=fw(q,k,v,0.,False,False)
    assert cq is None and ck is None and q.size(-1)==128
    return y,lse,seed,offs

class SplitBackward(Function):
    @staticmethod
    def forward(ctx,q,k,v,tile):
        y,lse,seed,offs=flash(q,k,v)
        ctx.save_for_backward(q,k,v,y,lse,seed,offs)
        ctx.tile=tile
        return y
    @staticmethod
    def backward(ctx,dy):
        assert ctx.tile==-4
        return (*all_grad(dy,*ctx.saved_tensors),None)
