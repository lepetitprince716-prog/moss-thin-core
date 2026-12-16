"""Full-rank f=8. W2 uses cuBLAS or a joint GEMM; keep the original bmm layout for dW1.
Fuse the W1 contraction, packing for dW1 and (in forward) the rounded base add.
Two tokens share one block-diagonal MMA. Gate is identically one in these recipes.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from .kron_joint import fused


@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def _axis(X, W, BASE, PACK, OUT, M, D:tl.constexpr, SX:tl.constexpr, SB:tl.constexpr,
          ADD:tl.constexpr, TRANS:tl.constexpr, BN:tl.constexpr, SO:tl.constexpr,
          ACT, T0, T1, SITU:tl.constexpr):
    pid = tl.program_id(0)
    row = tl.arange(0,16)
    i = (pid // (D//BN))*2 + row//8
    j = (pid % (D//BN))*BN + tl.arange(0,BN)
    sub = row % 8
    x = tl.load(X + (i*SX + sub*D)[:,None] + j[None,:], mask=i[:,None]<M, other=0.)
    tl.store(PACK + ((sub*M+i)*D)[:,None]+j[None,:], x, mask=i[:,None]<M)
    w = tl.load(W + sub[:,None]*8 + sub[None,:],
                mask=row[:,None]//8==row[None,:]//8, other=0.)
    if TRANS:
        w = tl.trans(w)
    y = tl.dot(w,x,out_dtype=tl.float32).to(tl.bfloat16)
    if ADD:
        base = tl.load(BASE+(i*SB + sub*D)[:,None]+j[None,:], mask=i[:,None]<M, other=0.)
        y = (base.to(tl.float32)+y.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + (i*SO+sub*D)[:,None] + j[None,:],y,mask=i[:,None]<M)


    if SITU:
        h,g = tl.split(tl.permute(tl.reshape(y,(2,2,4,BN)),(0,2,3,1)))
        h = tl.reshape(h,(8,BN)).to(tl.uint16,bitcast=True).to(tl.int32)
        g = tl.reshape(g,(8,BN)).to(tl.uint16,bitcast=True).to(tl.int32)
        left = tl.load(T0+h).to(tl.float32)
        right = tl.load(T1+g).to(tl.float32)
        subrow = tl.arange(0,8)
        token = (pid // (D//BN))*2+subrow//4
        pos = (token*4+subrow%4)[:,None]*D + j[None,:]
        tl.store(ACT+pos,(left*right).to(tl.bfloat16),mask=token[:,None]<M)


def axis(x,w,base=None,out=None,active=None,tables=(None,None)):
    m,n = x.shape[1:]
    assert n in (3072,16384) and x.shape[0]==1 and x.stride(-1)==1
    assert w.shape==(8,8) and w.is_contiguous() and x.dtype==w.dtype==torch.bfloat16
    if base is not None:
        assert x.shape==base.shape and base.stride(-1)==1 and base.dtype==x.dtype
    d = n//8
    pack = x.new_empty((1,8,m*d))
    if out is None:
        out = x.new_empty((1,m,n))
    if active is not None:
        assert n==16384 and active.shape==(1,m,8192)
    assert out.shape==x.shape and out.stride(-1)==1
    _axis[(triton.cdiv(m,2)*(d//128),)](x,w,base,pack,out,m,d,x.stride(1),
          0 if base is None else base.stride(1),base is not None,base is None,128,
          out.stride(1),active,*tables,active is not None,
          num_warps=4,num_stages=1,enable_fp_fusion=False)
    return out,pack


class Branch(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w1,w2,base,joint):
        if joint:
            y,pack,_=fused(x,w1,w2,base)
        else:
            m = x.size(1)
            h = F.linear(x.reshape(m*8,-1), w2)
            y,pack = axis(h.view(1,m,-1),w1,base)
        ctx.save_for_backward(x,w1,w2,pack)
        return y

    @staticmethod
    def backward(ctx,dy):
        x,w1,w2,h = ctx.saved_tensors
        return (*branch_grad(x,w1,w2,h,dy,ctx.needs_input_grad[0]),dy,None)


def branch_grad(x,w1,w2,h,dy,need_dx):
    dh,grad = axis(dy,w1)
    dw1 = torch.bmm(grad,h.transpose(1,2)).view(8,8)
    dh = dh.view(-1,w2.size(0))
    dw2 = dh.T @ x.view(-1,w2.size(1))
    dx = (dh @ w2).view_as(x) if need_dx else None
    return dx,dw1,dw2


def project(x,layer,variant):
    # Base must remain a separate edge for the v3 six-way BF16 dX accumulation.
    assert x.is_contiguous() and x.dtype==torch.bfloat16 and layer.factor==8
    base = layer.base(x)
    if variant=="blas":
        parts = [layer._kron_apply(x,a,b) for a,b in zip(layer.w1_list,layer.w2_list)]
        return base + (parts[0] if len(parts)==1 else torch.cat(parts,-1))
    if len(layer.names)==1:
        return Branch.apply(x,layer.w1_list[0].bfloat16(),layer.w2_list[0].bfloat16(),base,variant=="fast3")
    if variant in ("fast2","fast3"):
        weights=[t.bfloat16() for pair in zip(layer.w1_list,layer.w2_list) for t in pair]
        return PackedKron.apply(x,base,variant=="fast3",*weights)
    ys = [Branch.apply(x,a.bfloat16(),b.bfloat16(),y,False)
          for a,b,y in zip(layer.w1_list,layer.w2_list,base.chunk(len(layer.names),-1))]
    return torch.cat(ys,-1)


class KronUp(torch.autograd.Function):
    """Write the rounded preactivation once; use the same registers for SiTU."""
    @staticmethod
    def forward(ctx,x,w1,w2,base,tables,joint):
        if joint:
            pre,pack,active=fused(x,w1,w2,base,tables)
        else:
            m=x.size(1)
            h=F.linear(x.view(m*8,-1),w2)
            active=x.new_empty((1,m,8192))
            pre,pack=axis(h.view(1,m,-1),w1,base,active=active,tables=tables)
        ctx.save_for_backward(x,w1,w2,pack,pre)
        return active

    @staticmethod
    def backward(ctx,dactive):
        from . import ops
        x,w1,w2,h,pre=ctx.saved_tensors
        dy=torch.empty_like(pre)
        ops.call("situ",[pre,dactive.contiguous(),dy],pre.size(1))
        return (*branch_grad(x,w1,w2,h,dy,ctx.needs_input_grad[0]),dy,None,None)


class PackedKron(torch.autograd.Function):
    """Write the three independent W1 epilogues directly into a packed QKV activation."""
    @staticmethod
    def forward(ctx,x,base,joint,*weights):
        m=x.size(1)
        assert len(weights)==6 and base.shape==(1,m,9216)
        out=torch.empty_like(base)
        packs=[]
        for i,(b,y) in enumerate(zip(base.chunk(3,-1),out.chunk(3,-1))):
            w1,w2=weights[2*i:2*i+2]
            if joint:
                _,pack,_=fused(x,w1,w2,b,out=y)
            else:
                h=F.linear(x.view(m*8,-1),w2)
                _,pack=axis(h.view(1,m,-1),w1,b,out=y)
            packs.append(pack)
        ctx.save_for_backward(x,*weights,*packs)
        return out

    @staticmethod
    def backward(ctx,dy):
        x,*data=ctx.saved_tensors
        gs=dy.chunk(3,-1)
        dx=None
        weights=[None]*6
        for i in (2,1,0):
            w1,w2=data[2*i:2*i+2]
            part,da,db=branch_grad(x,w1,w2,data[6+i],gs[i],ctx.needs_input_grad[0])
            weights[2*i:2*i+2]=da,db
            if part is not None:
                dx=part if dx is None else dx+part
        return dx,dy,None,*weights
