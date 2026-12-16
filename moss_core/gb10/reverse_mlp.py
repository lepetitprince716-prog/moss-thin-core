"""Down dX LoRA expansion + exact SiTU reverse. No [M,8192] dX roundtrip."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from .lora_epilogue import expand
from . import ops

def reverse_tables():
    x=torch.arange(65536,dtype=torch.int32,device='cuda').to(torch.int16).view(torch.bfloat16)
    th,tg,sig=torch.tanh(x/25),torch.tanh(x/4),x.sigmoid()
    def pack(a,b):
        return torch.stack((a,b),-1).contiguous().view(torch.int32).flatten()
    return pack(25*th,1-th*th),pack(4*tg,1-tg*tg),pack(sig,1-sig)

@triton.jit
def _bf(a):
    return a.to(tl.bfloat16).to(tl.float32)

@triton.jit
def _unpack(table,x):
    item=tl.load(table+x.to(tl.uint16,bitcast=True).to(tl.int32))
    a=(item&65535).to(tl.uint16).to(tl.bfloat16,bitcast=True).to(tl.float32)
    b=((item>>16)&65535).to(tl.uint16).to(tl.bfloat16,bitcast=True).to(tl.float32)
    return a,b

@triton.jit(do_not_specialize=['M'], do_not_specialize_on_alignment=['M'])
def _rev(Z,DL,A,SAVED,T0,T1,T2,OUT,M,BM:tl.constexpr,BN:tl.constexpr,MAP:tl.constexpr):
    i=tl.program_id(0)*BM+tl.arange(0,BM)
    j=tl.program_id(1)*BN+tl.arange(0,BN)
    rk=tl.arange(0,32)
    h=tl.load(DL+i[:,None]*32+rk[None,:],mask=i[:,None]<M,other=0.)
    a=tl.load(A+rk[:,None]*8192+j[None,:])
    z=tl.load(Z+i[:,None]*8192+j[None,:],mask=i[:,None]<M,other=0.)
    off=i[:,None]*16384+j[None,:]
    up=tl.load(SAVED+off,mask=i[:,None]<M,other=0.)
    gate=tl.load(SAVED+off+8192,mask=i[:,None]<M,other=0.)
    correction=_bf(tl.dot(h,a,input_precision='ieee',out_dtype=tl.float32))
    d=_bf(z.to(tl.float32)+correction)
    if MAP:
        right,sqh=_unpack(T0,up)
        left,sqg=_unpack(T1,gate)
        sig,dsig=_unpack(T2,gate)
    else:
        th=_bf(libdevice.tanh(_bf(up.to(tl.float32)*(1./25.))))
        tg=_bf(libdevice.tanh(_bf(gate.to(tl.float32)*.25)))
        sig=_bf(tl.div_rn(1.,1.+libdevice.exp(-gate.to(tl.float32))))
        dsig=_bf(1.-sig)
        right=_bf(25.*th)
        left=_bf(4.*tg)
        sqh=_bf(1.-_bf(th*th))
        sqg=_bf(1.-_bf(tg*tg))
    prod=_bf(left*sig)
    dp=_bf(d*right)
    dh=_bf(_bf(_bf(d*prod)*25.)*sqh)
    dg=_bf(_bf(_bf(dp*sig)*4.)*sqg)
    ds=_bf(_bf(_bf(dp*left)*dsig)*sig)
    tl.store(OUT+off,(dh*(1./25.)).to(tl.bfloat16),mask=i[:,None]<M)
    tl.store(OUT+off+8192,(_bf(dg*.25)+ds).to(tl.bfloat16),mask=i[:,None]<M)

def reverse(z,dl,a,saved,tbl,bm=32,bn=64,warps=4,maps=True):
    m=z.numel()//8192
    assert z.shape==(m,8192) and saved.shape==(1,m,16384)
    assert a.shape==(32,8192) and dl.shape==(m,32)
    assert a.dtype==dl.dtype and a.dtype in (torch.float32,torch.bfloat16)
    assert saved.dtype==z.dtype==torch.bfloat16
    assert all(t.is_cuda and t.is_contiguous() and t.device==z.device for t in (z,dl,a,saved,*tbl))
    assert 8192%bn==0
    out=torch.empty_like(saved)
    _rev[(triton.cdiv(m,bm),8192//bn)](z,dl,a,saved,*tbl,out,m,bm,bn,maps,
                 num_warps=warps,num_stages=1,enable_fp_fusion=False)
    return out
class FusedFFN(torch.autograd.Function):
    """Whole up+down autograd node: the only changed arithmetic is the reverse epilogue."""
    @staticmethod
    def forward(ctx,x,wu,au,bu,wd,ad,bd,table,backtable,kw,mode):
        from .skinny_split import project
        from .train_twin import forward_up
        from torch.nn.functional import linear
        assert not wu.requires_grad and not wd.requires_grad and x.dtype==torch.bfloat16
        assert au.dtype==bu.dtype==ad.dtype==bd.dtype
        ctx.mode=mode
        hu=project(x,au,mode)
        active,pre=forward_up(x,wu,hu,bu,table)
        hd=project(active,ad,mode)
        out=expand(linear(active,wd),hd,bd)
        ctx.save_for_backward(x,wu,au,bu,wd,ad,bd,hu,active,pre,hd)
        ctx.table,ctx.kw=backtable,kw
        return out
    @staticmethod
    def backward(ctx,dy):
        from .skinny_split import gradients
        x,wu,au,bu,wd,ad,bd,hu,active,pre,hd=ctx.saved_tensors
        dl,dda,ddb=gradients(active,dy,bd,hd,ctx.mode)
        dz=reverse(dy.reshape(-1,3072)@wd,dl,ad,pre,ctx.table,**ctx.kw)
        dh,dua,dub=gradients(x,dz,bu,hu,ctx.mode)
        dx=expand(dz.reshape(-1,16384)@wu,dh,au.T).view_as(x)
        return dx,None,dua,dub,None,dda,ddb,None,None,None,None
