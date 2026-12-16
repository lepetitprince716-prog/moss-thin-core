"""Batch-one MOSS stacks. The v3 and Foundry arithmetic contracts are deliberately separate."""
from functools import partial
import torch
import torch.nn.functional as F
from . import ops
from .ffn_tile import tables
from .qkv_epilogue import QKV
from .reverse_mlp import FusedFFN, reverse_tables
from .reverse_norm import ReverseNorm
from .skinny_split import compact
from .split_attn import SplitBackward


def attend(q, k, v, native):
    q, k = q.transpose(1,2), k.transpose(1,2)
    v = v.contiguous().view(1,-1,24,128).transpose(1,2)
    if native:
        att = F.scaled_dot_product_attention(q,k,v)
    else:
        att = SplitBackward.apply(q,k,v,-4)
    return att.transpose(1,2).flatten(2)


def lora_pair(layer):
    if hasattr(layer,"A"):
        return layer.A, layer.B
    assert len(layer.lora_A)==1 and layer.scale==1 and layer.adapter_dtype=="fp32"
    b = layer.lora_B[0] if len(layer.lora_B)==1 else torch.cat(list(layer.lora_B))
    return layer.lora_A[0], b


def make_forward(model, track, kind, variant):
    split = "split" if variant.startswith("fast") else ""
    native = variant in ("native", "sdpa")
    lokr = kind=="lokr"
    if lokr:
        from .kron import project, KronUp
        if variant in ("fast2","fast3"):
            table=tables()
        def proj(x, layer):
            return project(x, layer, variant)
    else:
        table, backtable = tables(), reverse_tables()
        tile = dict(bm=16,bn=128,warps=4,maps=True)
        def proj(x, layer):
            return compact(x, layer.weight, *lora_pair(layer), split)

    def ffn(y, p):
        u, d = p["ffn_up_gate"], p["ffn_down"]
        if lokr:
            if variant in ("fast2","fast3"):
                active=KronUp.apply(y,u.w1_list[0].bfloat16(),u.w2_list[0].bfloat16(),u.base(y),table,variant=="fast3")
                return proj(active,d)
            return proj(ops.situ(proj(y,u)),d)
        return FusedFFN.apply(y, u.weight, *lora_pair(u), d.weight, *lora_pair(d),
                              table, backtable, tile, split)

    if track != "foundry":
        raise ValueError(f"Unsupported track: {track} (expected 'foundry')")
    if variant in ("fast2", "fast3"):
        return partial(joined_forward, model, proj, ffn, native)
    from .foundry_norm import affine, rotate
    def block(layer, x, rope, modulation):
        sa, ca, ga, sf, cf, gf = modulation.unbind(1)
        p = layer.proj
        y = affine(x, layer.norm1.weight, sa, ca)
        q, k, v = proj(y, p["qkv"]).chunk(3, -1)
        q = rotate(q, layer.q_norm.weight, rope)
        k = rotate(k, layer.k_norm.weight, rope)
        att = proj(attend(q, k, v, native), p["o"])
        x = ops.residual(x, att, ga)
        y = affine(x, layer.norm2.weight, sf, cf)
        return ops.residual(x, ffn(y, p), gf)
    for layer in model.layers:
        layer.forward = partial(block, layer)
    return model


def joined_forward(model,proj,ffn,native,z,t,text):
    """Preserve Foundry time, text, position and loss strides; fuse across block boundaries."""
    from ..model import rope3d
    from .foundry_norm import Joined,Packed,affine
    assert z.shape[:2]==(1,128) and text.size(0)==1
    h,w=z.shape[-2:]
    mod,head=model.time_conditioning(t,1)
    video=model.video_embedder(z.flatten(2).transpose(1,2).contiguous())
    text=model.text_embedder.proj(text.to(video.dtype))
    rope=rope3d(model.config,h,w,text.size(1),video.device).to(video.dtype)
    for block in model.text_embedder.blocks:
        text=block(text,rope[:,h*w:])
    x=torch.cat((video,text),1)
    sa,ca,ga,sf,cf,gf=mod.unbind(1)
    pending=None
    for layer in model.layers:
        p=layer.proj
        if pending is None:
            y=affine(x,layer.norm1.weight,sa,ca)
        else:
            x,y=Joined.apply(x,pending,gf,layer.norm1.weight,sa,ca)
        q,k,v=Packed.apply(proj(y,p["qkv"]),layer.q_norm.weight,layer.k_norm.weight,rope)
        att=proj(attend(q,k,v,native),p["o"])
        x,y=Joined.apply(x,att,ga,layer.norm2.weight,sf,cf)
        pending=ffn(y,p)
    x=ops.residual(x,pending,gf)
    x=model.final_norm_video(x[:,:h*w])
    x=x*(1+head[:,1,None])+head[:,0,None]
    return model.final_linear_video(x).transpose(1,2).reshape(1,-1,h,w)
