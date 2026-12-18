"""Batch-one LoRA and LoKr kernels with a shared transformer forward."""
from functools import partial
import torch
import torch.nn.functional as F
from . import ops
from .ffn_tile import tables
from .reverse_mlp import FusedFFN, reverse_tables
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
    assert len(layer.lora_A)==1 and layer.scale==1 and layer.adapter_dtype=="fp32"
    b = layer.lora_B[0] if len(layer.lora_B)==1 else torch.cat(list(layer.lora_B))
    return layer.lora_A[0], b


def make_lora_forward(model):
    table, backtable = tables(), reverse_tables()
    tile = dict(bm=16, bn=128, warps=4, maps=True)

    def proj(x, layer):
        return compact(x, layer.weight, *lora_pair(layer), "split")

    def ffn(y, p):
        u, d = p["ffn_up_gate"], p["ffn_down"]
        return FusedFFN.apply(y, u.weight, *lora_pair(u), d.weight, *lora_pair(d),
                              table, backtable, tile, "split")

    return partial(joined_forward, model, proj, ffn, False)


def make_lokr_forward(model):
    from .kron import KronUp, project

    table = tables()

    def proj(x, layer):
        return project(x, layer, "fast3")

    def ffn(y, p):
        u = p["ffn_up_gate"]
        active = KronUp.apply(y, u.w1_list[0].bfloat16(), u.w2_list[0].bfloat16(), u.base(y), table, True)
        return proj(active, p["ffn_down"])

    return partial(joined_forward, model, proj, ffn, False)


def joined_forward(model,proj,ffn,native,z,t,text):
    """Preserve Foundry time, text, position and loss strides; fuse across block boundaries."""
    from ..model import rope3d
    from .foundry_norm import Joined,Packed,affine
    assert z.shape[:2]==(1,128) and text.size(0)==1
    h,w=z.shape[-2:]
    mod,head=model.time_conditioning(t,1)
    video = z.flatten(2).transpose(1, 2).to(model.video_embedder.weight.dtype)
    video = model.video_embedder(video.contiguous())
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
