"""FP32 master adapters, split projection export and effective update norms."""
import math

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, names, rank, alpha, shared, adapter_dtype="input"):
        super().__init__()
        if adapter_dtype not in ("input", "fp32"):
            raise ValueError(adapter_dtype)
        self.base, self.names = base, names
        self.alpha, self.scale = alpha, alpha / rank
        self.adapter_dtype = adapter_dtype
        opts = dict(device=base.weight.device, dtype=torch.float32)
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()
        for i in range(len(names)):
            if i == 0 or not shared:
                a = torch.empty(rank, base.in_features, **opts)
                self.lora_A.append(nn.init.kaiming_uniform_(a, a=math.sqrt(5)))
            self.lora_B.append(torch.zeros(base.out_features // len(names), rank, **opts))

    @property
    def weight(self):
        return self.base.weight

    def pairs(self):
        for i, b in enumerate(self.lora_B):
            yield self.lora_A[0 if len(self.lora_A) == 1 else i], b

    def forward(self, x):
        base_out = self.base(x)
        fp32 = self.adapter_dtype == "fp32"
        lx = x.float() if fp32 else x
        if len(self.lora_A) == 1:
            b = self.lora_B[0] if len(self.lora_B) == 1 else torch.cat(list(self.lora_B))
            a = self.lora_A[0] if fp32 else self.lora_A[0].to(lx.dtype)
            bw = b if fp32 else b.to(lx.dtype)
            delta = F.linear(F.linear(lx, a), bw)
        else:
            delta = torch.cat([
                F.linear(F.linear(lx, a if fp32 else a.to(lx.dtype)),
                         b if fp32 else b.to(lx.dtype))
                for a, b in self.pairs()
            ], -1)
        return base_out + (delta * self.scale).to(base_out.dtype)


def inject_lora(model, rank, alpha, qkv_mode="fused", exclude_layer22=False, adapter_dtype="input"):
    if qkv_mode not in ("fused", "independent"):
        raise ValueError(qkv_mode)
    model.requires_grad_(False)
    for i, block in enumerate(model.layers):
        if exclude_layer22 and i == 22:
            continue
        for name, base in block.proj.items():
            names = ("q", "k", "v") if name == "qkv" else (name,)
            block.proj[name] = LoRALinear(base, names, rank, alpha, qkv_mode == "fused",
                                          adapter_dtype=adapter_dtype)


def projections(model):
    for i, block in enumerate(model.layers):
        for layer in block.proj.values():
            if isinstance(layer, LoRALinear):
                for name, (a, b) in zip(layer.names, layer.pairs()):
                    yield i, name, a, b, layer.alpha


@torch.no_grad()
def export_lora(model, path, dtype=torch.bfloat16, metadata: dict[str, str] | None = None):
    state = {}
    for i, name, a, b, alpha in projections(model):
        prefix = f"diffusion_model.layers.{i}.proj.{name}"
        # Even for FP32 CPU masters, each shared input matrix needs its own storage.
        state[prefix + ".lora_A.weight"] = a.to("cpu", dtype, copy=True)
        state[prefix + ".lora_B.weight"] = b.to("cpu", dtype, copy=True)
        if alpha != a.size(0):
            state[prefix + ".alpha"] = torch.tensor(alpha, dtype=torch.float32)
    save_file(state, path, metadata=metadata)


@torch.no_grad()
def top_sv_fraction(a, b):
    """Exact top singular value fraction sigma_1 / ||B A||_F via thin QR + rank-r SVD."""
    a64, b64 = a.detach().cpu().double(), b.detach().cpu().double()
    rb = torch.linalg.qr(b64, mode="r").R
    ra = torch.linalg.qr(a64.T, mode="r").R
    s = torch.linalg.svdvals(rb @ ra.T)
    sn = s.norm().item()
    return (s[0].item() / sn) if sn > 0.0 else None


@torch.no_grad()
def diagnostics(model):
    """Per-projection means, 5-band depth profile, and thin-QR L22 q spectrum."""
    groups = {key: [] for key in ("all", "attn", "ffn", "early", "mid", "late", "l22")}
    o_by_layer, q_by_layer = {}, {}
    sv22 = None
    for i, name, a, b, alpha in projections(model):
        a64, b64 = a.cpu().double(), b.cpu().double()
        squared = ((b64.T @ b64) * (a64 @ a64.T)).sum().clamp_min(0)
        norm = abs(alpha / a64.size(0)) * math.sqrt(squared.item())
        pair = (norm, norm / math.sqrt(b64.size(0) * a64.size(1)))
        groups["all"].append(pair)
        groups["ffn" if name.startswith("ffn") else "attn"].append(pair)
        groups["early" if i < 14 else "mid" if i < 28 else "late"].append(pair)
        if i == 22:
            groups["l22"].append(pair)
        if name == "o":
            o_by_layer[i] = norm
        elif name == "q":
            q_by_layer[i] = norm
            if i == 22:
                sv22 = top_sv_fraction(a, b)
    out = {metric: {g: sum(p[j] for p in pairs) / len(pairs) if pairs else 0.0
                    for g, pairs in groups.items()}
           for j, metric in enumerate(("EFF_dW", "EFF_RMS"))}
    bands = ((0, 6), (6, 14), (14, 24), (24, 34), (34, 42))
    o_b5 = [sum(o_by_layer[k] for k in range(lo, hi) if k in o_by_layer) /
            max(1, sum(1 for k in range(lo, hi) if k in o_by_layer))
            if any(k in o_by_layer for k in range(lo, hi)) else None
            for lo, hi in bands]
    q_b5 = [sum(q_by_layer[k] for k in range(lo, hi) if k in q_by_layer) /
            max(1, sum(1 for k in range(lo, hi) if k in q_by_layer))
            if any(k in q_by_layer for k in range(lo, hi)) else None
            for lo, hi in bands]
    out["depth"] = {
        "o_b5": o_b5,
        "q_b5": q_b5,
        "o_ratio": (o_b5[2] / o_b5[0]) if (o_b5[0] and o_b5[2] is not None) else None,
        "q_ratio": (q_b5[2] / q_b5[0]) if (q_b5[0] and q_b5[2] is not None) else None,
        "l04_o": o_by_layer.get(4),
        "l05_o": o_by_layer.get(5),
        "l15_o": o_by_layer.get(15),
        "sv22": sv22,
    }
    return out
