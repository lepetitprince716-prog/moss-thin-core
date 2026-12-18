"""Fast zero-materialization Full-Rank LoKr adapters with compile-safe tensor g(sigma) gating,
gauge-aligned FP32 factor EMA / offline SWA, and ComfyUI-native LyCORIS export for MOSS-Image-Base."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn


def _factor_dim(dim: int, factor: int) -> tuple[int, int]:
    if dim % factor == 0:
        return factor, dim // factor
    for f in range(factor, 0, -1):
        if dim % f == 0:
            return f, dim // f
    return 1, dim


def align_lokr_gauge(
    w1: torch.Tensor,
    w2: torch.Tensor,
    ref_w1: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align scalar gauge (c * W1, W2 / c) against ref_w1 so factor averaging tracks W1 (x) W2."""
    w1_f = w1.float()
    w2_f = w2.float()
    ref_f = ref_w1.float()
    n_w1 = float(w1_f.norm().item())
    n_ref = float(ref_f.norm().item())
    if n_w1 <= eps or n_ref <= eps:
        return w1_f, w2_f
    sign = -1.0 if float((w1_f * ref_f).sum().item()) < 0.0 else 1.0
    scale = sign * (n_ref / n_w1)
    return w1_f * scale, w2_f / scale


class LoKrLinear(nn.Module):
    """Exact Kronecker-product adapter: base(x) + g_buf * ((W1 (x) W2) @ x).

    Avoids materializing (out_features, in_features) dense deltas via:
        vec(W2 @ X @ W1^T) == (W1 (x) W2) @ vec(X).
    Uses a shared 0-D tensor buffer `gate_buf` so updating g(sigma) per step triggers
    ZERO torch.compile recompilations.
    """

    def __init__(
        self,
        base: nn.Linear,
        names: tuple[str, ...],
        factor: int = 8,
        w1_gain: float = 0.5,
        gate_buf: torch.Tensor | None = None,
        fused_lokr: bool = False,
    ):
        super().__init__()
        self.base = base
        self.names = names
        self.factor = factor
        self.fused_lokr = fused_lokr
        out_each = base.out_features // len(names)
        in_f = base.in_features
        self.p1, self.p2 = _factor_dim(out_each, factor)
        self.q1, self.q2 = _factor_dim(in_f, factor)
        opts = dict(device=base.weight.device, dtype=torch.float32)

        self.register_buffer(
            "gate_buf",
            gate_buf if gate_buf is not None else torch.ones((), **opts),
            persistent=False,
        )
        self.w1_list = nn.ParameterList()
        self.w2_list = nn.ParameterList()
        for _ in names:
            w1 = torch.empty(self.p1, self.q1, **opts)
            nn.init.orthogonal_(w1, gain=w1_gain)
            w2 = torch.zeros(self.p2, self.q2, **opts)
            self.w1_list.append(nn.Parameter(w1))
            self.w2_list.append(nn.Parameter(w2))

    @property
    def weight(self) -> nn.Parameter:
        return self.base.weight

    def _kron_apply(self, x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.q1, self.q2)
        h = F.linear(x_2d, w2.to(x.dtype))
        out = torch.einsum("pq,nqm->npm", w1.to(x.dtype), h)
        return out.reshape(*orig_shape, self.p1 * self.p2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused_lokr:
            from moss_core.triton_lokr import linear

            return linear(self, x)
        return self._eager(x)

    def _eager(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if len(self.names) == 1:
            delta = self._kron_apply(x, self.w1_list[0], self.w2_list[0])
        else:
            delta = torch.cat(
                [self._kron_apply(x, w1, w2) for w1, w2 in zip(self.w1_list, self.w2_list)],
                dim=-1,
            )
        return base_out + delta * self.gate_buf.to(delta.dtype)


def inject_lokr(
    model: nn.Module,
    factor: int = 8,
    w1_gain: float = 0.5,
    unlock_heads: bool = True,
    exclude_layer22: bool = False,
    fused_lokr: bool = False,
) -> torch.Tensor:
    """Attach Full-Rank LoKr adapters to MOSS-Image-Base and return shared 0-D gate_buf."""
    model.requires_grad_(False)
    dev = next(model.parameters()).device
    gate_buf = torch.ones((), device=dev, dtype=torch.float32)
    options = dict(factor=factor, w1_gain=w1_gain, gate_buf=gate_buf, fused_lokr=fused_lokr)

    for i, block in enumerate(model.layers):
        if exclude_layer22 and i == 22:
            continue
        for name, base in list(block.proj.items()):
            names = ("q", "k", "v") if name == "qkv" else (name,)
            block.proj[name] = LoKrLinear(base, names, **options)

    if unlock_heads:
        for attr in ("shared_block_modulation", "video_head_modulation", "final_linear_video", "video_embedder"):
            base = getattr(model, attr, None)
            if isinstance(base, nn.Linear):
                setattr(model, attr, LoKrLinear(base, (attr,), **options))
        te = getattr(model, "text_embedder", None)
        if te is not None:
            if isinstance(getattr(te, "proj", None), nn.Linear):
                te.proj = LoKrLinear(te.proj, ("text_embedder.proj",), **options)
            for bi, tblock in enumerate(getattr(te, "blocks", [])):
                for attr, names in (
                    ("qkv", ("qkv",)),
                    ("proj", ("proj",)),
                    ("ffn_gate", ("ffn_gate",)),
                    ("ffn_up", ("ffn_up",)),
                    ("ffn_down", ("ffn_down",)),
                ):
                    base = getattr(tblock, attr, None)
                    if isinstance(base, nn.Linear):
                        setattr(tblock, attr, LoKrLinear(base, names, **options))

    return gate_buf


def move_gate_buf(model: nn.Module, device: torch.device) -> torch.Tensor:
    """Create a single shared gate_buf on target device and bind all LoKrLinear modules to it."""
    gate_buf = torch.ones((), device=device, dtype=torch.float32)
    for mod in model.modules():
        if isinstance(mod, LoKrLinear):
            mod.gate_buf = gate_buf
    return gate_buf


def iter_lokr_modules(model: nn.Module):
    for i, block in enumerate(model.layers):
        for layer in block.proj.values():
            if isinstance(layer, LoKrLinear):
                for name, w1, w2 in zip(layer.names, layer.w1_list, layer.w2_list):
                    tag = "ffn" if name.startswith("ffn") else "attn"
                    yield f"diffusion_model.layers.{i}.proj.{name}", w1, w2, f"L{i}:{tag}"

    for attr in ("shared_block_modulation", "video_head_modulation", "final_linear_video", "video_embedder"):
        mod = getattr(model, attr, None)
        if isinstance(mod, LoKrLinear):
            yield f"diffusion_model.{attr}", mod.w1_list[0], mod.w2_list[0], f"head:{attr}"

    te = getattr(model, "text_embedder", None)
    if te is not None:
        if isinstance(getattr(te, "proj", None), LoKrLinear):
            yield "diffusion_model.text_embedder.proj", te.proj.w1_list[0], te.proj.w2_list[0], "head:te_proj"
        for bi, tblock in enumerate(getattr(te, "blocks", [])):
            for attr in ("qkv", "proj", "ffn_gate", "ffn_up", "ffn_down"):
                layer = getattr(tblock, attr, None)
                if isinstance(layer, LoKrLinear):
                    for name, w1, w2 in zip(layer.names, layer.w1_list, layer.w2_list):
                        yield f"diffusion_model.text_embedder.blocks.{bi}.{name}", w1, w2, "head:te_block"


class LoKrFactorEMA:
    """Post-optimizer CPU FP32 shadow EMA over LoKr (W1, W2) pairs (~284 MiB for 252 f=8 blocks).

    Maintains gauge alignment against the initial EMA anchor W1 so (c*W1, W2/c) scaling
    never deflates the effective Kronecker product. Never modifies optimizer or live params.
    """

    def __init__(self, half_life: float = 32.0):
        if half_life <= 0.0:
            raise ValueError(f"half_life must be > 0, got {half_life}")
        self.half_life = float(half_life)
        self.beta = math.pow(2.0, -1.0 / self.half_life)
        self.initialized = False
        self.updates = 0
        self.shadow: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.ref_w1: dict[str, torch.Tensor] = {}

    def state_dict(self):
        return dict(half_life=self.half_life, updates=self.updates, shadow=self.shadow, ref_w1=self.ref_w1)

    def load_state_dict(self, state):
        self.__init__(state["half_life"])
        self.updates = state["updates"]
        self.initialized = self.updates > 0
        self.shadow = state["shadow"]
        self.ref_w1 = state["ref_w1"]

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        if not self.initialized:
            for prefix, w1, w2, _ in iter_lokr_modules(model):
                w1_cpu = w1.detach().to("cpu", torch.float32, copy=True)
                w2_cpu = w2.detach().to("cpu", torch.float32, copy=True)
                self.shadow[prefix] = (w1_cpu, w2_cpu)
                self.ref_w1[prefix] = w1_cpu.clone()
            self.initialized = True
            self.updates = 1
            return

        b = self.beta
        one_minus_b = 1.0 - b
        for prefix, w1, w2, _ in iter_lokr_modules(model):
            w1_a, w2_a = align_lokr_gauge(
                w1.detach().to("cpu", torch.float32),
                w2.detach().to("cpu", torch.float32),
                self.ref_w1[prefix],
            )
            sw1, sw2 = self.shadow[prefix]
            sw1.mul_(b).add_(w1_a, alpha=one_minus_b)
            sw2.mul_(b).add_(w2_a, alpha=one_minus_b)
        self.updates += 1

    @torch.no_grad()
    def export_safetensors(self, path: str | Path, dtype: torch.dtype = torch.bfloat16,
                           metadata: dict[str, str] | None = None) -> int:
        if not self.initialized:
            raise RuntimeError("LoKrFactorEMA has not been initialized yet")
        state = {}
        for prefix, (w1, w2) in self.shadow.items():
            state[f"{prefix}.lokr_w1"] = w1.to("cpu", dtype, copy=True)
            state[f"{prefix}.lokr_w2"] = w2.to("cpu", dtype, copy=True)
        save_file(state, str(path), metadata=metadata)
        return len(self.shadow)

    @torch.no_grad()
    def diagnostics(self) -> dict[str, float]:
        if not self.initialized:
            return {}
        block_norms = [
            float(w1.norm().item() * w2.norm().item())
            for prefix, (w1, w2) in self.shadow.items()
            if ".layers." in prefix
        ]
        return {"EMA_EFF_dW_blocks": sum(block_norms) / len(block_norms) if block_norms else 0.0}


@torch.no_grad()
def swa_lokr_checkpoints(
    ckpt_paths: list[str | Path],
    out_path: str | Path,
    weights: list[float] | None = None,
    dtype: torch.dtype = torch.bfloat16,
    metadata: dict[str, str] | None = None,
) -> dict[str, float]:
    """Offline gauge-aligned factor SWA across K LoKr checkpoints from the same trajectory."""
    if not ckpt_paths:
        raise ValueError("ckpt_paths must be non-empty")
    if weights is None:
        ws = [1.0 / len(ckpt_paths)] * len(ckpt_paths)
    else:
        if len(weights) != len(ckpt_paths) or any(w < 0.0 for w in weights) or sum(weights) <= 0.0:
            raise ValueError("weights must match ckpt_paths and have positive sum")
        tot = sum(weights)
        ws = [float(w) / tot for w in weights]

    loaded = []
    for p in ckpt_paths:
        sd = {}
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
        loaded.append(sd)

    prefixes = sorted(k[: -len(".lokr_w1")] for k in loaded[0] if k.endswith(".lokr_w1"))
    out_state = {}
    norms = []
    for prefix in prefixes:
        k1, k2 = f"{prefix}.lokr_w1", f"{prefix}.lokr_w2"
        ref_w1 = loaded[0][k1].float()
        acc_w1 = torch.zeros_like(ref_w1)
        acc_w2 = torch.zeros_like(loaded[0][k2].float())
        for sd, w in zip(loaded, ws):
            w1_a, w2_a = align_lokr_gauge(sd[k1], sd[k2], ref_w1)
            acc_w1.add_(w1_a, alpha=w)
            acc_w2.add_(w2_a, alpha=w)
        out_state[k1] = acc_w1.to(dtype)
        out_state[k2] = acc_w2.to(dtype)
        if ".layers." in prefix:
            norms.append(float(acc_w1.norm().item() * acc_w2.norm().item()))

    if metadata is not None:
        metadata = dict(metadata, moss_eff_dw_blocks=str(sum(norms) / max(1, len(norms))))
    save_file(out_state, str(out_path), metadata=metadata)
    return {
        "n_slices": float(len(prefixes)),
        "EFF_dW_blocks": sum(norms) / len(norms) if norms else 0.0,
    }


@torch.no_grad()
def export_lokr(model: nn.Module, path: str, dtype: torch.dtype = torch.bfloat16,
                    metadata: dict[str, str] | None = None) -> int:
    state = {}
    n_slices = 0
    for prefix, w1, w2, _ in iter_lokr_modules(model):
        state[f"{prefix}.lokr_w1"] = w1.detach().to("cpu", dtype, copy=True)
        state[f"{prefix}.lokr_w2"] = w2.detach().to("cpu", dtype, copy=True)
        n_slices += 1
    save_file(state, str(path), metadata=metadata)
    return n_slices


@torch.no_grad()
def lokr_diagnostics(model: nn.Module) -> dict[str, float]:
    all_norms, block_norms, head_norms, l22_norms = [], [], [], []
    attn_norms, ffn_norms = [], []
    early_norms, mid_norms, late_norms = [], [], []
    for _, w1, w2, tag in iter_lokr_modules(model):
        n = float(w1.detach().float().norm().item() * w2.detach().float().norm().item())
        all_norms.append(n)
        if tag.startswith("head:"):
            head_norms.append(n)
        else:
            block_norms.append(n)
            layer_part, sub = tag.split(":", 1)
            layer_idx = int(layer_part[1:])
            if sub == "ffn":
                ffn_norms.append(n)
            else:
                attn_norms.append(n)
            if layer_idx == 22:
                l22_norms.append(n)
            if layer_idx <= 13:
                early_norms.append(n)
            elif layer_idx <= 33:
                mid_norms.append(n)
            else:
                late_norms.append(n)
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0
    return {
        "EFF_dW_all": mean(all_norms),
        "EFF_dW_blocks": mean(block_norms),
        "EFF_dW_heads": mean(head_norms),
        "EFF_dW_l22": mean(l22_norms),
        "EFF_dW_attn": mean(attn_norms),
        "EFF_dW_ffn": mean(ffn_norms),
        "EFF_dW_early": mean(early_norms),
        "EFF_dW_mid": mean(mid_norms),
        "EFF_dW_late": mean(late_norms),
    }
