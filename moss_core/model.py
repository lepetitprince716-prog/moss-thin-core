"""Single-stream MOSS-Image transformer on unpadded image and text tokens."""
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn


@dataclass(frozen=True)
class MOSSConfig:
    dim: int = 3072
    ffn_dim: int = 8192
    num_heads: int = 24
    num_layers: int = 42
    text_dim: int = 4096
    freq_dim: int = 256
    latent_channels: int = 128
    rope_base: float = 10000.0

    @property
    def head_dim(self):
        return self.dim // self.num_heads

    def __post_init__(self):
        if self.dim % self.num_heads or self.head_dim % 8 or self.freq_dim % 2:
            raise ValueError("Requires whole heads, head_dim divisible by 8 and even freq_dim")


def rope3d(c, height, width, length, device):
    # Four slots per token: reserved, time, centered row, centered column.
    n = c.head_dim // 8
    bands = 1 / c.rope_base ** (torch.arange(n, device="cpu", dtype=torch.float32) / n)
    h, w = torch.meshgrid(torch.arange(height, device=device),
                          torch.arange(width, device=device), indexing="ij")
    coords = torch.zeros(height * width + length, 4, device=device, dtype=torch.float32)
    coords[:height * width, 1] = length
    coords[:height * width, 2] = h.flatten() - (height - 1) / 2
    coords[:height * width, 3] = w.flatten() - (width - 1) / 2
    coords[height * width:, 1] = torch.arange(length, device=device)
    phase = coords.unsqueeze(-1) * bands.to(device)
    return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)


def rotate(x, rope):
    sin, cos = rope.unsqueeze(2).chunk(2, -1)
    a, b = x.chunk(2, -1)
    return x * torch.cat((cos, cos), -1) + torch.cat((-b, a), -1) * torch.cat((sin, sin), -1)


def situ(hidden, gate):
    return (4 * torch.tanh(gate / 4) * torch.sigmoid(gate)) * (25 * torch.tanh(hidden / 25))


def stock_flash(backend):
    if backend not in ("sdpa", "fa2_stock", "cudnn"):
        raise ValueError(backend)
    if backend == "fa2_stock" and torch.cuda.is_available():
        from flash_attn import flash_attn_func
        return flash_attn_func
    return None


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = F.rms_norm(x.float(), (x.size(-1),), eps=1e-6)
        return y.to(x.dtype) * self.weight


class AttentionBlock(nn.Module):
    def __init__(self, c, flash):
        super().__init__()
        self.flash, self.heads = flash, c.num_heads
        self.norm1, self.norm2 = RMSNorm(c.dim), RMSNorm(c.dim)
        self.q_norm, self.k_norm = RMSNorm(c.head_dim), RMSNorm(c.head_dim)

    def attend(self, qkv, rope):
        q, k, v = qkv.unflatten(-1, (3, self.heads, -1)).unbind(2)
        q = rotate(self.q_norm(q), rope).to(v.dtype)
        k = rotate(self.k_norm(k), rope).to(v.dtype)
        if self.flash is not None and v.is_cuda and v.dtype == torch.bfloat16:
            return self.flash(q, k, v).flatten(2)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                             v.transpose(1, 2))
        return out.transpose(1, 2).flatten(2)


class TextBlock(AttentionBlock):
    def __init__(self, c, flash):
        super().__init__(c, flash)
        d, f = c.dim, c.ffn_dim
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn_gate, self.ffn_up = nn.Linear(d, f), nn.Linear(d, f)
        self.ffn_down = nn.Linear(f, d)

    def forward(self, x, rope):
        x = x + self.proj(self.attend(self.qkv(self.norm1(x)), rope))
        y = self.norm2(x)
        return x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))


class Block(AttentionBlock):
    def __init__(self, c, flash):
        super().__init__(c, flash)
        d, f = c.dim, c.ffn_dim
        self.proj = nn.ModuleDict({
            "qkv": nn.Linear(d, 3 * d, bias=False),
            "o": nn.Linear(d, d, bias=False),
            "ffn_up_gate": nn.Linear(d, 2 * f, bias=False),
            "ffn_down": nn.Linear(f, d, bias=False),
        })

    def forward(self, x, rope, modulation):
        p = self.proj
        # Reading FrozenFP8Linear.weight would unpack a whole QKV matrix just for its dtype.
        base = getattr(p["qkv"], "base", p["qkv"])
        dtype = torch.bfloat16 if hasattr(base, "codes") else base.weight.dtype
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unsqueeze(2).unbind(1)
        y = self.norm1(x) * (1 + scale_a) + shift_a
        x = x + p["o"](self.attend(p["qkv"](y.to(dtype)), rope)) * gate_a
        y = self.norm2(x) * (1 + scale_f) + shift_f
        hidden, gate = p["ffn_up_gate"](y.to(dtype)).chunk(2, -1)
        return x + p["ffn_down"](situ(hidden, gate)) * gate_f


class MOSSImageTransformer(nn.Module):
    def __init__(self, config=MOSSConfig(), attn_backend="fa2_stock"):
        super().__init__()
        self.config = c = config
        flash = stock_flash(attn_backend)
        self.attn_backend = "fa2_stock" if flash else ("cudnn" if attn_backend == "cudnn" else "sdpa")
        d = c.dim
        self.video_embedder = nn.Linear(c.latent_channels, d)
        self.text_embedder = nn.Module()
        self.text_embedder.proj = nn.Linear(c.text_dim, d)
        self.text_embedder.blocks = nn.ModuleList(TextBlock(c, flash) for _ in range(2))
        self.time_embedding = nn.Sequential(nn.Linear(c.freq_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.shared_block_modulation = nn.Linear(d, 6 * d)
        self.layers = nn.ModuleList(Block(c, flash) for _ in range(c.num_layers))
        self.final_norm_video = RMSNorm(d)
        self.final_linear_video = nn.Linear(d, c.latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(d, 2 * d)

    def time_conditioning(self, timestep, batch):
        weight = self.time_embedding[0].weight
        t = torch.as_tensor(timestep, dtype=torch.float32, device=weight.device).reshape(-1)
        half = self.config.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, device=t.device, dtype=torch.float64) / half)
        phase = t.expand(batch).double()[:, None] * freq
        embedding = torch.cat((phase.cos(), phase.sin()), -1).float()
        time = self.time_embedding(embedding.to(weight.dtype))
        return (self.shared_block_modulation(time).view(batch, 6, -1),
                self.video_head_modulation(time).view(batch, 2, -1))

    def forward(self, hidden_states, timestep, encoder_hidden_states):
        batch, _, h, w = hidden_states.shape
        mod, head = self.time_conditioning(timestep, batch)
        video = hidden_states.flatten(2).transpose(1, 2).to(self.video_embedder.weight.dtype)
        video = self.video_embedder(video.contiguous())
        text = self.text_embedder.proj(encoder_hidden_states.to(video.dtype))
        rope = rope3d(self.config, h, w, text.size(1), video.device).to(video.dtype)
        for block in self.text_embedder.blocks:
            text = block(text, rope[:, h * w:])
        x = torch.cat((video, text), 1)
        for block in self.layers:
            x = block(x, rope, mod)
        x = self.final_norm_video(x[:, :h * w])
        x = x * (1 + head[:, 1, None]) + head[:, 0, None]
        return self.final_linear_video(x).transpose(1, 2).reshape(batch, -1, h, w)


def stream_fp32_(model):
    """Set stream precision before attaching adapters; only block projections stay BF16."""
    for name, child in model.named_children():
        if name != "layers":
            child.float()
    for block in model.layers:
        for name, child in block.named_children():
            child.to(dtype=torch.bfloat16 if name == "proj" else torch.float32)
    return model


def transformer_files(path):
    """Resolve exactly the shards used by the weight loader."""
    path = Path(path)
    if (path / "transformer").is_dir():
        path = path / "transformer"
    index = next(path.glob("*.safetensors.index.json"), None) if path.is_dir() else None
    if index:
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        return [path / name for name in sorted(set(mapping.values()))], mapping
    return (sorted(path.glob("*.safetensors")) if path.is_dir() else [path]), None


def load_transformer(path, config=MOSSConfig(), stream="fp32", attn_backend="fa2_stock"):
    files, mapping = transformer_files(path)
    weights = {}
    for file in files:
        shard = load_file(file)
        if mapping is not None and shard.keys() != {k for k, v in mapping.items() if v == file.name}:
            raise RuntimeError(f"Shard does not match index: {file.name}")
        for key, tensor in shard.items():
            key = key.removeprefix("diffusion_model.")
            if key in weights:
                raise RuntimeError(f"Duplicate weight: {key}")
            weights[key] = tensor
    weights.pop("rope.bands", None)  # Derived in FP32, never rounded to the weight dtype.
    for i in range(config.num_layers):
        prefix = f"layers.{i}.proj."
        parts = [prefix + name + ".weight" for name in "qkv"]
        fused = prefix + "qkv.weight"
        if fused not in weights and all(k in weights for k in parts):
            if any(weights[k].shape != (config.dim, config.dim) for k in parts):
                raise RuntimeError(f"Invalid QKV shape: {prefix}")
            weights[fused] = torch.cat([weights.pop(k) for k in parts])
    with torch.device("meta"):
        model = MOSSImageTransformer(config, attn_backend)
    model.load_state_dict(weights, assign=True, strict=True)
    if stream == "fp32":
        return stream_fp32_(model)
    if stream == "bf16":
        return model.bfloat16()
    raise ValueError(stream)
