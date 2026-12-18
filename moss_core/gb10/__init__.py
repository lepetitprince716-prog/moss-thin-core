"""Self-contained Blackwell (SM121 / SM120) Triton + CUDA training kernels for MOSS-Image-Base.

Provides resident (blocks_to_swap=0) BF16 DiT acceleration paths:
- `make_r32_fast2_forward`: bit-exact FP32 r=32 LoRA forward/backward across arbitrary sequence lengths.
- `make_lokr_fast3_forward`: bit-exact full-rank LoKr (factor=8) forward/backward.
- `make_lokr_fast4_forward`: production LoKr (factor=8) with fused `_axis_dw1`, in-place `addmm_` dX,
  and native FlashAttention backward.
- `make_lokr_fast5_forward`: experimental in-place LoKr and fused SiTU backward.
- `make_lokr_fast5_lean_forward`: resident LoKr with selective activation replay.
"""
from __future__ import annotations

import importlib.util

import torch

from .lean import make_lokr_fast5_lean_forward

__all__ = [
    "build_cuda_libs",
    "is_available",
    "make_r32_fast2_forward",
    "make_lokr_fast3_forward",
    "make_lokr_fast4_forward",
    "make_lokr_fast5_forward",
    "make_lokr_fast5_lean_forward",
]


def __getattr__(name: str):
    if name == "build_cuda_libs":
        from .build import build_cuda_libs

        return build_cuda_libs
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def is_available() -> bool:
    """Return True when CUDA and Triton are both available in the active environment."""
    return bool(torch.cuda.is_available() and importlib.util.find_spec("triton") is not None)


def _require_cuda_triton() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("GB10 fused kernels require CUDA.")
    if importlib.util.find_spec("triton") is None:
        raise RuntimeError("GB10 fused kernels require Triton (`pip install triton`).")


def make_r32_fast2_forward(model):
    """Build bit-exact resident r=32 FP32 LoRA forward/backward callable."""
    _require_cuda_triton()
    from .fast import make_lora_forward

    return make_lora_forward(model)


def make_lokr_fast3_forward(model):
    """Build bit-exact resident LoKr (factor=8) forward/backward callable."""
    _require_cuda_triton()
    from .fast import make_lokr_forward

    return make_lokr_forward(model)


def make_lokr_fast4_forward(model, *, chunk_pairs: int = 16):
    """Build production resident LoKr (factor=8) fast4 forward/backward callable."""
    _require_cuda_triton()
    from .fast4 import make_fast4_forward

    return make_fast4_forward(model, chunk_pairs=chunk_pairs)


def make_lokr_fast5_forward(model, *, sdpa_backend="flash"):
    """Build experimental resident f8 LoKr with pinned or automatic SDPA."""
    if sdpa_backend not in ("flash", "cudnn", "sdpa"):
        raise ValueError("sdpa_backend must be flash, cudnn or sdpa")
    _require_cuda_triton()
    from .fast5 import make_fast5_forward

    return make_fast5_forward(model, sdpa_backend=sdpa_backend)
