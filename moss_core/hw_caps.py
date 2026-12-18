"""Device capabilities, memory planning and attention dispatch for batch-one training."""

import sys
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import MappingProxyType


@dataclass(frozen=True)
class DeviceCaps:
    arch_family: str
    sm_major: int
    sm_minor: int
    vram_gib: float
    is_uma: bool
    is_windows: bool
    supports_bf16: bool
    supports_fp8_scaled_mm: bool
    supports_mxfp8: bool
    supports_nvfp4: bool
    supports_triton: bool
    supports_compile: bool
    recommended_hw_profile: str
    recommended_attn_backend: str

    @property
    def arch(self):
        return f"sm_{self.sm_major}{self.sm_minor}" if self.sm_major else "cpu"


@dataclass(frozen=True)
class ComputeProfile:
    base_quant: str
    attn_backend: str
    revision: int = 1
    weight_block_size: int | None = None

    @property
    def projections(self):
        return tuple((name, self.base_quant) for name in ("qkv", "o", "ffn_up_gate", "ffn_down"))


COMPUTE_PROFILES = MappingProxyType({
    "bf16_exact": ComputeProfile("off", "flash"),
    "fp8_balanced": ComputeProfile("fp8", "auto"),
    "blackwell_fast": ComputeProfile("mxfp8", "flash"),
})


def resolve_compute_profile(name, caps, options):
    profile = COMPUTE_PROFILES[name]
    if caps is not None and not caps.supports_bf16:
        raise ValueError(f"{name} requires BF16 support; got {caps.arch}")
    if name == "blackwell_fast":
        if caps is not None and (caps.sm_major, caps.sm_minor) not in ((12, 0), (12, 1)):
            raise ValueError(f"blackwell_fast requires SM 12.0 or 12.1; got {caps.arch}")
        if options.get("base_quant") == "nvfp4":
            profile = replace(profile, base_quant="nvfp4", weight_block_size=16)

    fixed = dict(base_quant=profile.base_quant, stream="bf16", adapter_dtype="fp32", fused_lokr=False)
    for key, value in fixed.items():
        if key in options and options[key] != value:
            raise ValueError(f"--{key} conflicts with --compute_profile {name}")
    for key in ("gb10_fast", "sdpa_backend", "nvfp4_sr_bwd", "fp8_skip_blocks", "recompute_ffn_blocks"):
        if key in options:
            raise ValueError(f"--{key} is controlled by --compute_profile {name}")
    if options.get("attn_backend", "auto") not in ("auto", profile.attn_backend):
        raise ValueError(f"--attn_backend conflicts with --compute_profile {name}")
    return profile


def hardware(device=None):
    import torch

    if not torch.cuda.is_available():
        return {"device": "cpu"}
    p = torch.cuda.get_device_properties(torch.cuda.current_device() if device is None else device)
    return dict(device="cuda", major=p.major, minor=p.minor, gib=p.total_memory / 2**30)


def detect_device_caps(hw=None, *, is_windows=None, triton=None):
    """Accept a hardware() snapshot for offline profile selection."""
    import torch
    from . import gb10

    hw = hardware() if hw is None else hw
    major, minor, gib = hw.get("major", 0), hw.get("minor", 0), hw.get("gib", 0)
    sm = (major, minor)
    family = {
        (0, 0): "cpu", (7, 5): "turing",
        (8, 0): "ampere", (8, 6): "ampere", (8, 7): "ampere", (8, 9): "ada",
        (9, 0): "hopper", (10, 0): "blackwell", (10, 3): "blackwell",
        (12, 0): "blackwell", (12, 1): "blackwell",
    }.get(sm, "unknown")
    bf16 = family in ("ampere", "ada", "hopper", "blackwell")
    windows = sys.platform == "win32" if is_windows is None else is_windows
    has_triton = bf16 and (gb10.is_available() if triton is None else triton)
    compile_ok = has_triton
    if windows and compile_ok and triton is None:
        from torch.utils._triton import has_triton as triton_available

        compile_ok = torch._dynamo.is_inductor_supported() and triton_available()
    uma = sm == (12, 1)
    profile = "resident"
    if major:
        tiers = ((48, "resident"), (22, "swap24"), (13, "swap16"), (9.5, "low12"), (0, "low8"))
        profile = next(name for limit, name in tiers if gib >= limit)
    attention = "sdpa"
    if bf16 and profile != "resident":
        attention = "cudnn"
    elif uma:
        attention = "flash"
    return DeviceCaps(
        family, major, minor, gib, uma, windows,
        supports_bf16=bf16,
        supports_fp8_scaled_mm=family in ("ada", "hopper", "blackwell") and hasattr(torch, "_scaled_mm"),
        supports_mxfp8=(family == "blackwell" and hasattr(torch, "_scaled_mm")
                        and hasattr(torch, "float8_e8m0fnu")),
        supports_nvfp4=(sm >= (12, 0) and hasattr(torch, "float4_e2m1fn_x2")
                        and hasattr(torch, "_scaled_mm")),
        supports_triton=has_triton, supports_compile=compile_ok,
        recommended_hw_profile=profile, recommended_attn_backend=attention,
    )


def require_mxfp8(caps):
    if not caps.supports_mxfp8:
        raise ValueError(f"--base_quant mxfp8 requires Blackwell CUDA with E8M0 scaled_mm; got {caps.arch}")
    if not caps.supports_triton:
        raise ValueError("--base_quant mxfp8 requires Triton for block quantization")


def require_nvfp4(caps):
    if not caps.supports_nvfp4:
        raise RuntimeError("--base_quant nvfp4 requires Blackwell CUDA SM 12.0+ and PyTorch "
                           f"float4_e2m1fn_x2 scaled_mm; got {caps.arch}")
    if not caps.supports_triton:
        raise RuntimeError("--base_quant nvfp4 requires Triton for block quantization")


_BACKENDS = {"flash": "FLASH_ATTENTION", "cudnn": "CUDNN_ATTENTION"}


def attention_context(backend, *, fused_only=False):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if backend == "sdpa":
        if fused_only:
            return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
                                SDPBackend.EFFICIENT_ATTENTION])
        return nullcontext()
    return sdpa_kernel(getattr(SDPBackend, _BACKENDS[backend]))


def _can_use(backend, config, tokens):
    import torch

    cuda = torch.backends.cuda
    check = cuda.can_use_flash_attention if backend == "flash" else cuda.can_use_cudnn_attention
    q = torch.empty((1, tokens, config.num_heads, config.head_dim), device="cuda",
                    dtype=torch.bfloat16, requires_grad=True).transpose(1, 2)
    with attention_context(backend):
        return check(cuda.SDPAParams(q, q, q, None, 0.0, False, False))


def _preferred_attention(args, caps):
    if args.requested_attn_backend != "auto":
        return args.requested_attn_backend
    if args.gb10_fast != "off":
        return args.sdpa_backend
    if args.attn_backend == "auto" or (args.hw == "auto" and not caps.is_uma):
        return caps.recommended_attn_backend
    return args.attn_backend


def resolve_attention(args, caps, config, tokens):
    preferred = _preferred_attention(args, caps)
    if preferred == "fa2_stock" and args.device == "cpu":
        return "sdpa", True
    if preferred not in _BACKENDS:
        return preferred, False
    fused = caps.supports_bf16 and args.stream == "bf16"
    if fused and _can_use(preferred, config, tokens):
        return preferred, False
    fixed_flash = args.gb10_fast in ("fast2", "fast3", "fast4") and not args.auto_gb10
    if args.requested_attn_backend != "auto" or fixed_flash:
        raise ValueError(f"--attn_backend {preferred} unavailable on {caps.arch} with {args.stream} "
                         f"and --gb10_fast {args.gb10_fast}; check PyTorch CUDA support")
    alternate = "flash" if preferred == "cudnn" else "cudnn"
    if fused and _can_use(alternate, config, tokens):
        return alternate, True
    return "sdpa", True


def ffn_replay_blocks(args):
    if args.gb10_fast != "fast5_lean":
        return 0
    from .gb10.lean import FP8_REPLAY_BLOCKS

    return getattr(args, "recompute_ffn_blocks", FP8_REPLAY_BLOCKS if args.base_quant == "fp8" else 0)


def activation_policy(args, attention):
    if args.gb10_fast == "fast5_lean":
        policy = "replay_h" if attention == "sdpa" else "replay_h_qkv_norm"
        return policy + ("_ffn" if ffn_replay_blocks(args) else "")
    if args.selective_olse:
        return "selective_olse"
    if args.grad_checkpointing:
        return "grad_checkpointing"
    return f"compile_budget_{args.activation_budget}" if args.compile else "save"


def estimate_vram_plan(caps, args, *, attention=None):
    """Estimate a batch-one 768/1024 run from a resolved recipe, without device probes."""
    swap, quant, fast = args.blocks_to_swap, args.base_quant, args.gb10_fast
    keep = 42 - swap
    # NVFP4 pages two directions, each 8 bytes of codes + 1 scale per 16 values.
    block = {"off": 216, "nvfp4": 108 * 18 / 16}.get(quant, 108)
    skipped = getattr(args, "fp8_skip_blocks", ())
    slot_sizes = [216 if i in skipped else block for i in range(42)]
    attention = attention or _preferred_attention(args, caps)
    replay = ffn_replay_blocks(args)
    # Subtract resident projections from measured peaks. MX scales stay on device
    # for all 42 blocks; only the E4M3 codes travel through the slot ring.
    base = sum(max(slot_sizes[i::keep]) for i in range(keep)) / 1024
    if fast == "fast5_lean":
        # FP8: 22.73 GiB without FFN replay, 14.89 GiB replaying all 42.
        extra = 22.73 - 42 * 108 / 1024 - (22.73 - 14.89) * replay / 42
        if attention == "sdpa":
            extra += 3.05  # Native autograd also saves Q, K and V.
    elif fast != "off":
        extra = (36.6 if fast == "fast2" else 40.25) - 42 * 216 / 1024
    else:
        # OLSE: 4944 MiB with two BF16 slots; GPU sample cache adds ~162 MiB.
        extra = (4512 + 162 * args.gpu_cache) / 1024
        if not (args.selective_olse or args.grad_checkpointing):
            # Interpolate compiled peaks at budget .25 (10.85 GiB, four slots)
            # and 1.0 (50.54 GiB, resident). Eager LoRA peaked at 70 GiB.
            b = args.activation_budget
            compiled = 5.44 * min(b / 0.25, 1) + 31.68 * max(b - 0.25, 0) / 0.75
            extra += compiled if args.compile else 56.58
    alloc = base + extra + (42 * 108 / 32 / 1024 if quant == "mxfp8" else 0)
    wddm = caps.is_windows and not caps.is_uma
    budget = caps.vram_gib * (14.2 / 16 if wddm else 1)
    total = alloc + (0.68 if wddm else 0)
    if caps.is_uma:
        total += sum(size for i, size in enumerate(slot_sizes) if i < swap or i >= keep) / 1024
    warnings = []
    if total > budget:
        flags = "--hw low8 --selective_olse --blocks_to_swap 40 --no-gpu_cache"
        if quant == "off" and caps.supports_fp8_scaled_mm and not getattr(args, "compute_profile", None):
            flags += " --base_quant fp8"
        warnings.append(f"Estimated {total:.2f} GiB exceeds the {budget:.2f} GiB device budget. "
                        f"Replace memory and kernel overrides with {flags}.")
    if not caps.supports_bf16:
        warnings.append("No native BF16; SDPA fallback may use more memory.")
    profile = getattr(args, "compute_profile", None)
    return dict(**(dict(compute_profile=profile) if profile else {}),
                arch=caps.arch, vram_gib=caps.vram_gib, is_uma=caps.is_uma, is_windows=caps.is_windows,
                hw_profile=caps.recommended_hw_profile if args.hw == "auto" else args.hw,
                blocks_to_swap=swap, resident_blocks=keep, base_quant=quant, block_mib=block,
                resident_base_gib=round(base, 3), gb10_fast=fast, attn_backend=attention,
                activation_policy=activation_policy(args, attention), recompute_ffn_blocks=replay,
                estimated_alloc_gib=round(alloc, 3), estimated_dxgi_or_rss_gib=round(total, 3),
                device_usable_budget_gib=round(budget, 3), fits_device_budget=total <= budget, warnings=warnings)
