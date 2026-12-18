"""Flat TOML recipes and device-aware training defaults."""

import argparse
import hashlib
import json
import math
import tomllib
from pathlib import Path

from moss_foundry.views import VALID_PHASE_MODES, VALID_SCHEDULES
from .hw_caps import (COMPUTE_PROFILES, detect_device_caps, hardware, require_mxfp8, require_nvfp4,
                      resolve_compute_profile)

PRESETS = Path(__file__).with_name("presets")
PROFILES = ("auto", "resident", "swap24", "swap16", "low12", "low8")


class RecipeArgs(argparse.Namespace):
    # Keep the resolved attention policy in vars(args) for existing recipe hashes.
    __slots__ = ("requested_attn_backend", "auto_gb10", "plan_caps", "plan_example")
    compute_profile = None
    nvfp4_weight_block_size = 16
    base_quant = "off"
    nvfp4_sr_bwd = True
    fp8_skip_blocks = ()
    sigma_sampling = "uniform"
    attn_backend = "auto"

    def __init__(self, *, requested_attn_backend=None, auto_gb10=False, **kwargs):
        super().__init__(**kwargs)
        self.requested_attn_backend = requested_attn_backend or self.attn_backend
        self.auto_gb10 = auto_gb10


def json_sha256(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def recipe_sha256(config):
    defaults = {"base_quant": "off", "sigma_sampling": "uniform", "attn_backend": "auto"}
    config = {k: v for k, v in config.items() if k not in defaults or v != defaults[k]}
    return json_sha256(config)


def _plan_caps(target, profile):
    if not target:
        size = dict(auto=16, swap16=16, swap24=24, low12=12, low8=8)
        target = "121:128:linux" if profile == "resident" else f"120:{size[profile]}:windows"
    arch, memory, os = target.split(":")
    major, minor = divmod(int(arch), 10)
    gib = float(memory)
    if major < 1 or not 0 < gib < float("inf") or os not in ("linux", "windows"):
        raise ValueError(target)
    return detect_device_caps(dict(major=major, minor=minor, gib=gib), is_windows=os == "windows", triton=True)


def validate_runtime_args(args, caps=None) -> None:
    # Programmatic training can bypass the CLI hardware check.
    if caps is None and hasattr(args, "device"):
        caps = detect_device_caps(hardware() if args.device == "cuda" else {"device": "cpu"})
    if getattr(args, "base_quant", "off") == "nvfp4":
        require_nvfp4(caps)
    if args.gb10_fast != "off" and caps and not (caps.is_uma and caps.supports_triton):
        raise ValueError(f"--gb10_fast {args.gb10_fast} requires SM 12.1 and Triton")
    _validate_options(args, caps)


def _validate_options(args, caps):
    if getattr(args, "sigma_sampling", "uniform") == "stratified10" and args.sigma_mode != "shift5":
        raise ValueError("--sigma_sampling stratified10 requires --sigma_mode shift5")
    requested = getattr(args, "requested_attn_backend", "auto")
    if requested in ("flash", "cudnn") and (args.device != "cuda" or args.stream != "bf16"):
        raise ValueError(f"--attn_backend {requested} requires --device cuda and --stream bf16")
    if args.selective_olse and args.grad_checkpointing:
        raise ValueError("Do not combine --selective_olse and --grad_checkpointing")
    mode = args.gb10_fast
    if not 0 <= args.blocks_to_swap < 42:
        raise ValueError("--blocks_to_swap must leave at least one of 42 blocks resident")
    if args.compile and not 0 <= getattr(args, "activation_budget", 1) <= 1:
        raise ValueError("--activation_budget must lie in [0, 1]")
    if hasattr(args, "recompute_ffn_blocks") and not (mode == "fast5_lean" and 0 <= args.recompute_ffn_blocks <= 42):
        raise ValueError("--recompute_ffn_blocks requires --gb10_fast fast5_lean and a count from 0 to 42")
    if mode in ("fast2", "fast3", "fast4") and requested not in ("auto", "flash"):
        raise ValueError(f"--gb10_fast {mode} requires Flash attention")
    if mode != "off" and requested == "fa2_stock":
        raise ValueError("--attn_backend fa2_stock requires --gb10_fast off")
    quant = getattr(args, "base_quant", "off")
    skip = getattr(args, "fp8_skip_blocks", ())
    if skip and (quant == "off" or any(type(i) is not int or not 0 <= i < 42 for i in skip)
                 or len(set(skip)) == 42):
        raise ValueError("--fp8_skip_blocks requires a quantized base and a proper subset of blocks 0..41")
    if quant == "nvfp4":
        if args.device != "cuda":
            raise RuntimeError("--base_quant nvfp4 requires Blackwell CUDA SM 12.0+")
        if mode not in ("off", "fast5_lean"):
            raise ValueError("--base_quant nvfp4 requires --gb10_fast off or fast5_lean")
    if quant == "fp8" and (mode not in ("off", "fast5_lean") or args.device != "cuda"):
        raise ValueError("--base_quant fp8 requires --device cuda and --gb10_fast off or fast5_lean")
    if quant == "fp8" and caps is not None and not caps.supports_fp8_scaled_mm:
        raise ValueError(f"--base_quant fp8 requires scaled_mm support, unavailable on {caps.arch}")
    if quant == "mxfp8":
        if mode not in ("off", "fast5_lean") or args.device != "cuda":
            raise ValueError("--base_quant mxfp8 requires Blackwell --device cuda and --gb10_fast off or fast5_lean")
        if caps is not None:
            require_mxfp8(caps)
    if getattr(args, "fused_lokr", False) and (mode != "off" or args.adapter != "lokr"):
        raise ValueError("--fused_lokr requires --adapter lokr --gb10_fast off")
    if getattr(args, "sdpa_backend", "flash") != "flash" and mode not in ("fast5", "fast5_lean"):
        raise ValueError(f"--sdpa_backend {args.sdpa_backend} requires --gb10_fast fast5 or fast5_lean")
    if mode == "off":
        return
    if (
        getattr(args, "exclude_layer22", False)
        or getattr(args, "stream", "bf16") != "bf16"
        or getattr(args, "adapter_dtype", "fp32") != "fp32"
    ):
        raise ValueError("GB10 requires all layers and bf16/fp32")
    if args.blocks_to_swap != 0:
        raise ValueError(f"--gb10_fast {mode} requires --blocks_to_swap 0 (resident BF16 model)")
    if args.unlock_heads:
        raise ValueError(f"--gb10_fast {mode} requires --unlock_heads=False")
    if args.high_noise_floor < 1.0 - 1e-6:
        raise ValueError(f"--gb10_fast {mode} requires --high_noise_floor 1.0")
    if args.compile or args.grad_checkpointing or args.selective_olse:
        raise ValueError(f"--gb10_fast {mode} replaces --compile, --grad_checkpointing, and --selective_olse")
    if mode == "fast2":
        if args.adapter != "lora" or args.rank != 32 or args.alpha != 32.0 or args.qkv_mode != "fused":
            raise ValueError("--gb10_fast fast2 requires --adapter lora --rank 32 --alpha 32 --qkv_mode fused")
    elif mode in ("fast3", "fast4", "fast5", "fast5_lean"):
        if args.adapter != "lokr" or args.factor != 8:
            raise ValueError(f"--gb10_fast {mode} requires --adapter lokr --factor 8")
    else:
        raise ValueError(f"Unknown --gb10_fast mode: {mode}")


def resolve_hw(profile, config, explicit, hw):
    caps = detect_device_caps(hw) if isinstance(hw, dict) else hw
    if not caps.sm_major:
        return dict(blocks_to_swap=0, compile=False, selective_olse=False, gpu_cache=False,
                    gb10_fast="off", attn_backend="sdpa", activation_budget=1.0)
    # Keep the original three-slot automatic BF16 recipe for exact resume.
    low12 = 39 if profile == "auto" and config.get("base_quant", "off") == "off" else 38
    if profile == "auto":
        profile = caps.recommended_hw_profile
    lokr, low, bf16 = config["adapter"] == "lokr", profile.startswith("low"), caps.supports_bf16
    swap = dict(resident=0, swap24=16, swap16=38 if lokr else 32, low12=low12, low8=40)[profile]
    can_compile = caps.supports_compile and caps.supports_triton
    settings = dict(blocks_to_swap=swap, compile=can_compile, gpu_cache=bf16 and not low,
                    selective_olse=low or (not can_compile and swap >= 32), grad_checkpointing=False,
                    activation_budget=0.25 if bf16 and swap and not low else 1.0,
                    attn_backend="cudnn" if bf16 and swap else "sdpa", gb10_fast="off")
    if config.get("compute_profile") == "bf16_exact":
        return settings
    if not swap and caps.is_uma and caps.supports_triton:
        lean = config.get("compute_profile") is not None or config.get("base_quant") == "nvfp4"
        lokr_mode = "fast5_lean" if lean else "fast4"
        fast = dict(compile=False, gb10_fast=lokr_mode if lokr else "fast2")
        candidate = RecipeArgs(requested_attn_backend=config["attn_backend"], **(config | settings | fast | explicit))
        if candidate.gb10_fast != "off":
            try:
                _validate_options(candidate, caps)
            except ValueError:
                return settings
            settings.update(fast)
    return settings


def _parser(auto):
    p = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--preset", choices=sorted(x.stem for x in PRESETS.glob("*.toml")))
    source.add_argument("--config", type=Path)
    if auto:
        p.add_argument("--plan-vram", nargs="?", const="", metavar="SM:GIB:OS",
                       help="Print an offline plan (e.g. 89:8:windows or 121:128:linux); omit target for a profile example")
    defaults = {}
    fields = {}

    def add(*names, default=None, **kwargs):
        if kwargs.get("action") == "store_true":
            kwargs["action"] = argparse.BooleanOptionalAction
            default = False
        field = p.add_argument(*names, **kwargs)
        fields[field.dest] = field
        defaults[field.dest] = default

    add("--hw", choices=PROFILES, default="auto" if auto else None)
    add("--compute_profile", choices=tuple(COMPUTE_PROFILES),
        help="Select a compute policy independently of --hw; blackwell_fast allows --base_quant nvfp4")
    add("--device", choices=("cpu", "cuda"))
    add("--sigma_lineage", choices=("core", "foundry"), default="foundry")
    add("--stream", choices=("bf16", "fp32"), default="bf16")
    add("--base_quant", choices=("off", "fp8", "mxfp8", "nvfp4"), default="off",
        help="Experimental frozen projections and input gradients; NVFP4 requires SM 12.0+")
    add("--nvfp4_sr_bwd", action=argparse.BooleanOptionalAction, default=True,
        help="Stochastically round NVFP4 output gradients (default: enabled)")
    add("--fp8_skip_blocks", "--quant_skip_blocks", default="",
        help="Comma-separated zero-based blocks to keep in BF16, e.g. 0,41")
    add("--adapter_dtype", choices=("input", "fp32"), default="fp32")
    add("--exclude_layer22", action="store_true")
    add("--uniform_ratio", type=float, default=0.01)
    add("--resume", default="")
    p.add_argument("--fork_schedule", "--fork-schedule", action="store_true",
                   help="Resume a decaying cosine schedule with a new horizon in a different output directory")
    add("--save_state_every", type=int, default=0)
    add("--keep_state_history", type=int, default=0)
    add("--save_dtype", choices=("bf16", "fp32"), default="bf16")
    add("--grad_accum", type=int, default=1)
    add("--optimizer", choices=("adamw", "muon", "loraplus"), default="adamw")
    add("--lr_a", type=float, default=2.5e-5)
    add("--lr_b", type=float, default=1e-4)
    add("--eps", type=float, default=1e-8)
    add("--fused_adamw", action=argparse.BooleanOptionalAction)
    add("--dit", "--model", help="MOSS-Image-Base transformer folder or safetensors")
    add("--cache", help="Comma-separated cache directories")
    add("--out", "--out_dir", help="Output directory")
    add("--name", default="moss_lokr", help="Checkpoint filename prefix")
    add("--steps", type=int, default=1400)
    add("--save_every", type=int, default=200)
    add("--adapter", choices=("lokr", "lora"), default="lokr")
    add("--rank", type=int, default=32)
    add("--alpha", type=float, default=32.0)
    add("--qkv_mode", choices=("fused", "independent"), default="fused")
    add("--factor", type=int, default=8)
    add("--fused_lokr", action="store_true", help="Use experimental Triton BF16 LoKr for factors 4, 8 and 16")
    add("--sdpa_backend", choices=("flash", "cudnn", "sdpa"), default="flash",
        help="Legacy attention option for fast5/fast5_lean; prefer --attn_backend")
    add("--w1_gain", type=float, default=0.5)
    add("--unlock_heads", action="store_true")
    add("--views_dir", default="", help="Optional directory containing core/ and anchor/ .moss_te.safetensors")
    add("--view_schedule", choices=VALID_SCHEDULES, default="none")
    add("--view_phase_mode", choices=VALID_PHASE_MODES, default="balanced")
    add("--lr", type=float, default=3.8e-5)
    add("--lr_schedule", choices=("constant", "tail_cosine"), default="constant")
    add("--tail_decay_start", type=int, default=1200)
    add("--min_lr_ratio", type=float, default=0.0)
    add("--early_attn_lr_mult", type=float, default=1.0, help="Optional LR multiplier for L0-13 attention")
    add("--head_lr_scale", type=float, default=0.5)
    add("--weight_decay", type=float, default=0.0)
    add("--max_grad_norm", type=float, default=1.0)
    add("--ema_start_step", type=int, default=0, help="Start gauge-aligned CPU FP32 LoKr EMA at this step")
    add("--ema_half_life", type=float, default=32.0)
    add("--high_res_prob", type=float, default=0.50, help="Probability of sampling higher-res bucket")
    add("--edge_weight", type=float, default=0.0)
    add("--sigma_mode", choices=("shift5", "shift2", "style_detail", "shift3", "tln"), default="shift5")
    add("--sigma_sampling", choices=("uniform", "stratified10"), default="uniform",
        help="Uniform (default) or shuffled deciles before shift5")
    add("--high_noise_floor", type=float, default=1.0)
    add("--ramp_lo", type=float, default=0.65)
    add("--ramp_hi", type=float, default=0.78)
    add("--attn_backend", choices=("auto", "flash", "cudnn", "sdpa", "fa2_stock"), default="auto",
        help="Hardware profile (auto, default), pinned flash/cudnn, PyTorch SDPA or external FA2")
    add("--blocks_to_swap", type=int, default=38)
    add("--activation_budget", type=float, default=0.25)
    add("--compile", action="store_true")
    add("--grad_checkpointing", action="store_true")
    add("--selective_olse", action="store_true", help="Save SDPA (O+LSE) and recompute other block ops")
    add("--gpu_cache", action="store_true")
    add("--gb10_fast", choices=("off", "fast2", "fast3", "fast4", "fast5", "fast5_lean"), default="off",
        help="GB10: fast2 (r=32 LoRA), fast3/fast4/fast5 (LoKr f=8), fast5_lean (LoKr f=8, FP8, MXFP8 or NVFP4 optional)")
    add("--recompute_ffn_blocks", type=int, help="Replay a fast5_lean FFN prefix (default: 18 for FP8, 0 for BF16)")
    add("--seed", type=int, default=42)
    add("--sample_manifest_in", default="", help="Optional JSON sample-order manifest for exact replay")
    add("--sample_manifest_out", default="", help="Optional path to save exact step-by-step sample order")
    add("--smoke_export", action="store_true", help="Export step-0 safetensors and exit")
    return p, fields, defaults


def parse_args(argv=None, *, auto=True):
    p, fields, defaults = _parser(auto)
    explicit = vars(p.parse_args(argv))
    target = explicit.pop("plan_vram", None)
    path = explicit.pop("config", None)
    if "preset" in explicit:
        path = PRESETS / (explicit.pop("preset") + ".toml")
    recipe = tomllib.loads(path.read_text(encoding="utf-8")) if path else {}
    return _resolve(fields, defaults, recipe, explicit, p.error, target=target)


def validate_recipe(recipe):
    """Validate explicit training choices without probing hardware or applying a device profile."""
    def invalid(message):
        raise ValueError(message)

    _, fields, defaults = _parser(auto=True)
    defaults.update(device="cuda", blocks_to_swap=0)
    _resolve(fields, defaults, dict(recipe), {}, invalid, portable=True)


def _resolve(fields, defaults, recipe, explicit, error, *, target=None, portable=False):
    for key, value in recipe.items():
        if key not in fields:
            error(f"unknown training key: {key}")
        field = fields[key]
        expected = field.type or (bool if isinstance(field, argparse.BooleanOptionalAction) else str)
        if expected is float and type(value) is int:
            recipe[key] = float(value)
        elif (type(value) is not expected or (field.choices and value not in field.choices)
              or (expected is float and not math.isfinite(value))):
            error(f"invalid {key}: {value}")
    for options in (recipe, explicit):
        if "fp8_skip_blocks" in options:
            try:
                options["fp8_skip_blocks"] = tuple(sorted({int(i) for i in options["fp8_skip_blocks"].split(",")}))
            except ValueError:
                error("--fp8_skip_blocks expects comma-separated integers")
    config = defaults | recipe | explicit
    if portable:
        caps = None
    elif target is not None:
        if config["device"] == "cpu":
            error("--plan-vram models a CUDA device; omit --device cpu")
        try:
            caps = _plan_caps(target, config["hw"])
        except ValueError:
            error("--plan-vram expects SM:GIB:OS, e.g. 89:8:windows or 121:128:linux")
        config["device"] = "cuda"
    else:
        hw = hardware() if config["device"] != "cpu" else {"device": "cpu"}
        caps = detect_device_caps(hw)
        config["device"] = config["device"] or hw["device"]
    if config["compute_profile"] is None:
        del config["compute_profile"]
    else:
        if config["device"] == "cpu":
            raise ValueError("--compute_profile requires CUDA")
        profile = resolve_compute_profile(config["compute_profile"], caps, recipe | explicit)
        config.update(base_quant=profile.base_quant, attn_backend=profile.attn_backend,
                      compute_profile_revision=profile.revision, projection_policy=profile.projections)
        if profile.base_quant == "nvfp4":
            config["nvfp4_weight_block_size"] = profile.weight_block_size
    if config["base_quant"] == "nvfp4":
        if caps is not None:
            require_nvfp4(caps)
    else:
        if not config.pop("nvfp4_sr_bwd"):
            error("--no-nvfp4_sr_bwd requires --base_quant nvfp4")
        explicit.pop("nvfp4_sr_bwd", None)
    if not config["fp8_skip_blocks"]:
        del config["fp8_skip_blocks"]
    if config["recompute_ffn_blocks"] is None:
        del config["recompute_ffn_blocks"]
    requested = config["attn_backend"]
    if config["hw"] and not portable:
        settings = resolve_hw(config["hw"], config, explicit, caps)
        config.update(settings)
        config.update(explicit)
        config["attn_backend"] = settings["attn_backend"] if requested == "auto" else requested
    elif requested == "auto":
        config["attn_backend"] = "cudnn"
    if "sdpa_backend" in recipe or "sdpa_backend" in explicit:
        if requested not in ("auto", config["sdpa_backend"]):
            error("conflicting --sdpa_backend and --attn_backend")
        if config["gb10_fast"] in ("fast5", "fast5_lean"):
            requested = config["sdpa_backend"]
    elif config["gb10_fast"] in ("fast5", "fast5_lean") and requested != "auto":
        config["sdpa_backend"] = requested
    # Selective checkpointing owns recomputation; record the budget used by the engine.
    if config["compile"] and config["selective_olse"]:
        config["activation_budget"] = 1.0
    if config["base_quant"] == "off":
        del config["base_quant"]
    if config["sigma_sampling"] == "uniform":
        del config["sigma_sampling"]
    auto_gb10 = "gb10_fast" not in explicit and "gb10_fast" not in recipe
    args = RecipeArgs(requested_attn_backend=requested, auto_gb10=auto_gb10, **config)
    args.plan_caps = caps if target is not None else None
    args.plan_example = target == ""
    if getattr(args, "fork_schedule", False) and (not args.resume or args.resume == "auto"):
        error("--fork_schedule requires --resume PATH and a new --out")
    if not 0 <= args.high_res_prob <= 1:
        error("--high_res_prob must be between 0 and 1")
    if not portable and target is None and not (args.cache and args.dit and args.out):
        error("--dit, --cache and --out required")
    if (
        min(args.grad_accum, args.steps, args.rank, args.factor) < 1
        or min(args.save_every, args.save_state_every, args.keep_state_history) < 0
    ):
        error("invalid step count, rank, factor or save interval")
    if args.optimizer == "loraplus" and args.adapter != "lora":
        error("loraplus requires lora")
    if args.sigma_mode not in (
        ("shift5", "shift3", "tln") if args.sigma_lineage == "core" else ("shift5", "shift2", "style_detail")
    ):
        error("sigma_mode incompatible with sigma_lineage")
    if args.fused_adamw is None:
        args.fused_adamw = args.device == "cuda"
    if args.gb10_fast != "off" and (args.device == "cpu" or (caps and not (caps.is_uma and caps.supports_triton))):
        error("--gb10_fast requires SM 12.1 and Triton")
    _validate_options(args, caps)
    return args
