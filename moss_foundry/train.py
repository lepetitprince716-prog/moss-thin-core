"""Full-rank LoKr + stratified multi-view trainer for MOSS-Image-Base.

Supports 16 GB consumer GPUs (H2D-only block swapping, torch.compile activation budgeting,
and selective O+LSE SDPA checkpointing) as well as resident unified-memory / high-VRAM GPUs
with built-in Blackwell GB10 fused kernels (`--gb10_fast fast2|fast3|fast4`).
"""
from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import math
import random
import time
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel

from moss_core.cache import samples_from_cache
from moss_core.lora import diagnostics as lora_diagnostics, export_lora, inject_lora
from moss_core.model import MOSSConfig, load_transformer
from moss_core.offload import (
    HostMasters,
    checkpoint_blocks,
    checkpoint_blocks_olse,
    compile_blocks,
    set_activation_memory_budget,
)

from .lokr import LoKrFactorEMA, export_lokr, inject_lokr, lokr_diagnostics, move_gate_buf
from .loss import compute_g_sigma, foundry_flow_loss, sample_style_sigma
from .views import (
    VALID_PHASE_MODES,
    VALID_SCHEDULES,
    compute_stem_phase_offsets,
    load_extra_views,
    select_view,
    stem_from_text_path,
)


def compute_lr_mult(
    step: int,
    total_steps: int,
    schedule: str = "constant",
    tail_decay_start: int = 1200,
    min_lr_ratio: float = 0.0,
) -> float:
    """Compute multiplicative LR factor for a 1-indexed step."""
    if schedule == "constant" or step <= tail_decay_start or total_steps <= tail_decay_start:
        return 1.0
    if schedule == "tail_cosine":
        decay_steps = max(1, total_steps - tail_decay_start)
        progress = min(max((step - tail_decay_start - 0.5) / decay_steps, 0.0), 1.0)
        cos_w = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cos_w)
    raise ValueError(f"Unknown lr_schedule: {schedule}")


def epoch_order(samples, seed: int, high_res_prob: float = 0.50):
    """Yield samples in deterministic shuffled epochs with optional resolution weighting."""
    rng = random.Random(seed)
    by_stem: dict[str, list] = {}
    for s in samples:
        by_stem.setdefault(stem_from_text_path(s.text), []).append(s)

    paired = (
        abs(high_res_prob - 0.50) > 1e-6
        and bool(by_stem)
        and all(len(v) == 2 for v in by_stem.values())
    )
    if not paired:
        for idx in itertools.count():
            ep = list(rng.sample(samples, len(samples)))
            if idx == 0:
                lengths = [s.n_img + s.n_text for s in ep]
                ep.insert(0, ep.pop(lengths.index(max(lengths))))
            yield from ep
        return

    stem_pairs = {
        st: sorted(pair, key=lambda x: x.n_img)
        for st, pair in sorted(by_stem.items())
    }
    stem_keys = list(stem_pairs.keys())
    for idx in itertools.count():
        order = list(rng.sample(stem_keys, len(stem_keys)))
        ep = [
            stem_pairs[st][1 if rng.random() < high_res_prob else 0]
            for st in order
        ]
        if idx == 0:
            lengths = [s.n_img + s.n_text for s in ep]
            ep.insert(0, ep.pop(lengths.index(max(lengths))))
        yield from ep


def replay_sample_stream(samples, manifest_path: Path):
    """Replay an exact recorded (bucket, stem) sample sequence."""
    by_key = {(s.latent.parent.name, s.latent.stem): s for s in samples}
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    for row in rows:
        key = (row["bucket"], row["stem"])
        if key not in by_key:
            raise KeyError(f"Sample manifest entry {key} missing from current cache")
        yield by_key[key]


def update_step(optimizer, params, loss_val: float, max_norm: float):
    try:
        if not math.isfinite(loss_val):
            return None
        try:
            norm = torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
        except RuntimeError as err:
            if "non-finite" not in str(err):
                raise
            return None
        optimizer.step()
        return float(norm.item())
    finally:
        optimizer.zero_grad(set_to_none=True)


def validate_runtime_args(args) -> None:
    if args.selective_olse and args.grad_checkpointing:
        raise ValueError("Do not combine --selective_olse and --grad_checkpointing")
    mode = args.gb10_fast
    if mode == "off":
        return
    if args.blocks_to_swap != 0:
        raise ValueError(f"--gb10_fast {mode} requires --blocks_to_swap 0 (resident BF16 model)")
    if args.unlock_heads:
        raise ValueError(f"--gb10_fast {mode} requires --unlock_heads=False")
    if args.high_noise_floor < 1.0 - 1e-6:
        raise ValueError(f"--gb10_fast {mode} requires --high_noise_floor 1.0")
    if args.compile or args.grad_checkpointing or args.selective_olse:
        raise ValueError(
            f"--gb10_fast {mode} replaces --compile, --grad_checkpointing, and --selective_olse"
        )
    if mode == "fast2":
        if args.adapter != "lora" or args.rank != 32 or args.alpha != 32.0 or args.qkv_mode != "fused":
            raise ValueError("--gb10_fast fast2 requires --adapter lora --rank 32 --alpha 32 --qkv_mode fused")
    elif mode in ("fast3", "fast4"):
        if args.adapter != "lokr" or args.factor != 8:
            raise ValueError(f"--gb10_fast {mode} requires --adapter lokr --factor 8")
    else:
        raise ValueError(f"Unknown --gb10_fast mode: {mode}")


def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser(
        description="MOSS-Image-Base Full-Rank LoKr and Multi-View Trainer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dit", "--model", required=True, help="MOSS-Image-Base transformer folder or safetensors")
    p.add_argument("--cache", required=True, help="Comma-separated cache directories")
    p.add_argument("--out", "--out_dir", required=True, help="Output directory")
    p.add_argument("--name", default="moss_lokr", help="Checkpoint filename prefix")
    p.add_argument("--steps", type=int, default=1400)
    p.add_argument("--save_every", type=int, default=200)
    p.add_argument("--adapter", choices=("lokr", "lora"), default="lokr")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--qkv_mode", choices=("fused", "independent"), default="fused")
    p.add_argument("--factor", type=int, default=8)
    p.add_argument("--w1_gain", type=float, default=0.5)
    p.add_argument("--unlock_heads", action="store_true")
    p.add_argument("--views_dir", default="", help="Optional directory containing core/ and anchor/ .moss_te.safetensors")
    p.add_argument("--view_schedule", choices=VALID_SCHEDULES, default="none")
    p.add_argument("--view_phase_mode", choices=VALID_PHASE_MODES, default="balanced")
    p.add_argument("--lr", type=float, default=3.8e-5)
    p.add_argument("--lr_schedule", choices=("constant", "tail_cosine"), default="constant")
    p.add_argument("--tail_decay_start", type=int, default=1200)
    p.add_argument("--min_lr_ratio", type=float, default=0.0)
    p.add_argument("--early_attn_lr_mult", type=float, default=1.0, help="Optional LR multiplier for L0-13 attention")
    p.add_argument("--head_lr_scale", type=float, default=0.5)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--ema_start_step", type=int, default=0, help="Start gauge-aligned CPU FP32 LoKr EMA at this step")
    p.add_argument("--ema_half_life", type=float, default=32.0)
    p.add_argument("--high_res_prob", type=float, default=0.50, help="Probability of sampling higher-res bucket")
    p.add_argument("--edge_weight", type=float, default=0.0)
    p.add_argument("--sigma_mode", choices=("shift5", "shift2", "style_detail"), default="shift5")
    p.add_argument("--high_noise_floor", type=float, default=1.0)
    p.add_argument("--ramp_lo", type=float, default=0.65)
    p.add_argument("--ramp_hi", type=float, default=0.78)
    p.add_argument("--attn_backend", choices=("cudnn", "sdpa", "fa2_stock"), default="cudnn")
    p.add_argument("--blocks_to_swap", type=int, default=38)
    p.add_argument("--activation_budget", type=float, default=0.25)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--grad_checkpointing", action="store_true")
    p.add_argument(
        "--selective_olse",
        action="store_true",
        help="Save SDPA (O+LSE) and recompute remaining block ops (halves 16 GB VRAM to ~5.5 GiB)",
    )
    p.add_argument("--gpu_cache", action="store_true")
    p.add_argument(
        "--gb10_fast",
        choices=("off", "fast2", "fast3", "fast4"),
        default="off",
        help="Blackwell GB10 fused kernels: fast2 (r=32 LoRA, bit-exact), fast3 (LoKr f=8, bit-exact), fast4 (LoKr f=8, fused Flash)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample_manifest_in", default="", help="Optional JSON sample-order manifest for exact replay")
    p.add_argument("--sample_manifest_out", default="", help="Optional path to save exact step-by-step sample order")
    p.add_argument("--smoke_export", action="store_true", help="Export step-0 safetensors and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    validate_runtime_args(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)
    samples = samples_from_cache(args.cache)
    use_gb10 = args.gb10_fast != "off"
    attn_backend = "sdpa" if (use_gb10 or device.type != "cuda") else args.attn_backend
    model = load_transformer(args.dit, MOSSConfig(), stream="bf16", attn_backend=attn_backend)

    if args.adapter == "lokr":
        inject_lokr(model, factor=args.factor, w1_gain=args.w1_gain, unlock_heads=args.unlock_heads)
    else:
        inject_lora(
            model,
            rank=args.rank,
            alpha=args.alpha,
            qkv_mode=args.qkv_mode,
            exclude_layer22=False,
            adapter_dtype="fp32",
        )

    if args.smoke_export:
        ckpt_p = out / f"{args.name}_smoke0.safetensors"
        if args.adapter == "lokr":
            export_lokr(model, str(ckpt_p))
        else:
            export_lora(model, str(ckpt_p))
        print(f"SMOKE_EXPORT_OK {ckpt_p}", flush=True)
        return

    lat_cache, txt_cache = {}, {}
    stems: set[str] = set()
    aspect_by_stem: dict[str, float] = {}
    for s in samples:
        st = stem_from_text_path(s.text)
        stems.add(st)
        if s.latent not in lat_cache:
            with safe_open(s.latent, framework="pt", device="cpu") as f:
                t = f.get_tensor("latent")
                if st not in aspect_by_stem and t.ndim == 3:
                    aspect_by_stem[st] = float(t.shape[2]) / max(float(t.shape[1]), 1.0)
                lat_cache[s.latent] = t.to(device) if args.gpu_cache else t
        if s.text not in txt_cache:
            with safe_open(s.text, framework="pt", device="cpu") as f:
                t = f.get_tensor("embeds")
                txt_cache[s.text] = t.to(device) if args.gpu_cache else t

    extra_views: dict[tuple[str, str], torch.Tensor] = {}
    extra_min_t, extra_max_t = 10**9, 0
    if args.view_schedule != "none":
        if not args.views_dir:
            raise ValueError("--views_dir is required when --view_schedule != none")
        extra_views, extra_min_t, extra_max_t = load_extra_views(Path(args.views_dir), stems, args.view_schedule)
        print(
            f"[foundry] Loaded {len(extra_views)} multi-view embeddings "
            f"(schedule={args.view_schedule}, phase={args.view_phase_mode}, T={extra_min_t}..{extra_max_t})",
            flush=True,
        )

    phase_offsets = compute_stem_phase_offsets(stems, args.view_schedule, args.view_phase_mode, aspect_by_stem)

    min_img = min(s.n_img for s in samples)
    max_img = max(s.n_img for s in samples)
    max_seq = max(max(s.n_img + s.n_text for s in samples), max_img + extra_max_t)
    min_seq = min(min(s.n_img + s.n_text for s in samples), min_img + extra_min_t)

    host = HostMasters(model, device, args.blocks_to_swap) if args.blocks_to_swap > 0 else None
    try:
        if host is None:
            model.to(device)
        gate_buf = move_gate_buf(model, device) if args.adapter == "lokr" else None
        if args.selective_olse:
            checkpoint_blocks_olse(model.layers)
        elif args.grad_checkpointing:
            checkpoint_blocks(model.layers)
        if args.compile:
            set_activation_memory_budget(1.0 if args.selective_olse else args.activation_budget)
            if args.blocks_to_swap > 0:
                compile_blocks(model.layers, (min_seq, max_seq))
            else:
                for block in model.layers:
                    block.forward = torch.compile(block.forward, dynamic=True, fullgraph=True)

        if use_gb10:
            if device.type != "cuda":
                raise RuntimeError(f"--gb10_fast {args.gb10_fast} requires CUDA")
            from moss_core.gb10 import (
                make_lokr_fast3_forward,
                make_lokr_fast4_forward,
                make_r32_fast2_forward,
            )

            if args.gb10_fast == "fast2":
                forward_fn = make_r32_fast2_forward(model)
            elif args.gb10_fast == "fast3":
                forward_fn = make_lokr_fast3_forward(model)
            else:
                forward_fn = make_lokr_fast4_forward(model, use_flash=True, fuse_dw1=True, fuse_dx=True)
            print(f"[foundry] Enabled GB10 fused runtime ({args.gb10_fast})", flush=True)
        else:
            forward_fn = model

        block_params, early_attn_params, head_params = [], [], []
        use_early_group = abs(args.early_attn_lr_mult - 1.0) > 1e-6
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("layers."):
                parts = name.split(".")
                layer_idx = int(parts[1])
                is_attn = ".proj.qkv." in name or ".proj.o." in name
                if use_early_group and layer_idx <= 13 and is_attn:
                    early_attn_params.append(p)
                else:
                    block_params.append(p)
            else:
                head_params.append(p)
        all_params = block_params + early_attn_params + head_params
        param_groups = [{"params": block_params, "lr": args.lr, "base_lr": args.lr}]
        if early_attn_params:
            param_groups.append(
                {
                    "params": early_attn_params,
                    "lr": args.lr * args.early_attn_lr_mult,
                    "base_lr": args.lr * args.early_attn_lr_mult,
                }
            )
        if head_params:
            param_groups.append(
                {
                    "params": head_params,
                    "lr": args.lr * args.head_lr_scale,
                    "base_lr": args.lr * args.head_lr_scale,
                }
            )
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay, fused=(device.type == "cuda"))

        ema = LoKrFactorEMA(half_life=args.ema_half_life) if (args.adapter == "lokr" and args.ema_start_step > 0) else None

        gen_sig = torch.Generator(device="cpu").manual_seed(args.seed + 101)
        gen_eps = torch.Generator(device="cpu").manual_seed(args.seed + 202)
        if args.sample_manifest_in:
            stream = replay_sample_stream(samples, Path(args.sample_manifest_in))
        else:
            stream = epoch_order(samples, args.seed, high_res_prob=args.high_res_prob)

        if use_gb10:
            sdp_ctx = contextlib.nullcontext()
        elif device.type == "cuda" and args.attn_backend == "cudnn":
            sdp_ctx = sdpa_kernel([SDPBackend.CUDNN_ATTENTION])
        elif device.type == "cuda" and args.attn_backend == "sdpa":
            sdp_ctx = sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
        else:
            sdp_ctx = contextlib.nullcontext()

        t0 = time.time()
        skipped = 0
        stem_hits: dict[str, int] = {}
        recorded_manifest = []
        with sdp_ctx, (out / "progress.jsonl").open("w", encoding="utf-8") as log:
            for step in range(1, args.steps + 1):
                lr_mult = compute_lr_mult(step, args.steps, args.lr_schedule, args.tail_decay_start, args.min_lr_ratio)
                for pg in optimizer.param_groups:
                    pg["lr"] = pg["base_lr"] * lr_mult

                s = next(stream)
                if args.sample_manifest_out:
                    recorded_manifest.append({"step": step, "bucket": s.latent.parent.name, "stem": s.latent.stem})
                stem = stem_from_text_path(s.text)
                hit_idx = stem_hits.get(stem, 0)
                stem_hits[stem] = hit_idx + 1
                view_key = select_view(hit_idx, args.view_schedule, phase_offsets.get(stem, 0))
                lat = lat_cache[s.latent].to(device, non_blocking=True).unsqueeze(0)
                txt_src = extra_views[(stem, view_key)] if view_key != "full" else txt_cache[s.text]
                txt = txt_src.to(device, non_blocking=True).unsqueeze(0)
                sigma = sample_style_sigma(gen_sig, args.sigma_mode)
                g_val = compute_g_sigma(sigma, args.high_noise_floor, args.ramp_lo, args.ramp_hi)
                if gate_buf is not None:
                    gate_buf.fill_(g_val)
                noise = torch.randn(lat.shape, generator=gen_eps, dtype=torch.float32).to(device, non_blocking=True)

                loss, mse_v, edge_v = foundry_flow_loss(forward_fn, lat, txt, sigma, noise, edge_weight=args.edge_weight)
                loss.backward()
                grad_norm = update_step(optimizer, all_params, float(loss.detach().item()), args.max_grad_norm)
                if grad_norm is None:
                    skipped += 1
                elif ema is not None and step >= args.ema_start_step:
                    ema.update(model)

                rec = {
                    "step": step,
                    "stem": s.latent.stem,
                    "view": view_key,
                    "n_text": int(txt.shape[1]),
                    "lr": round(optimizer.param_groups[0]["lr"], 9),
                    "sigma": round(sigma, 4),
                    "g_sigma": round(g_val, 4),
                    "loss": round(float(loss.detach().item()), 5),
                    "mse": round(mse_v, 5),
                    "edge": round(edge_v, 5),
                    "grad_norm": round(grad_norm, 4) if grad_norm is not None else None,
                    "skipped": skipped,
                    "elapsed_s": round(time.time() - t0, 1),
                }
                if step % 50 == 0 or step == 1:
                    print(
                        f"[{step:4d}/{args.steps}] v={view_key:6s} T={rec['n_text']:2d} lr={rec['lr']:.2e} loss={rec['loss']:.4f} "
                        f"mse={mse_v:.4f} sig={sigma:.3f} g={g_val:.2f} gn={rec['grad_norm']} dt={rec['elapsed_s']}s",
                        flush=True,
                    )
                if step % args.save_every == 0 or step == args.steps:
                    ckpt_p = out / f"{args.name}_u{step:04d}.safetensors"
                    if args.adapter == "lokr":
                        export_lokr(model, str(ckpt_p))
                        diag = lokr_diagnostics(model)
                        rec.update({k: round(v, 4) for k, v in diag.items()})
                        summary = (
                            f"EFF_blocks={diag['EFF_dW_blocks']:.4f} attn={diag['EFF_dW_attn']:.4f} "
                            f"ffn={diag['EFF_dW_ffn']:.4f}"
                        )
                        if ema is not None and ema.initialized:
                            ema_p = out / f"{args.name}_ema_u{step:04d}.safetensors"
                            ema.export_safetensors(ema_p)
                            ed = ema.diagnostics()
                            rec.update({k: round(v, 4) for k, v in ed.items()})
                            summary += f" EMA_blocks={ed['EMA_EFF_dW_blocks']:.4f}"
                    else:
                        export_lora(model, str(ckpt_p))
                        diag = lora_diagnostics(model)
                        rec["EFF_dW_all"] = round(diag["EFF_dW"]["all"], 4)
                        rec["EFF_dW_attn"] = round(diag["EFF_dW"]["attn"], 4)
                        rec["EFF_dW_ffn"] = round(diag["EFF_dW"]["ffn"], 4)
                        rec["EFF_dW_l22"] = round(diag["EFF_dW"]["l22"], 4)
                        rec["sv22"] = round(diag["depth"]["sv22"], 4) if diag["depth"]["sv22"] is not None else None
                        summary = f"EFF_all={rec['EFF_dW_all']:.4f} ffn={rec['EFF_dW_ffn']:.4f} sv22={rec['sv22']}"
                    vram = torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0
                    print(f"  -> SAVED {ckpt_p.name} | {summary} peak_vram={vram:.0f}MiB", flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()

        if args.sample_manifest_out:
            Path(args.sample_manifest_out).write_text(json.dumps(recorded_manifest, indent=2), encoding="utf-8")
    finally:
        if host is not None:
            host.close()


if __name__ == "__main__":
    main()
