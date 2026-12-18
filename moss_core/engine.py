"""Train cached MOSS adapters with reproducible sample streams and rolling state."""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import random
import time
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from moss_core.cache import samples_from_cache
from moss_core.lora import diagnostics as lora_diagnostics, export_lora, inject_lora
from moss_core.model import MOSSConfig, load_transformer
from moss_core.offload import (HostMasters, checkpoint_blocks, checkpoint_blocks_olse,
                               compile_blocks, set_activation_memory_budget)
from moss_foundry.lokr import LoKrFactorEMA, export_lokr, inject_lokr, lokr_diagnostics, move_gate_buf
from moss_foundry.loss import StratifiedShift5Sampler, compute_g_sigma, foundry_flow_loss, sample_style_sigma
from moss_foundry.views import compute_stem_phase_offsets, load_extra_views, select_view, stem_from_text_path

from . import checkpoint, gb10
from .hw_caps import (activation_policy, attention_context, detect_device_caps,
                      estimate_vram_plan, ffn_replay_blocks, resolve_attention)
from .recipe import parse_args, validate_runtime_args


def sample_sigma(gen, mode, uniform_ratio=0.01):
    u = torch.rand((), generator=gen).item()
    if mode == "tln":
        if u < uniform_ratio:
            return torch.randint(1, 1001, (), generator=gen).item() / 1000
        while True:
            z = torch.randn((), generator=gen).item() * 0.95 - 1.09
            noise = 1 - 1 / (1 + math.exp(-z))
            if noise <= 0.95:
                return max(1, math.ceil(noise * 1000 / 0.95)) / 1000
    shift = {"shift5": 5, "shift3": 3}[mode]
    sigma = shift * u / (1 + (shift - 1) * u)
    return max(1, math.ceil(sigma * 1000)) / 1000


def core_order(samples, seed, dropout, empty_lengths):
    shuffle, captions = random.Random(seed), random.Random(seed + 1)
    for index in itertools.count():
        epoch = [(s, captions.random() < dropout) for s in shuffle.sample(samples, len(samples))]
        if index == 0:
            lengths = [s.n_img + (empty_lengths[s.text.parent] if drop else s.n_text) for s, drop in epoch]
            epoch.insert(0, epoch.pop(lengths.index(max(lengths))))
        yield from epoch


def flow_loss(model, lat, text, sigma, noise):
    noisy = (1 - sigma) * lat + sigma * noise
    target = noise - lat
    pred = model(noisy, 1000.0 * sigma, text)
    return F.mse_loss(pred.float(), target.float())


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
    # The default visits every cached bucket in the original shuffled order.
    groups = None
    if abs(high_res_prob - 0.50) > 1e-6:
        by_stem = {}
        for s in samples:
            by_stem.setdefault(stem_from_text_path(s.text), []).append(s)
        groups = [sorted(group, key=lambda s: s.n_img) for _, group in sorted(by_stem.items())]
    for idx in itertools.count():
        if groups is None:
            ep = rng.sample(samples, len(samples))
        else:
            ep = []
            for group in rng.sample(groups, len(groups)):
                if len(group) == 1 or rng.random() < high_res_prob:
                    ep.append(group[-1])
                else:
                    ep.append(group[0] if len(group) == 2 else rng.choice(group[:-1]))
        if idx == 0:
            lengths = [s.n_img + s.n_text for s in ep]
            ep.insert(0, ep.pop(lengths.index(max(lengths))))
        yield from ep


def replay_sample_stream(samples, manifest_path, required=0, start=0):
    lookup = {(s.latent.parent.name, s.latent.stem): s for s in samples}
    rows = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    flat = [item for row in rows for item in row.get("batch", [row])]
    if len(flat) < required:
        raise ValueError(f"Sample manifest too short: {len(flat)} < {required}")
    if len(lookup) != len(samples):
        raise ValueError("Ambiguous bucket and stem in cache")
    return iter([lookup[item["bucket"], item["stem"]] for item in flat[start : required or None]])


def build_optimizer(args, params):
    groups = {}
    for name, param in params.items():
        group, rate = "blocks", args.lr
        if args.optimizer == "loraplus":
            group, rate = ("A", args.lr_a) if "lora_A" in name else ("B", args.lr_b)
        elif hasattr(args, "early_attn_lr_mult"):
            if not name.startswith("layers."):
                group, rate = "heads", args.lr * args.head_lr_scale
            elif (
                abs(args.early_attn_lr_mult - 1) > 1e-6
                and int(name.split(".")[1]) <= 13
                and (".proj.qkv." in name or ".proj.o." in name)
            ):
                group, rate = "early", args.lr * args.early_attn_lr_mult
        groups.setdefault(group, dict(params=[], lr=rate, base_lr=rate))["params"].append(param)
    ordered = [groups[k] for k in ("blocks", "early", "heads", "A", "B") if k in groups]
    opts = dict(lr=args.lr, eps=args.eps, weight_decay=args.weight_decay)
    if args.optimizer == "muon":
        return torch.optim.Muon(ordered, **opts, adjust_lr_fn="match_rms_adamw")
    return torch.optim.AdamW(ordered, **opts, fused=args.fused_adamw)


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


def export_adapter(model, path, args, step=None, ema=None, *, skipped=0, trajectory_sha256=None):
    dtype = torch.bfloat16 if args.save_dtype == "bf16" else torch.float32

    def metadata(norm):
        return checkpoint.metadata(args, step, norm, skipped=skipped, trajectory_sha256=trajectory_sha256)

    if ema is not None:
        diag = ema.diagnostics()
        ema.export_safetensors(path, dtype, metadata(diag["EMA_EFF_dW_blocks"]))
    elif step is not None and args.adapter == "lokr":
        diag = lokr_diagnostics(model)
        export_lokr(model, path, dtype, metadata(diag["EFF_dW_blocks"]))
    else:
        stats = lora_diagnostics(model)
        meta = metadata(stats["EFF_dW"]["all"]) if step is not None else None
        export_lora(model, path, dtype, meta)
        if step is None:
            return stats
        diag = {"EFF_dW_" + k: v for k, v in stats["EFF_dW"].items()}
        diag["sv22"] = stats["depth"]["sv22"]
    return {k: round(v, 4) if v is not None else None for k, v in diag.items()}


def backend_provenance(args, caps, model, attention, fallback):
    skipped = getattr(args, "fp8_skip_blocks", ())
    projections = next(block.proj for i, block in enumerate(model.layers) if i not in skipped)
    bases = {name: getattr(layer, "base", layer) for name, layer in projections.items()}
    base = bases["qkv"]
    layout = getattr(base, "nn_layout", None)
    fp8 = layout is not None
    quant = getattr(base, "base_quant", "fp8" if fp8 else "off")
    scales = {"off": "none", "fp8": "e4m3_per_tensor_amax", "mxfp8": "blockwise_1x32_e8m0"}
    if quant == "nvfp4":
        scales[quant] = f"e2m1_{base.weight_block_size}x16_e4m3_global_fp32"
    kernel = "scaled_mm" if fp8 else "linear"
    if args.gb10_fast != "off":
        kernel = f"{args.gb10_fast}/{kernel}"
    return dict(
        requested_base_quant=args.base_quant, resolved_base_quant=quant,
        kernel_family=kernel, weight_layout=("nn" if layout else "nt") if fp8 else "row_major",
        scale_recipe=scales[quant],
        fallback_occurred=fallback or (quant == "fp8" and layout is False and caps.arch_family == "blackwell"),
        activation_policy=activation_policy(args, attention), blocks_to_swap=args.blocks_to_swap, device_arch=caps.arch,
        requested_attn_backend=args.requested_attn_backend, resolved_attn_backend=attention,
        sigma_sampling=args.sigma_sampling,
        **(dict(compute_profile=args.compute_profile, compute_profile_revision=args.compute_profile_revision,
                projection_policy={k: getattr(b, "base_quant", "off") for k, b in bases.items()})
           if getattr(args, "compute_profile", None) else {}),
        **(dict(bf16_blocks=skipped) if skipped else {}),
        **(dict(weight_block_size=base.weight_block_size, nvfp4_sr_bwd=base.nvfp4_sr_bwd)
           if quant == "nvfp4" else {}),
    )


def train(args, config=MOSSConfig()):
    if getattr(args, "compute_profile", None) != "bf16_exact":
        return _train(args, config)
    previous = torch.get_deterministic_debug_mode()
    torch.use_deterministic_algorithms(True)
    try:
        return _train(args, config)
    finally:
        torch.set_deterministic_debug_mode(previous)


def _train(args, config):
    device = torch.device(args.device)
    caps = detect_device_caps(None if device.type == "cuda" else {"device": "cpu"})
    validate_runtime_args(args, caps)
    out = Path(args.out)
    samples = samples_from_cache(args.cache)
    attention, fallback = resolve_attention(args, caps, config, max(s.n_img + s.n_text for s in samples))
    if fallback and args.gb10_fast in ("fast2", "fast3", "fast4"):
        args.gb10_fast = "off"
    if device.type == "cuda" and not args.smoke_export:
        for message in estimate_vram_plan(caps, args, attention=attention)["warnings"]:
            warnings.warn(message, stacklevel=2)
    inputs = checkpoint.input_identities(args, samples, config)
    state = checkpoint.load_state(args, inputs)
    if state and state.get("resolved_attn_backend", attention) != attention:
        raise ValueError("Resume option differs: resolved_attn_backend")
    start = state["step"] if state else 0
    skipped = state["skipped"] if state else 0
    identity = checkpoint.run_identity(args, inputs, attention, state)
    checkpoints = state["checkpoints"] if state else []
    out.mkdir(parents=True, exist_ok=True)

    def entry(step, skipped, path):
        return dict(file=path.name, recipe_sha256=identity["recipe_sha256"],
                    trajectory_sha256=identity["trajectory_sha256"], **checkpoint.update_counts(step, skipped))

    def manifest(step, skipped, status):
        checkpoint.manifest(args, samples, checkpoints, status, provenance, identity, step, skipped)

    stem_hits = state["stem_hits"] if state else {}
    core = args.sigma_lineage == "core"
    if args.sample_manifest_in:
        stream = replay_sample_stream(samples, args.sample_manifest_in, args.steps * args.grad_accum)
    else:
        stream = epoch_order(samples, args.seed, args.high_res_prob)
    recorded_manifest = []
    if args.sample_manifest_out:
        record_path = Path(args.sample_manifest_out)
        if args.sample_manifest_in and record_path.resolve() == Path(args.sample_manifest_in).resolve():
            raise ValueError("Sample input and output manifests must be different files")
        if state and out.resolve() != Path(state["config"]["out"]).resolve():
            previous = state["config"]["sample_manifest_out"]
            if previous and record_path.resolve() == Path(previous).resolve():
                raise ValueError("Use a different sample output manifest for the new run")

    def next_batch(step):
        batch = [next(stream) for _ in range(args.grad_accum)]
        if args.sample_manifest_out:
            items = [dict(bucket=s.latent.parent.name, stem=s.latent.stem) for s in batch]
            recorded_manifest.append(dict(step=step, **(items[0] if len(items) == 1 else {"batch": items})))
        return batch

    # Reconstruct the committed prefix from the verified stream, not a possibly stale output file.
    for step in range(1, start + 1):
        next_batch(step)

    torch.manual_seed(args.seed)
    use_gb10 = args.gb10_fast != "off"
    attn_backend = "sdpa" if attention == "flash" else attention
    model = load_transformer(args.dit, config, stream=args.stream, attn_backend=attn_backend)

    if args.adapter == "lokr":
        inject_lokr(model, factor=args.factor, w1_gain=args.w1_gain, fused_lokr=args.fused_lokr,
                    unlock_heads=args.unlock_heads, exclude_layer22=args.exclude_layer22)
    else:
        inject_lora(model, rank=args.rank, alpha=args.alpha, qkv_mode=args.qkv_mode,
                    exclude_layer22=args.exclude_layer22, adapter_dtype=args.adapter_dtype)

    if args.smoke_export:
        ckpt_p = out / f"{args.name}_smoke0.safetensors"
        export_adapter(model, ckpt_p, args, 0, trajectory_sha256=identity["trajectory_sha256"])
        provenance = backend_provenance(args, caps, model, attention, fallback)
        checkpoints = [entry(0, 0, ckpt_p)]
        manifest(0, 0, "complete")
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

    # The resident lean builder owns conversion; paged paths stage frozen bytes only.
    nvfp4 = args.base_quant == "nvfp4"
    if nvfp4:
        from . import nvfp4_base

    if args.base_quant != "off" and not use_gb10:
        if nvfp4:
            nvfp4_base.quantize_blocks(model, device, args.fp8_skip_blocks, nvfp4_sr_bwd=args.nvfp4_sr_bwd,
                                       weight_block_size=args.nvfp4_weight_block_size, stage=args.blocks_to_swap > 0)
        else:
            from .fp8_base import quantize_blocks

            quantize_blocks(model, device, args.fp8_skip_blocks, base_quant=args.base_quant)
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
            # Match reduction order across ordinary and fused LoKr graphs. A cached
            # autotune decision can otherwise override deterministic kernel selection.
            options = None
            deterministic = args.adapter == "lokr" or getattr(args, "compute_profile", None) == "bf16_exact"
            if deterministic and "deterministic" in torch._inductor.list_options():
                options = {"deterministic": True, "autotune_local_cache": False}
            if args.blocks_to_swap > 0 or args.base_quant != "off":
                compile_blocks(model.layers, (min_seq, max_seq), options=options)
            else:
                for block in model.layers:
                    block.forward = torch.compile(block.forward, dynamic=True, fullgraph=True, options=options)

        if use_gb10:
            if args.gb10_fast == "fast2":
                forward_fn = gb10.make_r32_fast2_forward(model)
            elif args.gb10_fast == "fast3":
                forward_fn = gb10.make_lokr_fast3_forward(model)
            elif args.gb10_fast == "fast5":
                forward_fn = gb10.make_lokr_fast5_forward(model, sdpa_backend=attention)
            elif args.gb10_fast == "fast5_lean":
                forward_fn = gb10.make_lokr_fast5_lean_forward(
                    model, sdpa_backend=attention, base_quant=args.base_quant, lokr_v2=True,
                    recompute_ffn_blocks=ffn_replay_blocks(args),
                    fp8_skip_blocks=args.fp8_skip_blocks, nvfp4_sr_bwd=args.nvfp4_sr_bwd,
                    nvfp4_weight_block_size=args.nvfp4_weight_block_size,
                    save_pre_fp8=nvfp4 and not ffn_replay_blocks(args),
                )
            else:
                forward_fn = gb10.make_lokr_fast4_forward(model)
            print(f"[foundry] Enabled GB10 fused runtime ({args.gb10_fast})", flush=True)
        else:
            forward_fn = model

        provenance = backend_provenance(args, caps, model, attention, fallback)
        manifest(start, skipped, "running")
        params = {k: p for k, p in model.named_parameters() if p.requires_grad}
        optimizer = build_optimizer(args, params)
        all_params = [p for group in optimizer.param_groups for p in group["params"]]
        ema = (
            LoKrFactorEMA(half_life=args.ema_half_life)
            if (args.adapter == "lokr" and args.ema_start_step > 0)
            else None
        )

        stratified = args.sigma_sampling == "stratified10"
        gen_sig = (
            StratifiedShift5Sampler(args.seed) if stratified
            else torch.Generator(device="cpu").manual_seed(args.seed + (0 if core else 101))
        )
        gen_eps = torch.Generator(device="cpu").manual_seed(args.seed + (1000 if core else 202))

        if state:
            checkpoint.restore(state, params, optimizer, gen_sig, gen_eps, ema)
            del state
        sdp_ctx = contextlib.nullcontext()
        if not use_gb10 and attention != "fa2_stock":
            sdp_ctx = attention_context(attention, fused_only=caps.supports_bf16 and not fallback)

        t0 = time.time()

        progress = out / "progress.jsonl"
        if start and progress.exists():
            # An interruption may leave logged updates ahead of the committed state.
            with progress.open("r+b") as fp:
                while line := fp.readline():
                    try:
                        if json.loads(line)["step"] <= start:
                            continue
                    except json.JSONDecodeError:
                        pass
                    fp.truncate(fp.tell() - len(line))
                    break
        with sdp_ctx, progress.open("a" if start else "w", encoding="utf-8") as log:
            for step in range(start + 1, args.steps + 1):
                lr_mult = compute_lr_mult(
                    step, args.steps, args.lr_schedule, args.tail_decay_start, args.min_lr_ratio
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = pg["base_lr"] * lr_mult

                total = 0.0
                for micro, s in enumerate(next_batch(step)):
                    if nvfp4 and args.nvfp4_sr_bwd:
                        nvfp4_base.set_step(model, (step - 1) * args.grad_accum + micro, args.seed)
                    stem = stem_from_text_path(s.text)
                    hit_idx = stem_hits.get(stem, 0)
                    stem_hits[stem] = hit_idx + 1
                    view_key = select_view(hit_idx, args.view_schedule, phase_offsets.get(stem, 0))
                    lat = lat_cache[s.latent].to(device, non_blocking=True).unsqueeze(0)
                    txt_src = extra_views[(stem, view_key)] if view_key != "full" else txt_cache[s.text]
                    txt = txt_src.to(device, non_blocking=True).unsqueeze(0)
                    if stratified:
                        sigma = gen_sig.sample()
                    elif core:
                        sigma = sample_sigma(gen_sig, args.sigma_mode, args.uniform_ratio)
                    else:
                        sigma = sample_style_sigma(gen_sig, args.sigma_mode)
                    g_val = compute_g_sigma(sigma, args.high_noise_floor, args.ramp_lo, args.ramp_hi)
                    if gate_buf is not None:
                        gate_buf.fill_(g_val)
                    noise = torch.randn(lat.shape, generator=gen_eps, dtype=torch.float32).to(
                        device, non_blocking=True
                    )

                    if core:
                        loss = flow_loss(forward_fn, lat.float(), txt, sigma, noise)
                        mse_v, edge_v = loss.item(), 0.0
                    else:
                        loss, mse_v, edge_v = foundry_flow_loss(
                            forward_fn, lat, txt, sigma, noise, edge_weight=args.edge_weight
                        )
                    (loss / args.grad_accum).backward()
                    total += loss.detach().item()
                mean = total / args.grad_accum
                grad_norm = update_step(optimizer, all_params, mean, args.max_grad_norm)
                if grad_norm is None:
                    skipped += 1
                    checkpoint.record_skip(identity, step, skipped)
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
                    "loss": round(mean, 5),
                    "mse": round(mse_v, 5),
                    "edge": round(edge_v, 5),
                    "grad_norm": round(grad_norm, 4) if grad_norm is not None else None,
                    "skipped": skipped,
                    "valid_updates": step - skipped,
                    "elapsed_s": round(time.time() - t0, 1),
                }
                if step % 50 == 0 or step == 1:
                    print(
                        f"[{step:4d}/{args.steps}] v={view_key:6s} T={rec['n_text']:2d} lr={rec['lr']:.2e} loss={rec['loss']:.4f} "
                        f"mse={mse_v:.4f} sig={sigma:.3f} g={g_val:.2f} gn={rec['grad_norm']} dt={rec['elapsed_s']}s",
                        flush=True,
                    )

                export = step == args.steps or (args.save_every and step % args.save_every == 0)
                if export:
                    path = out / f"{args.name}_u{step:04d}.safetensors"
                    export_info = dict(skipped=skipped, trajectory_sha256=identity["trajectory_sha256"])
                    rec.update(export_adapter(model, path, args, step, **export_info))
                    saved = entry(step, skipped, path)
                    if ema and ema.initialized:
                        ep = out / f"{args.name}_ema_u{step:04d}.safetensors"
                        rec.update(export_adapter(model, ep, args, step, ema, **export_info))
                        saved["ema"] = ep.name
                    checkpoints.append(saved)
                for key in ("loss", "mse", "edge"):
                    if not math.isfinite(rec[key]):
                        rec[key] = None
                print(json.dumps(rec, allow_nan=False), file=log, flush=True)
                if export or (args.save_state_every and step % args.save_state_every == 0):
                    if args.sample_manifest_out:
                        checkpoint.atomic_json(record_path, recorded_manifest)
                    checkpoint.save_state(
                        out / "state_latest.pt",
                        params,
                        optimizer,
                        gen_sig,
                        gen_eps,
                        args=args,
                        resolved_attn_backend=attention,
                        ema=ema,
                        **identity,
                        **checkpoint.update_counts(step, skipped),
                        stem_hits=stem_hits,
                        checkpoints=checkpoints,
                    )
                    status = "complete" if step == args.steps else "running"
                    manifest(step, skipped, status)
            if start == args.steps:
                if args.sample_manifest_out:
                    checkpoint.atomic_json(record_path, recorded_manifest)
                manifest(start, skipped, "complete")
    finally:
        if host is not None:
            host.close()


def main(argv=None):
    args = parse_args(argv)
    if args.plan_caps:
        plan = estimate_vram_plan(args.plan_caps, args)
        plan["target_source"] = "profile_example" if args.plan_example else "explicit"
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0
    train(args)


if __name__ == "__main__":
    main()
