"""Train MOSS-Image LoRA from cached latents and unpadded text features."""
import argparse
import contextlib
import itertools
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel

from .cache import EMPTY, samples_from_cache
from .lora import diagnostics, export_lora, inject_lora
from .model import MOSSConfig, load_transformer
from .offload import (
    HostMasters,
    checkpoint_blocks,
    checkpoint_blocks_olse,
    compile_blocks,
    set_activation_memory_budget,
)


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


def epoch_order(samples, seed, dropout, empty_lengths):
    shuffle, captions = random.Random(seed), random.Random(seed + 1)
    for index in itertools.count():
        epoch = [(s, captions.random() < dropout) for s in shuffle.sample(samples, len(samples))]
        if index == 0:
            lengths = [s.n_img + (empty_lengths[s.text.parent] if drop else s.n_text)
                       for s, drop in epoch]
            epoch.insert(0, epoch.pop(lengths.index(max(lengths))))
        yield from epoch


def load_gold_grid(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    t = torch.tensor(data["t"], dtype=torch.float32)
    low, high = int(data["low"]), int(data["high_exclusive"])
    if t.ndim != 1 or not (0 <= low < high <= len(t)):
        raise ValueError(f"Invalid gold_grid bounds: low={low}, high={high}, len={len(t)}")
    return t, low, high


def flow_loss(model, lat, text, sigma, noise):
    noisy = (1 - sigma) * lat + sigma * noise
    target = noise - lat
    pred = model(noisy, 1000.0 * sigma, text)
    return F.mse_loss(pred.float(), target.float())


def gold_flow_loss(model, lat, text, t, noise):
    z = lat.to(torch.bfloat16)
    e = noise.to(torch.bfloat16)
    s = (t / 1000.0).view(1, 1, 1, 1)
    noisy = ((1.0 - s) * z.float() + s * e.float()).bfloat16()
    target = (e - z).float()
    return F.mse_loss(model(noisy, t, text).float(), target)


def build_optimizer(args, params):
    if args.optimizer == "muon":
        return torch.optim.Muon(params.values(), lr=args.lr, eps=args.eps,
                                weight_decay=args.weight_decay, adjust_lr_fn="match_rms_adamw")
    groups = list(params.values())
    if args.optimizer == "loraplus":
        groups = [{"params": [p for name, p in params.items() if key in name], "lr": rate}
                  for key, rate in (("lora_A", args.lr_a), ("lora_B", args.lr_b))]
    return torch.optim.AdamW(groups, lr=args.lr, eps=args.eps, weight_decay=args.weight_decay,
                             fused=args.fused_adamw)


def update(optimizer, params, loss, max_norm):
    """A poisoned microbatch invalidates the whole accumulation window."""
    try:
        if not math.isfinite(loss):
            return None
        try:
            norm = torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
        except RuntimeError as error:
            if "non-finite" not in str(error):
                raise
            return None
        optimizer.step()
        return norm.item()
    finally:
        optimizer.zero_grad(set_to_none=True)


def resume(args, params, optimizer, sigma_gen, noise_gen):
    state = torch.load(args.resume, map_location="cpu", weights_only=True)
    for key, value in state["args"].items():
        if key not in ("resume", "steps", "out_dir", "save_every", "save_dtype", "gpu_cache"):
            if getattr(args, key) != value:
                raise ValueError(f"Resume option differs: {key}")
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(state["params"][name])
    optimizer.load_state_dict(state["optimizer"])
    sigma_gen.set_state(state["sigma"])
    noise_gen.set_state(state["noise"])
    return state["step"], state["skipped"], state["checkpoints"]


def train(args, config=MOSSConfig()):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    samples = samples_from_cache(args.cache)
    lengths = [s.n_img + s.n_text for s in samples]
    empty = {}
    if args.caption_dropout_rate:
        for root in {s.text.parent for s in samples}:
            with safe_open(root / EMPTY, framework="pt") as f:
                empty[root] = f.get_slice("embeds").get_shape()[0]
        lengths.extend(s.n_img + empty[s.text.parent] for s in samples)
    seq_range = min(lengths), max(lengths)
    order = epoch_order(samples, args.seed, args.caption_dropout_rate, empty)
    torch.manual_seed(args.seed)
    sigma_gen = torch.Generator().manual_seed(args.seed)
    noise_gen = torch.Generator().manual_seed(args.seed + 1000)
    backend = args.attn_backend if device.type == "cuda" else "sdpa"
    if backend == "cudnn" and args.stream != "bf16":
        raise ValueError("--attn_backend cudnn requires --stream bf16")
    gold_grid = load_gold_grid(args.gold_grid) if args.gold_grid else None
    preloaded = {}
    if args.gpu_cache:
        lat_map, te_map = {}, {}
        for s in samples:
            lp = s.latent.resolve()
            if lp not in lat_map:
                lat_t, _ = s.load(False)
                lat_map[lp] = lat_t.unsqueeze(0).to(device)
            tp = s.text.resolve()
            if tp not in te_map:
                with safe_open(tp, framework="pt") as f:
                    te_map[tp] = f.get_tensor("embeds").unsqueeze(0).to(device)
            if args.caption_dropout_rate:
                ep = s.text.with_name(EMPTY).resolve()
                if ep not in te_map:
                    with safe_open(ep, framework="pt") as f:
                        te_map[ep] = f.get_tensor("embeds").unsqueeze(0).to(device)
        preloaded = {"lat": lat_map, "te": te_map}
    model = load_transformer(args.model, config, args.stream, backend)
    inject_lora(model, args.rank, args.alpha, args.qkv_mode, args.exclude_layer22,
                adapter_dtype=args.adapter_dtype)
    pager = HostMasters(model, device, args.blocks_to_swap)
    try:
        with contextlib.ExitStack() as stack:
            if backend == "cudnn":
                stack.enter_context(sdpa_kernel(SDPBackend.CUDNN_ATTENTION))
            if args.selective_olse:
                checkpoint_blocks_olse(model.layers)
            if args.compile:
                set_activation_memory_budget(1.0 if args.selective_olse else args.activation_budget)
                compile_blocks(model.layers, seq_range)
            if args.grad_checkpointing:
                checkpoint_blocks(model.layers)
            if args.gb10_fast2:
                from .gb10 import make_r32_fast2_forward
                forward_model = make_r32_fast2_forward(model)
            else:
                forward_model = model
            params = {name: p for name, p in model.named_parameters() if p.requires_grad}
            optimizer = build_optimizer(args, params)
            start, skipped, checkpoints = 0, 0, []
            if args.resume:
                start, skipped, checkpoints = resume(args, params, optimizer, sigma_gen, noise_gen)
            order = itertools.islice(order, start * args.grad_accum, None)
            groups = [{k: v for k, v in g.items() if k != "params"} for g in optimizer.param_groups]
            summary = dict(args=vars(args), samples=len(samples), seq_range=seq_range,
                           attn_backend=model.attn_backend, requested_attn_backend=args.attn_backend,
                           trainable_tensors=len(params), optimizer_groups=groups,
                           checkpoints=checkpoints)
            with (out / "progress.jsonl").open("a" if args.resume else "w", encoding="utf-8") as log:
                print(json.dumps({"event": "start", **summary}), file=log, flush=True)
                for step in range(start + 1, args.steps + 1):
                    before = time.perf_counter()
                    total, batch = 0.0, []
                    for _ in range(args.grad_accum):
                        sample, drop = next(order)
                        if preloaded:
                            lat = preloaded["lat"][sample.latent.resolve()]
                            tp = (sample.text.with_name(EMPTY) if drop else sample.text).resolve()
                            text = preloaded["te"][tp]
                            if gold_grid is None:
                                lat = lat.float()
                        else:
                            lat, text = sample.load(drop)
                            lat = lat.unsqueeze(0).to(device, torch.bfloat16 if gold_grid is not None else torch.float32)
                            text = text.unsqueeze(0).to(device)
                        noise = torch.randn(lat.shape, generator=noise_gen, dtype=torch.float32).to(device)
                        if gold_grid is not None:
                            t_grid, low, high = gold_grid
                            t_idx = int(torch.randint(low, high, (1,), generator=sigma_gen).item())
                            t_val = t_grid[t_idx:t_idx + 1].to(device)
                            sigma = float(t_val.item()) / 1000.0
                            loss = gold_flow_loss(forward_model, lat, text, t_val, noise)
                            item_meta = dict(latent=str(sample.latent), sigma=sigma,
                                             t_idx=t_idx, t=float(t_val.item()),
                                             dropout=drop, tokens=sample.n_img + text.size(1))
                        else:
                            sigma = sample_sigma(sigma_gen, args.sigma_mode, args.uniform_ratio)
                            loss = flow_loss(forward_model, lat, text, sigma, noise)
                            item_meta = dict(latent=str(sample.latent), sigma=sigma, dropout=drop,
                                             tokens=sample.n_img + text.size(1))
                        # Always traverse backward so the pager finishes even on a rejected update.
                        (loss / args.grad_accum).backward()
                        total += loss.detach().item()
                        batch.append(item_meta)
                    mean = total / args.grad_accum
                    norm = update(optimizer, list(params.values()), mean, args.max_grad_norm)
                    skipped += norm is None
                    row = dict(step=step, batch=batch, loss=mean if math.isfinite(mean) else None,
                               grad_norm=norm, skipped=norm is None, seconds=time.perf_counter() - before)
                    if device.type == "cuda":
                        row["peak_bytes"] = torch.cuda.max_memory_allocated(device)
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
                    if step == args.steps or (args.save_every and step % args.save_every == 0):
                        name = f"step-{step:06d}.safetensors"
                        dtype = torch.bfloat16 if args.save_dtype == "bf16" else torch.float32
                        export_lora(model, out / name, dtype)
                        checkpoints.append(dict(step=step, valid_steps=step - skipped,
                                                file=name, **diagnostics(model)))
                        summary.update(step=step, skipped=skipped)
                        torch.save(dict(step=step, args=vars(args), params=params, skipped=skipped,
                                        optimizer=optimizer.state_dict(), checkpoints=checkpoints,
                                        sigma=sigma_gen.get_state(), noise=noise_gen.get_state()),
                                   out / "state.pt")
                        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                                          encoding="utf-8")
            return summary
    finally:
        pager.close()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", "--model_dir", required=True, help="Transformer folder or safetensors file")
    p.add_argument("--cache", required=True, help="Comma-separated cache folders")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", "--target_updates", type=int, required=True)
    p.add_argument("--save_every", type=int, default=0, help="Update interval; zero saves only at the end")
    p.add_argument("--save_dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--resume", help="Training state.pt")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--qkv_mode", choices=("fused", "independent"), default="fused")
    p.add_argument("--exclude_layer22", action="store_true")
    p.add_argument("--stream", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--adapter_dtype", choices=("input", "fp32"), default="input")
    p.add_argument("--attn_backend", choices=("fa2_stock", "sdpa", "cudnn"), default="fa2_stock")
    p.add_argument("--blocks_to_swap", type=int, default=0)
    p.add_argument("--h2d_only", action="store_true", default=True, help="Only H2D paging is supported")
    p.add_argument("--gpu_cache", action="store_true")
    p.add_argument("--grad_checkpointing", action="store_true")
    p.add_argument("--selective_olse", action="store_true",
                   help="Save SDPA (O+LSE) and recompute remaining block ops (halves 16 GB VRAM)")
    p.add_argument("--gb10_fast2", action="store_true",
                   help="Use bit-exact Blackwell GB10 fused kernels for resident r=32 FP32 LoRA")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no_compile", dest="compile", action="store_false")
    p.add_argument("--activation_budget", type=float, default=1.0)
    p.add_argument("--sigma_mode", choices=("shift5", "shift3", "tln"), default="shift5")
    p.add_argument("--gold_grid", default=None, help="Discrete shift5 timestep JSON table")
    p.add_argument("--uniform_ratio", type=float, default=0.01, help="Uniform mixture in tln")
    p.add_argument("--caption_dropout_rate", type=float, default=0.0)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--optimizer", choices=("adamw", "loraplus", "muon"), default="adamw")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr_a", type=float, default=2.5e-5)
    p.add_argument("--lr_b", type=float, default=1e-4)
    p.add_argument("--eps", "--adam_eps", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--fused_adamw", action=argparse.BooleanOptionalAction, default=None)
    args = p.parse_args(argv)
    if args.fused_adamw is None:
        args.fused_adamw = args.device == "cuda"
    if min(args.steps, args.grad_accum, args.rank) < 1:
        p.error("steps, grad_accum and rank must be positive")
    if not args.compile and args.activation_budget != 1:
        p.error("--activation_budget requires --compile")
    if args.compile and args.grad_checkpointing:
        p.error("Do not combine --compile and --grad_checkpointing")
    if args.selective_olse and args.grad_checkpointing:
        p.error("Do not combine --selective_olse and --grad_checkpointing")
    if args.selective_olse and args.activation_budget != 1:
        p.error("--selective_olse manages activation saving directly; leave --activation_budget 1.0")
    if args.gb10_fast2:
        if args.device != "cuda":
            p.error("--gb10_fast2 requires --device cuda")
        if args.stream != "bf16" or args.adapter_dtype != "fp32":
            p.error("--gb10_fast2 requires --stream bf16 --adapter_dtype fp32")
        if args.blocks_to_swap != 0 or args.qkv_mode != "fused" or args.exclude_layer22:
            p.error("--gb10_fast2 requires --blocks_to_swap 0 --qkv_mode fused without --exclude_layer22")
        if args.rank != 32 or args.alpha != 32.0:
            p.error("--gb10_fast2 requires --rank 32 --alpha 32")
        if args.compile or args.grad_checkpointing or args.selective_olse:
            p.error("--gb10_fast2 replaces --compile, --grad_checkpointing, and --selective_olse")
    if args.gold_grid and args.sigma_mode != "shift5":
        p.error("--gold_grid requires --sigma_mode shift5")
    if args.attn_backend == "cudnn" and (args.device != "cuda" or args.stream != "bf16"):
        p.error("--attn_backend cudnn requires --device cuda and --stream bf16")
    if not (0 <= args.caption_dropout_rate <= 1 and 0 <= args.uniform_ratio <= 1):
        p.error("Probability outside [0, 1]")
    return args


def main(argv=None):
    return train(parse_args(argv))


if __name__ == "__main__":
    main()
