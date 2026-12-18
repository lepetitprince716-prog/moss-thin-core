"""Inspect, compare or average MOSS adapter factors."""

import argparse
import json
import math
import re

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from moss_foundry.lokr import _factor_dim, swa_lokr_checkpoints
from . import __version__
from .checkpoint import file_sha256
from .model import MOSSConfig

SUFFIXES = {"lora": (".lora_A.weight", ".lora_B.weight"), "lokr": (".lokr_w1", ".lokr_w2")}
BANDS = ("all", "blocks", "heads", "attn", "ffn", "early", "mid", "late", "l22")
BLOCK = re.compile(r"(?:^|\.)layers\.(\d+)\.")
FAMILIES = ("qkv", "o", "ffn_up", "ffn_down", "other")
STAGES = ("early", "mid", "late")


def projection_shapes(c):
    """Expected (out, in) sizes, including split QKV exports and optional heads."""
    d, f = c.dim, c.ffn_dim
    return {
        "q": (d, d), "k": (d, d), "v": (d, d), "qkv": (3 * d, d), "o": (d, d),
        "ffn_up_gate": (2 * f, d), "ffn_down": (d, f),
        "ffn_up": (f, d), "ffn_gate": (f, d), "proj": (d, d),
        "text_embedder.proj": (d, c.text_dim), "video_embedder": (d, c.latent_channels),
        "txt_in": (d, c.text_dim), "img_in": (d, c.latent_channels),
        "time_embedding.0": (d, c.freq_dim), "time_embedding.2": (d, d),
        "shared_block_modulation": (6 * d, d), "video_head_modulation": (2 * d, d),
        "final_linear_video": (c.latent_channels, d),
    }


def read(path):
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        keys = f.keys()
    kinds = [kind for kind, suffixes in SUFFIXES.items() if any(k.endswith(suffixes) for k in keys)]
    if len(kinds) != 1 or meta.get("moss_adapter", kinds[0]) != kinds[0]:
        raise ValueError("Expected one consistent adapter type")
    kind = kinds[0]
    state = load_file(path)
    pairs = factors(kind, state)
    for key in keys:
        if key.endswith(SUFFIXES[kind]):
            continue
        if not key.endswith(".alpha") or key.removesuffix(".alpha") not in pairs or state[key].numel() != 1:
            raise ValueError(f"Unexpected adapter tensor: {key}")
    shapes = projection_shapes(MOSSConfig())
    for name, (a, b, _) in pairs.items():
        key = name.removeprefix("diffusion_model.")
        if BLOCK.search(key) or key.startswith("text_embedder.blocks."):
            key = key.rsplit(".", 1)[-1]
        if kind == "lora" and "moss_rank" in meta and int(meta["moss_rank"]) != a.size(0):
            raise ValueError(f"LoRA rank does not match metadata: {name}")
        if kind == "lokr" and "moss_factor" in meta:
            factor = int(meta["moss_factor"])
            if factor < 1 or any(_factor_dim(x * y, min(factor, x * y)) != (x, y)
                                 for x, y in zip(a.shape, b.shape)):
                raise ValueError(f"LoKr dimensions do not match factor: {name}")
        if key in shapes:
            actual = (b.size(0), a.size(1)) if kind == "lora" else tuple(x * y for x, y in zip(a.shape, b.shape))
            if actual != shapes[key]:
                raise ValueError(f"Invalid MOSS projection dimensions for {name}: {actual}, expected {shapes[key]}")
    return kind, meta, state


def factors(kind, state, suffixes=None):
    a, b = suffixes or SUFFIXES[kind]
    left = {k.removesuffix(a) for k in state if k.endswith(a)}
    right = {k.removesuffix(b) for k in state if k.endswith(b)}
    if left != right:
        raise ValueError(f"Incomplete {kind} factor pair: {min(left ^ right)}")
    pairs = {}
    for prefix in sorted(left):
        x, y = state[prefix + a], state[prefix + b]
        if not prefix or any(t.ndim != 2 or min(t.shape) == 0 or not t.is_floating_point() for t in (x, y)):
            raise ValueError(f"Expected two nonempty floating-point matrices: {prefix}")
        scale = 1.0
        if kind == "lora":
            if x.size(0) != y.size(1):
                raise ValueError(f"LoRA rank mismatch: {prefix}")
            alpha = state.get(prefix + ".alpha")
            if alpha is not None:
                if alpha.numel() != 1:
                    raise ValueError(f"Expected scalar LoRA alpha: {prefix}")
                scale = float(alpha) / x.size(0)
        pairs[prefix] = (x, y, scale)
    return pairs


def bands(prefix):
    yield "all"
    m = BLOCK.search(prefix)
    if not m:
        yield "heads"
        return
    i = int(m[1])
    yield "blocks"
    yield "ffn" if ".ffn" in prefix else "attn"
    yield "early" if i < 14 else "mid" if i < 34 else "late"
    if i == 22:
        yield "l22"


def overlaps(size, left, right):
    # Partition an axis at the union of both Kronecker block grids.
    cuts = sorted(set(range(0, size, left)) | set(range(0, size, right)) | {size})
    for start, end in zip(cuts, cuts[1:]):
        i, x = divmod(start, left)
        j, y = divmod(start, right)
        yield i, j, slice(x, x + end - start), slice(y, y + end - start)


def inner(kind, x, y):
    a, b, s = x
    c, d, t = y
    if kind == "lokr":
        if a.shape != c.shape or b.shape != d.shape:
            shape = tuple(i * j for i, j in zip(a.shape, b.shape))
            if shape != tuple(i * j for i, j in zip(c.shape, d.shape)):
                raise ValueError("LoKr projection dimensions differ")
            rows, cols = [list(overlaps(n, i, j)) for n, i, j in zip(shape, b.shape, d.shape)]
            return (
                math.fsum(
                    float(a[i, k] * c[j, col] * (b[r, u] * d[v, w]).sum())
                    for i, j, r, v in rows
                    for k, col, u, w in cols
                )
                * s
                * t
            )
        product = (a * c).sum() * (b * d).sum()
    else:
        product = ((b.T @ d) * (a @ c.T)).sum()
    return float(product) * s * t


def fp64(pair):
    a, b, s = pair
    return a.double(), b.double(), s


def norms(kind, state):
    groups = {k: [] for k in BANDS}
    for prefix, pair in factors(kind, state).items():
        x = fp64(pair)
        norm = math.sqrt(max(inner(kind, x, x), 0))
        for band in bands(prefix):
            groups[band].append(norm)
    return {k: sum(v) / max(1, len(v)) for k, v in groups.items()}


def inspect(path):
    kind, meta, state = read(path)
    finite = all(bool(torch.isfinite(x).all()) for x in state.values())
    return dict(
        adapter=kind,
        metadata=meta,
        tensor_count=len(state),
        finite=finite,
        comfyui=dict(
            diffusion_model_keys=sum(k.startswith("diffusion_model.") for k in state),
            projections=len(factors(kind, state)),
            suffixes=SUFFIXES[kind],
        ),
        EFF_dW=norms(kind, state) if finite else None,
    )


def diff(first, second):
    kind, _, left = read(first)
    other, _, right = read(second)
    a, b = factors(kind, left), factors(other, right)
    if kind != other or a.keys() != b.keys():
        raise ValueError("Adapter types or projections differ")
    sums = {k: [0.0, 0.0, 0.0] for k in BANDS}
    for key in a:
        x, y = fp64(a[key]), fp64(b[key])
        aa, bb, ab = inner(kind, x, x), inner(kind, y, y), inner(kind, x, y)
        for band in bands(key):
            s = sums[band]
            s[0] += aa
            s[1] += bb
            s[2] += ab
    result = {}
    for band, (aa, bb, ab) in sums.items():
        result[band] = dict(
            cosine=ab / math.sqrt(aa * bb) if aa > 0 and bb > 0 else None,
            rel_l2=math.sqrt(max(0.0, aa + bb - 2 * ab) / aa) if aa > 0 else None,
        )
    return dict(adapter=kind, bands=result)


def projection_family(prefix):
    name = prefix.rsplit(".", 1)[-1]
    if name in ("q", "k", "v", "qkv"):
        return "qkv"
    if name in ("ffn_up_gate", "ffn_gate"):
        return "ffn_up"
    return name if name in FAMILIES else "other"


def layer_energies(path):
    state = load_file(path)
    layouts = [*SUFFIXES.items(), ("lora", (".lora_down.weight", ".lora_up.weight"))]
    energies = {}
    for kind, suffixes in layouts:
        for prefix, pair in factors(kind, state, suffixes).items():
            if prefix in energies:
                raise ValueError(f"Multiple updates for projection {prefix}")
            x = fp64(pair)
            energy = inner(kind, x, x)
            if not math.isfinite(energy):
                raise ValueError(f"Non-finite update for projection {prefix}")
            energies[prefix] = max(energy, 0.0)
    if not energies:
        raise ValueError("No adapter projections found")
    return energies


def checkpoint_spectrum(path):
    energies = layer_energies(path)
    total = math.fsum(energies.values())
    families = {name: [] for name in FAMILIES}
    blocks = {}
    for prefix, energy in energies.items():
        families[projection_family(prefix)].append(energy)
        if match := BLOCK.search(prefix):
            index = int(match[1])
            blocks[index] = blocks.get(index, 0.0) + energy

    # Depth shares exclude unindexed heads. Missing indices retain their positions.
    depth = max(blocks, default=-1) + 1
    indexed = math.fsum(blocks.values())
    stages = dict.fromkeys(STAGES, 0.0)
    for index, energy in blocks.items():
        stages[STAGES[3 * index // depth]] += energy

    def stats(energy, denominator):
        return dict(frobenius=math.sqrt(energy), energy_share=energy / denominator if denominator else 0.0)

    top = sorted(energies, key=lambda key: (-energies[key], key))[:5]
    return dict(
        path=str(path),
        total_frobenius=math.sqrt(total),
        by_family={
            name: dict(layer_count=len(values), **stats(math.fsum(values), total))
            for name, values in families.items()
        },
        by_stage={name: stats(value, indexed) for name, value in stages.items()},
        per_block=[dict(block=i, **stats(blocks[i], indexed)) for i in sorted(blocks)],
        top_layers=[dict(layer=key, frobenius=math.sqrt(energies[key])) for key in top],
    )


def spectrum(paths):
    checkpoints = [checkpoint_spectrum(path) for path in paths]
    report = dict(schema="moss.ckpt_spectrum.v1", checkpoints=checkpoints)
    if len(checkpoints) > 1:
        first = checkpoints[0]
        base = first["total_frobenius"]
        report["comparison"] = [
            dict(
                path=row["path"],
                frobenius_ratio_vs_first=row["total_frobenius"] / base if base else None,
                family_share_delta_vs_first={
                    name: row["by_family"][name]["energy_share"] - first["by_family"][name]["energy_share"]
                    for name in FAMILIES
                },
            )
            for row in checkpoints[1:]
        ]
    return report


def print_spectrum(report):
    for i, row in enumerate(report["checkpoints"]):
        print(f"{row['path']}  total Frobenius: {row['total_frobenius']:.6g}")
        comparison = report["comparison"][i - 1] if i else None
        if comparison:
            ratio = comparison["frobenius_ratio_vs_first"]
            print("  vs first:", f"{ratio:.4g}x" if ratio is not None else "n/a (zero baseline)")
        print("  family     layers    Frobenius    share" + ("   vs first" if comparison else ""))
        for name, group in row["by_family"].items():
            delta = f"  {100 * comparison['family_share_delta_vs_first'][name]:+7.2f} pp" if comparison else ""
            print(f"  {name:10} {group['layer_count']:6} {group['frobenius']:12.6g}"
                  f" {group['energy_share']:8.2%}{delta}")
        print("  stage (blocks only)  Frobenius    share")
        for name, group in row["by_stage"].items():
            print(f"  {name:17} {group['frobenius']:12.6g} {group['energy_share']:8.2%}")
        blocks = row["per_block"]
        if blocks:
            print("  block: Frobenius (share)")
            for start in range(0, len(blocks), 4):
                print("  " + "  ".join(
                    f"{b['block']:2}: {b['frobenius']:.4g} ({b['energy_share']:.1%})"
                    for b in blocks[start:start + 4]
                ))
        print("  top layers:")
        for layer in row["top_layers"]:
            print(f"  {layer['frobenius']:12.6g}  {layer['layer']}")


def swa(paths, out, weights=None, dtype=torch.bfloat16):
    kind, source, first = read(paths[0])
    weights = [1.0] * len(paths) if weights is None else weights
    if len(weights) != len(paths) or not math.isfinite(sum(weights)) or min(weights) < 0 or sum(weights) <= 0:
        raise ValueError("Expected one nonnegative weight per file and a positive sum")
    identity = ("moss_recipe_sha256", "moss_trajectory_sha256")
    if not all(source.get(k) for k in identity):
        raise ValueError("SWA requires recipe and trajectory identities")
    fields = (*identity, "moss_adapter", "moss_backbone", "moss_factor", "moss_rank", "moss_alpha", "moss_skipped")
    meta = {k: source[k] for k in fields if k in source}
    parents = []
    by_step = {}
    for path in paths:
        with safe_open(path, framework="pt") as f:
            parent = f.metadata() or {}
            if any(parent.get(k) != source.get(k) for k in fields):
                raise ValueError("SWA requires checkpoints from the same trajectory")
            if set(f.keys()) != first.keys() or any(
                f.get_slice(k).get_shape() != list(v.shape) for k, v in first.items()
            ):
                raise ValueError("SWA requires matching adapter keys and shapes")
            step = parent.get("moss_step")
            valid = parent.get("moss_valid_updates")
            if valid is not None and (step is None or not 0 <= int(valid) <= int(step)):
                raise ValueError("SWA requires consistent trajectory update counts")
            if "moss_skipped" in parent:
                skipped = int(parent["moss_skipped"])
                if (step is None or not 0 <= skipped <= int(step)
                        or valid != str(int(step) - skipped)):
                    raise ValueError("SWA requires consistent trajectory update counts")
            digest = file_sha256(path)
            if step is not None and by_step.setdefault(step, digest) != digest:
                raise ValueError("SWA found conflicting checkpoints at the same trajectory step")
            parents.append(dict(step=step, sha256=digest))
    steps = [p["step"] for p in parents]
    meta.update(moss_engine_version=__version__, moss_adapter=kind, moss_swa="factor",
                moss_swa_weights=json.dumps(weights), moss_swa_parents=json.dumps(parents))
    meta["moss_swa_steps"] = json.dumps(steps)
    if steps[-1] is not None:
        meta["moss_step"] = steps[-1]
        if "moss_skipped" in meta:
            meta["moss_valid_updates"] = str(int(steps[-1]) - int(meta["moss_skipped"]))
    if kind == "lokr":
        return swa_lokr_checkpoints(paths, out, weights, dtype, metadata=meta)
    acc = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in first.items()}
    for path, w in zip(paths, weights):
        for k, v in load_file(path).items():
            if k.endswith(".alpha"):
                if not torch.equal(first[k], v):
                    raise ValueError("LoRA alpha differs")
                acc[k] = v.float()
            else:
                acc[k].add_(v.float(), alpha=w / sum(weights))
    state = {k: v if k.endswith(".alpha") else v.to(dtype) for k, v in acc.items()}
    norm = norms(kind, state)["blocks"]
    meta["moss_eff_dw_blocks"] = str(norm)
    save_file(state, out, metadata=meta)
    return {"EFF_dW_blocks": norm}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd, n in (("inspect", 1), ("diff", 2), ("spectrum", "+"), ("swa", "+")):
        parser = sub.add_parser(cmd)
        parser.add_argument("paths", nargs=n)
        parser.add_argument("--json", action="store_true")
        if cmd == "swa":
            parser.add_argument("-o", required=True)
            parser.add_argument("--weights", type=lambda s: list(map(float, s.split(","))))
            parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    args = p.parse_args(argv)
    if args.cmd == "spectrum":
        report = spectrum(args.paths)
        if not args.json:
            return print_spectrum(report)
    elif args.cmd == "swa":
        report = swa(args.paths, args.o, args.weights, torch.float32 if args.dtype == "fp32" else torch.bfloat16)
    else:
        report = (diff if args.cmd == "diff" else inspect)(*args.paths)
    print(json.dumps(report, indent=None if args.json else 2, allow_nan=False))


if __name__ == "__main__":
    main()
