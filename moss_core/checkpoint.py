"""Atomic snapshots at optimizer boundaries."""

import hashlib
import json
import os
from functools import cache
from pathlib import Path

import torch

from moss_foundry.views import stem_from_text_path, view_files
from . import __version__
from .model import transformer_files
from .recipe import hardware, json_sha256, recipe_sha256

OPERATIONAL = {
    "resume",
    "fork_schedule",
    "out",
    "out_dir",
    "name",
    "sample_manifest_out",
    "save_every",
    "save_state_every",
    "save_dtype",
    "gpu_cache",
    "keep_state_history",
}
SCHEMA = "moss.train_state.v1"


def file_sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def training_inputs(model_path, samples, config, *, empty_prompt=None):
    """Fingerprint ordered bindings and contents once per training invocation."""
    digest = cache(file_sha256)
    files, mapping = transformer_files(model_path)
    model = [(p.name, digest(p)) for p in files]
    dataset = [(str(p), digest(p)) for s in samples for p in (s.latent, s.text)]
    if empty_prompt:
        dataset.extend((str(p), digest(p)) for p in sorted({s.text.with_name(empty_prompt) for s in samples}))
    return dict(model=json_sha256((vars(config), mapping, model)), dataset=json_sha256(dataset))


def input_identities(args, samples, config):
    inputs = training_inputs(args.dit, samples, config)
    if args.view_schedule != "none" and not args.views_dir:
        raise ValueError("--views_dir is required when --view_schedule != none")
    digest = cache(file_sha256)
    stems = {stem_from_text_path(s.text) for s in samples}
    views = [(key, path.name, digest(path))
             for key, path in view_files(Path(args.views_dir), stems, args.view_schedule)]
    return dict(**inputs, views=json_sha256(views),
                replay=digest(args.sample_manifest_in) if args.sample_manifest_in else None)


def verify_inputs(state, inputs):
    if state.get("input_sha256") != inputs:
        if not state.get("input_sha256") or not inputs:
            raise ValueError("Cannot verify resume: missing input identities")
        changed = [k for k in inputs if inputs[k] != state["input_sha256"].get(k)]
        raise ValueError(f"Resume input differs: {', '.join(changed)}")


def recipe_digest(args):
    """Hash training choices, including the horizon only when it shapes the learning rate."""
    config = {k: v for k, v in vars(args).items() if k not in OPERATIONAL}
    if config.get("lr_schedule") == "constant":
        config.pop("steps", None)
    return recipe_sha256(config)


def run_identity(args, inputs, attention, state):
    recipe = recipe_digest(args)
    parent = state.get("forked_from") if state else None
    if getattr(args, "fork_schedule", False):
        parent = dict(trajectory_sha256=state["trajectory_sha256"], step=state["step"])
    # Independent executions of the same recipe can diverge. Only an in-place
    # continuation of the latest snapshot belongs to the same SWA trajectory.
    out = Path(args.out).resolve()
    if (state and state["recipe_sha256"] == recipe and Path(state["config"]["out"]).resolve() == out
            and (args.resume == "auto" or Path(args.resume).resolve() == out / "state_latest.pt")):
        trajectory = state["trajectory_sha256"]
    else:
        counts = update_counts(state["step"], state["skipped"]) if state else update_counts(0, 0)
        trajectory = json_sha256((recipe, inputs, attention, parent, counts, os.urandom(16).hex()))
    return dict(recipe_sha256=recipe, input_sha256=inputs, trajectory_sha256=trajectory, forked_from=parent)


def record_skip(identity, step, skipped):
    """Start a new segment at each missed update, not at each checkpoint."""
    identity["trajectory_sha256"] = json_sha256((identity["trajectory_sha256"], update_counts(step, skipped)))


def update_counts(step, skipped):
    return dict(step=step, skipped=skipped, valid_updates=step - skipped)


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def manifest(args, samples, checkpoints, status, backend_provenance, identity, step, skipped):
    atomic_json(
        Path(args.out) / "run_manifest.json",
        dict(
            schema="moss.run_manifest.v1",
            engine_version=__version__,
            recipe=vars(args),
            **identity,
            **update_counts(step, skipped),
            hardware=hardware() if args.device == "cuda" else {"device": "cpu"},
            backend_provenance=backend_provenance,
            dataset=dict(cache=args.cache, samples=len(samples)),
            checkpoints=checkpoints,
            status=status,
        ),
    )


def metadata(args, step, norm, *, skipped=0, trajectory_sha256=None):
    spec = dict(factor=args.factor) if args.adapter == "lokr" else dict(rank=args.rank, alpha=args.alpha)
    values = dict(
        engine_version=__version__,
        backbone="MOSS-Image-Base",
        adapter=args.adapter,
        **update_counts(step, skipped),
        eff_dw_blocks=norm,
        recipe_sha256=recipe_digest(args),
        **spec,
    )
    if trajectory_sha256:
        values["trajectory_sha256"] = trajectory_sha256
    return {"moss_" + k: str(v) for k, v in values.items()}


def resume_checkpoints(state, source, out, steps, *, fork=False):
    """In a new run directory only verified copies of the parent's checkpoints belong."""
    source, out = Path(source).resolve(), Path(out).resolve()
    standalone = set()
    if source != out:
        if state["step"] >= steps:
            raise ValueError("Resuming in a new directory requires at least one new step")
        markers = ("progress.jsonl", "run_manifest.json", "summary.json", "state_latest.pt", "state.pt")
        if any((out / name).exists() for name in markers) or any(out.glob("state_history_*.pt")):
            raise ValueError("Cannot overwrite an existing run")
        standalone = {p.name for p in out.glob("*.safetensors")}

    def present(name):
        path = out / name
        if path.name != name or not path.is_file():
            return False
        original = source / name
        return source == out or (original.is_file() and file_sha256(path) == file_sha256(original))

    inherited = []
    for row in () if fork else state.get("checkpoints", ()):
        if not present(row["file"]):
            continue
        standalone.discard(row["file"])
        if "ema" in row:
            # A sidecar of a verified copy isn't standalone, but must itself match to be advertised.
            standalone.discard(row["ema"])
            if not present(row["ema"]):
                row = {k: v for k, v in row.items() if k != "ema"}
        inherited.append(row)
    if standalone:
        raise ValueError(f"Cannot overwrite an existing run: {min(standalone)}")
    return inherited


def load_state(args, inputs=None):
    if not args.resume:
        return None
    path = Path(args.resume)
    if args.resume == "auto":
        path = Path(args.out) / "state_latest.pt"
        if not path.exists():
            return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("schema") != SCHEMA:
        raise ValueError("Unsupported training state. Resume legacy state.pt with moss-train, or start a new run.")
    old, new = state["config"], vars(args)
    # Snapshots predating the optional kernels used these settings implicitly.
    old = {"fused_lokr": False, "sdpa_backend": "flash"} | old
    # Earlier OLSE snapshots stored the requested budget, not the effective one.
    if old.get("compile") and old.get("selective_olse") and "activation_budget" in old:
        old["activation_budget"] = 1.0
    for key in sorted((old.keys() | new.keys()) - OPERATIONAL - {"steps"}):
        if key not in old or key not in new or old[key] != new[key]:
            raise ValueError(f"Resume option differs: {key}")
    if state["step"] > args.steps:
        raise ValueError("Resume step exceeds target")
    verify_inputs(state, inputs)
    changed_horizon = args.lr_schedule == "tail_cosine" and old["steps"] != args.steps
    fork = getattr(args, "fork_schedule", False)
    if fork:
        out = Path(args.out).resolve()
        if not changed_horizon or out in (Path(old["out"]).resolve(), path.resolve().parent):
            raise ValueError("--fork_schedule requires a new cosine horizon and a different --out")
    elif changed_horizon and state["step"] > args.tail_decay_start:
        raise ValueError("Cosine decay already started; use --fork_schedule with a new --out to change steps")
    if args.out:
        state["checkpoints"] = resume_checkpoints(state, old["out"], args.out, args.steps, fork=fork)
    return state


@torch.no_grad()
def restore(state, params, optimizer, sigma, noise, ema=None):
    for name, p in params.items():
        p.copy_(state["params"][name])
    optimizer.load_state_dict(state["optimizer"])
    legacy = "schema" not in state
    if isinstance(sigma, torch.Generator):
        sigma.set_state(state["sigma" if legacy else "sigma_rng"])
    else:
        sigma.load_state_dict(state["sigma_rng"])
    noise.set_state(state["noise" if legacy else "noise_rng"])
    if ema is not None:
        ema.load_state_dict(state["ema"])


def save_state(path, params, optimizer, sigma, noise, *, args=None, ema=None, **state):
    history = 0
    if args is None:
        state.update(args=state.pop("legacy_args"), sigma=sigma.get_state(), noise=noise.get_state())
    else:
        history = args.keep_state_history
        state.update(
            schema=SCHEMA,
            config=vars(args),
            sigma_rng=sigma.get_state() if isinstance(sigma, torch.Generator) else sigma.state_dict(),
            noise_rng=noise.get_state(),
            ema=ema.state_dict() if ema else None,
            stream_kind="seeded",
        )
        if args.sample_manifest_in:
            state.update(
                stream_kind="manifest",
                manifest_path=args.sample_manifest_in,
                manifest_index=state["step"] * args.grad_accum,
            )
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        dict(state, params={k: p.detach().cpu() for k, p in params.items()}, optimizer=optimizer.state_dict()), tmp
    )
    if history and path.exists():
        slots = [path.with_name(f"state_history_{i}.pt") for i in range(history)]
        slot = min(slots, key=lambda p: p.stat().st_mtime_ns if p.exists() else -1)
        # Keep the last complete snapshot accessible until the new one is committed.
        link = slot.with_suffix(".tmp")
        if not link.exists():
            os.link(path, link)
        os.replace(link, slot)
    os.replace(tmp, path)
