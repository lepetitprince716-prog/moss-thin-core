"""Deterministic 100%-coverage per-stem multi-view caption loader (Full / Core / Anchor)
with stratified per-stem phase offsets to prevent synchronized late-training view droughts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

VALID_SCHEDULES = ("none", "full70_core20_anchor10", "full80_core20")
VALID_PHASE_MODES = ("synchronized", "balanced")
ACTIVE_VIEWS = "active_views.json"


def stem_from_text_path(path: Path) -> str:
    name = path.name
    for suf in (".moss_te.safetensors", ".moss_text.safetensors", ".safetensors"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return path.stem


def schedule_period(schedule: str) -> int:
    if schedule == "full70_core20_anchor10":
        return 10
    if schedule == "full80_core20":
        return 5
    return 1


def compute_stem_phase_offsets(
    stems: set[str] | list[str],
    schedule: str,
    mode: str = "balanced",
    aspect_by_stem: dict[str, float] | None = None,
) -> dict[str, int]:
    """Assign deterministic phase offsets in [0, period-1].

    In `balanced` mode, stems are sorted by (aspect_bucket, stem) when aspect ratios are
    available and assigned round-robin offsets `i % period`, guaranteeing every sliding window
    of updates preserves marginal Full/Core/Anchor proportions instead of synchronizing across
    all artworks simultaneously.
    """
    if mode not in VALID_PHASE_MODES:
        raise ValueError(f"Unknown view_phase_mode: {mode}")
    period = schedule_period(schedule)
    ordered = sorted(stems)
    if mode == "synchronized" or period <= 1:
        return {s: 0 for s in ordered}
    if aspect_by_stem:
        def _bucket(s: str) -> tuple[int, str]:
            ar = float(aspect_by_stem.get(s, 1.0))
            b = 0 if ar < 0.85 else (1 if ar < 1.35 else 2)
            return (b, s)
        ordered = sorted(ordered, key=_bucket)
    return {s: idx % period for idx, s in enumerate(ordered)}


def select_view(hit_idx: int, schedule: str, phase_offset: int = 0) -> str:
    if schedule == "none":
        return "full"
    if schedule == "full70_core20_anchor10":
        k = (hit_idx + phase_offset) % 10
        if k in (4, 9):
            return "core"
        if k == 7:
            return "anchor"
        return "full"
    if schedule == "full80_core20":
        return "core" if ((hit_idx + phase_offset) % 5) == 4 else "full"
    raise ValueError(f"Unknown view_schedule: {schedule}")


def view_files(views_dir: Path, stems: set[str], schedule: str):
    """Yield active view bindings in deterministic order, including shared captions."""
    if schedule == "none":
        return
    if schedule not in VALID_SCHEDULES:
        raise ValueError(f"Unknown view_schedule: {schedule}")
    manifest = views_dir / ACTIVE_VIEWS
    active = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
    for view in (("core", "anchor") if "anchor" in schedule else ("core",)):
        if active is not None and view not in active:
            raise FileNotFoundError(f"Missing {view} view in {manifest}")
        folder = views_dir / view
        shared = folder / "_shared.moss_te.safetensors"
        for stem in sorted(stems):
            path = folder / f"{stem}.moss_te.safetensors"
            if not path.exists():
                if not shared.exists():
                    raise FileNotFoundError(f"Missing {view} view tensor for stem={stem}: {path}")
                path = shared
            yield (stem, view), path


def load_extra_views(
    views_dir: Path,
    stems: set[str],
    schedule: str,
) -> tuple[dict[tuple[str, str], torch.Tensor], int, int]:
    """Load CPU BF16 embeddings for core/anchor views and return (cache, min_len, max_len)."""
    from safetensors import safe_open

    cache: dict[tuple[str, str], torch.Tensor] = {}
    min_len, max_len = 10**9, 0
    loaded = {}
    for (stem, vk), path in view_files(views_dir, stems, schedule):
        if path not in loaded:
            with safe_open(path, framework="pt", device="cpu") as f:
                t = f.get_tensor("embeds")
            if t.ndim != 2 or t.shape[1] != 4096:
                raise ValueError(f"Unexpected embed shape for {stem}/{vk}: {tuple(t.shape)}")
            loaded[path] = t
            min_len = min(min_len, int(t.shape[0]))
            max_len = max(max_len, int(t.shape[0]))
        cache[(stem, vk)] = loaded[path]
    return cache, min_len, max_len
