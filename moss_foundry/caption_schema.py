"""Style-disentangling 3-view caption schema and linter for MOSS-Image-Base LoRA training.

Enforces a content-complete, rendering-blind caption contract:
- Full (70%): 64-88 raw Qwen3.5 tokens (or 45-85 English words without a tokenizer) covering
  spatial layout, camera framing, posture/gaze/contact, objects, local colors, and visible
  physical light direction.
- Core (20%): 15-25 raw tokens summarizing subject, principal action, and setting.
- Anchor (10%): minimal 2-4 token per-image subject class (e.g. `one woman`, `one man`,
  `two women`, `two people`, `no people`).
- Hard bans: medium/style/linework vocabulary and vague age descriptors that leak rendering
  assumptions into content prompts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

STYLE_AND_MEDIUM_BANS = (
    "anime",
    "illustration",
    "illustrated",
    "cel-shaded",
    "cel shaded",
    "flat color",
    "flat-color",
    "flat colour",
    "lineart",
    "line art",
    "linework",
    "inked",
    "ink line",
    "ink lines",
    "gouache",
    "watercolor",
    "watercolour",
    "pastel",
    "matte",
    "posterized",
    "color-blocked",
    "color blocked",
    "halftone",
    "screen tone",
    "screentone",
    "sketch",
    "digital art",
    "2d",
    "2.5d",
    "graphic novel",
    "manga",
    "painting",
    "painted",
    "brushstroke",
    "brushstrokes",
    "brushwork",
    "concentric iris",
    "porcelain",
    "glossy",
    "glistening",
    "softly shaded",
    "stylized",
    "stylised",
)

AGE_DESCRIPTOR_BANS = (
    "young",
    "teen",
    "teenage",
    "teenager",
    "adult",
    "mature",
    "youthful",
    "childlike",
    "girlhood",
    "middle-aged",
    "elderly",
    "underage",
)

ALLOWED_ANCHORS = (
    "one woman",
    "one man",
    "two women",
    "two men",
    "two people",
    "three people",
    "a group",
    "one person",
    "no people",
    "a creature",
)

_SPATIAL_CUES = re.compile(
    r"\b(left|right|center|centre|foreground|background|midground|behind|beside|above|below|across|edge|corner|distance|overhead|profile|close-up|medium|full-body|knees-up|waist-up|bust|top-down|low-angle|high-angle|wide)\b",
    re.IGNORECASE,
)


def _find_banned_terms(text: str, terms: tuple[str, ...]) -> list[str]:
    hits = []
    for term in terms:
        pat = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
        if re.search(pat, text, flags=re.IGNORECASE):
            hits.append(term)
    return hits


@dataclass(frozen=True)
class CaptionAudit:
    ok: bool
    view: str
    word_count: int
    token_count: int | None
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


def lint_style_caption(
    text: str,
    view: str,
    *,
    tokenizer=None,
) -> CaptionAudit:
    """Validate a single Full/Core/Anchor caption against the style-disentanglement contract."""
    clean = " ".join(text.strip().split())
    words = clean.split() if clean else []
    n_words = len(words)
    n_toks = len(tokenizer.encode(clean, add_special_tokens=False)) if tokenizer is not None else None
    errors: list[str] = []
    warnings: list[str] = []

    if not clean:
        errors.append("empty caption")
        return CaptionAudit(False, view, 0, n_toks, tuple(errors), tuple(warnings))

    for hit in _find_banned_terms(clean, STYLE_AND_MEDIUM_BANS):
        errors.append(f"banned_style_word:{hit}")
    for hit in _find_banned_terms(clean, AGE_DESCRIPTOR_BANS):
        errors.append(f"banned_age_word:{hit}")

    if view == "full":
        if n_toks is not None:
            if not (60 <= n_toks <= 96):
                errors.append(f"full_token_budget_out_of_range:{n_toks} (target 64-88, hard 60-96)")
        else:
            if not (45 <= n_words <= 85):
                errors.append(f"full_word_budget_out_of_range:{n_words} (target 50-75)")
        if not _SPATIAL_CUES.search(clean):
            warnings.append("full_missing_spatial_or_framing_cue")
    elif view == "core":
        if n_toks is not None:
            if not (12 <= n_toks <= 30):
                errors.append(f"core_token_budget_out_of_range:{n_toks} (target 15-25)")
        else:
            if not (10 <= n_words <= 28):
                errors.append(f"core_word_budget_out_of_range:{n_words} (target 12-22)")
    elif view == "anchor":
        if n_toks is not None and not (1 <= n_toks <= 4):
            errors.append(f"anchor_token_budget_out_of_range:{n_toks} (target 2, max 4)")
        if not (1 <= n_words <= 4):
            errors.append(f"anchor_word_budget_out_of_range:{n_words} (target 2, max 4)")
        if clean.lower() not in ALLOWED_ANCHORS:
            warnings.append(f"non_canonical_anchor:{clean}")
    else:
        errors.append(f"unknown_view:{view}")

    return CaptionAudit(not errors, view, n_words, n_toks, tuple(errors), tuple(warnings))


def build_vlm_caption_prompt() -> str:
    """Return a standardized content-complete, rendering-blind 3-view prompt for VLM captioning."""
    return (
        "Return strict JSON with keys `full`, `core`, `anchor` describing ONLY the visible scene facts of this image.\n"
        "- `full` (55-72 English words / 64-88 Qwen tokens): Exhaustively state (1) subject count, frame occupancy, "
        "left/right/foreground/background placement, (2) camera elevation, viewing direction, and exact crop framing, "
        "(3) body posture, head/gaze direction, and hand-object contact, (4) hair/wardrobe layers, objects, structures, "
        "and local object colors, (5) visible physical light direction, illuminated surfaces, and any non-neutral colored "
        "ambient cast falling on skin or clothing (e.g. cool blue shadow across face; stay silent on neutral skin).\n"
        "- `core` (14-22 English words): One natural sentence with subject, principal action, and defining setting.\n"
        "- `anchor` (2 words): Truthful minimal subject class ONLY (`one woman`, `one man`, `two women`, `two people`, "
        "`one person`, `a group`, or `no people`).\n"
        "HARD BANS (never include in any field): zero medium/style/technique words (anime, illustration, cel, ink, "
        "lineart, flat, matte, gouache, painting, stylized, brushstroke, halftone, porcelain, glossy, 2D), zero palette-"
        "harmony commentary, zero age descriptors (young, teen, adult, mature), and zero invented backstory or "
        "unseen time/season."
    )
