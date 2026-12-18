"""Audit a flat captioned dataset before caching."""

import argparse
import json
from collections import Counter
from pathlib import Path

from moss_foundry.caption_schema import lint_style_caption
from .cache import captions, images_in, target_size


def lint(src, views=None):
    from PIL import Image, ImageOps

    errors, warnings = [], []
    sizes = {}
    buckets = Counter()
    for image in images_in(src):
        try:
            with Image.open(image) as im:
                size = ImageOps.exif_transpose(im).size
            for w, h in set(target_size(*size, r) for r in (768, 1024)):
                buckets[f"{w}x{h}"] += 1
        except (OSError, ValueError) as exc:
            errors.append(f"{image.name}: {exc}")
            size = None
        if image.stem in sizes:
            errors.append(f"duplicate stem: {image.stem}")
        sizes[image.stem] = size
        for view, path in captions(image, views):
            if not path.is_file():
                errors.append(f"{image.stem}/{view}: missing caption")
                continue
            audit = lint_style_caption(path.read_text(encoding="utf-8"), view)
            for dest, issues in ((errors, audit.errors), (warnings, audit.warnings)):
                dest.extend(f"{image.stem}/{view}: {msg}" for msg in issues)
    if not sizes:
        errors.append("no images")
    return dict(errors=errors, warnings=warnings, dimensions=sizes, buckets=buckets)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["lint"])
    p.add_argument("src", type=Path)
    p.add_argument("--views_src", type=Path)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    result = lint(args.src, args.views_src)
    print(json.dumps(result, indent=None if args.json else 2))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
