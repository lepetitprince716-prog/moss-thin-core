"""Offline Qwen3.5 and FLUX.2 cache for flat folders of captioned images."""

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from moss_foundry.views import ACTIVE_VIEWS
from .checkpoint import atomic_json, file_sha256
from .recipe import hardware, json_sha256

TE = ".moss_te.safetensors"
LATENT = ".moss_latent.safetensors"
EMPTY = "empty_prompt.safetensors"
PAGED_WINDOW_TOKENS = 16384


@dataclass(frozen=True)
class Sample:
    latent: Path
    text: Path
    n_img: int
    n_text: int

    def load(self, drop=False):
        path = self.text.with_name(EMPTY) if drop else self.text
        with safe_open(path, framework="pt") as f:
            embeds = f.get_tensor("embeds")
        return load_file(self.latent)["latent"], embeds


def samples_from_cache(cache):
    samples = []
    for folder in str(cache).split(","):
        root = Path(folder.strip())
        manifest = root / "dataset_manifest.json"
        if manifest.exists():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            if data["schema"] != "moss.dataset_manifest.v1":
                raise ValueError("Unsupported cache manifest")
            files = [(root / r["latent_file"], root / r["text_file"]) for r in data["samples"]]
        else:
            files = []
            for path in sorted(root.glob("*" + LATENT)):
                stem = re.sub(r"_\d+x\d+$", "", path.name.removesuffix(LATENT))
                files.append((path, root / (stem + TE)))
        if not files:
            raise ValueError(f"No cached latents in {root}")
        for path, text in files:
            with safe_open(path, framework="pt") as f, safe_open(text, framework="pt") as t:
                _, h, w = f.get_slice("latent").get_shape()
                length, _ = t.get_slice("embeds").get_shape()
                digest = (f.metadata() or {}).get("caption_sha256")
                if digest and digest != (t.metadata() or {}).get("caption_sha256"):
                    raise ValueError(f"Caption mismatch for {path.name}")
            samples.append(Sample(path, text, h * w, length))
    return samples


def target_size(w, h, resolution):
    if min(w, h, resolution) < 16:
        raise ValueError("A latent cell needs at least 16 pixels per side")
    scale = min(1.0, resolution / math.sqrt(w * h))
    max_cells = resolution**2 // 256
    return tuple(16 * min(max_cells, max(1, int(side * scale / 16))) for side in (w, h))


def pack_latents(z, mean, var, eps):
    b, c, h, w = z.shape
    patches = z.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
    packed = patches.reshape(b, 4 * c, h // 2, w // 2)
    return (packed - mean.view(1, -1, 1, 1)) / (var + eps).sqrt().view(1, -1, 1, 1)


def _move_text_prefix(encoder, device):
    for name, child in encoder.named_children():
        if name != "layers":
            child.to(device)


def _restore_layer(layer, host):
    for p, weight in zip(layer.parameters(), host, strict=True):
        p.data = weight


def page_text_layers(encoder, device):
    """Keep the embedding, rotary and final norm resident; page one decoder layer."""

    def enter(layer, inputs):
        layer.host = [p.detach() for p in layer.parameters()]
        layer.to(device)

    def leave(layer, inputs, output):
        _restore_layer(layer, layer.host)
        del layer.host

    _move_text_prefix(encoder, device)
    for layer in encoder.layers:
        layer.register_forward_pre_hook(enter)
        layer.register_forward_hook(leave)


def _text_ids(tokenizer, caption, limit):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": caption}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    if not prompt.rstrip().endswith("<think>"):
        raise ValueError("Expected an open <think> in the MOSS tokenizer template")
    return tokenizer(prompt, return_tensors="pt", truncation=True, max_length=limit).input_ids[0]


def encode_text(tokenizer, encoder, caption, limit, device):
    ids = _text_ids(tokenizer, caption, limit)
    states = encoder(input_ids=ids.unsqueeze(0).to(device), use_cache=False).last_hidden_state
    return states[0].to("cpu", torch.bfloat16).contiguous()


def _encode_layer_major(encoder, sequences, device):
    """Run Qwen's own batch-one prefix, then replay decoder calls one layer at a time."""
    _move_text_prefix(encoder, device)
    layers, norm = encoder.layers, encoder.norm
    calls = [[] for _ in layers]

    def record(inputs, hidden_states, *args, **kwargs):
        inputs.append((args, kwargs))
        return hidden_states

    # Preserve layer type attributes used for mask selection. Shallow copies
    # share weights; only their forward is replaced, never the real decoder's.
    proxies = torch.nn.ModuleList(copy(layer) for layer in layers)
    for proxy, inputs in zip(proxies, calls, strict=True):
        proxy.forward = partial(record, inputs)
    try:
        encoder.layers, encoder.norm = proxies, torch.nn.Identity()
        states = [
            encoder(input_ids=ids.unsqueeze(0).to(device), use_cache=False).last_hidden_state
            for ids in sequences
        ]
    finally:
        encoder.layers, encoder.norm = layers, norm

    for layer, inputs in zip(layers, calls, strict=True):
        host = [p.detach() for p in layer.parameters()]
        try:
            layer.to(device)
            for i, (state, call) in enumerate(zip(states, inputs, strict=True)):
                args, kwargs = call
                states[i] = layer(state, *args, **kwargs)
        finally:
            _restore_layer(layer, host)
    return [norm(state)[0].to("cpu", torch.bfloat16).contiguous() for state in states]


def _token_windows(tokenizer, captions, limit):
    """Bound live decoder states without padding or splitting a caption."""
    window = {}
    tokens = 0
    for caption in captions:
        ids = _text_ids(tokenizer, caption, limit)
        if window and tokens + len(ids) > PAGED_WINDOW_TOKENS:
            yield window
            window = {}
            tokens = 0
        window[caption] = ids
        tokens += len(ids)
    if window:
        yield window


def _encode_ids(tokenizer, encoder, sequences, device):
    if not sequences:
        return []
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = tokenizer.eos_token_id
    # Right padding preserves positions 0..L-1 and the entire causal prefix.
    # Mask by length: EOS may also occur inside the chat template.
    ids = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=pad)
    lengths = [len(seq) for seq in sequences]
    mask = torch.arange(ids.size(1)) < torch.tensor(lengths)[:, None]
    states = encoder(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).last_hidden_state
    states = states.to("cpu", torch.bfloat16)
    return [row[:length].contiguous() for row, length in zip(states, lengths, strict=True)]


def encode_text_batch(tokenizer, encoder, captions, limit, device):
    """Return unpadded CPU embeddings in caption order."""
    return _encode_ids(tokenizer, encoder, [_text_ids(tokenizer, c, limit) for c in captions], device)


def _chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def images_in(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})


def captions(image, views):
    yield "full", image.with_suffix(".txt")
    if views:
        for view in ("core", "anchor"):
            folder = views / view
            if folder.is_dir():
                path = folder / (image.stem + ".txt")
                yield view, path if path.exists() else folder / "_shared.txt"


def fresh(path, keys):
    if not path.exists():
        return False
    with safe_open(path, framework="pt") as f:
        return keys.items() <= (f.metadata() or {}).items()


def component_revision(folder):
    """Hash local weights, configuration and tokenizer assets once per component."""
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No model files in {folder}")
    return json_sha256([(p.relative_to(folder).as_posix(), file_sha256(p)) for p in files])


def te_offload(mode):
    if mode != "auto":
        return mode
    hw = hardware()
    return "resident" if hw.get("device") == "cpu" or (hw.get("major", 0) >= 8 and hw["gib"] >= 24) else "paged"


def load_text(args, device):
    from transformers import AutoModel, Qwen2Tokenizer

    tok = Qwen2Tokenizer.from_pretrained(args.model_dir / "tokenizer", local_files_only=True)
    model = AutoModel.from_pretrained(args.model_dir / "text_encoder", dtype=torch.bfloat16, local_files_only=True)
    encoder = getattr(model, "language_model", model).eval().requires_grad_(False)
    if te_offload(args.te_offload) != "paged" or not hasattr(encoder, "layers"):
        encoder.to(device)
    return tok, encoder


def cache_text(args, images, device):
    tokenizer_revision = component_revision(args.model_dir / "tokenizer")
    encoder_revision = component_revision(args.model_dir / "text_encoder")
    jobs = {args.cache / EMPTY: ""} if args.cache_empty else {}
    views_out = getattr(args, "views_out", None) or args.cache
    active = set()
    for image in images:
        for view, src in captions(image, args.views_src):
            if view != "full":
                active.add(view)
            folder = args.cache if view == "full" else views_out / view
            folder.mkdir(parents=True, exist_ok=True)
            dest = folder / (src.stem + TE)
            jobs[dest] = src.read_text(encoding="utf-8").strip()
            # An older per-image view would otherwise shadow a new shared caption.
            local = folder / (image.stem + TE)
            if local != dest and local.exists():
                jobs[local] = jobs[dest]
    pending = defaultdict(list)
    for path, caption in jobs.items():
        keys = dict(
            caption_sha256=hashlib.sha256(caption.encode()).hexdigest(),
            tokenizer_sha256=tokenizer_revision,
            encoder_sha256=encoder_revision,
            max_text_tokens=str(args.max_text_tokens),
            prompt_tail="off",
            encoder="Qwen3.5-9B last_hidden_state, chat template add_generation_prompt+enable_thinking",
        )
        if not args.force and fresh(path, keys):
            continue
        # The token limit is common to all destinations in this run.
        pending[caption].append((path, keys))
    if pending:
        _encode_pending(args, pending, device)
    if args.views_src:
        views_out.mkdir(parents=True, exist_ok=True)
        atomic_json(views_out / ACTIVE_VIEWS, sorted(active))
    elif args.force:
        for root in {args.cache, views_out}:
            if any((root / name).exists() for name in (ACTIVE_VIEWS, "core", "anchor")):
                atomic_json(root / ACTIVE_VIEWS, [])


def _encode_pending(args, pending, device):
    tokenizer, encoder = load_text(args, device)
    paged = te_offload(args.te_offload) == "paged"
    size = args.te_batch_size or (8 if paged else 16)

    def save(caption, embeds):
        for path, keys in pending[caption]:
            save_file({"embeds": embeds}, path, metadata=dict(keys, caption=caption, n_text=str(len(embeds))))

    if paged and hasattr(encoder, "layers"):
        if len(pending) > 1 and all(hasattr(encoder, name) for name in ("embed_tokens", "rotary_emb", "norm")):
            for window in _token_windows(tokenizer, pending, args.max_text_tokens):
                outputs = _encode_layer_major(encoder, window.values(), device)
                for caption, embeds in zip(window, outputs, strict=True):
                    save(caption, embeds)
            return
        page_text_layers(encoder, device)
        size = 1

    if size == 1:
        for caption in pending:
            save(caption, encode_text(tokenizer, encoder, caption, args.max_text_tokens, device))
        return

    tokens = {c: _text_ids(tokenizer, c, args.max_text_tokens) for c in pending}
    for batch in _chunks(sorted(tokens, key=lambda c: len(tokens[c])), size):
        outputs = _encode_ids(tokenizer, encoder, [tokens[c] for c in batch], device)
        for caption, embeds in zip(batch, outputs, strict=True):
            save(caption, embeds)


def load_vae(args, device):
    from diffusers import AutoencoderKLFlux2

    vae = AutoencoderKLFlux2.from_pretrained(
        args.model_dir / "vae", local_files_only=True, torch_dtype=torch.float32, low_cpu_mem_usage=False
    )
    return vae.eval().to(device)


def _image_info(image):
    from PIL import ExifTags, Image

    data = image.read_bytes()
    with Image.open(BytesIO(data)) as src:
        # PNG's getexif override calls load() when no EXIF chunk is in the header.
        orientation = Image.Image.getexif(src).get(ExifTags.Base.Orientation)
        size = src.size[::-1] if orientation in (5, 6, 7, 8) else src.size
    return image, hashlib.sha256(data).hexdigest(), size


def _crop_pixels(image, size):
    from PIL import Image, ImageOps

    with Image.open(image) as src:
        rgba = ImageOps.exif_transpose(src).convert("RGBA")
    rgb = Image.new("RGB", rgba.size, "white")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    crop = ImageOps.fit(rgb, size, method=Image.Resampling.LANCZOS)
    return torch.frombuffer(bytearray(crop.tobytes()), dtype=torch.uint8).view(size[1], size[0], 3)


def _pixel_batches(pending, batch_size, pool):
    batches = ((size, batch) for size, jobs in pending.items() for batch in _chunks(jobs, batch_size))
    if pool is None:
        for size, batch in batches:
            yield batch, [_crop_pixels(image, size) for image, _, _ in batch]
        return

    # Submit just one batch ahead, including across small bucket boundaries.
    previous = None
    for size, batch in batches:
        crops = pool.map(partial(_crop_pixels, size=size), (image for image, _, _ in batch))
        if previous:
            yield previous
        previous = batch, crops
    if previous:
        yield previous


def _plan_latents(args, image_info):
    vae_revision = component_revision(args.model_dir / "vae")
    pending = defaultdict(list)
    rows = []
    buckets = Counter()
    resolutions = [int(r) for r in args.resolutions.split(",")]
    for image, digest, size in image_info:
        with safe_open(args.cache / (image.stem + TE), framework="pt") as f:
            meta = f.metadata()
        for w, h in dict.fromkeys(target_size(*size, r) for r in resolutions):
            path = args.cache / f"{image.stem}_{w}x{h}{LATENT}"
            info = dict(
                width=str(w),
                height=str(h),
                image_sha256=digest,
                vae_sha256=vae_revision,
                latent_dtype=args.latent_dtype,
                caption_sha256=meta["caption_sha256"],
            )
            rows.append(
                dict(
                    stem=image.stem,
                    latent_file=path.name,
                    text_file=image.stem + TE,
                    width=w,
                    height=h,
                    n_img=w * h // 256,
                    n_text=int(meta["n_text"]),
                    image_sha256=digest,
                    caption_sha256=meta["caption_sha256"],
                )
            )
            buckets[f"{w}x{h}"] += 1
            if not args.force and fresh(path, info):
                continue
            info.update(n_img=str(w * h // 256), n_text=meta["n_text"], vae_dtype="fp32")
            pending[w, h].append((image, path, info))
    return rows, buckets, pending


def cache_latents(args, images, device):
    dtype = torch.float32 if args.latent_dtype == "fp32" else torch.bfloat16
    workers = args.workers or min(4, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as pool:
        scan = pool.map if pool else map
        rows, buckets, pending = _plan_latents(args, scan(_image_info, images))
        if pending:
            vae = load_vae(args, device)
        for batch, crops in _pixel_batches(pending, args.vae_batch_size or 4, pool):
            pixels = torch.stack(list(crops)).permute(0, 3, 1, 2).to(device, torch.float32)
            z = vae.encode(pixels / 127.5 - 1).latent_dist.mode()
            latent = pack_latents(z, vae.bn.running_mean, vae.bn.running_var, vae.config.batch_norm_eps)
            for (_, path, info), row in zip(batch, latent.to("cpu", dtype).contiguous(), strict=True):
                save_file({"latent": row}, path, metadata=info)

    rows.sort(key=lambda row: row["latent_file"])
    atomic_json(
        args.cache / "dataset_manifest.json", dict(schema="moss.dataset_manifest.v1", samples=rows, buckets=buckets)
    )


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("src", "model_dir", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--resolutions", default="768,1024")
    parser.add_argument("--max_text_tokens", type=int, default=4096)
    parser.add_argument("--latent_dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--cache_empty", action="store_true", help="Encode the empty caption for dropout")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--views_src", type=Path)
    parser.add_argument("--views_out", type=Path)
    parser.add_argument("--te_offload", choices=("auto", "paged", "resident"), default="auto")
    parser.add_argument(
        "--te_batch_size", type=int, default=0, help="Resident text batch size (0: 16); paged Qwen always uses 1"
    )
    parser.add_argument("--vae_batch_size", type=int, default=0, help="VAE batch size per resolution (0: 4)")
    parser.add_argument("--workers", type=int, default=0, help="Image workers (0: up to 4 CPUs, 1: inline)")
    args = parser.parse_args(argv)
    if min(args.te_batch_size, args.vae_batch_size, args.workers) < 0:
        parser.error("Batch sizes and workers must be nonnegative")
    if args.max_text_tokens < 1:
        parser.error("max_text_tokens must be positive")
    images = images_in(args.src)
    if not images or len({p.stem for p in images}) != len(images):
        parser.error("Expected images with unique stems")
    args.cache.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_text(args, images, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    cache_latents(args, images, device)


if __name__ == "__main__":
    main()
