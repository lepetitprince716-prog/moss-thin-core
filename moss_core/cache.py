"""Offline Qwen3.5 and FLUX.2 cache for flat folders of captioned images."""
import argparse
import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

TE = ".moss_te.safetensors"
LATENT = ".moss_latent.safetensors"
EMPTY = "empty_prompt.safetensors"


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
        files = sorted(root.glob("*" + LATENT))
        if not files:
            raise ValueError(f"No cached latents in {root}")
        for path in files:
            stem = re.sub(r"_\d+x\d+$", "", path.name.removesuffix(LATENT))
            text = root / (stem + TE)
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
    max_cells = resolution ** 2 // 256
    return tuple(16 * min(max_cells, max(1, int(side * scale / 16))) for side in (w, h))


def pack_latents(z, mean, var, eps):
    b, c, h, w = z.shape
    patches = z.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
    packed = patches.reshape(b, 4 * c, h // 2, w // 2)
    return (packed - mean.view(1, -1, 1, 1)) / (var + eps).sqrt().view(1, -1, 1, 1)


def page_text_layers(encoder, device):
    """Keep the embedding, rotary and final norm resident; page one decoder layer."""
    def enter(layer, inputs):
        layer.host = [p.detach() for p in layer.parameters()]
        layer.to(device)

    def leave(layer, inputs, output):
        for p, host in zip(layer.parameters(), layer.host):
            p.data = host
        del layer.host

    for name, child in encoder.named_children():
        if name != "layers":
            child.to(device)
    for layer in encoder.layers:
        layer.register_forward_pre_hook(enter)
        layer.register_forward_hook(leave)


def encode_text(tokenizer, encoder, caption, limit, device):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": caption}], tokenize=False,
        add_generation_prompt=True, enable_thinking=True)
    if not prompt.rstrip().endswith("<think>"):
        raise ValueError("Expected an open <think> in the MOSS tokenizer template")
    ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=limit).input_ids
    states = encoder(input_ids=ids.to(device), use_cache=False).last_hidden_state
    return states[0].to("cpu", torch.bfloat16).contiguous()


def cache_text(args, images, device):
    from transformers import AutoModel, Qwen2Tokenizer
    tok = Qwen2Tokenizer.from_pretrained(args.model_dir / "tokenizer", local_files_only=True)
    model = AutoModel.from_pretrained(args.model_dir / "text_encoder", dtype=torch.bfloat16,
                                      local_files_only=True)
    encoder = getattr(model, "language_model", model).eval().requires_grad_(False)
    page_text_layers(encoder, device)
    if args.cache_empty:
        empty = encode_text(tok, encoder, "", args.max_text_tokens, device)
        save_file({"embeds": empty}, args.cache / EMPTY)
    for image in images:
        caption = image.with_suffix(".txt").read_text(encoding="utf-8").strip()
        embeds = encode_text(tok, encoder, caption, args.max_text_tokens, device)
        meta = {"caption": caption, "caption_sha256": hashlib.sha256(caption.encode()).hexdigest(),
                "n_text": str(len(embeds)), "max_text_tokens": str(args.max_text_tokens),
                "prompt_tail": "off", "encoder": "Qwen3.5-9B last_hidden_state, chat template add_generation_prompt+enable_thinking"}
        save_file({"embeds": embeds}, args.cache / (image.stem + TE), metadata=meta)


def cache_latents(args, images, device):
    from diffusers import AutoencoderKLFlux2
    from PIL import Image, ImageOps
    vae = AutoencoderKLFlux2.from_pretrained(args.model_dir / "vae", local_files_only=True,
                                              torch_dtype=torch.float32, low_cpu_mem_usage=False)
    vae.eval().to(device)
    dtype = torch.float32 if args.latent_dtype == "fp32" else torch.bfloat16
    resolutions = [int(r) for r in args.resolutions.split(",")]
    for image in images:
        with safe_open(args.cache / (image.stem + TE), framework="pt") as f:
            meta = f.metadata()
        with Image.open(image) as src:
            rgba = ImageOps.exif_transpose(src).convert("RGBA")
            rgb = Image.new("RGB", rgba.size, "white")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
        for w, h in dict.fromkeys(target_size(*rgb.size, r) for r in resolutions):
            crop = ImageOps.fit(rgb, (w, h), method=Image.Resampling.LANCZOS)
            pixels = torch.frombuffer(bytearray(crop.tobytes()), dtype=torch.uint8)
            pixels = pixels.view(1, h, w, 3).permute(0, 3, 1, 2).to(device, torch.float32)
            z = vae.encode(pixels / 127.5 - 1).latent_dist.mode()
            latent = pack_latents(z, vae.bn.running_mean, vae.bn.running_var, vae.config.batch_norm_eps)
            info = {"n_img": str(w * h // 256), "width": str(w), "height": str(h),
                    "caption_sha256": meta["caption_sha256"], "n_text": meta["n_text"],
                    "vae_dtype": "fp32"}
            path = args.cache / f"{image.stem}_{w}x{h}{LATENT}"
            save_file({"latent": latent[0].to("cpu", dtype).contiguous()}, path, metadata=info)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("src", "model_dir", "cache"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--resolutions", default="768,1024")
    parser.add_argument("--max_text_tokens", type=int, default=4096)
    parser.add_argument("--latent_dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--cache_empty", action="store_true", help="Encode the empty caption for dropout")
    args = parser.parse_args()
    images = sorted(p for p in args.src.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    if not images or len({p.stem for p in images}) != len(images):
        parser.error("Expected images with unique stems")
    args.cache.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_text(args, images, device)
    torch.cuda.empty_cache()
    cache_latents(args, images, device)


if __name__ == "__main__":
    main()
