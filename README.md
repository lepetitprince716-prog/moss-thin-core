# moss-thin-core

[中文文档](README_ZH.md)

Standalone PyTorch trainer for **MOSS-Image-Base** (5B single-stream rectified-flow DiT), supporting standard **LoRA** and full-rank **LoKr** adapters with native ComfyUI `.safetensors` export.

- **Zero training-time TE/VAE footprint**: caches Qwen3.5-9B text embeddings (paged one layer at a time) and FP32 FLUX.2 VAE multi-scale latents offline.
- **16 GB consumer GPU fast path**: asynchronous H2D-only block swapping (`HostMasters`), `torch.compile` activation budgeting (`0` WDDM shared-memory spill on 16 GB Windows GPUs), and **selective O+LSE SDPA checkpointing** (`--selective_olse`) that cuts peak VRAM in half to **~5.5 GiB**.
- **Blackwell GB10 (SM 12.1) fused CUDA + Triton backend**: self-contained, zero-recompile multi-aspect kernels (`--gb10_fast fast2|fast3|fast4`) delivering up to **3.25×** bit-exact speedup on `r=32` FP32 LoRA and **2.06×** speedup on full-rank `LoKr (factor=8)`.
- **Style & multi-view training (`moss_foundry`)**: zero-materialization Kronecker `LoKr`, stratified balanced multi-view caption scheduling (`Full 70% / Core 20% / Anchor 10%`), gauge-aligned FP32 factor EMA / SWA, and ComfyUI LyCORIS export.

---

## Verified Hardware Benchmarks

All runs use batch size 1, BF16 frozen transformer projections, FP32 trainable adapters, rectified-flow `shift=5.0`, and mixed `768²` / `1024²` multi-aspect datasets.

### NVIDIA DGX Spark (GB10 SM 12.1, 121.7 GiB UMA, Resident)

| Configuration | Baseline | Optimized (`moss_core.gb10`) | Speedup | Peak VRAM | Parity |
|---|---|---|---:|---:|---|
| `r=32` FP32 LoRA, fixed `1024²` | `6.444 s/step` (eager) | **`1.977 s/step`** | **3.25×** | `70.0 → 36.6 GiB` | 0 bitdiff (`74.3M` grads) |
| `r=32` FP32 LoRA, fixed `768²` | `3.129 s/step` (eager) | **`1.031 s/step`** | **3.03×** | `47.0 → 27.7 GiB` | 0 bitdiff |
| `r=32` FP32 LoRA, 161 multi-aspect lengths (`1400` steps) | `102.93m` eager / `47.42m` compile | **`34.69m`** (`fast2`) | **2.97× / 1.37×** | `29.62 GiB` | 0 bitdiff, 0 post-step-1 JIT |
| Full-rank `LoKr f=8`, 161 multi-aspect lengths (`1400` steps) | `47.72m` compile (`50.54 GiB`) | **`41.65m`** (`fast3`) / **`36.72m`** (`fast4`) | **1.15× / 1.30×** | `40.25 GiB` | `fast3`: 0 bitdiff; `fast4`: `20u W cos=0.9988` |
| Full-rank `LoKr f=8`, matched 70-step steady-state (steps 11–70) | `3.340 s/step` (standard) | **`1.625 s/step`** (`fast4`) | **2.06×** | — | mean `|Δloss| = 6.0e-4` |

### 16 GB Consumer GPUs (Windows WDDM / PCIe Block Swapping)

| GPU & Mode | Config (`1400` steps, `768²`/`1024²`) | Step Time | Wall Time | Peak VRAM | Notes |
|---|---|---:|---:|---:|---|
| **RTX 5080 16 GB** · `r=32` FP32 LoRA | `blocks_to_swap=32 --compile --activation_budget 0.25 --attn_backend cudnn --gpu_cache` | `1.28 s/step` | **`29.95m`** | `12.37 GiB` local (`82 MiB` nonlocal) | Zero WDDM spill |
| **RTX 5080 16 GB** · `LoKr f=8` (default) | `blocks_to_swap=38 --compile --activation_budget 0.25 --attn_backend cudnn --gpu_cache` | `1.297 s/step` | **`30.26m`** | `10.85 GiB` (`11,109 MiB`) | H2D latency 100% hidden |
| **RTX 5080 16 GB** · `LoKr f=8` (low-VRAM) | `blocks_to_swap=38 --compile --selective_olse --attn_backend cudnn --gpu_cache` | `1.388 s/step` | **`32.38m`** | **`5.41 GiB` (`5,538 MiB`)** | **`-5.44 GiB` VRAM** (`-6.5%` speed) |
| **RTX 4060 Ti 16 GB** · `LoKr f=8` | 600-step real run (0 skips) | `3.617 s/step` | **`38.6m`** (600 steps) | `< 14 GiB` | Steady consumer fallback |

> **WDDM memory note (16 GB Windows GPUs)**: raising `--activation_budget` from `0.25` to `0.40` on a 16 GB WDDM budget (`~14.2 GiB` usable) triggers shared-memory spilling (`58.7 s/step`, `45×` slowdown). Keep `--activation_budget 0.25` or switch to `--selective_olse`.

---

## Installation

Requires Python 3.11+, PyTorch 2.8+ (CUDA build for GPU training), and `safetensors`.

```sh
pip install -e .

# Optional: offline Qwen3.5-9B + FLUX.2 VAE dataset caching
pip install -e ".[cache]"

# Optional: Blackwell GB10 fused Triton + CUDA kernels (requires CUDA toolkit nvcc)
pip install -e ".[gb10]"
```

Run the CPU unit test suite:

```sh
./check
```

---

## Quick Start

### 1. Offline Dataset Caching

Pair every image in `$IMAGES` with a UTF-8 `.txt` caption (for example `sample.png` and `sample.txt`). `$MODEL` should contain `tokenizer/`, `text_encoder/`, `vae/`, and `transformer/`.

```sh
python3 -m moss_core.cache \
  --model_dir "$MODEL" \
  --src "$IMAGES" \
  --cache "$CACHE" \
  --resolutions 768,1024 \
  --latent_dtype fp32
```

### 2. Train Standard LoRA (`moss_core.train`)

**16 GB GPU (RTX 5080 / 4060 Ti, zero-spill fast path):**

```sh
python3 -m moss_core.train \
  --model "$MODEL/transformer" --cache "$CACHE" --out_dir "$OUT" \
  --steps 1400 --save_every 200 --rank 32 --alpha 32 --qkv_mode fused \
  --stream bf16 --adapter_dtype fp32 --attn_backend cudnn \
  --optimizer adamw --lr 1e-4 --eps 1e-6 --weight_decay 0.01 --grad_accum 1 \
  --sigma_mode shift5 --blocks_to_swap 32 --compile --activation_budget 0.25 --gpu_cache
```

For lower VRAM (`~5.5 GiB` peak), replace `--activation_budget 0.25` with `--selective_olse --activation_budget 1.0`.

**DGX Spark / GB10 (resident bit-exact `r=32` fast2):**

```sh
python3 -m moss_core.train \
  --model "$MODEL/transformer" --cache "$CACHE" --out_dir "$OUT" \
  --steps 1400 --save_every 200 --rank 32 --alpha 32 --qkv_mode fused \
  --stream bf16 --adapter_dtype fp32 --blocks_to_swap 0 --gb10_fast2 --gpu_cache \
  --optimizer adamw --lr 1e-4 --eps 1e-6 --weight_decay 0.01 --sigma_mode shift5
```

### 3. Train Full-Rank LoKr + Multi-View (`moss_foundry.train`)

**16 GB GPU (default ~11.1 GiB, or add `--selective_olse` for ~5.5 GiB):**

```sh
python3 -m moss_foundry.train \
  --dit "$MODEL/transformer" --cache "$CACHE" --out "$OUT" --name my_style \
  --adapter lokr --factor 8 --w1_gain 0.5 \
  --steps 1400 --save_every 200 --lr 3.8e-5 --weight_decay 0.0 --sigma_mode shift5 \
  --blocks_to_swap 38 --compile --activation_budget 0.25 --attn_backend cudnn --gpu_cache
```

**DGX Spark / GB10 (resident `fast4` fused LoKr, or `--gb10_fast fast3` for bit-exact parity):**

```sh
python3 -m moss_foundry.train \
  --dit "$MODEL/transformer" --cache "$CACHE" --out "$OUT" --name my_style \
  --adapter lokr --factor 8 --w1_gain 0.5 \
  --steps 1400 --save_every 200 --lr 3.8e-5 --weight_decay 0.0 --sigma_mode shift5 \
  --blocks_to_swap 0 --gb10_fast fast4 --gpu_cache
```

Add `--views_dir "$VIEWS" --view_schedule full70_core20_anchor10 --view_phase_mode balanced` when using pre-encoded `core/` and `anchor/` caption caches.

### 4. Pre-building GB10 CUDA Micro-Kernels (Optional)

The three small CUDA libraries (`kernels.cu`, `rev_norm.cu`, `foundry.cu`) compile lazily via `nvcc` on first use into `~/.cache/moss-thin-core/gb10/<arch>/` (override with `MOSS_GB10_CACHE_DIR` or `MOSS_GB10_ARCH`). To pre-build ahead of time:

```sh
python3 -m moss_core.gb10.build --arch sm_121
```

---

## Outputs & ComfyUI Compatibility

- `moss_core.train` writes `step-XXXXXX.safetensors` (504 split projection tensors, BF16 default or `--save_dtype fp32`), `progress.jsonl`, `summary.json`, and resumable `state.pt`.
- `moss_foundry.train` writes native ComfyUI LyCORIS `.safetensors` (`.lokr_w1` / `.lokr_w2`, 252 block projections) and `progress.jsonl` with per-checkpoint effective update norms (`EFF_dW`).
- Load outputs directly with standard ComfyUI `LoraLoaderModelOnly`.

## Scope & Known Limitations

- The `moss_core.gb10` CUDA/Triton backend targets batch size 1 on frozen BF16 MOSS-Image-Base (42 layers, `dim=3072`, `ffn_dim=8192`, 24 heads) and has been benchmarked on NVIDIA GB10 (`sm_121`). Other GPUs should use the portable `--compile` / `--selective_olse` path.
- E4M3 FP8 projection quantization during training is intentionally omitted because rounding error significantly diverges gradients over multi-step runs; keeping frozen projections in BF16 and trainable adapters in FP32 preserves exact trajectories at minimal overhead.

## License

Apache License 2.0. See [LICENSE](LICENSE).
