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

Run the CPU unit test suite (requires Pillow for image fixtures):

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

### Unified training and resume

For multi-view training, put short captions in `$VIEWS/core/<stem>.txt` and anchors in `$VIEWS/anchor/<stem>.txt` or `anchor/_shared.txt`. Install the cache extra above. Omit the view flags for single captions.

```sh
moss-data lint "$IMAGES" --views_src "$VIEWS" --json
moss-cache --model_dir "$MODEL" --src "$IMAGES" --cache "$CACHE" --views_src "$VIEWS"
moss-run --preset style_lokr_r4 --dit "$MODEL/transformer" --cache "$CACHE" --out "$OUT" \
  --views_dir "$CACHE" --view_schedule full70_core20_anchor10 --save_state_every 50 --resume auto
moss-ckpt inspect "$OUT/moss_lokr_u0400.safetensors" --json
moss-ckpt diff "$OUT/moss_lokr_u0200.safetensors" "$OUT/moss_lokr_u0400.safetensors"
moss-ckpt spectrum "$OUT/moss_lokr_u0200.safetensors" "$OUT/moss_lokr_u0400.safetensors" --json
moss-ckpt swa "$OUT/moss_lokr_u0200.safetensors" "$OUT/moss_lokr_u0400.safetensors" -o style.safetensors
```

- `moss-cache` checks tokenizer, text encoder and VAE file contents before reusing entries. Use `--force` to rebuild all entries. Training reads only active buckets from `dataset_manifest.json`. Text encoding defaults to resident on SM 8+ with ≥24 GiB, paged otherwise. Paged Qwen runs one caption at a time per layer, saving each token window before loading the next.
- Use a flat `--config recipe.toml` (keys match long options without `--`) or a preset: `style_lokr_r4`, `lora_r32_fast`, `low_vram_8gb`. Hardware settings override the recipe; explicit flags win. `--hw auto` selects `resident`, `swap24`, `swap16`, `low12` or `low8`. See `run_manifest.json` for resolved values.
- With `--sigma_mode shift5`, use `--sigma_sampling stratified10` to visit each uniform decile once in random order per ten microbatches, before shifting. The default is `uniform`. Snapshots preserve the position within a cycle.
- `--attn_backend auto` follows the hardware profile. Pin `flash` or `cudnn` for a comparison that fails if the kernel is unavailable, or use `sdpa` for PyTorch dispatch. Check `backend_provenance` in `run_manifest.json` for the selected backend, weight layout and any fallback.
- Repeat the command to resume from `state_latest.pt`. Exact resume requires matching model, ordered cache, view and replay fingerprints. Snapshots without fingerprints cannot be verified. After cosine decay begins, changing `--steps` requires `--resume PATH --fork_schedule` and a different `--out`.
- `--sample_manifest_out order.json` records one row per update, including every microbatch; use `--sample_manifest_in order.json` to replay. Legacy `state.pt` uses `moss-train`.
- Each checkpoint in `run_manifest.json` records its recipe hash and cumulative `skipped` and `valid_updates` counts. Compare matching projections with `diff` (relative L2 uses the first file as reference). SWA requires matching recipe and trajectory hashes and records parent file hashes. It averages factors, aligning LoKr gauges first, rather than dense updates.
- `spectrum` computes effective ΔW Frobenius norms from LoRA and LoKr factors without forming dense updates. Family shares use the entire checkpoint’s squared norm. Block and stage shares use indexed layers only, splitting depth into thirds up to the highest block index. Pass multiple files to compare norms and family shares against the first; omit `--json` for a table.

### Estimate training memory offline

`moss-run --plan-vram SM:GIB:OS` prints JSON and exits without probing CUDA or reading weights or caches. Use the target GPU's compute capability without the dot, its memory in GiB and either `windows` or `linux`. You can pass the same preset, TOML file and overrides as for training.

```sh
moss-run --plan-vram 89:8:windows --hw low8 --base_quant fp8
moss-run --plan-vram 120:12:windows --hw low12 --base_quant mxfp8
moss-run --plan-vram 89:24:linux --preset lora_r32_fast
moss-run --plan-vram 121:128:linux --gb10_fast fast5_lean --base_quant fp8
```

Without a target, the command uses an example for the selected profile (SM 120 on Windows, 16 GiB for `auto`; SM 121 with 128 GiB on Linux for `resident`). The plan assumes the target has the required kernels. Training checks the actual device and warns before loading weights if the estimate exceeds its budget.

The first example estimates **4.62 GiB allocated, 5.30 GiB local**. `low8` keeps two of 42 blocks on the GPU. Each swap transfers 108 MiB of FP8 or MXFP8 codes instead of 216 MiB of BF16 weights. MXFP8 scales stay on the GPU. Both low-memory profiles use selective O+LSE checkpointing and keep the sample cache on the host. Explicit `--hw low12` and quantized 12 GiB runs keep four blocks; automatic BF16 keeps three for checkpoint compatibility.

Estimates use batch-one 768²/1024² runs. WDDM adds about 0.68 GiB and budgets 14.2 GiB per 16 GiB. Linux uses the allocation estimate, plus host weights on unified memory. Sequence lengths, cache size, kernel fallback and other processes can change the available margin.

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
- Frozen projections default to BF16. Experimental `--base_quant fp8` requires CUDA E4M3 scaled matrix multiplication and `--gb10_fast off` or `fast5_lean`. `--base_quant mxfp8` requires Blackwell, Triton, E8M0 scales and `--gb10_fast off`. Rounding changes the training trajectory.
- On GB10, `fast5_lean` replays the first 18 FFNs with FP8 and none with BF16. Use `--recompute_ffn_blocks 42` to replay all of them and save more memory.

## License

Apache License 2.0. See [LICENSE](LICENSE).
