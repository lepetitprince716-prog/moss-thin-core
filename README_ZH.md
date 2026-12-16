# moss-thin-core

[English README](README.md)

面向 **MOSS-Image-Base**（5B 单流 Rectified-Flow DiT）的独立轻量化 PyTorch 训练引擎，同时支持标准 **LoRA** 与全秩 **LoKr**，训练权重可直接由 ComfyUI `LoraLoaderModelOnly` 原生加载。

- **零训练期 TE/VAE 显存占用**：离线分页缓存 Qwen3.5-9B 文本特征（逐层换入换出）与 FP32 FLUX.2 VAE 多尺度潜空间。
- **16 GB 消费卡零溢出快训**：异步 `H2D-only` 块交换（`HostMasters`）+ `torch.compile` 激活预算（Windows 16 GB 显卡真零 WDDM 共享内存溢出），并提供 **选择性 O+LSE SDPA 重计算**（`--selective_olse`），可将峰值显存腰斩至 **~5.5 GiB**。
- **Blackwell GB10（SM 12.1）融合 CUDA + Triton 后端**：自包含多宽高比零重编译内核（`--gb10_fast fast2|fast3|fast4`），`r=32` 真 FP32 LoRA 逐位无损提速达 **3.25×**，全秩 `LoKr (factor=8)` 实测提速 **2.06×**。
- **全秩 LoKr 与平衡多视图（`moss_foundry`）**：零物化 Kronecker 前反向、按图相位错峰的多视图调度（`Full 70% / Core 20% / Anchor 10%`）、规范对齐 FP32 因子 EMA / SWA 与 ComfyUI LyCORIS 原生导出。

---

## 硬件实测基准

以下均在 `batch_size=1`、冻结层 BF16、可训练适配器 FP32、`shift=5.0`、`768²`/`1024²` 多尺度数据集上实测。

### NVIDIA DGX Spark（GB10 SM 12.1，121.7 GiB 统一内存，全驻留）

| 配置 | 基线 | 优化后（`moss_core.gb10`） | 提速 | 峰值显存 | 数值一致性 |
|---|---|---|---:|---:|---|
| `r=32` 真 FP32 LoRA，固定 `1024²` | `6.444 s/步`（eager） | **`1.977 s/步`** | **3.25×** | `70.0 → 36.6 GiB` | `74.3M` 梯度 0 bitdiff |
| `r=32` 真 FP32 LoRA，固定 `768²` | `3.129 s/步`（eager） | **`1.031 s/步`** | **3.03×** | `47.0 → 27.7 GiB` | 0 bitdiff |
| `r=32` 真 FP32 LoRA，161 种多宽高比（`1400` 步） | `102.93m` eager / `47.42m` compile | **`34.69m`**（`fast2`） | **2.97× / 1.37×** | `29.62 GiB` | 0 bitdiff，首步后 0 重编译 |
| 全秩 `LoKr f=8`，161 种多宽高比（`1400` 步） | `47.72m` compile（`50.54 GiB`） | **`41.65m`**（`fast3`）/ **`36.72m`**（`fast4`） | **1.15× / 1.30×** | `40.25 GiB` | `fast3` 0 bitdiff；`fast4` `20u W cos=0.9988` |
| 全秩 `LoKr f=8`，同批 70 步稳态对照（11–70 步） | `3.340 s/步`（标准路径） | **`1.625 s/步`**（`fast4`） | **2.06×** | — | 平均 `|Δloss| = 6.0e-4` |

### 16 GB 消费级显卡（Windows WDDM / PCIe 异步块交换）

| 显卡与模式 | 配置（`1400` 步，`768²`/`1024²`） | 单步耗时 | 总耗时 | 峰值显存 | 说明 |
|---|---|---:|---:|---:|---|
| **RTX 5080 16 GB** · `r=32` FP32 LoRA | `blocks_to_swap=32 --compile --activation_budget 0.25 --attn_backend cudnn --gpu_cache` | `1.28 s/步` | **`29.95m`** | `12.37 GiB` 本地（`82 MiB` nonlocal） | 真零 WDDM 溢出 |
| **RTX 5080 16 GB** · `LoKr f=8`（推荐默认） | `blocks_to_swap=38 --compile --activation_budget 0.25 --attn_backend cudnn --gpu_cache` | `1.297 s/步` | **`30.26m`** | `10.85 GiB`（`11,109 MiB`） | H2D 传输延迟完全隐藏 |
| **RTX 5080 16 GB** · `LoKr f=8`（低显存档） | `blocks_to_swap=38 --compile --selective_olse --attn_backend cudnn --gpu_cache` | `1.388 s/步` | **`32.38m`** | **`5.41 GiB`（`5,538 MiB`）** | **显存直降 `5.44 GiB`**（仅慢 `6.5%`） |
| **RTX 4060 Ti 16 GB** · `LoKr f=8` | 600 步实跑（0 跳步） | `3.617 s/步` | **`38.6m`**（600 步） | `< 14 GiB` | 稳态零跳步 |

> **Windows 16 GB 显存边界提示**：在约 `14.2 GiB` WDDM 预算下，将 `--activation_budget` 提高到 `0.40` 会触发共享内存溢出（实测跌至 `58.7 s/步`，慢 `45×`）。请保持 `--activation_budget 0.25` 或使用 `--selective_olse`。

---

## 安装与自检

需要 Python 3.11+、PyTorch 2.8+（GPU 训练需 CUDA 版）与 `safetensors`。

```sh
pip install -e .
pip install -e ".[cache]"   # 可选：离线 Qwen3.5-9B + FLUX.2 VAE 缓存
pip install -e ".[gb10]"    # 可选：Blackwell GB10 融合内核（需安装 CUDA nvcc）
./check                     # 运行 CPU 单元测试
```

---

## 快速上手

### 1. 离线缓存数据集

将图片与同名 UTF-8 `.txt` 标注放在 `$IMAGES` 下，`$MODEL` 指向包含 `tokenizer/`、`text_encoder/`、`vae/`、`transformer/` 的目录：

```sh
python3 -m moss_core.cache \
  --model_dir "$MODEL" --src "$IMAGES" --cache "$CACHE" \
  --resolutions 768,1024 --latent_dtype fp32
```

### 2. 训练标准 LoRA（`moss_core.train`）

**16 GB 消费卡（RTX 5080 / 4060 Ti）：**

```sh
python3 -m moss_core.train \
  --model "$MODEL/transformer" --cache "$CACHE" --out_dir "$OUT" \
  --steps 1400 --save_every 200 --rank 32 --alpha 32 --qkv_mode fused \
  --stream bf16 --adapter_dtype fp32 --attn_backend cudnn \
  --optimizer adamw --lr 1e-4 --eps 1e-6 --weight_decay 0.01 --grad_accum 1 \
  --sigma_mode shift5 --blocks_to_swap 32 --compile --activation_budget 0.25 --gpu_cache
```

如需将显存压至约 `5.5 GiB`，将 `--activation_budget 0.25` 替换为 `--selective_olse --activation_budget 1.0`。

**DGX Spark / GB10（全驻留无损 `r=32 fast2`）：**

```sh
python3 -m moss_core.train \
  --model "$MODEL/transformer" --cache "$CACHE" --out_dir "$OUT" \
  --steps 1400 --save_every 200 --rank 32 --alpha 32 --qkv_mode fused \
  --stream bf16 --adapter_dtype fp32 --blocks_to_swap 0 --gb10_fast2 --gpu_cache \
  --optimizer adamw --lr 1e-4 --eps 1e-6 --weight_decay 0.01 --sigma_mode shift5
```

### 3. 训练全秩 LoKr + 多视图（`moss_foundry.train`）

**16 GB 消费卡（默认 ~11.1 GiB；加 `--selective_olse` 降至 ~5.5 GiB）：**

```sh
python3 -m moss_foundry.train \
  --dit "$MODEL/transformer" --cache "$CACHE" --out "$OUT" --name my_style \
  --adapter lokr --factor 8 --w1_gain 0.5 \
  --steps 1400 --save_every 200 --lr 3.8e-5 --weight_decay 0.0 --sigma_mode shift5 \
  --blocks_to_swap 38 --compile --activation_budget 0.25 --attn_backend cudnn --gpu_cache
```

**DGX Spark / GB10（全驻留 `fast4` 融合 LoKr，或 `--gb10_fast fast3` 逐位无损模式）：**

```sh
python3 -m moss_foundry.train \
  --dit "$MODEL/transformer" --cache "$CACHE" --out "$OUT" --name my_style \
  --adapter lokr --factor 8 --w1_gain 0.5 \
  --steps 1400 --save_every 200 --lr 3.8e-5 --weight_decay 0.0 --sigma_mode shift5 \
  --blocks_to_swap 0 --gb10_fast fast4 --gpu_cache
```

如需预编译 GB10 CUDA 微内核到 `~/.cache/moss-thin-core/gb10/<arch>/`：

```sh
python3 -m moss_core.gb10.build --arch sm_121
```

---

## 适用边界与说明

- `moss_core.gb10` 融合后端针对 `batch_size=1` 的冻结 BF16 MOSS-Image-Base（42 层、`dim=3072`、`ffn_dim=8192`、24 头）构建，并在 NVIDIA GB10（`sm_121`）上完成实测验证；其他显卡请使用通用的 `--compile` / `--selective_olse` 路径。
- 训练期未提供 E4M3 FP8 底座投影量化：多步梯度校验表明粗糙 FP8 舍入会显著拉偏训练轨迹，而保持底座 BF16 与适配器 FP32 仅增加极小开销即可稳定复现完整轨迹。

## 开源协议

Apache License 2.0，详见 [LICENSE](LICENSE)。
