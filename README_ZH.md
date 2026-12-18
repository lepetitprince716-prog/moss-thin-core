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
./check                     # 运行 CPU 单元测试（图片测试需 Pillow）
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

### 统一训练与断点恢复

安装上面的缓存扩展。多视图训练时，短标注放在 `$VIEWS/core/<stem>.txt`，锚点放在 `$VIEWS/anchor/<stem>.txt` 或 `anchor/_shared.txt`。单视图可省略视图参数。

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

- `moss-cache` 根据分词器、文本编码器和 VAE 的文件内容判断能否复用缓存，`--force` 强制重建。训练只读 `dataset_manifest.json` 中的有效分桶。SM 8 以上且显存至少 24 GiB 时，文本编码器默认常驻，否则逐层换入。分页模式下，Qwen 每层逐条处理标注，每个 token 窗口完成后即写盘。
- 可用平铺的 `--config recipe.toml`（键名去掉长选项的 `--`），或选用 `style_lokr_r4`、`lora_r32_fast`、`low_vram_8gb`。硬件配置覆盖配方，显式命令行参数优先。`--hw auto` 自动选择 `resident`、`swap24`、`swap16`、`low12` 或 `low8`。最终配置见 `run_manifest.json`。
- `--sigma_mode shift5` 默认用 `uniform` 采样。加上 `--sigma_sampling stratified10` 后，每十个微批次随机遍历均匀分布的十个等分区间，在各区间内采样后再做 shift5 变换。断点会保存周期内的采样位置。
- `--attn_backend auto` 按硬件配置选择注意力后端。对比性能时可指定 `flash` 或 `cudnn`，内核不可用时直接报错；选 `sdpa` 则由 PyTorch 分派。`run_manifest.json` 的 `backend_provenance` 记录实际后端、权重布局及是否发生回退。
- 重复原命令即可从 `state_latest.pt` 恢复。精确续训会比对模型、有序缓存、视图和回放清单的指纹，缺少指纹的快照无法验证。余弦衰减开始后，如要改变 `--steps`，请用 `--resume PATH --fork_schedule` 并指定不同的 `--out`。
- `--sample_manifest_out order.json` 按更新步记录所有微批，另一次训练用 `--sample_manifest_in order.json` 回放。旧版 `state.pt` 仍用 `moss-train` 恢复。
- `run_manifest.json` 为每个检查点记录配方哈希、累计跳过次数 `skipped` 和有效更新次数 `valid_updates`。`diff` 比较对应投影，以首个文件为相对 L2 的基准。SWA 要求配方和轨迹哈希一致，并记录各输入文件的哈希。它对因子求平均，LoKr 先对齐尺度和符号，不等价于对稠密更新矩阵求平均。
- `spectrum` 直接从 LoRA 和 LoKr 因子计算有效 ΔW 的 Frobenius 范数，不构造稠密更新矩阵。投影族的能量占比以整个文件的范数平方为分母；各块和阶段的占比只统计带层号的投影，从第 0 块到最大块号按深度三等分。传入多个文件时，以首个文件为基准比较范数和投影族占比；省略 `--json` 即可查看表格。

### 离线估算训练显存

`moss-run --plan-vram SM:GIB:OS` 输出 JSON 后退出，不探测 CUDA，也不读取权重和缓存。依次填入目标显卡的算力版本（去掉小数点）、显存容量（GiB）和系统（`windows` 或 `linux`）。可以沿用训练时的预设、TOML 配方和命令行参数。

```sh
moss-run --plan-vram 89:8:windows --hw low8 --base_quant fp8
moss-run --plan-vram 120:12:windows --hw low12 --base_quant mxfp8
moss-run --plan-vram 89:24:linux --preset lora_r32_fast
moss-run --plan-vram 121:128:linux --gb10_fast fast5_lean --base_quant fp8
```

省略目标时，命令按所选档位给出示例。默认用 Windows SM 120，`auto` 按 16 GiB 算，`resident` 则用 Linux SM 121 128 GiB。离线估算假定目标环境具备所需内核。训练时会检查实际设备，预计超出预算时，在加载权重前给出警告。

第一条命令预计分配 **4.62 GiB**，WDDM 本地占用约 **5.30 GiB**。`low8` 只让 42 个块中的两个驻留显卡。每次换入一个块，BF16 传输 216 MiB，FP8 和 MXFP8 都只传 108 MiB。MXFP8 的缩放因子常驻显卡。两个低显存档都启用选择性 O+LSE 重计算，样本缓存在主存。显式指定 `--hw low12` 或在 12 GiB 自动档启用量化时，驻留四个块。BF16 自动档保留三个块，兼容已有断点。

估算依据是批量为 1 的 768²/1024² 训练。WDDM 额外计入约 0.68 GiB 开销，按每 16 GiB 可用 14.2 GiB 估算。Linux 按分配量计算，统一内存还要计入主存中的权重。序列长度、缓存大小、内核回退和其他进程都会影响实际余量。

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
- 冻结投影默认用 BF16。实验选项 `--base_quant fp8` 要求 CUDA 支持 E4M3 缩放矩阵乘法，并设置 `--gb10_fast off` 或 `fast5_lean`。`--base_quant mxfp8` 要求 Blackwell、Triton 和 E8M0 缩放支持，且需设置 `--gb10_fast off`。量化舍入会改变训练轨迹。
- GB10 的 `fast5_lean` 在 FP8 下默认重算前 18 个块的 FFN，BF16 下默认不重算。要进一步节省显存，可用 `--recompute_ffn_blocks 42` 重算全部 FFN。

## 开源协议

Apache License 2.0，详见 [LICENSE](LICENSE)。
