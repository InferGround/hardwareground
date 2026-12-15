# HardwareGround（硬件厂商可执行算子契约与自动化认证套件）

[English README](README.md) | [**合作伙伴完整技术手册（中文）**](docs/handbook/README.md) | [**Partner Technical Handbook (EN)**](docs/handbook/en/README.md) | [30 分钟快速接入指南](docs/VENDOR_ONBOARDING.md) | [8×B200 标杆成绩单](reports/b200-dsv41f-v1.md)

`HardwareGround` 是 `InferGround` 生态面向**新硬件 / 国产 AI 芯片厂商**的**可执行算子契约与自动化认证套件（Executable Spec & CTS）**。统一的一套硬件中立**纯 C99 ABI**（`spec/dsv41f/v1/hg_abi.h`）现已覆盖四大前沿模型规格（LLM：`spec/dsv41f/v1`、`spec/glm53/v1`、`spec/hy4/v1`；视频生成 DiT/VAE：`spec/mxh3/v1`），并提供：

1. **语义参考后端（`backends/cpu-ref`）**：无黑魔法的纯 C++ FP32/BF16 参考实现，完整覆盖 Phase 0（`RT-01~05`）、Phase 1（`OP-A1~A5`、`OP-B1~B5`）与 Phase 2 扩展算子（`OP-C1~C9`，含视频 DiT/VAE 算子），任意 Linux CPU 环境秒级编译；
2. **B200 纯源码极限标杆（`backends/b200`）**：100% 从开源源码编译（`nvcc`/`g++`），内置自包含 MIT 源码快照（`backends/b200/vendor/`：`DeepGEMM`、`DeepJIT`、`FlashMLA`、`DeepSelect`）+ 纯 CUDA Group B / Group C（`OP-C1~C9`，含 SM100 Tensor Core WMMA FlashAttention 与 Ulysses SP8 NVLink P2P）与 `cudaIpc` EP8，**零 `libtorch`、零 `libpython`、零 `cuBLAS`/`cuBLASLt`、零 NCCL/NVSHMEM/cuDNN**；
3. **三道自动化验收门 + 串联防漂移对拍（`harness/hg-verify`）**：通过 `dlopen` 加载任意厂商交付的 `libhg_<vendor>.so`（厂商无需修改任何 Rust 代码），支持切换任意模型规格自动验证：
   - **Gate 1（正确性门）**：与 `cpu-ref` 对拍数值精度、负例错误码校验、`deterministic=1` 下多次 SHA-256 逐字节一致；
   - **Gate 2（系统合规门）**：热路径零显存分配（`== 0 B`）、异步发射延迟（`< 20 us`）、静态图捕获与 100 次重放一致性、8 进程并发 EP8、以及 `ldd` 依赖白名单门禁；
   - **Gate 3（实测 Roofline 门）**：以真机实测 `beta_peak`（`RT-04`）、`F_peak`（`OP-A1`）、`B_comm`（`RT-05`）为分母，计算真实 `shapes.toml` 矩阵下的 MBU 与 MFU 并产出 `.md`/`.json` 成绩单；
   - **端到端防漂移冒烟（`--anti-drift`）**：串联全部 10 组算子执行完整 `dsv41f` 单层前向 + 4 步自回归解码，与 `cpu-ref` 核对隐状态余弦相似度及逐 token ID 精确一致；
4. **厂商 30 分钟接入模板（`backends/template-vendor`）**：空白 C ABI 桩工程与详细接入文档（见 [docs/VENDOR_ONBOARDING.md](docs/VENDOR_ONBOARDING.md)）。

## 8×B200 纯源码真机实测成绩单（多模型矩阵）

实测于 `NVIDIA B200`（`sm_100a` ×8，Broker Job `20261215-074433-0944`）：

| 模型规格 | 目标架构 | Gate 1 | Gate 2 | 实测 `beta_peak` / `F_peak` (BF16 / FP8) | 完整成绩单 |
| -- | -- | -- | -- | -- | -- |
| **`dsv41f/v1`** | DeepSeek-V4.1-Flash（`H=5120, E=384/48, mHC=4, Engram, Draft, ViT`） | **36/36 PASS** | **17/17 PASS**（`3.17–14.82 us`） | `6779.6 GB/s` / `1637.8 / 3006.0 TFLOPS` | [b200-dsv41f-v1.md](reports/b200-dsv41f-v1.md) & [防漂移 (6/6)](reports/b200-anti-drift-v1.md) |
| **`glm53/v1`** | GLM-5.3（`H=6144, V=154880, E=256/32, top-8, I=2048, MLA`） | **19/19 PASS** | **13/13 PASS**（`3.30–14.85 us`） | `6740.5 GB/s` / `1637.8 / 3005.0 TFLOPS` | [b200-glm53-v1.md](reports/b200-glm53-v1.md) |
| **`hy4/v1`** | Hy4-FP8（`H=6144, V=120832, E=256/32, iHC=4, Gated MLA, ViT`） | **21/21 PASS** | **15/15 PASS**（`3.16–14.52 us`） | `6814.5 GB/s` / `1639.4 / 3003.0 TFLOPS` | [b200-hy4-v1.md](reports/b200-hy4-v1.md) |
| **`mxh3/v1`** | MiniMax-H3 视频 DiT + ViT3D VAE（`H=5376, 56×128, USP=8, OP-C4..C9`） | **23/23 PASS** | **11/11 PASS**（`3.36–12.49 us`，8 卡 Ulysses NVLink P2P） | `6821.9 GB/s` / `1635.7 / 2995.3 TFLOPS` | [b200-mxh3-v1.md](reports/b200-mxh3-v1.md)（Job `20261215-095845-1060`） |

- **代表算子 Roofline（`dsv41f/v1`、`glm53/v1`、`hy4/v1`）**：
  - `OP-A1` `prefill_m8192_qkv_fpeak`（`dsv41f`）：`1639.0 / 3001.3 TFLOPS`；`Hy4 prefill_m2048_dense_up`：`1668.1 / 3037.0 TFLOPS (100.0% MFU)`
  - `OP-A2` `moe_decode_t192_skew2x`（`dsv41f`，`bf16 / fp8 / mxfp4`）：`562.6 us (89.2% MBU)` / **`301.0 us (86.0% MBU, 5829.9 GB/s)`** / **`212.9 us (62.7% MBU, 4252.5 GB/s)`**
  - `OP-A2` `moe_prefill_t12288`（`dsv41f`）/ `moe_prefill_t8192`（`glm53`）：`BF16 931 / 1006 TFLOPS`、**`FP8 1456 / 1525 TFLOPS`**、**`MXFP4 1625 / 1752 TFLOPS`**
  - `OP-A3` `mla_prefill_packed2048`：**`262.1 us`**（`5120.3 GB/s`，**`75.5% MBU`**，`524.3 TFLOPS`）
  - `OP-A4` `indexer_sq32_kv16384`：**`58.8 us`**（`73.0 TFLOPS`，SM100 Tensor Core `Q@K^T` + `DeepSelect`）
  - `OP-B1` `rmsnorm_m8192_d5120_fp8`（`dsv41f`）/ `d6144`（`glm53`、`hy4`）：**`73.6 us (75.9% MBU)`** / **`83.0 us (5479 GB/s, 80.4–81.3% MBU)`**
  - `OP-B4` `mhc_m8192_d5120`（`dsv41f`）/ `ihc_m8192_d6144`（`hy4`）：**`188.0 us (92.1% MBU)`** / **`219.4 us (6424 GB/s, 94.3% MBU)`**
  - `OP-C1` `engram_t2048_hc4_d5120`：**`76.9 us`**（`3548 GB/s`，`52.3% MBU`，cos `1.000000`）
  - `OP-C2` `draft_conf_n1024_e2048_m64`：**`8.40 us`**（`516 GB/s`，cos `1.000000`）
  - `OP-C3` `vit_b2_p128_h16_d64_parity` / `vit_b4_p2048_h16_d64`：**`21.7 us`** / **`1059.1 us`**（cos `1.000000`，`0 B` workspace，CUDA Graph 100× 精确一致）
  - `mxh3/v1` 视频模型（`OP-A1 / OP-C4..C9`）：`dit_qkv / dit_fc1` FP8 **`3038.6 / 3053.9 TFLOPS (100.0% MFU)`**，`dit_adaln_m4_96768` **`91.7% MBU (6256 GB/s)`**，`OP-C4` AdaLN-Zero **`87.5 us (3615 GB/s)`**，`OP-C8` SwiGLU BF16/MXFP8 **`105.7 us (3841 GB/s)`** / **`122.5 us`**（`SWIZZLE_32_4_4` 逐字节一致），`OP-C9` Temporal GroupNorm+SiLU **`59.0 us (2415 GB/s)`**，`OP-C7` 8 进程 NVLink P2P Ulysses SP8 精确通过

## 30 分钟厂商接入步骤

1. 拷贝 `backends/template-vendor` 为 `backends/<your-chip>`（或放入自有私有仓）；
2. 实现 `hg_get_vtable()` 中的 `query_caps` 与 `RT-01~05`（Phase 0），编译产出 `libhg_<vendor>.so`；
3. 运行 `./target/release/hg-verify --backend ./libhg_<vendor>.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --gate all --ops rt01,rt02,rt03,rt04,rt05` 获取目标硬件的实测 `beta_peak` 与基线报告；
4. 逐步补齐 `OP-A1~A5` 与 `OP-B1~B5`，通过 Gate 1 + Gate 2 + Gate 3 及 `./target/release/hg-verify --anti-drift`。
