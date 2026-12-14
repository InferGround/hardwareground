# HardwareGround（硬件厂商可执行算子契约与自动化认证套件）

[English README](README.md) | [厂商接入指南](docs/VENDOR_ONBOARDING.md) | [8×B200 标杆成绩单](reports/b200-dsv41f-v1.md)

`HardwareGround` 是 `InferGround` 生态面向**新硬件 / 国产 AI 芯片厂商**的**可执行算子契约与自动化认证套件（Executable Spec & CTS）**。首发规格 `spec/dsv41f/v1` 基于 `DeepSeek-V4.1-Flash`，将底层计算与通信原语收口为硬件中立的**纯 C99 ABI**（`spec/dsv41f/v1/hg_abi.h`），并提供：

1. **语义参考后端（`backends/cpu-ref`）**：无黑魔法的纯 C++ FP32/BF16 参考实现，完整覆盖 Phase 0（`RT-01~05`）与 Phase 1（`OP-A1~A5`、`OP-B1~B5`），任意 Linux CPU 环境秒级编译；
2. **B200 纯源码极限标杆（`backends/b200`）**：100% 从开源源码编译（`nvcc`/`g++`），内置自包含 MIT 源码快照（`backends/b200/vendor/`：`DeepGEMM`、`DeepJIT`、`FlashMLA`、`DeepSelect`）+ 纯 CUDA Group B 与 `cudaIpc` NVLink P2P EP8，**零 `libtorch`、零 `libpython`、零 `cuBLAS`/`cuBLASLt`、零 NCCL/NVSHMEM**；
3. **三道自动化验收门 + 串联防漂移对拍（`harness/hg-verify`）**：通过 `dlopen` 加载任意厂商交付的 `libhg_<vendor>.so`（厂商无需修改任何 Rust 代码），自动验证：
   - **Gate 1（正确性门）**：与 `cpu-ref` 对拍数值精度、负例错误码校验、`deterministic=1` 下多次 SHA-256 逐字节一致；
   - **Gate 2（系统合规门）**：热路径零显存分配（`== 0 B`）、异步发射延迟（`< 20 us`）、静态图捕获与 100 次重放一致性、8 进程并发 EP8、以及 `ldd` 依赖白名单门禁；
   - **Gate 3（实测 Roofline 门）**：以真机实测 `beta_peak`（`RT-04`）、`F_peak`（`OP-A1`）、`B_comm`（`RT-05`）为分母，计算真实 `shapes.toml` 矩阵下的 MBU 与 MFU 并产出 `.md`/`.json` 成绩单；
   - **端到端防漂移冒烟（`--anti-drift`）**：串联全部 10 组算子执行完整 `dsv41f` 单层前向 + 4 步自回归解码，与 `cpu-ref` 核对隐状态余弦相似度及逐 token ID 精确一致；
4. **厂商 30 分钟接入模板（`backends/template-vendor`）**：空白 C ABI 桩工程与详细接入文档（见 [docs/VENDOR_ONBOARDING.md](docs/VENDOR_ONBOARDING.md)）。

## 8×B200 纯源码真机实测成绩单（`dsv41f/v1`）

实测于 `NVIDIA B200`（`sm_100a` ×8，Broker Job `20261214-232222-5769`，详见 [reports/b200-dsv41f-v1.md](reports/b200-dsv41f-v1.md) 与 [reports/b200-anti-drift-v1.md](reports/b200-anti-drift-v1.md)）：

- **总判定**：**PASS** — **Gate 1 29/29 全绿**、**Gate 2 12/12 全绿**（全部 10 组算子 `0 B` 显存增量、`3.25–13.56 us` Host 启动、100× CUDA Graph Replay 哈希一致、8 卡 8 进程 NVLink P2P EP8 通过、`ldd_b200_pure_source` 通过）、**串联 Anti-Drift 6/6 全绿**
- **实测硬件基线**：
  - `beta_peak`（`RT-04`）：**`6763.19 GB/s`**
  - `F_peak` BF16 / FP8（`OP-A1`）：**`1630.24 / 2994.59 TFLOPS`**
  - `B_comm`（`RT-05` GPU 0↔1 NVLink P2P）：**单向 `709.74 GB/s` / 双向 `1137.59 GB/s` / 4KB 延迟 `3.65 us`**
- **代表算子 Roofline**：
  - `OP-A1` `decode_m192_lmhead_bf16 / fp8`：`6183.63 GB/s (91.4% MBU)` / `5978.93 GB/s (88.4% MBU)`
  - `OP-A1` `prefill_m8192_qkv_fpeak_bf16 / fp8`：`1633.42 TFLOPS (100.0% MFU)` / `2992.59 TFLOPS (99.9% MFU)`
  - `OP-A2` `moe_decode_t192_skew2x` / `moe_prefill_t12288`：`6053.55 GB/s (89.5% MBU)` / `944.52 TFLOPS (57.9% MFU)`
  - `OP-A3` `mla_prefill_packed2048`：`3035.17 GB/s (44.9% MBU)`，`310.80 TFLOPS`
  - `OP-A4` `indexer_sq32_kv16384`：`57.62 us`（`74.54 TFLOPS`，SM100 Tensor Core `Q@K^T` + `DeepSelect`）
  - `OP-B1` `rmsnorm_m8192_d5120_fp8`：`73.34 us`（`5164.82 GB/s`，`76.4% MBU`）
  - `OP-B4` `mhc_m8192_d5120`：`6240.46 GB/s (92.3% MBU)`

## 30 分钟厂商接入步骤

1. 拷贝 `backends/template-vendor` 为 `backends/<your-chip>`（或放入自有私有仓）；
2. 实现 `hg_get_vtable()` 中的 `query_caps` 与 `RT-01~05`（Phase 0），编译产出 `libhg_<vendor>.so`；
3. 运行 `./target/release/hg-verify --backend ./libhg_<vendor>.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --gate all --ops rt01,rt02,rt03,rt04,rt05` 获取目标硬件的实测 `beta_peak` 与基线报告；
4. 逐步补齐 `OP-A1~A5` 与 `OP-B1~B5`，通过 Gate 1 + Gate 2 + Gate 3 及 `./target/release/hg-verify --anti-drift`。
