# HardwareGround

**Executable Operator Contract & Automated Compliance Test Suite (CTS) for InferGround**

[中文 README](README.zh-CN.md) | [**Partner Technical Handbook (EN)**](docs/handbook/en/README.md) | [**合作伙伴技术手册 (中文)**](docs/handbook/README.md) | [Vendor Quickstart](docs/VENDOR_ONBOARDING.md) | [8×B200 Reference Scorecard](reports/b200-dsv41f-v1.md)

HardwareGround narrows frontier LLM and multimodal video model kernel and runtime requirements (`spec/dsv41f/v1`, `spec/glm53/v1`, `spec/hy4/v1`, `spec/mxh3/v1`) into a single hardware-neutral **pure C99 ABI** (`spec/dsv41f/v1/hg_abi.h`), paired with:

1. **Semantic Golden Backend (`backends/cpu-ref`)**: Readable FP32/BF16 reference implementation covering all Phase 0 runtime primitives (`RT-01~05`), Phase 1 operator groups (`OP-A1~A5`, `OP-B1~B5`), and Phase 2 extensions (`OP-C1~C9`, including video DiT/VAE operators). Compiles in seconds on any Linux CPU host.
2. **SM100 Pure-Source Reference Backend (`backends/b200`)**: 100% open-source compiled NVIDIA B200 backend with self-contained snapshotted MIT vendor kernels (`backends/b200/vendor/`: `DeepGEMM`, `DeepJIT`, `FlashMLA`, `DeepSelect`) + pure CUDA Group B, Group C (`OP-C1~C9`, incl. SM100 Tensor Core WMMA FlashAttention & Ulysses SP8 NVLink P2P), and NVLink `cudaIpc` EP8 kernels — **zero `libtorch`, zero `libpython`, zero `cuBLAS`/`cuBLASLt`, zero NCCL/NVSHMEM/cuDNN**.
3. **Automated 3-Gate Verifier & Anti-Drift Suite (`harness/hg-verify`)**: Loads any `libhg_<vendor>.so` via `dlopen` (zero Rust changes required from hardware vendors) and validates across any model spec (`dsv41f/v1`, `glm53/v1`, `hy4/v1`, `mxh3/v1`):
   - **Gate 1 (Correctness, Negatives & Determinism)**: Numerical parity vs `cpu-ref`, negative error-code checks, and multi-run bitwise SHA-256 determinism.
   - **Gate 2 (System Compliance)**: Zero hot-path implicit memory allocations (`0 B`), `< 20 us` async host launch latency, static Graph Capture & 100× Replay SHA-256 match, 8-process EP8 concurrency, and `ldd` runtime dependency whitelist.
   - **Gate 3 (Empirical Roofline)**: Empirical `beta_peak` (`RT-04`), `F_peak` (`OP-A1`), `B_comm` (`RT-05`), and Graph-Replay MBU / MFU across real `shapes.toml` matrices.
   - **Chained Anti-Drift Smoke (`--anti-drift`)**: Chains all 10 Phase 1 operators through a full single-layer `dsv41f` forward pass + 4-step autoregressive decode loop against `cpu-ref`.
4. **Vendor Starter Template (`backends/template-vendor`)**: Minimal C99/C++ skeleton to onboard a new accelerator in 30 minutes (see [docs/VENDOR_ONBOARDING.md](docs/VENDOR_ONBOARDING.md)).

## 8×B200 Pure-Source Reference Scorecards (Multi-Model)

Measured on `NVIDIA B200` (`sm_100a` ×8, broker job `20261215-074433-0944`):

| Model Spec | Target Architecture | Gate 1 | Gate 2 | Empirical `beta_peak` / `F_peak` (BF16 / FP8) | Full Report |
| -- | -- | -- | -- | -- | -- |
| **`dsv41f/v1`** | DeepSeek-V4.1-Flash (`H=5120, E=384/48, mHC=4, Engram, Draft, ViT`) | **36/36 PASS** | **17/17 PASS** (`3.17–14.82 us`) | `6779.6 GB/s` / `1637.8 / 3006.0 TFLOPS` | [b200-dsv41f-v1.md](reports/b200-dsv41f-v1.md) & [Anti-Drift (6/6)](reports/b200-anti-drift-v1.md) |
| **`glm53/v1`** | GLM-5.3 (`H=6144, V=154880, E=256/32, top-8, I=2048, MLA`) | **19/19 PASS** | **13/13 PASS** (`3.30–14.85 us`) | `6740.5 GB/s` / `1637.8 / 3005.0 TFLOPS` | [b200-glm53-v1.md](reports/b200-glm53-v1.md) |
| **`hy4/v1`** | Hy4-FP8 (`H=6144, V=120832, E=256/32, iHC=4, Gated MLA, ViT`) | **21/21 PASS** | **15/15 PASS** (`3.16–14.52 us`) | `6814.5 GB/s` / `1639.4 / 3003.0 TFLOPS` | [b200-hy4-v1.md](reports/b200-hy4-v1.md) |
| **`mxh3/v1`** | MiniMax-H3 Video DiT + ViT3D VAE (`H=5376, 56×128, USP=8, OP-C4..C9`) | **23/23 PASS** | **11/11 PASS** (`3.36–12.49 us`, Ulysses8 NVLink P2P) | `6821.9 GB/s` / `1635.7 / 2995.3 TFLOPS` | [b200-mxh3-v1.md](reports/b200-mxh3-v1.md) (job `20261215-095845-1060`) |

- **Selected Roofline Highlights (`dsv41f/v1`, `glm53/v1`, `hy4/v1`)**:
  - `OP-A1` `prefill_m8192_qkv_fpeak_bf16 / fp8` (`dsv41f`): `1639.0 TFLOPS (100.0% MFU)` / `3001.3 TFLOPS (99.8% MFU)`; `Hy4 prefill_m2048_dense_up`: `1668.1 / 3037.0 TFLOPS (100.0% MFU)`
  - `OP-A2` `moe_decode_t192_skew2x` (`dsv41f`, `bf16 / fp8 / mxfp4`): `562.6 us (89.2% MBU)` / **`301.0 us (86.0% MBU, 5829.9 GB/s)`** / **`212.9 us (62.7% MBU, 4252.5 GB/s)`**
  - `OP-A2` `moe_prefill_t12288` (`dsv41f`) / `moe_prefill_t8192` (`glm53`): `BF16 931 / 1006 TFLOPS`, **`FP8 1456 / 1525 TFLOPS`**, **`MXFP4 1625 / 1752 TFLOPS`**
  - `OP-A3` `mla_prefill_packed2048`: **`262.1 us`** (`5120.3 GB/s`, **`75.5% MBU`**, `524.3 TFLOPS`)
  - `OP-A4` `indexer_sq32_kv16384`: **`58.8 us`** (`73.0 TFLOPS`, SM100 Tensor Core `Q@K^T` + vendor `DeepSelect`)
  - `OP-B1` `rmsnorm_m8192_d5120_fp8` (`dsv41f`) / `d6144` (`glm53`, `hy4`): **`73.6 us (75.9% MBU)`** / **`83.0 us (5479 GB/s, 80.4–81.3% MBU)`**
  - `OP-B4` `mhc_m8192_d5120` (`dsv41f`) / `ihc_m8192_d6144` (`hy4`): **`188.0 us (92.1% MBU)`** / **`219.4 us (6424 GB/s, 94.3% MBU)`**
  - `OP-C1` `engram_t2048_hc4_d5120`: **`76.9 us`** (`3548 GB/s`, `52.3% MBU`, cos `1.000000`)
  - `OP-C2` `draft_conf_n1024_e2048_m64`: **`8.40 us`** (`516 GB/s`, cos `1.000000`)
  - `OP-C3` `vit_b2_p128_h16_d64_parity` / `vit_b4_p2048_h16_d64`: **`21.7 us`** / **`1059.1 us`** (cos `1.000000`, `0 B` workspace, Graph Replay exact)
  - `mxh3/v1` Video DiT & VAE (`OP-A1 / OP-C4..C9`): `dit_qkv / dit_fc1` FP8 **`3038.6 / 3053.9 TFLOPS (100.0% MFU)`**, `dit_adaln_m4_96768` **`91.7% MBU (6256 GB/s)`**, `OP-C4` AdaLN-Zero **`87.5 us (3615 GB/s)`**, `OP-C8` SwiGLU BF16/MXFP8 **`105.7 us (3841 GB/s)`** / **`122.5 us` (`SWIZZLE_32_4_4` bit-exact)**, `OP-C9` Temporal GroupNorm+SiLU **`59.0 us (2415 GB/s)`**, `OP-C7` 8-process NVLink P2P Ulysses SP8 exact!

## Quick Start (CPU-Only Sandbox)

```bash
# 1. Verify code hygiene, ABI cleanliness, and vendor snapshot integrity
./scripts/check-code-english.sh --strict
./scripts/check-abi-clean.sh
./scripts/snapshot-b200-deps.sh --check

# 2. Build Rust verifier & CPU reference backend
cargo build --release
./backends/cpu-ref/build.sh
./scripts/check-no-python.sh ./backends/cpu-ref/build/libhg_cpu_ref.so

# 3. Run full 3-gate verification & chained anti-drift smoke on cpu-ref
./target/release/hg-verify \
  --backend ./backends/cpu-ref/build/libhg_cpu_ref.so \
  --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so \
  --spec ./spec/dsv41f/v1/shapes.toml \
  --gate all \
  --report-md ./reports/cpu-ref-dsv41f-v1.md \
  --report-json ./reports/cpu-ref-dsv41f-v1.json

./scripts/check-anti-drift.sh
```

## Standalone B200 Pure-Source Build & Verification

`backends/b200/vendor/` includes the pinned MIT sources (`DeepGEMM`, `DeepJIT`, `FlashMLA`, `DeepSelect`), so `backends/b200` builds standalone with only CUDA Toolkit + header-only CUTLASS:

```bash
# Build standalone (no InferGround checkout required)
HG_CUTLASS_DIR=/path/to/cutlass/include ./backends/b200/build.sh
./scripts/check-no-python.sh --strict-b200 ./backends/b200/build/libhg_b200.so

# Refresh vendor snapshot from an InferGround checkout (maintainers)
HG_INFERGROUND_ROOT=/data/agy/inferground ./scripts/snapshot-b200-deps.sh

# Full 8xB200 3-gate verification & anti-drift smoke (via InferGround B200 broker)
./scripts/b200-verify.sh --gpus 8 --time 20m --gate all
./scripts/check-anti-drift.sh --b200
```

## License

Licensed under the Apache License, Version 2.0 (`LICENSE`). See `THIRD_PARTY_NOTICES` and `backends/b200/vendor/PIN` for third-party MIT/BSD/Apache-2.0 attributions.
