# HardwareGround

**Executable Operator Contract & Automated Compliance Test Suite (CTS) for InferGround**

[中文 README](README.zh-CN.md) | [Vendor Onboarding Guide](docs/VENDOR_ONBOARDING.md) | [8×B200 Reference Scorecard](reports/b200-dsv41f-v1.md)

HardwareGround narrows a frontier LLM's kernel and runtime requirements (`DeepSeek-V4.1-Flash` / `dsv41f` in `spec/dsv41f/v1`) into a thin, hardware-neutral **pure C99 ABI** (`spec/dsv41f/v1/hg_abi.h`), paired with:

1. **Semantic Golden Backend (`backends/cpu-ref`)**: Readable FP32/BF16 reference implementation covering all Phase 0 runtime primitives (`RT-01~05`) and Phase 1 operator groups (`OP-A1~A5`, `OP-B1~B5`). Compiles in seconds on any Linux CPU host.
2. **SM100 Pure-Source Reference Backend (`backends/b200`)**: 100% open-source compiled NVIDIA B200 backend with self-contained snapshotted MIT vendor kernels (`backends/b200/vendor/`: `DeepGEMM`, `DeepJIT`, `FlashMLA`, `DeepSelect`) + pure CUDA Group B & NVLink `cudaIpc` EP8 kernels — **zero `libtorch`, zero `libpython`, zero `cuBLAS`/`cuBLASLt`, zero NCCL/NVSHMEM**.
3. **Automated 3-Gate Verifier & Anti-Drift Suite (`harness/hg-verify`)**: Loads any `libhg_<vendor>.so` via `dlopen` (zero Rust changes required from hardware vendors) and validates:
   - **Gate 1 (Correctness, Negatives & Determinism)**: Numerical parity vs `cpu-ref`, negative error-code checks, and multi-run bitwise SHA-256 determinism.
   - **Gate 2 (System Compliance)**: Zero hot-path implicit memory allocations (`0 B`), `< 20 us` async host launch latency, static Graph Capture & 100× Replay SHA-256 match, 8-process EP8 concurrency, and `ldd` runtime dependency whitelist.
   - **Gate 3 (Empirical Roofline)**: Empirical `beta_peak` (`RT-04`), `F_peak` (`OP-A1`), `B_comm` (`RT-05`), and Graph-Replay MBU / MFU across real `shapes.toml` matrices.
   - **Chained Anti-Drift Smoke (`--anti-drift`)**: Chains all 10 Phase 1 operators through a full single-layer `dsv41f` forward pass + 4-step autoregressive decode loop against `cpu-ref`.
4. **Vendor Starter Template (`backends/template-vendor`)**: Minimal C99/C++ skeleton to onboard a new accelerator in 30 minutes (see [docs/VENDOR_ONBOARDING.md](docs/VENDOR_ONBOARDING.md)).

## 8×B200 Pure-Source Reference Scorecard (`dsv41f/v1`)

Measured on `NVIDIA B200` (`sm_100a` ×8, broker job `20261214-232222-5769`; full reports in [reports/b200-dsv41f-v1.md](reports/b200-dsv41f-v1.md) and [reports/b200-anti-drift-v1.md](reports/b200-anti-drift-v1.md)):

- **Overall Verdict**: **PASS** — **29/29 Gate 1 PASS**, **12/12 Gate 2 PASS** (`0 B` hot-path delta, `3.25–13.56 us` host launch across all 10 ops, 100× Graph Replay exact, 8-process 8-GPU NVLink P2P EP8 PASS, `ldd_b200_pure_source` PASS), **6/6 Chained Anti-Drift PASS**
- **Empirical Baselines**:
  - `beta_peak` (`RT-04`): **`6763.19 GB/s`**
  - `F_peak` BF16 / FP8 (`OP-A1`): **`1630.24 / 2994.59 TFLOPS`**
  - `B_comm` (`RT-05`, GPU 0↔1 NVLink P2P): **uni `709.74 GB/s` / bi `1137.59 GB/s` / 4 KB lat `3.65 us`**
- **Selected Roofline Highlights**:
  - `OP-A1` `decode_m192_lmhead_bf16 / fp8`: `6183.63 GB/s (91.4% MBU)` / `5978.93 GB/s (88.4% MBU)`
  - `OP-A1` `prefill_m8192_qkv_fpeak_bf16 / fp8`: `1633.42 TFLOPS (100.0% MFU)` / `2992.59 TFLOPS (99.9% MFU)`
  - `OP-A2` `moe_decode_t192_skew2x` / `moe_prefill_t12288`: `6053.55 GB/s (89.5% MBU)` / `944.52 TFLOPS (57.9% MFU)`
  - `OP-A3` `mla_prefill_packed2048`: `3035.17 GB/s (44.9% MBU)`, `310.80 TFLOPS`
  - `OP-A4` `indexer_sq32_kv16384`: `57.62 us` (`74.54 TFLOPS`, SM100 Tensor Core `Q@K^T` + vendor `DeepSelect`)
  - `OP-B1` `rmsnorm_m8192_d5120_fp8`: `73.34 us` (`5164.82 GB/s`, `76.4% MBU`)
  - `OP-B4` `mhc_m8192_d5120`: `6240.46 GB/s (92.3% MBU)`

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
