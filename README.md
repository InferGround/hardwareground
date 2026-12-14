# HardwareGround

**Executable Operator Contract & Automated Compliance Test Suite (CTS) for InferGround**

HardwareGround narrows a frontier LLM's kernel and runtime requirements (`DeepSeek-V4.1-Flash` / `dsv41f` in `spec/dsv41f/v1`) into a thin, hardware-neutral **pure C99 ABI** (`hg_abi.h`), paired with:

1. **Semantic Golden Backend (`backends/cpu-ref`)**: Readable FP32/BF16 reference implementation covering all Phase 0 runtime primitives (`RT-01~05`) and Phase 1 operator groups (`OP-A1~A5`, `OP-B1~B5`). Compiles in seconds on any Linux CPU host.
2. **SM100 Pure-Source Reference Backend (`backends/b200`)**: 100% open-source compiled NVIDIA B200 backend reusing InferGround's audited MIT kernels (`DeepGEMM`, `DeepJIT`, `FlashMLA`, `DeepSelect`, `TileLang` templates, pure CUDA kernels) with **zero `libtorch`, zero `libpython`, and zero `cuBLAS`/`cuBLASLt`**.
3. **Automated 3-Gate Verifier (`harness/hg-verify`)**: Loads any `libhg_<vendor>.so` via `dlopen` (zero Rust changes required from hardware vendors) and validates:
   - **Gate 1 (Correctness & Negatives & Determinism)**: Numerical parity vs `cpu-ref`, negative error-code checks, and 3-run bitwise SHA-256 determinism.
   - **Gate 2 (System Compliance)**: Zero hot-path implicit memory allocations, `< 20 us` async host launch latency, static Graph Capture & 100x Replay, 8-process EP8 concurrency, and `ldd` runtime dependency whitelist.
   - **Gate 3 (Measured Roofline)**: Empirical `beta_peak` (`RT-04`), `F_peak` (`OP-A1`), `B_comm` (`RT-05`), and Graph-Replay MBU / MFU across real `shapes.toml` matrices.
4. **Vendor Starter Template (`backends/template-vendor`)**: Minimal C99/C++ skeleton to onboard a new accelerator in 30 minutes.

## Quick Start (CPU-only Sandbox)

```bash
# 1. Verify code hygiene & ABI cleanliness
./scripts/check-code-english.sh --strict
./scripts/check-abi-clean.sh

# 2. Build Rust verifier & CPU reference backend
cargo build --release --offline
./backends/cpu-ref/build.sh
./scripts/check-no-python.sh ./backends/cpu-ref/build/libhg_cpu_ref.so

# 3. Run full 3-gate verification on cpu-ref
./target/release/hg-verify \
  --backend ./backends/cpu-ref/build/libhg_cpu_ref.so \
  --spec ./spec/dsv41f/v1/shapes.toml \
  --gate all \
  --report-md ./reports/cpu-ref-dsv41f-v1.md \
  --report-json ./reports/cpu-ref-dsv41f-v1.json
```

## B200 Pure-Source Verification (via InferGround Broker)

```bash
HG_INFERGROUND_ROOT=/data/agy/inferground ./scripts/b200-verify.sh --gpus 1 --time 15m --gate all
```

## License

Licensed under the Apache License, Version 2.0 (`LICENSE`). See `THIRD_PARTY_NOTICES` for third-party MIT/BSD/Apache-2.0 attributions.
