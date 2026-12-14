# NVIDIA B200 Pure-Source Reference Backend (`libhg_b200.so`)

100% open-source compiled backend implementing the HardwareGround `dsv41f/v1` C ABI (`spec/dsv41f/v1/hg_abi.h`) under the Option B pure-source policy:
- **Zero `libtorch` / `libc10`** (replaced by `aten_shim/` lightweight C++20 tensor views and stream guards)
- **Zero `libpython` / `pybind11` runtime** (`-DD41F_NO_PYBIND` + header stubs)
- **Zero `cuBLAS` / `cuBLASLt` / `cuDNN`** (`cublasLt.h` shadow stub + direct `deep_gemm::sm100_bf16_gemm` and `deep_gemm::sm100_fp8_fp4_gemm_1d1d`)

## Build (CPU-Only Permitted)

```bash
export HG_INFERGROUND_ROOT=/data/agy/inferground
export HG_CUTLASS_DIR=/home/codex/dsv41f-deps/cutlass/include
./build.sh
../../scripts/check-no-python.sh --strict-b200 build/libhg_b200.so
```

## Real-Hardware Verification (Broker Only)

GPU verification must run through the InferGround B200 broker via `scripts/b200-verify.sh`:

```bash
cd ../..
./scripts/b200-verify.sh --gpus 1 --time 15m \
  --gate all --ops rt01,rt02,rt03,rt04,rt05,op_a1,op_b1 \
  --out-md ./reports/b200-dsv41f-v1.md \
  --out-json ./reports/b200-dsv41f-v1.json
```
