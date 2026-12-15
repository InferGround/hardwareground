# HardwareGround Vendor Onboarding Guide (`dsv41f/v1`)

> **New to LLM / Video DiT models, quantization, or Roofline?** Start with the full [**Partner Technical Handbook (English)**](handbook/en/README.md) / [**合作伙伴完整技术手册（中文）**](handbook/README.md).

---

## 1. Zero-NDA Architecture & Integration Boundary

HardwareGround isolates all vendor-proprietary kernels, compiler intrinsics, and runtime code behind a **single C99 ABI header** ([spec/dsv41f/v1/hg_abi.h](file:///data/agy/hardwareground/spec/dsv41f/v1/hg_abi.h)):

- **No Rust changes required**: `hg-verify` loads any `libhg_<vendor>.so` via `dlopen` and resolves a single exported symbol:
  ```c
  const hg_vtable_t* hg_get_vtable(uint32_t abi_version);
  ```
- **Private source stays private**: you may build `libhg_<vendor>.so` inside your own NDA repository and only run `hg-verify` against the compiled `.so` to generate the certified Markdown/JSON report.
- **Zero Python / Zero PyTorch runtime**: Gate 2 enforces via `ldd` that `libhg_<vendor>.so` does **not** link against `libpython`, `libtorch`, or `libc10`.

---

## 2. Step-by-Step Onboarding Checklist

### Step 0: Verify the Host Harness & Reference Baseline (CPU-Only, ~30s)

```bash
git clone https://github.com/InferGround/hardwareground.git
cd hardwareground

cargo build --release --offline
./backends/cpu-ref/build.sh
./backends/template-vendor/build.sh

# Smoke-test the template skeleton
./target/release/hg-verify \
  --backend ./backends/template-vendor/build/libhg_template_vendor.so \
  --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so \
  --gate 1 --ops rt01,rt02
```

### Step 1: Clone the Template & Implement Phase 0 Runtime Primitives (`RT-01..05`)

Copy `backends/template-vendor/` to `backends/<your_vendor>/` (or your private repo) and implement:

| Primitive | Required Entrypoints | Gate Acceptance |
| -- | -- | -- |
| **Lifecycle** | `query_caps`, `backend_init`, `backend_shutdown`, `last_error` | Reports device name, arch, `num_devices`, `supported_quants`, graph/P2P flags |
| **RT-01** | `rt_malloc`, `rt_free`, `rt_malloc_host_pinned`, `rt_free_host_pinned`, `rt_mem_info` | Exact H2D/D2H roundtrip; `rt_mem_info` accurately reflects free HBM bytes (used by Gate 2 `0 B` leak check) |
| **RT-02** | `rt_stream_*`, `rt_event_*`, `rt_memcpy_async` | Non-blocking stream/event timing in ms |
| **RT-03** | `rt_graph_capture_begin/end`, `instantiate`, `launch`, `destroy`, `node_count` | Required for Gate 2 Graph Capture + 100× Replay and Gate 3 Graph-Replay timing |
| **RT-04** | `rt_probe_hbm_read_bw` | Measures empirical streaming HBM read ceiling `beta_peak` (GB/s) |
| **RT-05** | `rt_probe_p2p_bw` | Measures inter-device uni/bi P2P bandwidth `B_comm` (GB/s) and 4 KB latency (us) |

Run Phase 0 certification first:
```bash
./target/release/hg-verify \
  --backend ./libhg_<vendor>.so \
  --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so \
  --gate all --ops rt01,rt02,rt03,rt04,rt05
```

### Step 2: Implement Phase 1 Operator Groups (`OP-A1..A5`, `OP-B1..B5`)

Unimplemented vtable slots MUST remain `NULL` (they are reported as `SKIPPED` rather than crashing). Implement incrementally in priority order:

1. **`OP-A1` (Dense Quantized GEMM)** + **`weight_repack_query` / `weight_repack`**
   - Supports BF16×BF16 and your hardware's native quantized format (declare bits in `hg_caps_t.supported_quants`, e.g. `HG_QUANT_FP8_UE8M0_32X32`, `HG_QUANT_MXFP4_FP8`, `HG_QUANT_W8A8_INT8`).
   - Use `weight_repack_query` / `weight_repack` to convert row-major weights & scales into your chip's preferred fractal/TMA/interleaved layout at **load time** (excluded from Gate 3 kernel timing!).
2. **`OP-B1` (RMSNorm + Dynamic Block Quantization)**
   - Fused residual add + RMSNorm + block-32/128 quantization.
3. **`OP-B2`..`OP-B5`** (`kv_norm_rope_write`, `moe_router_gate`, `mhc_pre_mix`/`mhc_post_mix`, `sampling_top2`/`sampling_sample`)
   - Note: `OP-B4` Sinkhorn-20 uses exact row-softmax + eps on iter 0, followed by 19 alternating row/col normalizations with `+ eps`; check [hg_cpu_ops_b.cpp](file:///data/agy/hardwareground/backends/cpu-ref/src/hg_cpu_ops_b.cpp) for exact math.
4. **`OP-A2` (MoE Grouped GEMM)**, **`OP-A3` (Sparse MLA Prefill & Decode)**, **`OP-A4` (Sparse Indexer & Candidate Chain)**
   - Must require **zero D2H synchronization** inside hot-path kernels so CUDA/vendor Graph Capture succeeds! Use pre-allocated caller `workspace` (queried via `*_workspace`).
5. **`OP-A5` (EP8 Dispatch & Combine)**
   - Supports both single-rank (`num_ranks == 1`, Gate 1) and 8-process multi-device (`num_ranks == 8`, Gate 2 `ep8_8process_concurrency`).

### Step 3: Full 3-Gate + Chained Anti-Drift Verification

```bash
# Full 3-gate certification report
./target/release/hg-verify \
  --backend ./libhg_<vendor>.so \
  --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so \
  --gate all \
  --report-md ./reports/<vendor>-dsv41f-v1.md \
  --report-json ./reports/<vendor>-dsv41f-v1.json

# Chained single-layer + 4-step autoregressive decode anti-drift verification
./target/release/hg-verify --anti-drift \
  --backend ./libhg_<vendor>.so \
  --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so \
  --report-md ./reports/<vendor>-anti-drift-v1.md
```

---

## 3. Reading the 3-Gate Scorecard

| Gate | Pass Criteria | Common Pitfalls |
| -- | -- | -- |
| **Gate 1 (Accuracy, Negatives, Determinism)** | BF16 `cos >= 0.9999`, `rel_l2 <= 1e-2`; FP8 `cos >= 0.999`, `rel_l2 <= 3e-2`; negative shape/null tests return non-zero without crashing; 2 consecutive runs match SHA-256 bit-for-bit | Non-deterministic atomic reduction order; missing null/shape validation; wrong UE8M0 rounding direction |
| **Gate 2 (System Compliance)** | `0 B` hot-path memory delta; `< 20 us` async host launch latency; Graph Capture + 100× Replay SHA-256 matches eager; 8-process EP8 exits cleanly; `ldd` has zero `libpython`/`libtorch` | Hidden `malloc`/workspace allocation inside kernel launch; host-side heuristic search taking `> 20 us` (cache compiled kernel handles!); D2H sync inside kernel breaking Graph Capture |
| **Gate 3 (Empirical Roofline)** | Measured against **your own hardware's** empirical `beta_peak` (`RT-04`), `F_peak` (`OP-A1`), and `B_comm` (`RT-05`) — fair cross-architecture MBU/MFU comparison | Measuring against datasheet peaks instead of empirical ceilings; un-vectorized memory-bound kernels |
