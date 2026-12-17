# HardwareGround Vendor Onboarding Guide (`dsv41f/v1`)

> **New to LLM / Video DiT models, quantization, or Roofline?** Start with the [**Partner Technical Handbook**](handbook/en/README.md) ([中文版](handbook/README.md)).

---

## 1. Zero-NDA Architecture & Integration Boundary

HardwareGround isolates all vendor-proprietary kernels, compiler intrinsics, and runtime code behind a **single C99 ABI header** ([`spec/dsv41f/v1/hg_abi.h`](../spec/dsv41f/v1/hg_abi.h)):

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
   - Note: `OP-B4` Sinkhorn-20 uses exact row-softmax + eps on iter 0, followed by 19 alternating row/col normalizations with `+ eps`; check [`hg_cpu_ops_b.cpp`](../backends/cpu-ref/src/hg_cpu_ops_b.cpp) for exact math.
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
| **Gate 1 (Accuracy, Negatives, Determinism & Anti-Caching)** | BF16 `cos >= 0.9999`, `rel_l2 <= 1e-2`; FP8 `cos >= 0.999`, `rel_l2 <= 3e-2`; negative shape/null tests return non-zero without crashing; 3 consecutive runs match SHA-256 bit-for-bit; output buffers pre-filled with `0xA5`/`0x5A` dirty sentinels to catch partial writes; in-place input mutation verifies no pointer caching | Non-deterministic atomic reduction order; missing null/shape validation; unwritten output tail elements; wrong UE8M0 rounding direction |
| **Gate 2 (System Compliance)** | `0 B` hot-path memory delta; `< 20 us` async host launch latency; Graph Capture + 100× Replay SHA-256 matches eager; 8-process EP8 exits cleanly; `ldd` has zero `libpython`/`libtorch` | Hidden `malloc`/workspace allocation inside kernel launch; host-side heuristic search taking `> 20 us` (cache compiled kernel handles!); D2H sync inside kernel breaking Graph Capture |
| **Gate 3 (Empirical Roofline)** | Dual bandwidth anchors: Read-Only `beta_ro_peak` (`RT-04`) for weight-heavy ops + Read-Write `beta_rw_peak` (`RT-02` D2D copy) for streaming ops; dispatch floor `t0` (`us`); unclamped MBU/MFU with explicit `L2_RESIDENT` / `launch_bound` / `memory_bound` / `compute_bound` attribution; two-block `jitter_pct` check (`--retest-on-jitter`, `--strict-idle`) | Measuring against datasheet peaks instead of empirical ceilings; shared-host GPU contention or thermal throttling (`NOISY` status); un-vectorized memory-bound kernels |

Every generated report also embeds a tamper-evident **`provenance`** block (`backend_sha256`, `backend_size_bytes`, `spec_sha256`, `ldd_needed`, `hostname`, `os_kernel`, `timestamp_utc`) so certified `.so` binaries and spec thresholds can be audited end-to-end.

---

## 4. Automated Kernel Optimization / Coding Agent Loop

HardwareGround remains strictly **pure Rust + C99 (zero Python runtime)**. External kernel-optimization agents (e.g., EvoKernel, LLM coding agents, or internal autotuners) can integrate directly via subprocess using `--ops <op_id> --json-stdout`:

```bash
# Single-operator fast scoring loop (stdout is pure JSON; progress goes to stderr)
./target/release/hg-verify \
  --backend ./libhg_<vendor>.so \
  --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so \
  --spec ./spec/dsv41f/v1/shapes.toml \
  --gate all \
  --ops op_b1 \
  --retest-on-jitter \
  --json-stdout
```

### Exit Code Contract
- **`0`**: `overall_pass == true` (all executed Gate 1 & Gate 2 checks passed).
- **`1`**: `overall_pass == false` (verification completed, at least one Gate 1 or Gate 2 check failed).
- **`2`**: Setup / CLI / `dlopen` / runtime error (or `--strict-idle` detected an occupied device before Gate 3).

### Key JSON Fields for Agent Scoring
- `overall_pass`: boolean gate verdict (require `true` before considering latency).
- `gate1[]`: per-case `status`, `cosine`, `rel_l2`, `negatives_ok`, `deterministic_ok`.
- `gate2[]`: `mem_delta_bytes` (must be `0`), `host_launch_us`, `graph_match`.
- `gate3.baseline`: `beta_peak_gbs` (RO), `beta_rw_peak_gbs` (RW), `launch_floor_t0_us`, `f_peak_bf16_tflops`, `f_peak_fp8_tflops`, `precheck_used_mb`, `device_occupied_warning`.
- `gate3.entries[]`: `median_us`, `floor_us`, `roofline_eff` (`floor_us / median_us`), `bound_by`, `status` (`MEASURED` | `L2_RESIDENT` | `NOISY`), `jitter_pct`, `retests`, `mbu`, `mfu`.
- `provenance`: `backend_sha256`, `spec_sha256`, `ldd_needed`, `timestamp_utc`.

---

## Appendix A: Multi-Accelerator Environment & SMI Reference

`hg-verify` itself never hardcodes vendor SMI tools (it uses `RT-01 rt_mem_info` for vendor-neutral idle prechecks). For host/container setup before running `hg-verify`, refer to the common accelerator conventions below:

| Vendor / Accelerator | SMI CLI | Visible-Device Env Var | Typical Container Device Pass-Through |
| -- | -- | -- | -- |
| **NVIDIA (B200 / H100)** | `nvidia-smi` | `CUDA_VISIBLE_DEVICES` | `--gpus all` (or `--gpus '"device=0,1"'`) |
| **Enflame (GCU / L600)** | `efsmi` | `TOPS_VISIBLE_DEVICES` | `--device=/dev/gcu*` (or Enflame container runtime) |
| **Huawei Ascend (910B/C)** | `npu-smi info` | `ASCEND_RT_VISIBLE_DEVICES` | `--device=/dev/davinci* --device=/dev/davinci_manager` |
| **Hygon DCU** | `hy-smi` / `rocm-smi` | `HIP_VISIBLE_DEVICES` | `--device=/dev/kfd --device=/dev/dri` |
| **Moore Threads (MUSA)** | `mthreads-gmi` | `MUSA_VISIBLE_DEVICES` | `--runtime=mthreads` |
| **MetaX (MACA)** | `mx-smi` | `CUDA_VISIBLE_DEVICES` | `--device=/dev/dri --device=/dev/mxcd` |
