# Chapter 4: ABI Integration, 3-Gate Certification & Troubleshooting Playbook

> **English** | [中文版](../04-abi-verification-and-debugging.md) | [Handbook Index](README.md)
>
> Everything you need to go from a blank vendor `.so` to a certified multi-model scorecard — including **14 real-world debugging recipes** and a guide to fair cross-architecture comparison against our 8×NVIDIA B200 baseline.

---

## 4.1 Zero-NDA ABI Integration Rules

### 4.1.1 Single Exported Symbol
Partners never need to touch Rust code or share private kernel source:
1. Include [`spec/dsv41f/v1/hg_abi.h`](../../../spec/dsv41f/v1/hg_abi.h);
2. Build `libhg_<your_vendor>.so` exporting one mandatory C symbol:
   ```c
   const hg_vtable_t* hg_get_vtable(uint32_t abi_version);
   ```
3. `hg-verify` loads your `.so` via `dlopen` and runs all enabled gates.

### 4.1.2 Backward Compatibility & Incremental Onboarding
- `hg_vtable_t` carries `abi_version` (`0x00010000`) and `struct_size = sizeof(hg_vtable_t)`.
- `hg-verify` copies `struct_size` bytes into a zero-initialized `HgVtable`, so older Phase 1 `.so` binaries load cleanly with Phase 2 slots padded to `NULL`.
- Any unimplemented optional slot set to `NULL` is reported as `SKIPPED` during default runs (and errors cleanly only if explicitly selected via `--ops`).

### 4.1.3 Error Codes & Negative Tests (`hg_status_t`)

Every entrypoint returns `int32_t` and sets a thread-local diagnostic message readable via `vtable->last_error()` on failure:

| Status Code | Meaning | Typical Trigger |
| -- | -- | -- |
| `HG_OK` (`0`) | Success | Operation completed or enqueued cleanly |
| `HG_ERR_INVALID` (`1`) | Null pointer or invalid scalar | `args == NULL`, `out_bytes == NULL`, `temperature <= 0` |
| `HG_ERR_SHAPE` (`2`) | Dimension or alignment mismatch | Mismatched GEMM `K`, `K % 32 != 0`, `n_heads % world_size != 0` |
| `HG_ERR_UNSUPPORTED` (`3`) | Unsupported dtype / config | Unsupported `dtype` or `head_dim` |
| `HG_ERR_WORKSPACE` (`4`) | Insufficient caller workspace | `workspace_bytes < required` or `workspace == NULL` |
| `HG_ERR_BACKEND` (`5`) | Driver / device execution error | Kernel launch error, OOM, multi-rank barrier timeout |

---

## 4.2 `hg-verify` CLI Cheatsheet

Build the verifier and CPU golden reference once (~15 s on any Linux host):

```bash
cargo build --release
./backends/cpu-ref/build.sh
./backends/template-vendor/build.sh
```

| Workflow | Command |
| -- | -- |
| **1. Smoke-test starter skeleton** | `./target/release/hg-verify --backend ./backends/template-vendor/build/libhg_template_vendor.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --gate 1 --ops rt01,rt02` |
| **2. Fast single-op Gate 1 debug** | `./target/release/hg-verify --backend ./libhg_vendor.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --spec ./spec/dsv41f/v1/shapes.toml --gate 1 --ops opb1` |
| **3. Single-op Gate 2 system check** | `./target/release/hg-verify --backend ./libhg_vendor.so --spec ./spec/dsv41f/v1/shapes.toml --gate 2 --ops opb1` |
| **4. Full `dsv41f/v1` 3-gate certification (jitter-guarded)** | `./target/release/hg-verify --backend ./libhg_vendor.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --spec ./spec/dsv41f/v1/shapes.toml --gate all --retest-on-jitter --strict-idle --report-md ./reports/vendor-dsv41f-v1.md --report-json ./reports/vendor-dsv41f-v1.json` |
| **5. Chained single-layer + 4-step decode anti-drift** | `./target/release/hg-verify --anti-drift --backend ./libhg_vendor.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --spec ./spec/dsv41f/v1/shapes.toml --report-md ./reports/vendor-anti-drift-v1.md` |
| **6. Switch to `glm53/v1` or `hy4/v1`** | Point `--spec` to `./spec/glm53/v1/shapes.toml` or `./spec/hy4/v1/shapes.toml` |
| **7. Certify Video DiT `mxh3/v1` (`OP-C4~C9`)** | `./target/release/hg-verify --backend ./libhg_vendor.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --spec ./spec/mxh3/v1/shapes.toml --gate all --retest-on-jitter --report-md ./reports/vendor-mxh3-v1.md` |
| **8. Coding Agent / CI single-op JSON scoring** | `./target/release/hg-verify --backend ./libhg_vendor.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --spec ./spec/dsv41f/v1/shapes.toml --gate all --ops opb1 --retest-on-jitter --json-stdout` |
| **9. Audit runtime `ldd` hygiene** | `./scripts/check-no-python.sh ./libhg_vendor.so` |

**CLI Exit Code Contract**: `0` = all executed Gate 1 & Gate 2 checks passed (`overall_pass == true`); `1` = verification completed with at least one Gate 1/2 failure (`overall_pass == false`); `2` = CLI argument, `dlopen`, runtime, or `--strict-idle` precheck error.

---

## 4.3 Exact Pass Criteria for Gate 1, Gate 2, Gate 3 & Anti-Drift

### Gate 1: Numerical Parity, Negatives, Determinism & Anti-Caching
- **Numerical Parity vs. `cpu-ref`** (zero NaN/Inf required):
  - **BF16 / F32**: $\cos \ge 0.9999$ and $\text{rel\_L2} \le 10^{-2}$
  - **FP8**: $\cos \ge 0.999$ and $\text{rel\_L2} \le 3 \times 10^{-2}$
  - **MXFP4**: $\cos \ge 0.995$ and $\text{rel\_L2} \le 8 \times 10^{-2}$
  - **Discrete indices / relayout** (`OP-A4`, `OP-B3`, `OP-B5`, `OP-C7`): **100% exact match**
- **Negatives**: Invalid pointers, mismatched shapes, and undersized workspaces must return non-zero `hg_status_t` without crashing.
- **Determinism**: Under `deterministic = 1`, consecutive runs must produce identical SHA-256 output digests.
- **Dirty-Buffer Pre-Fill & In-Place Input Mutation (Anti-Caching)**:
  - Full-overwrite output buffers are pre-filled with non-zero sentinel bytes (`0xA5`) before every Gate 1 call to catch unwritten tail/boundary elements.
  - Core ops (`OP-A1`, `OP-B1`) run an explicit `anti_caching_inplace_mutation` test that reuses the **exact same device pointers**, overwrites input values in-place, fills outputs with `0xA5` / `0x5A`, and asserts the output changes and matches reference math.

### Gate 2: System Compliance
- **`ldd` Hygiene**: Zero `libpython`, `libtorch`, or `libc10` (and for pure-source B200: zero `libcublas*`, `libnccl`, `libnvshmem`, `libcudnn`).
- **Zero Hot-Path Memory Allocation**: `rt_mem_info` delta across 100 post-warmup submissions strictly `== 0 B`.
- **Host Launch Latency**: Mean async submission time over 100 calls strictly `< 20 us`.
- **Static Graph Capture & 100× Replay**: Replaying the captured graph 100× onto zeroed output memory matches eager SHA-256 bit-for-bit.
- **8-Process Multi-Device Concurrency**: 8 independent OS processes execute `OP-A5` (EP8) and `OP-C7` (Ulysses SP8) cleanly with exact verification.

### Gate 3: Empirical Roofline, Jitter Guard & Provenance
- **Idle Precheck**: Queries `RT-01 rt_mem_info` before allocating benchmark buffers; warns on occupied VRAM (`OCCUPIED WARNING`) and aborts with exit code `2` under `--strict-idle`.
- **Hardware Anchors**: Measures dual bandwidth anchors — Read-Only `beta_ro_peak` (`RT-04`) and Read-Write `beta_rw_peak` (`RT-02` D2D copy) — plus dispatch floor `t0` (`us`), `F_peak` BF16/FP8 (`OP-A1`), and `B_comm` (`RT-05`).
- **Two-Block Timing & Unclamped Roofline**: Benchmarks every `shapes.toml` matrix over `20 warmups + 100 Graph-Replay iterations` split into two consecutive blocks to report `Median (us)`, `Floor (us)`, `Eff (%)`, `Bound` (`launch_bound` / `memory_bound` / `compute_bound` / `l2_resident`), unclamped `MBU (%)` / `MFU (%)`, `Jitter (%)` (auto-retested up to 2× with `--retest-on-jitter`, flagged `NOISY` if still above `--max-jitter-pct`), and `Host Gap (%)`.
- **Embedded Provenance**: Every JSON and Markdown report records `provenance` (`backend_sha256`, `backend_size_bytes`, `spec_sha256`, `ldd_needed`, `hostname`, `os_kernel`, `timestamp_utc`) for tamper-evident binary and spec auditing.

### Chained Anti-Drift (`--anti-drift`)
- Chains all 10 Phase 1 operators through a complete Attention sublayer + MoE sublayer + **4-step autoregressive decode loop** against `cpu-ref`, requiring tight hidden-state cosine similarity and **100% exact `top1` and sampled `token_id` agreement at every step**.

---

## 4.4 Troubleshooting Playbook (14 Real-World Failure Patterns)

| Symptom | Most Likely Root Cause | Fast Fix |
| -- | -- | -- |
| **1. `OP-B1`/`OP-C8` FP8 `cos ≈ 0.85`, `rel_L2 ≈ 1.0`** | **Inverted UE8M0 exponent sign** (`1/scale` stored instead of `scale`), or missing `max(amax, 1e-4)` floor | Verify `e4m3_to_f32(q[0]) * 2^(sf[0] - 127)` reconstructs the first input; `sf_byte` must store `+ceil(log2(amax/448)) + 127` |
| **2. `OP-B2` or `OP-C3`/`OP-C5` RoPE `cos` ~ `0.5–0.8`** | **Swapped Interleaved vs. NeoX RoPE pairing!** | `OP-A3`/`OP-B2` use **Interleaved `(2j, 2j+1)`**; `OP-C3a`/`OP-C5` use **NeoX Half-Split `(d, d+half)`** |
| **3. `OP-C5` 3D RoPE mismatch** | Rotated the full `head_dim` instead of `[0, rot_dim)`, or ignored `positions[t]` | DiT rotates `96` of `128`; ViT3D VAE rotates `48` of `64`. Trailing `[rot_dim..head_dim)` must pass through after RMSNorm |
| **4. `OP-B4` Sinkhorn-20 `rel_L2` near `1e-2`** | Added `eps` inside iter-0 softmax denominator or forgot `+ eps` after iter-0 softmax | Follow §3.3 strictly: iter-0 row softmax (no `eps`) → add `+ eps` to all 16 entries → col norm `/(sum + eps)` → 19 alternating row/col norms |
| **5. `OP-B3` / `OP-A4` index off by 1** | Wrong **tie-break** order, or `bias` included in `OP-B3` weight normalization | Ties always pick the **smaller index**; `OP-B3` ranks by `score + bias` but normalizes weights using unbiased `score` |
| **6. Gate 1 `deterministic_ok = false`** | Non-deterministic `atomicAdd` reductions, or uninitialized padding bytes in output/scale buffers | Use fixed-order tree reductions (warp shuffle + SMEM); zero-fill padding regions (`SWIZZLE_32_4_4`, OOB RoPE) |
| **7. Gate 2 `mem_delta_bytes != 0`** | Hidden `malloc` inside kernel wrapper or lazy driver buffer growth after warmup | Move all scratch to `*_workspace`; pre-initialize metadata/caches during `backend_init` or first warmup |
| **8. Gate 2 `host_launch_us > 20 us`** | Re-running heuristic search, string hashing, or TMA descriptor encoding on every call | Add a lightweight pointer/shape-keyed cache (e.g., 1-slot TMA cache); B200 achieves `3.1–14.8 us` across all 24 ops |
| **9. Gate 2 Graph Capture fails** | **D2H sync** inside operator (e.g., reading `expert_offsets` or `cu_seqlens` on CPU) or `malloc` during capture | Eliminate all hot-path D2H; read `cu_seqlens` / `expert_offsets` on device with fixed upper-bound grids |
| **10. Gate 2 Graph Replay SHA-256 != Eager** | Reading uninitialized workspace, or mutating a `const` input buffer in-place across 100 replays | Never mutate `const` inputs; ensure operators are idempotent across repeated graph replays |
| **11. Gate 3 memory-bound MBU stuck at `20%–35%`** | Scalar 16-bit/8-bit global loads causing uncoalesced transactions, or multiple global passes per row | Switch to **128-bit vectorized loads/stores** (`uint4`/`float4`), keep row data in registers, and cut to **1 block barrier** (pushes MBU to `75%–94%`) |
| **12. `OP-A5` / `OP-C7` 8-process hang/timeout** | All 8 workers bound to device `0`, P2P not enabled, or stale rendezvous files | Bind each worker to `cfg->device_id = rank`; verify inter-device P2P/IPC permissions; isolate sessions by `session_tag` |
| **13. Gate 1 fails with `0xA5`/`0x5A` garbage or `anti_caching_inplace_mutation` FAIL** | Kernel failed to overwrite trailing/boundary output elements (previously hidden by zero-initialized buffers), or backend cached outputs keyed by device pointer | Audit grid bounds (`thread_idx < total_elems`) so every valid output element is written; never memoize outputs by raw pointer address without reading device contents |
| **14. Gate 3 shows `NOISY`, `OCCUPIED WARNING`, or `L2_RESIDENT` / `launch_bound`** | Shared-host GPU contention or thermal throttling (`NOISY` / `OCCUPIED WARNING`); small decode working set fitting in L2 (`L2_RESIDENT`, MBU > 100%) or hitting fixed dispatch floor `t0` (`launch_bound`) | Run on an exclusive idle device with `--strict-idle --retest-on-jitter`; treat `L2_RESIDENT` as expected cache reuse (not a bug) and judge `launch_bound` shapes by `Eff (%)` rather than raw MBU |

---

## 4.5 Fair Cross-Architecture Comparison Against 8×NVIDIA B200

HardwareGround includes **four 100% pure-source 8×NVIDIA B200 scorecards** in [`reports/`](../../../reports/) (zero cuBLAS/cuDNN/NCCL):

| Model Spec | Verified Report | Gate 1 / Gate 2 | Empirical `beta_peak` / `F_peak` (BF16 / FP8) |
| -- | -- | -- | -- |
| **`dsv41f/v1`** | [b200-dsv41f-v1.md](../../../reports/b200-dsv41f-v1.md) & [Anti-Drift](../../../reports/b200-anti-drift-v1.md) | 36/36 & 17/17 PASS (Anti-Drift 6/6) | `6779.6 GB/s` / `1637.8 / 3006.0 TFLOPS` |
| **`glm53/v1`** | [b200-glm53-v1.md](../../../reports/b200-glm53-v1.md) | 19/19 & 13/13 PASS | `6740.5 GB/s` / `1637.8 / 3005.0 TFLOPS` |
| **`hy4/v1`** | [b200-hy4-v1.md](../../../reports/b200-hy4-v1.md) | 21/21 & 15/15 PASS | `6814.5 GB/s` / `1639.4 / 3003.0 TFLOPS` |
| **`mxh3/v1`** | [b200-mxh3-v1.md](../../../reports/b200-mxh3-v1.md) | 23/23 & 11/11 PASS (incl. 8-proc Ulysses P2P) | `6821.9 GB/s` / `1635.7 / 2995.3 TFLOPS` |

### Three-Step Comparison Method
1. **Compare normalized efficiency first (`MBU %` and `MFU %`)**: If your accelerator has `beta_peak = 2,000 GB/s` and achieves `1,600 GB/s` (`80% MBU`) on `OP-B1`, your kernel software quality already matches B200 (`76%–81% MBU`). If MBU is `25%`, you have **3× pure software headroom** before hitting silicon limits.
2. **Audit Gate 2 launch overhead & graph replay**: For decode (`M = 1 ~ 32`), getting `host_launch_us < 10 us` and Graph Replay working often yields bigger end-to-end TPS gains than micro-tuning ALU instructions.
3. **Verify quantization scaling ratios**: Check whether `BF16 → FP8 → MXFP4` on `OP-A2` MoE Decode delivers near-theoretical speedups (B200 reference: `562.6 us → 301.0 us → 212.9 us`, 2.64×). Flat speedups usually indicate dequantization overhead exceeding bandwidth savings.

---

> Back to [Handbook Index](README.md) | See [30-Minute Vendor Quickstart](../../VENDOR_ONBOARDING.md)
