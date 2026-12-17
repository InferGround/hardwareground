# Chapter 1: LLM & Video Model Foundations (From Scratch)

> **English** | [中文版](../01-foundations.md) | [Handbook Index](README.md)
>
> This chapter explains how modern frontier LLMs and video diffusion transformers execute from a **hardware engineer's perspective** (matrix math, byte movement, cache locality, and synchronization), giving you the intuition behind every operator in HardwareGround.

---

## 1.1 How Do LLMs and Video Diffusion Models Actually Run?

### 1.1.1 The Two Phases of LLM Inference: Prefill vs. Decode

When a user sends a 2,000-token prompt to an LLM and receives a 500-token answer, the hardware executes two fundamentally different workloads:

| Dimension | **Prefill (Prompt Processing / First Token)** | **Decode (Autoregressive Token Generation)** |
| -- | -- | -- |
| **What it does** | Processes all `S` input tokens in parallel (`S = 2048 ~ 8192`), populates the historical **KV Cache**, and produces the 1st output token | Processes `1` new token per request (with batch size `B`, `M = B = 1 ~ 192`), reads the entire KV Cache + weights, and emits the next token |
| **Matrix shape** | In `D[M, N] = A[M, K] @ B[N, K]^T`, **`M` is large** (thousands) | **`M` is small** (`1` to a few dozen / low hundreds) |
| **Primary bottleneck** | **Compute-Bound** — weights loaded once are reused across thousands of tokens; governed by matrix compute throughput (`TFLOPS`) | **Memory-Bound** — tens of GB of weights & KV Cache must be streamed per step for very few FLOPs; governed by HBM bandwidth (`GB/s`) |
| **Latency sensitivity** | Drives **TTFT** (Time To First Token), tens to hundreds of ms | Drives **TPOT / TPS** (tokens/sec); single layers take tens of microseconds, making **host launch overhead (`< 20 us`) and static graphs** critical |

> **Key Takeaway**: Achieving 90% compute utilization in Prefill does **not** guarantee fast Decode (and vice versa). Every `shapes.toml` matrix explicitly tags `phase = "prefill"` vs. `"decode"` and `regime = "compute"` vs. `"memory"`.

### 1.1.2 How Video Generation Models (DiT + VAE) Differ from LLMs

In **`mxh3` (MiniMax-H3)**, generating a 5-second `1344×768` video with synchronized stereo audio consists of three stages:

```mermaid
flowchart LR
    Prompt["Text / Reference Image / Reference Video"] --> Enc["1. Multimodal Encoder<br/>Qwen3-VL-32B (TP=8)"]
    Enc --> DiT["2. Unified Multimodal DiT Denoising<br/>50 Layers × 50 Steps (Ulysses SP=8)<br/>Long Bidirectional Attention + Dense GEMM"]
    DiT --> VAE["3. Video & Audio VAE Decode<br/>ViT3D Decoder (Tile-Parallel=8)<br/>+ BigVGAN Audio Decoder"]
    VAE --> Video["Output: 24fps Video + 32kHz Stereo Audio"]
```

At the operator level, video DiT differs from LLMs in **four major ways**:
1. **Almost entirely Compute-Bound with huge sequences**: A single video latent grid packs `37,760` to `117,632` spatiotemporal tokens; even at `batch = 1` across 8 GPUs, each rank's linear projections still have `M = 4,720 ~ 14,704`.
2. **Bidirectional (Non-Causal) Attention**: Unlike LLM causal attention (lower triangular mask), every video patch attends to every other spatial-temporal patch across all frames — **2× the FLOPs** of causal attention at the same sequence length.
3. **AdaLN-Zero & 3D Axial RoPE instead of KV Cache & MoE**: Every DiT layer modulates activations conditioned on the denoising timestep `t` and modality tag (video / text / audio) via **AdaLN-Zero**, and encodes `(T, H, W)` coordinates with **Partial 3D Axial RoPE**.
4. **Ulysses Sequence Parallelism (SP=8)**: Ranks shard the sequence dimension (`seq / 8`) for GEMMs/norms, then perform an **All-to-All** transpose to shard the attention heads (`56 / 8 = 7` local heads over full `seq = 37,760`), run attention, and All-to-All back.

---

## 1.2 The Empirical Roofline Model: Evaluating Efficiency Fairly

Raw microseconds alone cannot tell you whether a kernel is well-optimized across different chips. HardwareGround Gate 3 uses the **Empirical Roofline Model**.

### 1.2.1 Empirically Measured Hardware Anchors (Not Datasheet Peaks)

Datasheet peaks assume ideal boost clocks and zero thermal throttling. Gate 3 measures **real physical anchors** on your own device before benchmarking any operator:

1. **Dual HBM Streaming Bandwidth Anchors (`beta_ro_peak` & `beta_rw_peak`, GB/s)**:
   - **Read-Only anchor `beta_ro_peak` (`RT-04`)**: Streams `>= 512 MiB` sequentially through compute cores (B200 empirical: `~6,740–6,820 GB/s`, ~85% of 8,000 GB/s theoretical). Used for weight-dominated read-heavy ops (`OP-A1`, `OP-A2`, `OP-A3`, `OP-A4`, `OP-B3`, `OP-B5`, `OP-C2`, `OP-C3`, `OP-C6`).
   - **Read-Write anchor `beta_rw_peak` (`RT-02` D2D copy)**: Copies a large device buffer (`read N + write N = 2N` bytes) via `rt_memcpy_async(..., HG_MEMCPY_D2D)`. Typically 10%–20% lower than pure read-only bandwidth on HBM stacks; used for read+write streaming ops (`OP-B1`, `OP-B2`, `OP-B4`, `OP-C1`, `OP-C4`, `OP-C5`, `OP-C7`, `OP-C8`, `OP-C9`).
2. **Minimum Dispatch / Graph-Replay Floor `t0` (us)**: Measured by replaying a minimal 64-byte D2D copy through `RT-02`/`RT-03`. Establishes the physical launch-latency floor for tiny decode shapes (`M = 1..16`).
3. **Empirical Matrix Throughput `F_peak` (TFLOPS)**: Measured by `OP-A1` large square GEMM (e.g., `8192×5120×5120`) in BF16 and FP8 (B200 empirical: `~1,635 TFLOPS` BF16 / `~3,000 TFLOPS` FP8).
4. **Empirical Inter-Device Bandwidth `B_comm` (GB/s) & Small-Message Latency**: Measured by `RT-05` between GPU 0↔1 (B200 NVLink empirical: `~708 GB/s` unidir, `~1,170 GB/s` bidir, `~3.6 us` 4 KB latency).

### 1.2.2 Arithmetic Intensity, Attainable Floor, MBU/MFU, and `L2_RESIDENT`

For an operator execution with minimum theoretical $\text{FLOPs}$, minimum memory traffic $\text{Bytes}$, bandwidth anchor $\beta_{\text{anchor}} \in \{\beta_{\text{ro}}, \beta_{\text{rw}}\}$, and median device latency $t$ (seconds):

- **Arithmetic Intensity**: $\text{AI} = \dfrac{\text{FLOPs}}{\text{Bytes}}$ (FLOP/Byte)
- **Hardware Ridge Point**: $\text{AI}_{\text{ridge}} = \dfrac{F_{\text{peak}}}{\beta_{\text{anchor}}}$
  - On B200: `~240 FLOP/Byte` (BF16) and `~441 FLOP/Byte` (FP8).
  - **MBU (Memory Bandwidth Utilization)** and **MFU (Model FLOPs Utilization)** are reported **unclamped** (never silently capped at `100%`):
    $$\text{MBU} = \frac{\text{Bytes} / t}{\beta_{\text{anchor}}} \times 100\%, \qquad \text{MFU} = \frac{\text{FLOPs} / t}{F_{\text{peak}}} \times 100\%$$
- **Attainable Time Floor & Bottleneck Attribution (`bound_by` & `Eff %`)**:
  $$t_{\text{floor}} = \max\!\left(t_0,\; \frac{\text{Bytes}}{\beta_{\text{anchor}}},\; \frac{\text{FLOPs}}{F_{\text{peak}}}\right), \qquad \text{Eff} = \frac{t_{\text{floor}}}{t} \times 100\%$$
  - **`launch_bound`**: $t_0$ dominates — the shape is so small (e.g., `M=1` RMSNorm) that hardware launch overhead dominates over HBM traffic. Don't misread a low MBU here as a bad kernel; check `Eff %` against `t0` instead.
  - **`memory_bound`**: $\text{Bytes}/\beta_{\text{anchor}}$ dominates — optimize fusion and 128-bit vectorized memory access.
  - **`compute_bound`**: $\text{FLOPs}/F_{\text{peak}}$ dominates — optimize SRAM tiling and tensor-unit occupancy.
  - **`l2_resident` (status `L2_RESIDENT`)**: Measured MBU exceeds `100%` because hot working sets stay inside on-chip L2/SRAM cache across replay iterations. Gate 3 reports the true >100% number explicitly rather than clamping it.

> **Practical Optimization Rule**:
> - For memory-bound ops (`RMSNorm`, `RoPE`, `AdaLN`, `SwiGLU`, `mHC`, Decode GEMM/MoE), saving arithmetic instructions barely helps — **fusing ops into one HBM read + one HBM write and using 128-bit vectorized loads/stores** is what pushes MBU from 25% to **75%–94%**.
> - For compute-bound ops (Prefill GEMM, DiT QKV/FC1, FlashAttention), tiling into on-chip SRAM to maximize reuse feeds tensor units to **85%–100% MFU**.

### 1.2.3 Host Gap (CPU Launch Bubble)

If a device kernel finishes in `10 us` while the CPU takes `15 us` to submit it, half of your chip sits idle. Gate 3 tracks both device-event latency $t_{\text{dev}}$ and host wall-clock latency $t_{\text{wall}}$:
$$\text{Host Gap} = \frac{t_{\text{wall}} - t_{\text{dev}}}{t_{\text{wall}}} \times 100\%$$
Large ops should stay below `5%`; tiny decode ops (`< 15 us`) eliminate host overhead via **Static Graph Replay** (§1.5.2).

---

## 1.3 Low-Precision Numeric Formats & Quantization (Bit-Level Guide)

Roughly **80% of Gate 1 accuracy failures** trace back to subtle misunderstandings of low-precision formats and scale encoding.

| ABI Enum | Width | Bit Layout (`s-e-m`) | Max Finite Value | Primary Role |
| -- | -- | -- | -- | -- |
| `HG_F32` | 32-bit | `1s + 8e + 23m` | $\pm 3.4 \times 10^{38}$ | Reduction accumulators (dot products, Softmax, RMS, Sinkhorn), scales, Video VAE Encoder |
| `HG_BF16` | 16-bit | `1s + 8e + 7m` | $\pm 3.39 \times 10^{38}$ | **Primary activation & residual format**: same exponent range as FP32 (overflow-resistant), ~3 decimal digits |
| `HG_FP16` | 16-bit | `1s + 5e + 10m` | $\pm 65504$ | Higher mantissa precision, prone to overflow; used in specific modules (e.g., `mxh3` ViT3D VAE) |
| `HG_FP8_E4M3` | 8-bit | `1s + 4e + 3m` (bias=7) | **$\pm 448.0$** (no Inf; `0x7F`/`0xFF` = NaN) | **Primary low-precision GEMM & KV Cache format**: 2× bandwidth & 2× compute vs. BF16 |
| `HG_UE8M0` | 8-bit | `0s + 8e + 0m` (bias=127) | $2^{-127} \sim 2^{+127}$ (`0xFF` = NaN) | **Power-of-two shared exponent scale**: byte $e$ represents exactly $2^{e - 127}$ |
| `HG_MXFP4` | 4-bit | `1s + 2e + 1m` (E2M1, 2 per byte) | **$\pm 6.0$** (16 discrete values) | **Ultra-compact MoE weights (`OP-A2`)**: 2× smaller than FP8 weights |

### 1.3.1 Block-32 Dynamic Quantization & UE8M0 Encoding (Must-Know)

Because FP8 E4M3 saturates at `448.0`, modern models (`dsv41f`, `glm53`, `hy4`, `mxh3` MXFP8) quantize activations in **contiguous groups of 32 channels sharing one UE8M0 exponent**:

Given 32 values $x_0, \dots, x_{31}$:
1. Compute group max absolute value with floor protection:
   $$\text{amax} = \max\left(\max_{i=0..31} |x_i|,\; 10^{-4}\right)$$
2. Compute the **ceiling power-of-two exponent** $e$ so scaled values never exceed `448.0`:
   $$e = \left\lceil \log_2\left(\frac{\text{amax}}{448.0}\right) \right\rceil, \quad \text{scale} = 2^e$$
3. Store `HG_UE8M0` byte: $\text{sf\_byte} = \text{clamp}(e + 127,\; 0,\; 254)$;
4. Quantize each element with saturation:
   $$q_i = \text{fp8\_e4m3\_sat}\left(x_i \cdot 2^{-e}\right)$$
5. Dequantize trivially:
   $$\hat{x}_i = \text{e4m3\_to\_f32}(q_i) \times 2^{\text{sf\_byte} - 127}$$

> **Common Pitfall**:
> - For any positive IEEE-754 float `s = safe_amax / 448.0f`, `(((bits - 1u) >> 23) + 1u) - 127u` computes $\lceil \log_2(s) \rceil$ exactly in integer bit ops without calling `log2f`/`ceilf`.
> - **Watch the sign!** `sf_byte` always stores the **positive dequantization scale** ($2^e$), whereas quantization multiplies by the reciprocal ($2^{-e}$).

### 1.3.2 Packed `HG_MXFP4` (E2M1) Nibble Convention

Two 4-bit elements are packed per byte (innermost `shape` and `stride` count **packed bytes `K / 2`**):
- **Even logical index `2i`** occupies the low nibble (`byte & 0x0F`);
- **Odd logical index `2i + 1`** occupies the high nibble (`(byte >> 4) & 0x0F`);
- E2M1 lookup table: bit 3 is sign (`1` = negative); bits `[2:0]` map to `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`.

---

## 1.4 Tensor Layouts, Strides & Load-Time Weight Repacking

### 1.4.1 General Strided Addressing (`hg_tensor_t`)

Every tensor descriptor supports arbitrary 1D–4D strides (e.g., views into packed QKV `[tokens, 21504]` or AdaLN modulation tables `[num_mod_rows, 6*H]`):
$$\text{elem\_offset}(i_0, i_1, i_2) = i_0 \cdot \text{stride}[0] + i_1 \cdot \text{stride}[1] + i_2 \cdot \text{stride}[2]$$
> **Important**: Strides are measured in **elements** (or packed bytes for `HG_MXFP4`), **not bytes**. Never hardcode `stride[0] == shape[1]`.

### 1.4.2 Why All GEMMs Use NT Layout (`D = A @ B^T`)

In `OP-A1`, `A[M, K]` and `B[N, K]` are both contiguous along the reduction dimension `K` in row-major memory — optimal for vectorized dot products and directly matching PyTorch `nn.Linear(K, N)` weight storage.

### 1.4.3 Load-Time Weight Repacking (`weight_repack_query` / `weight_repack`)

Hardware accelerators prefer chip-specific fractal/TMA/interleaved weight layouts. HardwareGround exposes a **cold-path repack hook**:
1. At weight-load time, the caller queries `weight_repack_query(src_w, op_kind, ...)`;
2. Return `out_data_bytes = 0, out_scale_bytes = 0` if no repack is needed;
3. Otherwise the caller allocates destination memory and runs `weight_repack` **once before Gate 3 timing begins**, ensuring zero layout-conversion tax in the hot path.

---

## 1.5 System-Level Essentials: Streams, Static Graphs & Multi-GPU Parallelism

### 1.5.1 Async Streams & Zero Hot-Path Allocation
- **Never block the CPU**: Operator entrypoints enqueue work onto `stream` (`< 20 us` host time) and return immediately — never call `stream_sync` inside a compute kernel wrapper.
- **Caller-Owned Workspace**: Never `malloc`/`free` inside hot-path operator launches. Report scratch requirements via `*_workspace(args, &bytes)`; Gate 2 enforces `mem_delta == 0 B` via `rt_mem_info`.

### 1.5.2 Static Graph Capture & Replay
In Decode, launching thousands of tiny kernels per second makes CPU dispatch a major bottleneck. **Static Graph** (CUDA Graph / ACL Graph / HIP Graph) records an execution DAG once and replays it with a single host submission.

> **Three Rules That Break Graph Capture (Enforced by Gate 2)**:
> 1. **No D2H sync inside kernels**: Never copy `expert_offsets`, `cu_seqlens`, or `seq_lens` back to the CPU to compute grid dimensions — launch a fixed upper-bound grid and let device threads read device pointers and exit early if out-of-range.
> 2. **No dynamic allocation** during capture.
> 3. **No dangling host stack pointers** passed to device kernels.

### 1.5.3 Multi-Device Parallelism Across 8 Accelerators

| Parallelism | Full Name | What Is Sharded | Core Collective | Used By |
| -- | -- | -- | -- | -- |
| **TP8** | Tensor Parallelism | Linear layer rows/columns across 8 ranks | `AllReduce` | Dense layers, Qwen3-VL text/vision encoders |
| **EP8** | Expert Parallelism | 384/256 MoE experts evenly across 8 ranks (48/32 per rank) | **`Dispatch` + `Combine` (`OP-A5`)** | `dsv41f`, `glm53`, `hy4` MoE layers |
| **Ulysses SP8** | Sequence Parallelism | Sequence dim (`seq/8`) for linear/norm; head dim (`H/8`) for attention | **`All-to-All` (`OP-C7`)** | `mxh3` long-sequence video DiT |

---

> Next: [Chapter 2: Target Model Architectures & Dataflows](02-models-architecture.md)
