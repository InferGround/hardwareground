# Chapter 3: Complete Reference for All 24 Primitives & Operators

> [中文版 (Chinese)](../03-operators-reference.md) | **English** | [Handbook Index](README.md)
>
> Your desk reference for every primitive and operator in `hg_abi.h`: **intuition, exact mathematical definition, tensor layout rules, common pitfalls, and Roofline tuning techniques**.  
> The executable ground truth for every formula lives in [`backends/cpu-ref/src/`](../../../backends/cpu-ref/src/).

---

## 3.1 Phase 0 Runtime Primitives (`RT-01 ~ RT-05`)

Phase 0 establishes your runtime foundation and can be certified independently before implementing any compute kernel.

### `RT-01` Memory & Workspace Management
- **Entrypoints**: `rt_malloc`, `rt_free`, `rt_malloc_host_pinned`, `rt_free_host_pinned`, `rt_mem_info`.
- **Critical Note**: Gate 2 calls `rt_mem_info(device_id, &free, &total)` before and after post-warmup launches and enforces `free_before - free_after == 0 B`. Initialize any hidden driver pools or caches during `backend_init` or the first warmup pass.

### `RT-02` Async Streams, Events & Memcpy
- **Entrypoints**: `rt_stream_create/destroy/sync`, `rt_event_create/destroy/record/elapsed_ms`, `rt_stream_wait_event`, `rt_memcpy_async`.
- **Critical Note**: `rt_memcpy_async` must support `H2D`, `D2H`, and `D2D` asynchronously on `stream`.

### `RT-03` Static Graph Capture & Replay
- **Entrypoints**: `rt_graph_capture_begin/end`, `rt_graph_instantiate`, `rt_graph_launch`, `rt_graph_destroy`, `rt_graph_node_count`.
- **Critical Note**: Gate 2 verifies 100× Graph Replay matches eager SHA-256 bit-for-bit; Gate 3 uses Graph Replay to measure clean device latency. Early bring-up backends may set `supports_graph = 0` temporarily, but production certification expects static graph support.

### `RT-04` Empirical HBM Read Bandwidth Probe (`beta_peak`)
- **Entrypoint**: `rt_probe_hbm_read_bw(device_id, bytes, iters, &out_gbs)`.
- **Mandatory Rules**:
  1. Stream `>= 512 MiB` (far larger than L2/LLC to avoid cache inflation);
  2. Read through **compute units** using wide vector loads (e.g., 128-bit) and reduce — **NEVER** use a DMA copy engine (`memcpy`), because real operators execute on compute cores.

### `RT-05` Multi-Device P2P Bandwidth & Small-Message Latency Probe (`B_comm`)
- **Entrypoint**: `rt_probe_p2p_bw(src_dev, dst_dev, bytes, iters, &out_result)`.
- Measures unidirectional GB/s, simultaneous bidirectional GB/s, and 4 KB small-message latency (us).

---

## 3.2 Phase 1 Group A: Heavy Compute & Multi-Device Collectives (`OP-A1 ~ OP-A5`)

### `OP-A1` Dense Quantized GEMM (`gemm_nt`)
- **Math (NT layout)**:
  $$D[m, n] = \sum_{k=0}^{K-1} \text{dequant}(A[m, k]) \cdot \text{dequant}(B[n, k]), \quad A \in \mathbb{R}^{M \times K},\; B \in \mathbb{R}^{N \times K},\; D \in \mathbb{R}^{M \times N}$$
- **Precisions**: BF16×BF16 → BF16 (FP32 accumulate); FP8 E4M3 with Block-32 UE8M0 scales (`A` per `(1, 32)`, `B` per `(32, 32)`).
- **Tuning**: Implement `weight_repack_query` / `weight_repack` to pre-pack `B` and its scales into native tensor-core layout at load time (excluded from Gate 3 timing). Cache compiled kernel handles & descriptors by `(M, N, K, dtype, ptr)` to keep host launch `< 20 us` (on B200, descriptor caching dropped launch overhead from `37 us` to `3.3–12.0 us`).

### `OP-A2` MoE Grouped GEMM (`moe_grouped_gemm`)
- **Math** (for each local expert $e \in [0, E-1]$ spanning rows $[s_e, t_e)$ from `expert_offsets`):
  1. `gate_up = X[s_e:t_e] @ W_gate_up[e]^T` (`[M_e, 2*I]`, split or interleaved-8 when `HG_LAYOUT_MOE_INTERLEAVED`);
  2. **Clamped SwiGLU**: $\text{act} = \text{silu}(\min(\text{gate}, L)) \cdot \min(\text{up}, L)$, with $L = \text{swiglu\_limit} = 10.0$;
  3. `out[s_e:t_e] = act @ W_down[e]^T` (`[M_e, H]`).
- **Supported dtypes**: `BF16`, `FP8×FP8`, and `FP8×MXFP4` (2.6× faster decode on B200: `562.6 us → 212.9 us`).
- **Critical Pitfall**: **Never** copy `expert_offsets` back to the host to launch `E` separate GEMMs in a CPU loop — that breaks Static Graph Capture! Instead, pad/scatter active tokens on-device into aligned buckets (e.g., 128-row alignment) and launch persistent grouped GEMM kernels with zero D2H sync.

### `OP-A3` Sparse MLA Prefill & Decode (`mla_prefill` / `mla_decode`)
- **Pipeline**: Optional Q Per-Head RMSNorm (`eps = 1e-20`) → **Interleaved** RoPE on trailing 64 dims `[448..512)` → Sparse Top-512 + `sliding_window = 128` causal attention over shared 528B paged KV cache (`[512B FP8 | 16B UE8M0]`) with optional `attn_sink` → **Conjugate RoPE (`-sin`)** on output `O` trailing 64 dims.
- **Tuning Lesson**: Vectorize Q pre-processing and O post-processing with 128-bit (`uint4`) loads/stores (on B200, vectorizing pre/post cut `mla_prefill_packed2048` from `442 us / 44.9% MBU` to **`262 us / 75.5% MBU`**).

### `OP-A4` Sparse Indexer & Candidate Chain (`indexer_topk` / `candidate_chain`)
- **Indexer**: For each query `t` and key `j` in `[start[t], end[t])`:
  $$\text{score}(t, j) = \sum_{h=0}^{31} \text{ReLU}(Q[t, h, :] \cdot K[j, :]) \cdot (W[t, h] \cdot \text{softmax\_scale} \cdot \text{head\_scale})$$
  Outside `[start, end)` is $-\infty$; select `top_k = 512` (tie → lower index, `-1` padding).
- **Candidate Chain**: Block-8 max-reduce (forcing $+\infty$ on the last valid block), select Top-2048 blocks, compact to Top-512 tokens.
- **Tuning Lesson**: Compute `Q @ K^T` as a Tensor Core GEMM `((sq*32), skv, 128)` rather than scalar loops (delivered a **13× speedup** on B200: `757 us → 58 us`).

### `OP-A5` EP8 Dispatch & Combine (`ep_create/destroy/selftest/dispatch/combine`)
- Dispatches tokens across 8 ranks ordered by `(local_expert asc, src_token_global asc, slot asc)` with `128`-row expert alignment; combines expert outputs weighted by `topk_weights` in ascending rank/slot order for deterministic SHA-256 parity.
- Gate 2 spawns **8 independent OS processes** bound to 8 physical devices to validate concurrent multi-process execution.

---

## 3.3 Phase 1 Group B: Fused Memory-Bound & Control Ops (`OP-B1 ~ OP-B5`)

### `OP-B1` Fused Residual + RMSNorm + Dynamic Block Quantization (`rmsnorm_quant`)
- **Math**:
  1. Optional residual add: $x' = \text{round\_dtype}(x + \text{residual})$, write `residual_out`;
  2. $\text{rstd} = (\frac{1}{D}\sum x'_j{}^2 + \varepsilon)^{-1/2}$ in FP32;
  3. $y_{\text{norm}}[j] = x'_j \cdot \text{rstd} \cdot (w_j \cdot \text{out\_scale})$ (write `y_origin` if non-NULL);
  4. If `y->dtype == HG_FP8_E4M3`: Block-32 quantization (§1.3.1) writing `y` and `UE8M0` `scale_data`.
- **High-MBU Recipe**: Load 8×BF16 per thread via 128-bit `uint4`, assign **4 lanes per group-32** (2-instruction warp-shuffle `amax` reduction, zero SMEM conflicts), pack 8×FP8 into 64-bit `uint2` stores, keep row values in registers, and use a **single block barrier** (lifted B200 from `306 us / 18% MBU` to **`73.6 us / 75.9% MBU`** at `D=5120` and **`83.0 us / 81.3% MBU`** at `D=6144`).

### `OP-B2` KV Norm + YaRN RoPE + Paged KV Write (`kv_norm_rope_write`)
- RMSNorm over `[N, 1, 512]`, **Interleaved** RoPE on trailing 64 dims `[448..512)` (`(2j, 2j+1)` pairs), optional Block-32 FP8+UE8M0 cast-back into **528-byte** paged slots `[512B FP8 | 16B UE8M0]`.

### `OP-B3` MoE Router Gate (`moe_router_gate`)
- `logit[e] = W[e] · x[t]`, $\text{score}[e] = \sqrt{\text{softplus}(\text{logit}[e])}$.
- **Crucial Rule**: Rank descending by **`score[e] + bias[e]`** (tie → lower `e`), then normalize weights using the **unbiased `score[e]`** scaled by `route_scale` (`1.5` for `dsv41f`).

### `OP-B4` mHC / iHC Mixing & Sinkhorn-20 (`mhc_pre_mix` / `mhc_post_mix`)
- `pre = sigmoid(in[0..4]*s0 + b[0..4]) + eps`, `post = sigmoid(in[4..8]*s1 + b[4..8]) * 2.0`, `comb = in[8..24]*s2 + b[8..24]` (`4×4`).
- **Sinkhorn-20 Exact Rule**:
  - **Iter 0**: Row softmax (**no `eps` in denominator**), then **add `+ eps` to every entry**, then column normalize `/(col_sum + eps)`;
  - **Iters 1–19**: Alternating row normalize `/(row_sum + eps)` and column normalize `/(col_sum + eps)`.
- `pre_mix`: `out[t, h] = sum_m pre[t, m] * x_trunk[t, m, h]`.
- `post_mix`: `out_trunk[t, m, h] = post[t, m] * layer_out[t, h] + sum_j comb[t, j, m] * residual[t, j, h]` (achieves **`92.1%–94.3% MBU` / `6,424 GB/s`** on B200!).

### `OP-B5` Device Sampling & Greedy Top-2 (`sampling_top2` / `sampling_sample`)
- `sampling_top2`: Strict `>` ascending scan for `top1` (tie → lowest index) and `top2` (excluding `top1`, `-1` if absent), plus `nonfinite` count.
- `sampling_sample`: Temperature scaling → optional grammar `bitmask` (`-inf` for 0 bits) → Top-K / Top-P / Min-P filtering → multinomial draw via `uniform_draws` or device RNG.

---

## 3.4 Phase 2 LLM Multimodal & Speculative Extensions (`OP-C1 ~ OP-C3`)

### `OP-C1` Engram Gate (`engram_gate`)
- If `image_mask != NULL && image_mask[t] != 0`: passthrough `out[t, m, :] = hidden[t, m, :]`.
- Otherwise:
  $$\text{dot} = \left(\sum_d x_d w_d k_d\right) \text{rstd}_x \text{rstd}_k H^{-1/2}, \quad \text{signed} = \sqrt{\max(|\text{dot}|, \text{clamp})} \cdot \text{sign}(\text{dot}), \quad \text{out}_d = \text{bf16}(x_d + \sigma(\text{signed}) v_d)$$

### `OP-C2` 3-Layer Draft Confidence Head (`draft_confidence`)
- $\text{acc} = x_0[i] \cdot w[0..E) + (\text{has\_markov} ?\; x_1[i] \cdot w[E..E+R) : 0)$, $\text{out}[i] = \sigma(\text{clamp}(\text{acc}/\text{temp}, -60, 60))$ in FP32.

### `OP-C3` Vision Tower 2D RoPE & Varlen Attention (`vision_rope_2d` / `vision_attn_varlen`)
- **Two RoPE Conventions — Do Not Confuse Them!**
  - **Interleaved `(2j, 2j+1)`**: Used by `OP-A3` MLA & `OP-B2` KV Norm.
  - **NeoX Half-Split `(d, d + half)`**: Used by **`OP-C3a` Vision 2D RoPE** and **`OP-C5` Video 3D RoPE**:
    $$y_d = x_d c_d - x_{d+\text{half}} s_d, \qquad y_{d+\text{half}} = x_{d+\text{half}} c_d + x_d s_d$$
- Out-of-bounds `cos_sin_cache` positions in `OP-C3a` must write zero; `OP-C3b` runs non-causal varlen attention (`16×64`) over `cu_seqlens`.

---

## 3.5 Phase 2 Video Model Extensions (`OP-C4 ~ OP-C9`, `mxh3/v1`)

### `OP-C4` Multimodal AdaLN-Zero (`adaln_modulate` & `adaln_gate_residual`)
- `adaln_modulate`: If `do_rmsnorm != 0`, $x_n = \text{bf16}(x_{r,j} \cdot \text{rstd}_r \cdot w_j)$ else $x_n = x_{r,j}$; then:
  $$y_{r,j} = \text{bf16}\big(x_n \cdot (1 + \text{scale}_{\text{idx}[r], j}) + \text{shift}_{\text{idx}[r], j}\big)$$
- `adaln_gate_residual`:
  $$\text{out}_{r,j} = \text{bf16}\big(\text{residual}_{r,j} + \text{bf16}(\text{gate}_{\text{idx}[r], j} \cdot \text{other}_{r,j})\big)$$

### `OP-C5` Fused Per-Head QK-RMSNorm + Partial 3D Axial RoPE (`qknorm_rope_3d`)
- Runs Q and K per-head RMSNorm over full `head_dim` (`eps = 1e-5`), then applies NeoX half-split RoPE on `[0, rot_dim)` via `positions[t]` lookup into `cos_sin_cache`, leaving `[rot_dim, head_dim)` untouched (DiT: `D=128, rot=96`; ViT3D VAE: `D=64, rot=48`). Must honor arbitrary row/head strides for in-place packed QKV `[tokens, 21504]`.

### `OP-C6` Bidirectional / Causal Packed Varlen Attention (`dit_attn_varlen`)
- Supports `head_dim = 128` (DiT bidirectional BF16/FP8 `S=37760`, Qwen3-VL causal GQA `8:1`) and `head_dim = 64` (ViT3D VAE `B=4, S=1797, H=32`).
- In FP8 mode, fold `descale_q * descale_k` into `softmax_scale`, multiply normalized output by `descale_v`, and emit `HG_BF16`. Must handle non-multiple-of-64 segment lengths (like `1797`) with zero D2H sync.

### `OP-C7` Ulysses SP8 Pack, NVLink All-to-All & Head Merge (`ulysses_*`)
1. `ulysses_pack_qkv`: strided `[local_rows, H, D]` Q/K/V → `[W, local_rows, H/W, 3, D]` destination-major BF16.
2. `ulysses_a2a`: equal-split `W`-rank all-to-all (`send[W, chunk] → recv[W, chunk]`), validated across **8 concurrent OS processes** in Gate 2.
3. `ulysses_merge_heads`: `[W, local_rows, H/W, D]` → contiguous `[local_rows, H, D]`.

### `OP-C8` Dense Fused SwiGLU + Optional MXFP8 `SWIZZLE_32_4_4` Quantization (`swiglu_quant`)
- Computes $y = \text{bf16}(\text{silu}(\text{gate})) \cdot \text{up}$ from `gate_up[rows, 2*FFN]`.
- When `out->dtype == HG_FP8_E4M3` and `swizzle_32_4_4 = 1`, zero-pads scale buffer to `ceil(rows/128)*128 × ceil(kb/4)*4` (`kb = FFN/32`, `kb_tiles = ceil(kb/4)`) and places block `(r, b)` at:
  ```c
  int64_t tile_r    = r / 128;      int64_t in_r = r % 128;
  int64_t row_group = in_r % 32;    int64_t quad = in_r / 32;
  int64_t tile_c    = b / 4;        int64_t in_c = b % 4;
  int64_t offset    = ((tile_r * kb_tiles + tile_c) * 32 + row_group) * 16
                      + quad * 4 + in_c;
  ```

### `OP-C9` Video VAE Temporal-Isolated GroupNorm + Optional SiLU (`temporal_groupnorm_silu`)
- Operates on `[T, C, spatial]` (`F32` or `BF16`, `G = 32, eps = 1e-6`), computing mean and variance **independently per `(t, group)`** (recommend FP64 accumulators for large spatial maps) followed by affine `(weight, bias)` and optional `SiLU`. Vectorizing `F32` with `float4` delivered a **3.16× speedup** on B200 (`186 us → 59.0 us / 2,415 GB/s`).

---

> Next: [Chapter 4: ABI Integration, 3-Gate Certification & Troubleshooting Playbook](04-abi-verification-and-debugging.md)
