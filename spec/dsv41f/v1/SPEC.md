# HardwareGround Specification: `dsv41f/v1`

> **Model Target**: DeepSeek-V4.1-Flash (`dsv41f`)  
> **ABI Header**: [`hg_abi.h`](hg_abi.h) (Pure C99, `HG_ABI_VERSION = 0x00010000`)  
> **Acceptance Shapes**: [`shapes.toml`](shapes.toml)

---

## 1. ABI Contract Rules

1. **Single Exported Symbol**: A backend shared library (`libhg_<vendor>.so`) must export `const hg_vtable_t* hg_get_vtable(uint32_t abi_version)`. Unimplemented optional operators must have their vtable slots set to `NULL` (verified as `SKIPPED` by `hg-verify`).
2. **Pure POD Boundary**: All public descriptors use fixed-width integers, pointers, and plain structs. No C++ STL containers, CUDA types, PyTorch `at::Tensor`, or Python types may cross the boundary.
3. **Caller-Owned Memory**: All tensor allocations and hot-path `workspace` buffers are allocated via `rt_malloc` and owned by the caller (`hg-verify` or `InferGround`). Hot-path kernel launches (`RT-01` checked before/after warmup) must allocate **0 bytes** implicitly.
4. **Explicit Stream & Error Reporting**: Every compute/memory operator receives `void* stream` explicitly and returns `int32_t` (`hg_status_t`), setting a thread-local diagnostic message readable via `vtable->last_error()` on failure.
5. **Packed Sub-byte Convention (`HG_MXFP4`, `HG_INT4`)**: Along the innermost packed dimension, shape and stride are counted in packed bytes (`K / 2` for `K` logical elements). Even logical index `2i` occupies bits `[3:0]` (low nibble), and odd index `2i+1` occupies bits `[7:4]` (high nibble).

---

## 2. Phase 0 Runtime Primitives (`RT-01` .. `RT-05`)

- **`RT-01` Memory & Workspace**: `rt_malloc`, `rt_free`, `rt_malloc_host_pinned`, `rt_free_host_pinned`, `rt_mem_info`.
- **`RT-02` Async Stream & Events**: `rt_stream_create/destroy/sync`, `rt_event_create/destroy/record/elapsed_ms`, `rt_stream_wait_event`, `rt_memcpy_async`.
- **`RT-03` Static Graph Capture & Replay**: `rt_graph_capture_begin`, `rt_graph_capture_end`, `rt_graph_instantiate`, `rt_graph_launch`, `rt_graph_destroy`, `rt_graph_node_count`.
- **`RT-04` Streaming Read Bandwidth Probe (`beta_peak`)**: Reads `>= 512 MiB` device memory sequentially through compute units (NOT DMA copy engine) to prevent L2/cache inflation and reports empirical GB/s. `hg-verify` takes the median of 3 runs as `beta_peak`.
- **`RT-05` Multi-GPU Interconnect Probe**: Measures unidirectional/bidirectional P2P bandwidth and 4 KB small-message latency across device pairs.

---

## 3. Phase 1 Operator Semantics (`OP-A1`..`OP-A5`, `OP-B1`..`OP-B5`)

### `OP-A1` Dense Quantized GEMM
Computes `D[M, N] = A[M, K] @ B[N, K]^T` (NT layout).
- **BF16**: `A, B` in `HG_BF16`, `D` in `HG_BF16` or `HG_F32`.
- **FP8 UE8M0 Block (32x32)**: `A` in `HG_FP8_E4M3` with per-`(1, 32)` scales (`[M, K/32]` `HG_UE8M0`/`HG_F32`, or TMA-packed `[M, K/128]` `HG_I32`); `B` in `HG_FP8_E4M3` with per-`(32, 32)` scales (`[ceil(N/32), K/32]`, or repacked per-row TMA-aligned via `weight_repack`).
- **UE8M0 Exponent Decoding**: A byte `e` in `HG_UE8M0` represents scale `2^(e - 127)` (`0xFF` is reserved NaN and invalid).
- **Roofline Model**:
  - `flops = 2 * M * N * K`
  - `bytes = M * K * elem(A) + N * K * elem(B) + M * N * elem(D) + scale_bytes`

### `OP-A2` MoE Grouped GEMM
48 local experts per rank (`EP8` of 384 routed experts), `K=5120`, `I=2304`. For each local expert `e` spanning rows `[offsets[e], offsets[e+1])`:
1. `gate_up = X_e @ W_gate_up[e]^T` (`[M_e, 2*I]`), split into `gate` (`[0..I)`) and `up` (`[I..2*I)`) (or interleaved-8 layout when `layout_tag == HG_LAYOUT_MOE_INTERLEAVED`).
2. `act = silu(clamp(gate, max=swiglu_limit)) * clamp(up, max=swiglu_limit)` where `swiglu_limit = 10.0`.
3. `out_e = act @ W_down[e]^T` (`[M_e, K]`).
- **Roofline Model**: `flops = 2 * T * (3 * H * I)`, `bytes = active_experts_weight_bytes + T * (H * elem(X) + H * elem(Out))`.

### `OP-A3` Sparse MLA Prefill & Decode
- `n_heads = 64`, `n_kv_heads = 1`, `head_dim = 512`, `rope_dim = 64` (applied to trailing dims `[448, 512)` in interleaved `(2j, 2j+1)` pairs).
- Optional RMSNorm on `Q` (`rms_norm_eps = 1e-20`), interleaved RoPE on `Q`, causal + sparse `topk = 512` (plus local `sliding_window = 128`), optional `attn_sink` denominator term `exp(sink[h])`, conjugate RoPE (`-sin`) on output `O`'s trailing 64 dims.
- **Roofline Model**:
  - Prefill FLOPs: `~4 * sum_q(eff_kv_len) * n_heads * head_dim`
  - Decode bytes: `total_q * avg_eff_kv * kv_bytes_per_token + q_out_bytes`

### `OP-A4` Sparse Indexer & Candidate Chain
- **Indexer**: `dot_h(q, k_j) = sum_d dequant(q[t, h, d]) * dequant(k[j, d])`; `score(t, j) = sum_h relu(dot_h) * (w[t, h] * softmax_scale * head_scale)`; valid range `[start[t], end[t])`, else `-inf`; outputs top-`512` ascending indices (`-1` pad, tie -> lower index).
- **Candidate Chain**: Max-reduce over blocks of size 8 (forcing `+inf` on the last valid block), top-`2048` blocks, compact token selection of top-`512`.

### `OP-A5` EP Dispatch & Combine
- `num_ranks = 8`, contiguous expert placement (`expert e` on rank `e / (E / R)`).
- Expanded layout ordered by `(local_expert ascending, src_token_global ascending, slot ascending)` with `expert_alignment = 128`.
- Combine sums token's expanded rows per rank, then across ranks in ascending rank order, plus optional bias.

### `OP-B1` RMSNorm + Dynamic Block Quantization
Given `x[M, D]`, `w[D]`, optional `residual[M, D]`, `eps = 1e-20`:
1. If `residual != NULL`: `x' = round_dtype(x + residual)`, write `residual_out = x'`; else `x' = x`.
2. `rstd = rsqrt(mean(x'^2) + eps)` in FP32.
3. `y_norm[j] = x'[j] * rstd * (w[j] * out_scale)`. Write `y_origin` if non-NULL.
4. If `y->dtype == HG_FP8_E4M3`: per `group_size` (32) channels, `amax = max(max_abs(round_dtype(y_norm[g])), 1e-4)`, `exp = ceil(log2(amax / 448.0))` (or exact `amax / 448.0` if `!round_sf_ue8m0`), quantize `y[g] = fp8_e4m3_sat(y_norm[g] * 2^(-exp))` and store UE8M0 byte `exp + 127` (or `2^exp` in FP32).
- **Roofline Model**: `bytes = (read(x) + read(residual?) + write(residual_out?) + write(y) + write(y_origin?) + write(sf?))` (weights cached in L2/regs, counted once).

### `OP-B2` KV Norm + YaRN RoPE + Paged KV Write
- RMSNorm over `[N, 1, 512]` with `weight[512]` and `eps=1e-20`.
- Interleaved RoPE on dims `[448, 512)` using `cos_sin_cache[pos, 0..32]` and `[32..64]`.
- Optional per-32 E4M3 + UE8M0 cast-back and token-interleaved 528-byte paged cache store (`[512 e4m3 | 16 ue8m0]`).

### `OP-B3` MoE Router Gate
- `logit = W[e] @ x[t]^T` (`E=384, H=5120`), `score[e] = sqrt(softplus(logit))`.
- Rank by `score[e] + bias[e]` descending (tie -> lower `e`); select top-`6`.
- `topk_weights[j] = score[e_j] / sum(score[e_0..5]) * 1.5`.

### `OP-B4` mHC Mixing & Sinkhorn-20
- `pre = sigmoid(in[0..4]*s0 + b[0..4]) + 1e-6`, `post = sigmoid(in[4..8]*s1 + b[4..8]) * 2.0`, `comb = in[8..24]*s2 + b[8..24]`.
- Sinkhorn-20 on `4x4` `comb`: row softmax (no eps in denom, add `1e-6` after), col norm `(sum + 1e-6)`, then 19 iterations of row/col norm `(sum + 1e-6)`.
- `pre_mix`: `out[t, h] = sum_m pre[t, m] * x_trunk[t, m, h]`.
- `post_mix`: `out_trunk[t, m, h] = post[t, m] * layer_out[t, h] + sum_j comb[t, j, m] * residual[t, j, h]`.

### `OP-B5` Device Sampling & Greedy Top-2
- `sampling_top2`: Strict `>` ascending scan for `top1` (tie -> lowest index) and `top2` (excluding `top1`, `-1` if absent), plus finite check count `nonfinite`.
- `sampling_sample`: Temperature scaling, optional grammar bitmask (`-inf` for zero bits), Top-K / Top-P / Min-P filtering, and multinomial draw using `uniform_draws` (or device RNG).

---

## 3.1 Phase 2 Optional Extension Operators (`OP-C1`..`OP-C3`)

Phase 2 slots are appended at the end of `hg_vtable_t` with backward-compatible zero-padding (`Phase 1` vendor `.so` binaries with shorter `struct_size` or `NULL` slots load cleanly and report `SKIPPED` unless explicitly selected via `--ops`):

### `OP-C1` Engram Gate (`hg_engram_gate_args_t`)
- Inputs: `x[T, hc_mult, H]` (`HG_BF16`), `k[T, hc_mult, H]` (`HG_BF16`), `v[T, H]` (`HG_BF16`), `weight_fused[hc_mult, H]` (`HG_F32`, pre-multiplied `key_norm_w * q_norm_w`), optional `image_mask[T]` (`HG_I32`).
- Semantics (per `(t, m)`):
  - If `image_mask != NULL && image_mask[t] != 0`: `out[t, m, :] = x[t, m, :]` (passthrough).
  - Else: `rstd_x = rsqrt(mean(x^2) + eps)`, `rstd_k = rsqrt(mean(k^2) + eps)`, `dot = (sum_d x_d * w_d * k_d) * rstd_x * rstd_k * H^(-0.5)`, `signed_val = sqrt(max(|dot|, clamp)) * sign(dot)`, `out[t, m, d] = bf16(x[t, m, d] + sigmoid(signed_val) * v[t, d])`.

### `OP-C2` 3-Layer Draft / DFlash Confidence Head (`hg_draft_confidence_args_t`)
- Inputs: `x0[N, n_embed]` (`HG_BF16`), optional `x1[N, markov_rank]` (`HG_BF16` when `has_markov_emb != 0`), `weight[n_embed + markov_rank]` (`HG_BF16`).
- Semantics (per row `i`): `acc = x0[i] . weight[0..n_embed) + (has_markov_emb ? x1[i] . weight[n_embed..n_embed+markov_rank) : 0)`, `out[i] = sigmoid(clamp(acc / temperature, -60.0, 60.0))` in `HG_F32`.

### `OP-C3` Vision Tower (2D NeoX RoPE + Varlen Non-Causal Attention)
- **`OP-C3a` (`hg_vision_rope_2d_args_t`)**: NeoX split-half 2D rotary (`interleaved = 0`, pairing `(d, d + half)` for `d in [0, half)`), using `cos_sin[pos, 0..half)` and `[half..dim)`, writing zeros for out-of-bounds positions.
- **`OP-C3b` (`hg_vision_attn_args_t`)**: Non-causal (`is_causal = 0`) varlen multi-head attention over packed sequences delimited by `cu_seqlens[B + 1]` (`HG_I32`), `q/k/v/out[total_tokens, n_heads, head_dim]` (`HG_BF16`), `softmax_scale = head_dim^(-0.5)`.

### `OP-C4`..`OP-C9` Video Model Extensions (`mxh3/v1`)
Appended after `OP-C3` in `hg_vtable_t` with backward-compatible zero-padding (see [`../../mxh3/v1/SPEC.md`](../../mxh3/v1/SPEC.md) for full math and shapes):
- **`OP-C4`**: Multimodal AdaLN-Zero (`adaln_modulate`, `adaln_gate_residual`).
- **`OP-C5`**: Fused Per-Head QK-RMSNorm + Partial 3D Axial RoPE (`qknorm_rope_3d`).
- **`OP-C6`**: Bidirectional / Causal Packed Varlen Attention (`dit_attn_varlen`, `D=128/64`, BF16 & per-tensor FP8-E4M3, GQA).
- **`OP-C7`**: Ulysses Sequence-Parallel QKV Pack, Equal-Split NVLink All-to-All & Head Merge (`ulysses_pack_qkv`, `ulysses_a2a`, `ulysses_merge_heads`).
- **`OP-C8`**: Dense Fused SwiGLU + Optional MXFP8 `SWIZZLE_32_4_4` Block-32 Quantization (`swiglu_quant`).
- **`OP-C9`**: Video VAE Temporal-Isolated GroupNorm + Optional SiLU (`temporal_groupnorm_silu`).

---

## 4. Three Automated Acceptance Gates (`hg-verify`)

1. **Gate 1 (Correctness & Negatives & Determinism)**:
   - Numerical parity vs `cpu-ref`: BF16 (`cos >= 0.9999`, `rel_L2 <= 1e-2`), FP8 (`cos >= 0.999`, `rel_L2 <= 3e-2`), FP4 (`cos >= 0.995`, `rel_L2 <= 8e-2`), discrete indices exact match.
   - Negative tests: mismatched `K` -> `HG_ERR_SHAPE`, insufficient workspace -> `HG_ERR_WORKSPACE`, null pointer -> `HG_ERR_INVALID`, unsupported dtype -> `HG_ERR_UNSUPPORTED` (with non-empty `last_error()`).
   - Determinism: `deterministic=1`, 3 repeated runs produce identical SHA-256 bytes.
2. **Gate 2 (System Compliance)**:
   - Hot-path memory delta `== 0 B` (via `RT-01` `rt_mem_info` before/after post-warmup calls).
   - Host launch latency mean `< 20 us` over 100 async submissions.
   - Static Graph Capture + 100x Replay matches Eager output.
   - 8-process EP8 concurrency (`OP-A5`) without deadlock or context corruption.
   - `ldd` zero `libpython` / `libtorch` (and for `b200`: zero `libcublas` / `libcublasLt`).
3. **Gate 3 (Measured Roofline)**:
   - Benchmarks empirical `beta_peak` (`RT-04`), `F_peak` (`OP-A1` large `8192x5120x5120`), `B_comm` (`RT-05`).
   - Measures median kernel latency over 100 Graph-Replay iterations after 20 warmups.
   - Reports MBU (`bytes / (t * beta_peak)`) and MFU (`flops / (t * F_peak)`) + Host Gap (`< 5%`).
