#include "hg_b200_common.hpp"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace hg_b200 {

namespace {

#define HG_CUDA_C_CHECK(call)                                                    \
    do {                                                                         \
        cudaError_t err_ = (call);                                               \
        if (err_ != cudaSuccess) {                                               \
            return failf(HG_ERR_BACKEND, "CUDA error (%s): %s",                  \
                         #call, cudaGetErrorString(err_));                       \
        }                                                                        \
    } while (0)

__device__ __forceinline__ float c_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

/* ========================================================================= *
 * OP-C1: Engram Gate (128-bit uint4 vectorized, single __syncthreads())
 * ========================================================================= */

__global__ void engram_gate_vec8_kernel(
    const uint16_t* __restrict__ hidden_ptr,
    const uint16_t* __restrict__ kv_ptr,
    const float* __restrict__ wf_ptr,
    const uint8_t* __restrict__ image_mask,
    uint16_t* __restrict__ out_ptr,
    int64_t tokens, int64_t hc, int64_t hidden,
    int64_t h_s0, int64_t h_s1,
    int64_t kv_s0, int64_t kv_s1,
    int64_t wf_s0,
    int64_t mask_s0,
    int64_t out_s0, int64_t out_s1,
    float eps, float clamp_value) {
    /* 1 block (256 threads = 8 warps) per (token, stream). */
    const int64_t s = blockIdx.x;
    const int64_t t = blockIdx.y;
    if (s >= hc || t >= tokens) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    constexpr int kWarps = 8;

    const uint16_t* __restrict__ x_row = hidden_ptr + t * h_s0 + s * h_s1;
    uint16_t* __restrict__ o_row = out_ptr + t * out_s0 + s * out_s1;
    const int64_t h8 = hidden >> 3;

    if (image_mask != nullptr && image_mask[t * mask_s0] != 0) {
        if (o_row != x_row) {
            const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x_row);
            uint4* __restrict__ ov = reinterpret_cast<uint4*>(o_row);
            for (int64_t iv = tid; iv < h8; iv += blockDim.x) {
                ov[iv] = __ldg(xv + iv);
            }
        }
        return;
    }

    const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x_row);
    const uint4* __restrict__ kv = reinterpret_cast<const uint4*>(kv_ptr + t * kv_s0 + s * kv_s1);
    const uint4* __restrict__ vv = reinterpret_cast<const uint4*>(kv_ptr + t * kv_s0 + hc * kv_s1);
    const float4* __restrict__ wv = reinterpret_cast<const float4*>(wf_ptr + s * wf_s0);
    uint4* __restrict__ ov = reinterpret_cast<uint4*>(o_row);

    float sq_x = 0.0f;
    float sq_k = 0.0f;
    float raw = 0.0f;

    for (int64_t iv = tid; iv < h8; iv += blockDim.x) {
        const uint4 xw = __ldg(xv + iv);
        const uint4 kw = __ldg(kv + iv);
        const float4 w0 = __ldg(wv + iv * 2);
        const float4 w1 = __ldg(wv + iv * 2 + 1);
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xw);
        const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
        const float wf_arr[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float xf = __bfloat162float(xb[u]);
            const float kf = __bfloat162float(kb[u]);
            sq_x = fmaf(xf, xf, sq_x);
            sq_k = fmaf(kf, kf, sq_k);
            raw = fmaf(xf * wf_arr[u], kf, raw);
        }
    }

    __shared__ float s_sqx[kWarps];
    __shared__ float s_sqk[kWarps];
    __shared__ float s_raw[kWarps];

    sq_x = c_warp_sum(sq_x);
    sq_k = c_warp_sum(sq_k);
    raw = c_warp_sum(raw);
    if (lane == 0) {
        s_sqx[warp_id] = sq_x;
        s_sqk[warp_id] = sq_k;
        s_raw[warp_id] = raw;
    }
    __syncthreads();

    float tot_sqx = (lane < kWarps) ? s_sqx[lane] : 0.0f;
    float tot_sqk = (lane < kWarps) ? s_sqk[lane] : 0.0f;
    float tot_raw = (lane < kWarps) ? s_raw[lane] : 0.0f;
    tot_sqx = c_warp_sum(tot_sqx);
    tot_sqk = c_warp_sum(tot_sqk);
    tot_raw = c_warp_sum(tot_raw);

    const float inv_h = 1.0f / static_cast<float>(hidden);
    const float rstd_x = rsqrtf(tot_sqx * inv_h + eps);
    const float rstd_k = rsqrtf(tot_sqk * inv_h + eps);
    const float dot = tot_raw * rstd_x * rstd_k * rsqrtf(static_cast<float>(hidden));
    const float mag = sqrtf(fmaxf(fabsf(dot), clamp_value));
    const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
    const float g = 1.0f / (1.0f + expf(-(mag * sgn)));

    for (int64_t iv = tid; iv < h8; iv += blockDim.x) {
        const uint4 xw = __ldg(xv + iv);
        const uint4 vw = __ldg(vv + iv);
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xw);
        const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vw);
        uint4 ow{};
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ow);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            ob[u] = __float2bfloat16_rn(fmaf(g, __bfloat162float(vb[u]), __bfloat162float(xb[u])));
        }
        ov[iv] = ow;
    }
}

/* ========================================================================= *
 * OP-C2: 3-Layer Draft / DFlash Confidence Head
 * ========================================================================= */

__global__ void draft_confidence_kernel(
    const uint16_t* __restrict__ x0_ptr,
    const uint16_t* __restrict__ x1_ptr,
    const uint16_t* __restrict__ w_ptr,
    float* __restrict__ out_ptr,
    int64_t n, int64_t n_embed, int64_t markov_rank,
    int64_t x0_s0, int64_t x1_s0, int64_t out_s0,
    float inv_temp, bool has_markov) {
    const int64_t r = blockIdx.x;
    if (r >= n) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    constexpr int kWarps = 8;

    float acc = 0.0f;
    if ((n_embed & 7) == 0 && (x0_s0 & 7) == 0) {
        const int64_t e8 = n_embed >> 3;
        const uint4* __restrict__ xv = reinterpret_cast<const uint4*>(x0_ptr + r * x0_s0);
        const uint4* __restrict__ wv = reinterpret_cast<const uint4*>(w_ptr);
        for (int64_t iv = tid; iv < e8; iv += blockDim.x) {
            const uint4 xw = __ldg(xv + iv);
            const uint4 ww = __ldg(wv + iv);
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xw);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&ww);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                acc = fmaf(__bfloat162float(xb[u]), __bfloat162float(wb[u]), acc);
            }
        }
    } else {
        const uint16_t* __restrict__ xr = x0_ptr + r * x0_s0;
        for (int64_t k = tid; k < n_embed; k += blockDim.x) {
            acc = fmaf(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&xr[k])),
                       __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&w_ptr[k])),
                       acc);
        }
    }

    if (has_markov && x1_ptr != nullptr && markov_rank > 0) {
        const uint16_t* __restrict__ x1r = x1_ptr + r * x1_s0;
        const uint16_t* __restrict__ w1r = w_ptr + n_embed;
        for (int64_t j = tid; j < markov_rank; j += blockDim.x) {
            acc = fmaf(__bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&x1r[j])),
                       __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&w1r[j])),
                       acc);
        }
    }

    __shared__ float s_warp[kWarps];
    acc = c_warp_sum(acc);
    if (lane == 0) s_warp[warp_id] = acc;
    __syncthreads();

    if (warp_id == 0) {
        float tot = (lane < kWarps) ? s_warp[lane] : 0.0f;
        tot = c_warp_sum(tot);
        if (lane == 0) {
            float scaled = fminf(60.0f, fmaxf(-60.0f, tot * inv_temp));
            out_ptr[r * out_s0] = 1.0f / (1.0f + expf(-scaled));
        }
    }
}

/* ========================================================================= *
 * OP-C3a: Vision Tower 2D Rotary (NeoX non-interleaved, 16x64)
 * ========================================================================= */

__global__ void vision_rope_2d_kernel(
    uint16_t* __restrict__ x_ptr,
    const float* __restrict__ cs_ptr,
    int64_t seqlen, int64_t nh, int64_t rdim, int64_t seqlen_ro,
    int64_t x_s0, int64_t x_s1,
    int64_t cs_s0, int64_t cs_s1,
    int32_t seqlen_offset) {
    /* 1 block = 256 threads = 8 warps = 8 heads; lane c = 0..half-1 handles (c, c+half). */
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int64_t h = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
    const int64_t t = blockIdx.y;
    const int64_t half = rdim >> 1;
    if (h >= nh || t >= seqlen) return;

    const int64_t pos = static_cast<int64_t>(seqlen_offset) + t;
    const bool in_bounds = (pos >= 0 && pos < seqlen_ro);
    uint16_t* row = x_ptr + t * x_s0 + h * x_s1;

    for (int64_t c = lane; c < half; c += 32) {
        const float cv = in_bounds ? __ldg(cs_ptr + pos * cs_s0 + c * cs_s1) : 0.0f;
        const float sv = in_bounds ? __ldg(cs_ptr + pos * cs_s0 + (half + c) * cs_s1) : 0.0f;
        const float x0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&row[c]));
        const float x1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&row[c + half]));
        const __nv_bfloat16 y0 = __float2bfloat16_rn(fmaf(x0, cv, -(x1 * sv)));
        const __nv_bfloat16 y1 = __float2bfloat16_rn(fmaf(x0, sv, x1 * cv));
        row[c] = *reinterpret_cast<const uint16_t*>(&y0);
        row[c + half] = *reinterpret_cast<const uint16_t*>(&y1);
    }
}

/* ========================================================================= *
 * OP-C3b: Vision Tower Varlen Non-Causal Attention (tiled online softmax)
 *   - Supports head_dim == 64 (dsv41f ViT: 16 heads x 64 dim).
 *   - 4 warps (128 threads) per block = 4 query rows per block.
 *   - Tile KV = 32 rows cached in shared memory (float [32][64] K and V).
 *   - Reads cu_seqlens on device (zero host sync, CUDA Graph compatible).
 * ========================================================================= */

__global__ void vision_attn_varlen_d64_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint16_t* __restrict__ k_ptr,
    const uint16_t* __restrict__ v_ptr,
    const int32_t* __restrict__ cu_seqlens,
    uint16_t* __restrict__ out_ptr,
    int64_t batch, int64_t total, int64_t nh,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int64_t o_s0, int64_t o_s1,
    int64_t cu_s0,
    float scale) {
    /* grid.x = ceil_div(total, 4), grid.y = nh; blockDim.x = 128 (4 warps). */
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int64_t h = blockIdx.y;
    const int64_t q_base = static_cast<int64_t>(blockIdx.x) * 4;
    const int64_t q_row = q_base + warp_id;
    if (h >= nh || q_base >= total) return;

    /* Find the sequence [s0, s1) containing q_row (binary search over cu_seqlens). */
    int32_t lo = 0;
    int32_t hi = static_cast<int32_t>(batch);
    const int64_t probe_row = (q_row < total) ? q_row : (total - 1);
    while (lo + 1 < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (cu_seqlens[mid * cu_s0] <= static_cast<int32_t>(probe_row)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const int32_t seq_s0 = cu_seqlens[lo * cu_s0];
    const int32_t seq_s1 = cu_seqlens[(lo + 1) * cu_s0];

    /* Also determine block's union range [blk_s0, blk_s1) for shared-memory KV staging. */
    __shared__ int32_t s_blk_s0;
    __shared__ int32_t s_blk_s1;
    if (tid == 0) {
        int32_t b0 = seq_s0;
        int32_t b1 = seq_s1;
        const int64_t last_q = min(total - 1, q_base + 3);
        int32_t lo2 = lo;
        int32_t hi2 = static_cast<int32_t>(batch);
        while (lo2 + 1 < hi2) {
            const int32_t mid = (lo2 + hi2) >> 1;
            if (cu_seqlens[mid * cu_s0] <= static_cast<int32_t>(last_q)) {
                lo2 = mid;
            } else {
                hi2 = mid;
            }
        }
        b1 = cu_seqlens[(lo2 + 1) * cu_s0];
        s_blk_s0 = b0;
        s_blk_s1 = b1;
    }
    __syncthreads();

    const int32_t blk_s0 = s_blk_s0;
    const int32_t blk_s1 = s_blk_s1;

    /* Each lane owns 2 dims: d0 = 2*lane, d1 = 2*lane + 1 (covers all 64 dims in 1 warp). */
    float q0 = 0.0f, q1 = 0.0f;
    if (q_row < total) {
        const uint16_t* qr = q_ptr + q_row * q_s0 + h * q_s1;
        q0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&qr[lane * 2])) * scale;
        q1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&qr[lane * 2 + 1])) * scale;
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    __shared__ float s_k[32][64];
    __shared__ float s_v[32][64];

    for (int32_t tile = blk_s0; tile < blk_s1; tile += 32) {
        const int32_t tile_len = min(32, blk_s1 - tile);
        /* Cooperative load of [tile_len, 64] K and V into shared memory (128 threads * 16 elems). */
        for (int idx = tid; idx < tile_len * 32; idx += 128) {
            const int r_loc = idx >> 5;
            const int c_pair = idx & 31;
            const int64_t g_row = tile + r_loc;
            const uint16_t* kr = k_ptr + g_row * k_s0 + h * k_s1;
            const uint16_t* vr = v_ptr + g_row * v_s0 + h * v_s1;
            s_k[r_loc][c_pair * 2] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&kr[c_pair * 2]));
            s_k[r_loc][c_pair * 2 + 1] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&kr[c_pair * 2 + 1]));
            s_v[r_loc][c_pair * 2] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&vr[c_pair * 2]));
            s_v[r_loc][c_pair * 2 + 1] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&vr[c_pair * 2 + 1]));
        }
        __syncthreads();

        if (q_row < total) {
            const int32_t k_beg = max(tile, seq_s0) - tile;
            const int32_t k_end = min(tile + tile_len, seq_s1) - tile;
            for (int32_t ki = k_beg; ki < k_end; ++ki) {
                float dot = q0 * s_k[ki][lane * 2] + q1 * s_k[ki][lane * 2 + 1];
                dot = c_warp_sum(dot);
                const float m_new = fmaxf(m_run, dot);
                const float alpha = (m_run == -INFINITY) ? 0.0f : expf(m_run - m_new);
                const float p = expf(dot - m_new);
                l_run = l_run * alpha + p;
                acc0 = acc0 * alpha + p * s_v[ki][lane * 2];
                acc1 = acc1 * alpha + p * s_v[ki][lane * 2 + 1];
                m_run = m_new;
            }
        }
        __syncthreads();
    }

    if (q_row < total) {
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        uint16_t* orow = out_ptr + q_row * o_s0 + h * o_s1;
        const __nv_bfloat16 y0 = __float2bfloat16_rn(acc0 * inv_l);
        const __nv_bfloat16 y1 = __float2bfloat16_rn(acc1 * inv_l);
        orow[lane * 2] = *reinterpret_cast<const uint16_t*>(&y0);
        orow[lane * 2 + 1] = *reinterpret_cast<const uint16_t*>(&y1);
    }
}

}  // namespace

int32_t launch_engram_gate_cuda(const hg_engram_gate_args_t* args, void* stream) {
    if (!args) return failf(HG_ERR_INVALID, "engram_gate: args is null");
    int32_t rc = check_tensor_basic(args->hidden, "engram_gate.hidden", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->kv, "engram_gate.kv", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->weight_fused, "engram_gate.weight_fused", 2);
    if (rc != HG_OK) return rc;

    if (args->hidden->dtype != HG_BF16 || args->kv->dtype != HG_BF16 ||
        args->weight_fused->dtype != HG_F32) {
        return failf(HG_ERR_UNSUPPORTED, "engram_gate: hidden/kv must be BF16 and weight_fused F32");
    }
    const int64_t tokens = args->hidden->shape[0];
    const int64_t hc = args->hidden->shape[1];
    const int64_t hidden = args->hidden->shape[2];
    if ((hidden & 7) != 0 ||
        args->kv->shape[0] != tokens || args->kv->shape[1] != hc + 1 || args->kv->shape[2] != hidden ||
        args->weight_fused->shape[0] != hc || args->weight_fused->shape[1] != hidden) {
        return failf(HG_ERR_SHAPE, "engram_gate: shape mismatch or hidden not multiple of 8");
    }
    const hg_tensor_t* out_t = args->out ? args->out : args->hidden;
    const dim3 grid(static_cast<unsigned>(hc), static_cast<unsigned>(tokens));
    engram_gate_vec8_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(args->hidden->data),
        static_cast<const uint16_t*>(args->kv->data),
        static_cast<const float*>(args->weight_fused->data),
        args->image_mask ? static_cast<const uint8_t*>(args->image_mask->data) : nullptr,
        static_cast<uint16_t*>(out_t->data),
        tokens, hc, hidden,
        args->hidden->stride[0], args->hidden->stride[1],
        args->kv->stride[0], args->kv->stride[1],
        args->weight_fused->stride[0],
        args->image_mask ? args->image_mask->stride[0] : 0,
        out_t->stride[0], out_t->stride[1],
        args->eps, args->clamp_value);
    HG_CUDA_C_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_draft_confidence_cuda(const hg_draft_confidence_args_t* args, void* stream) {
    if (!args) return failf(HG_ERR_INVALID, "draft_confidence: args is null");
    int32_t rc = check_tensor_basic(args->x0, "draft_confidence.x0", 2);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->weight, "draft_confidence.weight", 1);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->out, "draft_confidence.out", 1);
    if (rc != HG_OK) return rc;
    if (args->x0->dtype != HG_BF16 || args->weight->dtype != HG_BF16 || args->out->dtype != HG_F32) {
        return failf(HG_ERR_UNSUPPORTED, "draft_confidence: x0/weight must be BF16 and out F32");
    }
    if (!(args->temperature > 0.0f) || !std::isfinite(args->temperature)) {
        return failf(HG_ERR_INVALID, "draft_confidence: temperature must be positive and finite");
    }
    const int64_t n = args->x0->shape[0];
    const int64_t n_embed = args->x0->shape[1];
    int64_t markov_rank = 0;
    if (args->has_markov_emb != 0) {
        rc = check_tensor_basic(args->x1, "draft_confidence.x1", 2);
        if (rc != HG_OK) return rc;
        if (args->x1->dtype != HG_BF16 || args->x1->shape[0] != n) {
            return failf(HG_ERR_SHAPE, "draft_confidence: x1 shape/dtype mismatch");
        }
        markov_rank = args->x1->shape[1];
    }
    if (args->out->shape[0] != n || args->weight->shape[0] < n_embed + markov_rank) {
        return failf(HG_ERR_SHAPE, "draft_confidence: shape mismatch");
    }
    draft_confidence_kernel<<<static_cast<unsigned>(n), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(args->x0->data),
        (args->has_markov_emb != 0 && args->x1) ? static_cast<const uint16_t*>(args->x1->data) : nullptr,
        static_cast<const uint16_t*>(args->weight->data),
        static_cast<float*>(args->out->data),
        n, n_embed, markov_rank,
        args->x0->stride[0],
        (args->has_markov_emb != 0 && args->x1) ? args->x1->stride[0] : 0,
        args->out->stride[0],
        1.0f / args->temperature,
        args->has_markov_emb != 0);
    HG_CUDA_C_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_vision_rope_2d_cuda(const hg_vision_rope_2d_args_t* args, void* stream) {
    if (!args) return failf(HG_ERR_INVALID, "vision_rope_2d: args is null");
    int32_t rc = check_tensor_basic(args->x, "vision_rope_2d.x", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->cos_sin_cache, "vision_rope_2d.cos_sin_cache", 2);
    if (rc != HG_OK) return rc;
    if (args->x->dtype != HG_BF16 || args->cos_sin_cache->dtype != HG_F32) {
        return failf(HG_ERR_UNSUPPORTED, "vision_rope_2d: x must be BF16 and cos_sin_cache F32");
    }
    if (args->interleaved != 0) {
        return failf(HG_ERR_UNSUPPORTED, "vision_rope_2d: only interleaved=0 is supported");
    }
    const int64_t seqlen = args->x->shape[0];
    const int64_t nh = args->x->shape[1];
    const int64_t rdim = args->x->shape[2];
    if ((rdim & 1) != 0 || args->cos_sin_cache->shape[1] != rdim) {
        return failf(HG_ERR_SHAPE, "vision_rope_2d: rotary_dim mismatch");
    }
    const dim3 grid(static_cast<unsigned>((nh + 7) / 8), static_cast<unsigned>(seqlen));
    vision_rope_2d_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint16_t*>(args->x->data),
        static_cast<const float*>(args->cos_sin_cache->data),
        seqlen, nh, rdim, args->cos_sin_cache->shape[0],
        args->x->stride[0], args->x->stride[1],
        args->cos_sin_cache->stride[0], args->cos_sin_cache->stride[1],
        args->seqlen_offset);
    HG_CUDA_C_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_vision_attn_varlen_cuda(const hg_vision_attn_args_t* args, void* stream) {
    if (!args) return failf(HG_ERR_INVALID, "vision_attn_varlen: args is null");
    int32_t rc = check_tensor_basic(args->q, "vision_attn.q", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->k, "vision_attn.k", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->v, "vision_attn.v", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->cu_seqlens, "vision_attn.cu_seqlens", 1);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->out, "vision_attn.out", 3);
    if (rc != HG_OK) return rc;
    if (args->q->dtype != HG_BF16 || args->k->dtype != HG_BF16 ||
        args->v->dtype != HG_BF16 || args->out->dtype != HG_BF16 ||
        args->cu_seqlens->dtype != HG_I32) {
        return failf(HG_ERR_UNSUPPORTED, "vision_attn_varlen: q/k/v/out must be BF16 and cu_seqlens I32");
    }
    if (args->is_causal != 0) {
        return failf(HG_ERR_UNSUPPORTED, "vision_attn_varlen: only is_causal=0 is supported");
    }
    if (!(args->softmax_scale > 0.0f) || !std::isfinite(args->softmax_scale)) {
        return failf(HG_ERR_INVALID, "vision_attn_varlen: softmax_scale must be finite and positive");
    }
    const int64_t total = args->q->shape[0];
    const int64_t nh = args->q->shape[1];
    const int64_t hd = args->q->shape[2];
    const int64_t batch = args->cu_seqlens->shape[0] - 1;
    if (hd != 64 || batch < 1 ||
        args->k->shape[0] != total || args->k->shape[1] != nh || args->k->shape[2] != hd ||
        args->v->shape[0] != total || args->v->shape[1] != nh || args->v->shape[2] != hd ||
        args->out->shape[0] != total || args->out->shape[1] != nh || args->out->shape[2] != hd) {
        return failf(HG_ERR_SHAPE, "vision_attn_varlen: shape mismatch (requires head_dim==64)");
    }
    const dim3 grid(static_cast<unsigned>((total + 3) / 4), static_cast<unsigned>(nh));
    vision_attn_varlen_d64_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(args->q->data),
        static_cast<const uint16_t*>(args->k->data),
        static_cast<const uint16_t*>(args->v->data),
        static_cast<const int32_t*>(args->cu_seqlens->data),
        static_cast<uint16_t*>(args->out->data),
        batch, total, nh,
        args->q->stride[0], args->q->stride[1],
        args->k->stride[0], args->k->stride[1],
        args->v->stride[0], args->v->stride[1],
        args->out->stride[0], args->out->stride[1],
        args->cu_seqlens->stride[0],
        args->softmax_scale);
    HG_CUDA_C_CHECK(cudaGetLastError());
    return HG_OK;
}

}  // namespace hg_b200
