#include "hg_b200_common.hpp"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <limits>

namespace hg_b200 {

namespace {

#define HG_CUDA_B_CHECK(call)                                                    \
    do {                                                                         \
        cudaError_t err_ = (call);                                               \
        if (err_ != cudaSuccess) {                                               \
            return failf(HG_ERR_BACKEND, "CUDA error (%s): %s",                  \
                         #call, cudaGetErrorString(err_));                       \
        }                                                                        \
    } while (0)

__device__ __forceinline__ float b_read_f32(const void* ptr, int64_t off, bool is_bf16) {
    if (is_bf16) {
        const uint16_t raw = reinterpret_cast<const uint16_t*>(ptr)[off];
        return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
    }
    return reinterpret_cast<const float*>(ptr)[off];
}

__device__ __forceinline__ void b_write_f32(void* ptr, int64_t off, float v, bool is_bf16) {
    if (is_bf16) {
        const __nv_bfloat16 b = __float2bfloat16_rn(v);
        reinterpret_cast<uint16_t*>(ptr)[off] = *reinterpret_cast<const uint16_t*>(&b);
    } else {
        reinterpret_cast<float*>(ptr)[off] = v;
    }
}

__device__ __forceinline__ float b_round_bf16(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float b_e4m3_to_f32(uint8_t bits) {
    const __nv_fp8_storage_t st = static_cast<__nv_fp8_storage_t>(bits);
    return __half2float(__nv_cvt_fp8_to_halfraw(st, __NV_E4M3));
}

__device__ __forceinline__ float b_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ __forceinline__ float b_warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

/* ========================================================================= *
 * OP-B2: KV Norm + YaRN RoPE + Paged KV Write
 * ========================================================================= */

__global__ void kv_norm_rope_write_d512_vec8_kernel(
    const uint16_t* __restrict__ kv_ptr,
    const uint16_t* __restrict__ w_ptr,
    const int32_t* __restrict__ pos_ptr,
    const float* __restrict__ cs_ptr,
    uint16_t* __restrict__ out_ptr,
    uint8_t* __restrict__ cache_ptr,
    const int32_t* __restrict__ slot_ptr,
    int64_t n,
    int64_t kv_s0, int64_t pos_s0,
    int64_t cs_s0, int64_t cs_s1,
    int64_t out_s0,
    int64_t cache_s0, int64_t cache_s1, int64_t block_size,
    int64_t slot_s0,
    float norm_eps,
    int32_t rope_dim, int32_t rope_off,
    int32_t cast_back) {
    /* 64 threads (2 warps) per token: each thread owns 8 consecutive BF16 elements (1 uint4).
     * 128-bit coalesced loads/stores, 64-bit FP8 stores, zero-shuffle in-register RoPE,
     * 4-thread group-32 warp max, and only 1 __syncthreads() total. */
    const int64_t t = blockIdx.x;
    if (t >= n) return;

    __shared__ float s_warp[2];

    const int tid = threadIdx.x; /* 0..63 */
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int c_base = tid << 3;

    const uint4* __restrict__ kv_v4 = reinterpret_cast<const uint4*>(kv_ptr + t * kv_s0);
    const uint4* __restrict__ w_v4 = reinterpret_cast<const uint4*>(w_ptr);

    const uint4 kvw = __ldg(kv_v4 + tid);
    const __nv_bfloat16* kvb = reinterpret_cast<const __nv_bfloat16*>(&kvw);

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const float fv = __bfloat162float(kvb[u]);
        v[u] = fv;
        sq = fmaf(fv, fv, sq);
    }

    sq = b_warp_sum(sq);
    if (lane == 0) s_warp[warp_id] = sq;
    __syncthreads();

    const float rstd = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 512.0f) + norm_eps);

    const uint4 ww = __ldg(w_v4 + tid);
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&ww);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        v[u] = b_round_bf16(v[u] * rstd * __bfloat162float(wb[u]));
    }

    /* In-register interleaved RoPE for trailing rope_dim elements (both rope_off & rope_dim % 8 == 0). */
    const int32_t rope_end = rope_off + rope_dim;
    if (c_base >= rope_off && c_base < rope_end) {
        const int64_t pos = pos_ptr[t * pos_s0];
        const float* cs_row = cs_ptr + pos * cs_s0;
        const int32_t half_rope = rope_dim >> 1;
        const int32_t j_base = (c_base - rope_off) >> 1;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int32_t j = j_base + p;
            const float cv = cs_row[j * cs_s1];
            const float sv = cs_row[(half_rope + j) * cs_s1];
            const float x0 = v[2 * p];
            const float x1 = v[2 * p + 1];
            v[2 * p] = b_round_bf16(x0 * cv - x1 * sv);
            v[2 * p + 1] = b_round_bf16(x0 * sv + x1 * cv);
        }
    }

    if (cast_back != 0 || cache_ptr != nullptr) {
        uint8_t* slot_dst = nullptr;
        if (cache_ptr != nullptr && slot_ptr != nullptr) {
            const int64_t slot = slot_ptr[t * slot_s0];
            if (slot >= 0) {
                const int64_t b = slot / block_size;
                const int64_t bo = slot % block_size;
                slot_dst = cache_ptr + b * cache_s0 + bo * cache_s1;
            }
        }
        float t_amax = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            t_amax = fmaxf(t_amax, fabsf(v[u]));
        }
        /* 4 consecutive threads = 32 elements = 1 quantization group. */
        float amax = fmaxf(t_amax, __shfl_xor_sync(0xffffffffu, t_amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, 1e-4f);

        const float raw_scale = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(raw_scale);
        const int32_t e = static_cast<int32_t>(((bits - 1u) >> 23) + 1u) - 127;
        const float qscale = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
        const uint8_t sf_byte = static_cast<uint8_t>(e + 127);
        const float inv_s = __uint_as_float(static_cast<uint32_t>(sf_byte) << 23);

        uint2 fp8_pack{};
        uint8_t* fp8_bytes = reinterpret_cast<uint8_t*>(&fp8_pack);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint8_t code = static_cast<uint8_t>(
                __nv_cvt_float_to_fp8(v[u] * qscale, __NV_SATFINITE, __NV_E4M3));
            fp8_bytes[u] = code;
            if (cast_back != 0) {
                v[u] = b_round_bf16(b_e4m3_to_f32(code) * inv_s);
            }
        }
        if (slot_dst != nullptr) {
            reinterpret_cast<uint2*>(slot_dst)[tid] = fp8_pack;
            if ((lane & 3) == 0) {
                slot_dst[512 + (tid >> 2)] = sf_byte;
            }
        }
    }

    if (out_ptr != nullptr) {
        uint4 out_w{};
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_w);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            ob[u] = __float2bfloat16_rn(v[u]);
        }
        reinterpret_cast<uint4*>(out_ptr + t * out_s0)[tid] = out_w;
    }
}

__global__ void kv_norm_rope_write_kernel(
    const void* __restrict__ kv_ptr,
    const void* __restrict__ w_ptr,
    const int32_t* __restrict__ pos_ptr,
    const float* __restrict__ cs_ptr,
    void* __restrict__ out_ptr,
    uint8_t* __restrict__ cache_ptr,
    const int32_t* __restrict__ slot_ptr,
    int64_t n, int64_t d,
    int64_t kv_s0, int64_t kv_s_last,
    int64_t w_s0, int64_t pos_s0,
    int64_t cs_s0, int64_t cs_s1,
    int64_t out_s0, int64_t out_s_last,
    int64_t cache_s0, int64_t cache_s1, int64_t block_size,
    int64_t slot_s0,
    float norm_eps,
    int32_t rope_dim, int32_t rope_off,
    int32_t cast_back, int32_t group_size,
    bool kv_bf16, bool w_bf16, bool out_bf16) {
    const int64_t t = blockIdx.x;
    if (t >= n) return;

    extern __shared__ float smem[];
    float* s_warp = smem;
    float* s_row = smem + 8;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    float sq = 0.0f;
    for (int64_t c = tid; c < d; c += blockDim.x) {
        const float v = b_read_f32(kv_ptr, t * kv_s0 + c * kv_s_last, kv_bf16);
        s_row[c] = v;
        sq += v * v;
    }
    sq = b_warp_sum(sq);
    if (lane == 0) s_warp[warp_id] = sq;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane < num_warps) ? s_warp[lane] : 0.0f;
        val = b_warp_sum(val);
        if (lane == 0) s_warp[0] = rsqrtf(val / static_cast<float>(d) + norm_eps);
    }
    __syncthreads();

    const float rstd = s_warp[0];
    for (int64_t c = tid; c < d; c += blockDim.x) {
        const float wv = b_read_f32(w_ptr, c * w_s0, w_bf16);
        s_row[c] = b_round_bf16(s_row[c] * rstd * wv);
    }
    __syncthreads();

    const int64_t pos = pos_ptr[t * pos_s0];
    const float* cs_row = cs_ptr + pos * cs_s0;
    const int32_t half_rope = rope_dim >> 1;
    for (int32_t j = tid; j < half_rope; j += blockDim.x) {
        const int64_t d0 = rope_off + (j << 1);
        const float c = cs_row[j * cs_s1];
        const float s = cs_row[(half_rope + j) * cs_s1];
        const float x0 = s_row[d0];
        const float x1 = s_row[d0 + 1];
        s_row[d0] = b_round_bf16(x0 * c - x1 * s);
        s_row[d0 + 1] = b_round_bf16(x0 * s + x1 * c);
    }
    __syncthreads();

    if (cast_back != 0 || cache_ptr != nullptr) {
        const int64_t groups = d / group_size;
        uint8_t* slot_dst = nullptr;
        if (cache_ptr != nullptr && slot_ptr != nullptr) {
            const int64_t slot = slot_ptr[t * slot_s0];
            if (slot >= 0) {
                const int64_t b = slot / block_size;
                const int64_t bo = slot % block_size;
                slot_dst = cache_ptr + b * cache_s0 + bo * cache_s1;
            }
        }
        /* group_size == 32 -> 1 warp per group */
        for (int64_t g = warp_id; g < groups; g += num_warps) {
            const int64_t c = (g << 5) + lane;
            const float yr = s_row[c];
            float amax = fmaxf(b_warp_max(fabsf(yr)), 1e-4f);
            const float raw_scale = amax / 448.0f;
            const uint32_t bits = __float_as_uint(raw_scale);
            const int32_t e = static_cast<int32_t>(((bits - 1u) >> 23) + 1u) - 127;
            const float qscale = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
            const uint8_t sf_byte = static_cast<uint8_t>(e + 127);
            const float inv_s = __uint_as_float(static_cast<uint32_t>(sf_byte) << 23);

            const uint8_t code = static_cast<uint8_t>(__nv_cvt_float_to_fp8(yr * qscale, __NV_SATFINITE, __NV_E4M3));
            if (slot_dst != nullptr) {
                slot_dst[c] = code;
                if (lane == 0) {
                    slot_dst[d + g] = sf_byte;
                }
            }
            if (cast_back != 0) {
                s_row[c] = b_round_bf16(b_e4m3_to_f32(code) * inv_s);
            }
        }
        __syncthreads();
    }

    if (out_ptr != nullptr) {
        for (int64_t c = tid; c < d; c += blockDim.x) {
            b_write_f32(out_ptr, t * out_s0 + c * out_s_last, s_row[c], out_bf16);
        }
    }
}

/* ========================================================================= *
 * OP-B3: MoE Router Gate + Token Permute
 * ========================================================================= */

__global__ void router_gemv_f32_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    float* __restrict__ logits_f32,
    int64_t tokens, int64_t experts, int64_t hidden,
    int64_t x_s0, int64_t w_s0) {
    const int64_t e = blockIdx.x;
    const int64_t t = blockIdx.y;
    if (e >= experts || t >= tokens) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;
    __shared__ float s_warp[8];

    float acc = 0.0f;
    if ((hidden & 7) == 0 && (x_s0 & 7) == 0 && (w_s0 & 7) == 0) {
        const int64_t h8 = hidden >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(x_bf16 + t * x_s0);
        const uint4* wv = reinterpret_cast<const uint4*>(w_bf16 + e * w_s0);
        for (int64_t i = tid; i < h8; i += blockDim.x) {
            const uint4 xw = xv[i];
            const uint4 ww = wv[i];
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xw);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&ww);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                acc += __bfloat162float(xb[u]) * __bfloat162float(wb[u]);
            }
        }
    } else {
        const uint16_t* xr = x_bf16 + t * x_s0;
        const uint16_t* wr = w_bf16 + e * w_s0;
        for (int64_t h = tid; h < hidden; h += blockDim.x) {
            acc += __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&xr[h])) *
                   __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&wr[h]));
        }
    }
    acc = b_warp_sum(acc);
    if (lane == 0) s_warp[warp_id] = acc;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < num_warps) ? s_warp[lane] : 0.0f;
        v = b_warp_sum(v);
        if (lane == 0) {
            logits_f32[t * experts + e] = v;
        }
    }
}

__global__ void router_softplus_topk_kernel(
    const float* __restrict__ logits_f32,
    const float* __restrict__ bias_f32,
    const uint8_t* __restrict__ mask_u8,
    int32_t* __restrict__ topk_idx,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ expert_counts,
    int64_t tokens, int64_t experts, int32_t num_topk,
    int64_t bias_s0, int64_t mask_s0,
    int64_t idx_s0, int64_t idx_s1,
    int64_t wt_s0, int64_t wt_s1,
    int64_t cnt_s0,
    float routed_scaling_factor) {
    const int64_t t = blockIdx.x;
    if (t >= tokens) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    if (mask_u8 != nullptr && mask_u8[t * mask_s0] == 0) {
        for (int32_t j = tid; j < num_topk; j += blockDim.x) {
            topk_idx[t * idx_s0 + j * idx_s1] = -1;
            topk_weights[t * wt_s0 + j * wt_s1] = 0.0f;
        }
        return;
    }

    extern __shared__ float smem[];
    float* s_scores = smem;
    float* s_ranks = smem + experts;
    float* s_wval = s_ranks + experts;
    int32_t* s_widx = reinterpret_cast<int32_t*>(s_wval + 8);
    int32_t* s_chosen_i = s_widx + 8;
    float* s_chosen_s = reinterpret_cast<float*>(s_chosen_i + num_topk);

    const float* row = logits_f32 + t * experts;
    for (int64_t e = tid; e < experts; e += blockDim.x) {
        const float dot = row[e];
        const float sp = (dot > 20.0f) ? dot : log1pf(expf(dot));
        const float sc = sqrtf(fmaxf(sp, 0.0f));
        s_scores[e] = sc;
        s_ranks[e] = sc + (bias_f32 != nullptr ? bias_f32[e * bias_s0] : 0.0f);
    }
    __syncthreads();

    for (int32_t k = 0; k < num_topk; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = static_cast<int32_t>(experts);
        for (int64_t e = tid; e < experts; e += blockDim.x) {
            const float rv = s_ranks[e];
            if (rv > best_v || (rv == best_v && static_cast<int32_t>(e) < best_i)) {
                best_v = rv;
                best_i = static_cast<int32_t>(e);
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_wval[warp_id] = best_v;
            s_widx[warp_id] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -INFINITY;
            int32_t gi = 0;
            for (int w = 0; w < num_warps; ++w) {
                const float wv = s_wval[w];
                const int32_t wi = s_widx[w];
                if (wv > gv || (wv == gv && wi < gi)) {
                    gv = wv;
                    gi = wi;
                }
            }
            s_chosen_i[k] = gi;
            s_chosen_s[k] = s_scores[gi];
            s_ranks[gi] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float denom = 0.0f;
        for (int32_t k = 0; k < num_topk; ++k) denom += s_chosen_s[k];
        const float inv_denom = denom > 0.0f ? (routed_scaling_factor / denom) : 0.0f;
        for (int32_t k = 0; k < num_topk; ++k) {
            const int32_t e = s_chosen_i[k];
            topk_idx[t * idx_s0 + k * idx_s1] = e;
            topk_weights[t * wt_s0 + k * wt_s1] = s_chosen_s[k] * inv_denom;
            if (expert_counts != nullptr) {
                atomicAdd(&expert_counts[e * cnt_s0], 1);
            }
        }
    }
}

__global__ void router_fill_identity_kernel(int32_t* perm, int64_t n, int64_t s0) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) perm[i * s0] = static_cast<int32_t>(i);
}

/* ========================================================================= *
 * OP-B4: mHC Mixing & Sinkhorn-20
 * ========================================================================= */

__global__ void mhc_split_sinkhorn_kernel(
    const float* __restrict__ input_mixes,
    const float* __restrict__ mhc_scale,
    const float* __restrict__ mhc_base,
    float* __restrict__ pre_mix,
    float* __restrict__ post_mix,
    float* __restrict__ comb_sinkhorn,
    int64_t n,
    int64_t in_s0, int64_t in_s1,
    int64_t sc_s0, int64_t b_s0,
    int64_t pre_s0, int64_t pre_s1,
    int64_t post_s0, int64_t post_s1,
    int64_t comb_s0, int64_t comb_s1, int64_t comb_s2,
    float eps, int32_t iters) {
    /* 16 threads per token (half-warp) -> exact 4x4 Sinkhorn in registers. */
    const int64_t global_lane = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t t = global_lane >> 4;
    const int lane16 = static_cast<int>(global_lane & 15);
    if (t >= n) return;
    const uint32_t mask16 = ((threadIdx.x & 31) < 16) ? 0x0000ffffu : 0xffff0000u;

    const float s0 = mhc_scale[0];
    const float s1 = mhc_scale[sc_s0];
    const float s2 = mhc_scale[2 * sc_s0];

    if (lane16 < 4) {
        const int m = lane16;
        const float in_pre = input_mixes[t * in_s0 + m * in_s1];
        const float pz = fmaf(in_pre, s0, mhc_base[m * b_s0]);
        pre_mix[t * pre_s0 + m * pre_s1] = 1.0f / (1.0f + expf(-pz)) + eps;

        const float in_post = input_mixes[t * in_s0 + (4 + m) * in_s1];
        const float qz = fmaf(in_post, s1, mhc_base[(4 + m) * b_s0]);
        post_mix[t * post_s0 + m * post_s1] = (1.0f / (1.0f + expf(-qz))) * 2.0f;
    }

    const float in_c = input_mixes[t * in_s0 + (8 + lane16) * in_s1];
    float v = fmaf(in_c, s2, mhc_base[(8 + lane16) * b_s0]);

    /* Iter 0: row softmax (no eps in denom, add eps after) + col norm (+ eps). */
    float rmax = v;
    rmax = fmaxf(rmax, __shfl_xor_sync(mask16, rmax, 2));
    rmax = fmaxf(rmax, __shfl_xor_sync(mask16, rmax, 1));
    float ev = expf(v - rmax);
    float rsum = ev;
    rsum += __shfl_xor_sync(mask16, rsum, 2);
    rsum += __shfl_xor_sync(mask16, rsum, 1);
    v = ev / rsum + eps;

    float csum = v;
    csum += __shfl_xor_sync(mask16, csum, 8);
    csum += __shfl_xor_sync(mask16, csum, 4);
    v = v / (csum + eps);

    for (int32_t it = 1; it < iters; ++it) {
        float rs = v;
        rs += __shfl_xor_sync(mask16, rs, 2);
        rs += __shfl_xor_sync(mask16, rs, 1);
        v = v / (rs + eps);

        float cs = v;
        cs += __shfl_xor_sync(mask16, cs, 8);
        cs += __shfl_xor_sync(mask16, cs, 4);
        v = v / (cs + eps);
    }

    const int r = lane16 >> 2;
    const int c = lane16 & 3;
    comb_sinkhorn[t * comb_s0 + r * comb_s1 + c * comb_s2] = v;
}

__global__ void mhc_pre_apply_kernel(
    const uint16_t* __restrict__ x_trunk,
    const float* __restrict__ pre_mix,
    uint16_t* __restrict__ out_mixed,
    int64_t n, int64_t hidden,
    int64_t x_s0, int64_t x_s1, int64_t pre_s0, int64_t pre_s1, int64_t out_s0) {
    const int64_t t = blockIdx.y;
    if (t >= n) return;
    const int64_t h8 = hidden >> 3;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    const float p0 = pre_mix[t * pre_s0 + 0 * pre_s1];
    const float p1 = pre_mix[t * pre_s0 + 1 * pre_s1];
    const float p2 = pre_mix[t * pre_s0 + 2 * pre_s1];
    const float p3 = pre_mix[t * pre_s0 + 3 * pre_s1];

    if ((hidden & 7) == 0 && (x_s0 & 7) == 0 && (x_s1 & 7) == 0 && (out_s0 & 7) == 0) {
        if (idx >= h8) return;
        const uint4 v0 = reinterpret_cast<const uint4*>(x_trunk + t * x_s0 + 0 * x_s1)[idx];
        const uint4 v1 = reinterpret_cast<const uint4*>(x_trunk + t * x_s0 + 1 * x_s1)[idx];
        const uint4 v2 = reinterpret_cast<const uint4*>(x_trunk + t * x_s0 + 2 * x_s1)[idx];
        const uint4 v3 = reinterpret_cast<const uint4*>(x_trunk + t * x_s0 + 3 * x_s1)[idx];
        const __nv_bfloat16* b0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&v2);
        const __nv_bfloat16* b3 = reinterpret_cast<const __nv_bfloat16*>(&v3);
        uint4 ow{};
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ow);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float acc = p0 * __bfloat162float(b0[u]) +
                              p1 * __bfloat162float(b1[u]) +
                              p2 * __bfloat162float(b2[u]) +
                              p3 * __bfloat162float(b3[u]);
            ob[u] = __float2bfloat16_rn(acc);
        }
        reinterpret_cast<uint4*>(out_mixed + t * out_s0)[idx] = ow;
    } else {
        if (idx >= hidden) return;
        float acc = 0.0f;
        const float ps[4] = {p0, p1, p2, p3};
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            acc += ps[m] * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(x_trunk + t * x_s0 + m * x_s1 + idx));
        }
        const __nv_bfloat16 b = __float2bfloat16_rn(acc);
        out_mixed[t * out_s0 + idx] = *reinterpret_cast<const uint16_t*>(&b);
    }
}

__global__ void mhc_post_mix_kernel(
    const float* __restrict__ comb_sinkhorn,
    const uint16_t* __restrict__ residual,
    const float* __restrict__ post_mix,
    const uint16_t* __restrict__ layer_out,
    uint16_t* __restrict__ out_trunk,
    int64_t n, int64_t hidden,
    int64_t comb_s0, int64_t comb_s1, int64_t comb_s2,
    int64_t res_s0, int64_t res_s1,
    int64_t post_s0, int64_t post_s1,
    int64_t lo_s0, int64_t out_s0, int64_t out_s1) {
    const int64_t t = blockIdx.y;
    if (t >= n) return;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t h8 = hidden >> 3;
    if (idx >= h8) return;

    float pm[4];
    float cm[4][4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        pm[m] = post_mix[t * post_s0 + m * post_s1];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            cm[j][m] = comb_sinkhorn[t * comb_s0 + j * comb_s1 + m * comb_s2];
        }
    }

    const uint4 lo_w = reinterpret_cast<const uint4*>(layer_out + t * lo_s0)[idx];
    const uint4 r0_w = reinterpret_cast<const uint4*>(residual + t * res_s0 + 0 * res_s1)[idx];
    const uint4 r1_w = reinterpret_cast<const uint4*>(residual + t * res_s0 + 1 * res_s1)[idx];
    const uint4 r2_w = reinterpret_cast<const uint4*>(residual + t * res_s0 + 2 * res_s1)[idx];
    const uint4 r3_w = reinterpret_cast<const uint4*>(residual + t * res_s0 + 3 * res_s1)[idx];

    const __nv_bfloat16* lob = reinterpret_cast<const __nv_bfloat16*>(&lo_w);
    const __nv_bfloat16* rb0 = reinterpret_cast<const __nv_bfloat16*>(&r0_w);
    const __nv_bfloat16* rb1 = reinterpret_cast<const __nv_bfloat16*>(&r1_w);
    const __nv_bfloat16* rb2 = reinterpret_cast<const __nv_bfloat16*>(&r2_w);
    const __nv_bfloat16* rb3 = reinterpret_cast<const __nv_bfloat16*>(&r3_w);

    float lo_f[8], r0_f[8], r1_f[8], r2_f[8], r3_f[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        lo_f[u] = __bfloat162float(lob[u]);
        r0_f[u] = __bfloat162float(rb0[u]);
        r1_f[u] = __bfloat162float(rb1[u]);
        r2_f[u] = __bfloat162float(rb2[u]);
        r3_f[u] = __bfloat162float(rb3[u]);
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        uint4 ow{};
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ow);
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            float acc = pm[m] * lo_f[u];
            acc = fmaf(cm[0][m], r0_f[u], acc);
            acc = fmaf(cm[1][m], r1_f[u], acc);
            acc = fmaf(cm[2][m], r2_f[u], acc);
            acc = fmaf(cm[3][m], r3_f[u], acc);
            ob[u] = __float2bfloat16_rn(acc);
        }
        reinterpret_cast<uint4*>(out_trunk + t * out_s0 + m * out_s1)[idx] = ow;
    }
}

/* ========================================================================= *
 * OP-B5: Device Sampling & Greedy Top-2
 * ========================================================================= */

struct PartialTop2 {
    float v1;
    float v2;
    int32_t i1;
    int32_t i2;
    int32_t nf;
    int32_t pad;
};

static constexpr int kTop2Splits = 64;

__device__ __forceinline__ void top2_insert(float& v1, int32_t& i1, float& v2, int32_t& i2,
                                            float val, int32_t idx) {
    if (idx < 0) return;
    if (val > v1 || (val == v1 && idx < i1)) {
        if (i1 >= 0 && i1 != idx) {
            v2 = v1;
            i2 = i1;
        }
        v1 = val;
        i1 = idx;
    } else if (idx != i1 && (val > v2 || (val == v2 && (i2 < 0 || idx < i2)))) {
        v2 = val;
        i2 = idx;
    }
}

__device__ __forceinline__ void top2_merge_pair(float& v1, int32_t& i1, float& v2, int32_t& i2,
                                                float ov1, int32_t oi1, float ov2, int32_t oi2) {
    top2_insert(v1, i1, v2, i2, ov1, oi1);
    top2_insert(v1, i1, v2, i2, ov2, oi2);
}

__global__ void sampling_top2_stage1_kernel(
    const void* __restrict__ logits,
    PartialTop2* __restrict__ partials,
    int64_t batch, int64_t vocab,
    int64_t l_s0, int64_t l_s1, bool is_bf16) {
    const int split = blockIdx.x;
    const int64_t b = blockIdx.y;
    if (b >= batch) return;

    const int64_t raw_chunk = (vocab + kTop2Splits - 1) / kTop2Splits;
    const int64_t chunk = ((raw_chunk + 7) / 8) * 8;
    const int64_t start = split * chunk;
    const int64_t end = min(vocab, start + chunk);

    float v1 = -INFINITY, v2 = -INFINITY;
    int32_t i1 = -1, i2 = -1;
    int32_t nf = 0;

    if (is_bf16 && l_s1 == 1 && (l_s0 & 7) == 0 && (start & 7) == 0 && (end & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(logits) & 15) == 0)) {
        const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(
            static_cast<const uint16_t*>(logits) + b * l_s0);
        const int64_t s8 = start >> 3;
        const int64_t e8 = end >> 3;
        for (int64_t iv = s8 + threadIdx.x; iv < e8; iv += blockDim.x) {
            const uint4 w = __ldg(row4 + iv);
            const __nv_bfloat16* bv = reinterpret_cast<const __nv_bfloat16*>(&w);
            const int32_t base_idx = static_cast<int32_t>(iv << 3);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float v = __bfloat162float(bv[u]);
                const int32_t idx = base_idx + u;
                if (!isfinite(v)) ++nf;
                if (v > v1 || (v == v1 && idx < i1)) {
                    if (i1 >= 0) { v2 = v1; i2 = i1; }
                    v1 = v; i1 = idx;
                } else if (v > v2 || (v == v2 && (i2 < 0 || idx < i2))) {
                    v2 = v; i2 = idx;
                }
            }
        }
    } else {
        for (int64_t i = start + threadIdx.x; i < end; i += blockDim.x) {
            const float v = b_read_f32(logits, b * l_s0 + i * l_s1, is_bf16);
            if (!isfinite(v)) {
                ++nf;
            }
            if (v > v1 || (v == v1 && static_cast<int32_t>(i) < i1)) {
                if (i1 >= 0) {
                    v2 = v1;
                    i2 = i1;
                }
                v1 = v;
                i1 = static_cast<int32_t>(i);
            } else if (v > v2 || (v == v2 && (i2 < 0 || static_cast<int32_t>(i) < i2))) {
                v2 = v;
                i2 = static_cast<int32_t>(i);
            }
        }
    }

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov1 = __shfl_xor_sync(0xffffffffu, v1, o);
        const int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, o);
        const float ov2 = __shfl_xor_sync(0xffffffffu, v2, o);
        const int32_t oi2 = __shfl_xor_sync(0xffffffffu, i2, o);
        nf += __shfl_xor_sync(0xffffffffu, nf, o);
        top2_merge_pair(v1, i1, v2, i2, ov1, oi1, ov2, oi2);
    }

    __shared__ PartialTop2 s_w[8];
    if (lane == 0) {
        s_w[warp_id] = PartialTop2{v1, v2, i1, i2, nf, 0};
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv1 = -INFINITY, bv2 = -INFINITY;
        int32_t bi1 = -1, bi2 = -1, bnf = 0;
        for (int w = 0; w < num_warps; ++w) {
            bnf += s_w[w].nf;
            top2_merge_pair(bv1, bi1, bv2, bi2, s_w[w].v1, s_w[w].i1, s_w[w].v2, s_w[w].i2);
        }
        partials[b * kTop2Splits + split] = PartialTop2{bv1, bv2, bi1, bi2, bnf, 0};
    }
}

__global__ void sampling_top2_stage2_kernel(
    const PartialTop2* __restrict__ partials,
    int32_t* __restrict__ t1i, int32_t* __restrict__ t2i,
    float* __restrict__ t1v, float* __restrict__ t2v,
    int32_t* __restrict__ nf_out,
    int64_t batch,
    int64_t s1i, int64_t s2i, int64_t s1v, int64_t s2v, int64_t snf) {
    const int64_t b = blockIdx.x;
    if (b >= batch) return;
    const int lane = threadIdx.x;
    float bv1 = -INFINITY, bv2 = -INFINITY;
    int32_t bi1 = -1, bi2 = -1, bnf = 0;
    for (int s = lane; s < kTop2Splits; s += 32) {
        const PartialTop2 p = partials[b * kTop2Splits + s];
        bnf += p.nf;
        top2_merge_pair(bv1, bi1, bv2, bi2, p.v1, p.i1, p.v2, p.i2);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov1 = __shfl_xor_sync(0xffffffffu, bv1, o);
        const int32_t oi1 = __shfl_xor_sync(0xffffffffu, bi1, o);
        const float ov2 = __shfl_xor_sync(0xffffffffu, bv2, o);
        const int32_t oi2 = __shfl_xor_sync(0xffffffffu, bi2, o);
        bnf += __shfl_xor_sync(0xffffffffu, bnf, o);
        top2_merge_pair(bv1, bi1, bv2, bi2, ov1, oi1, ov2, oi2);
    }
    if (lane == 0) {
        if (bi1 < 0) bi1 = 0;
        t1i[b * s1i] = bi1;
        t2i[b * s2i] = bi2;
        t1v[b * s1v] = bv1;
        t2v[b * s2v] = bv2;
        nf_out[b * snf] = bnf;
    }
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void sampling_sample_kernel(
    const void* __restrict__ logits,
    const float* __restrict__ temperatures,
    const int32_t* __restrict__ top_k_ptr,
    const float* __restrict__ top_p_ptr,
    const float* __restrict__ min_p_ptr,
    const uint32_t* __restrict__ bitmask,
    const uint64_t* __restrict__ rng_seeds,
    const float* __restrict__ uniform_draws,
    int32_t* __restrict__ out_token_ids,
    float* __restrict__ ws_vals,
    int32_t* __restrict__ ws_idx,
    int64_t batch, int64_t vocab,
    int64_t l_s0, int64_t l_s1, bool is_bf16,
    int64_t t_s0, int64_t tk_s0, int64_t tp_s0, int64_t mp_s0,
    int64_t bm_s0, int64_t seed_s0, int64_t draw_s0, int64_t out_s0) {
    const int64_t b = blockIdx.x;
    if (b >= batch) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    const float temp = temperatures[b * t_s0];
    const uint32_t* mask_row = bitmask ? (bitmask + b * bm_s0) : nullptr;
    float* my_vals = ws_vals + b * vocab;
    int32_t* my_idx = ws_idx + b * vocab;

    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_k_rem;
    __shared__ int32_t s_count;
    __shared__ float s_max;

    /* Pass 1: compute greedy argmax and masked values. */
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int64_t i = tid; i < vocab; i += blockDim.x) {
        float v = -INFINITY;
        if (!mask_row || (((mask_row[i >> 5] >> (i & 31)) & 1u) != 0u)) {
            const float raw = b_read_f32(logits, b * l_s0 + i * l_s1, is_bf16);
            if (!(isnan(raw) || (isinf(raw) && raw > 0.0f))) {
                v = raw;
            }
        }
        my_vals[i] = v;
        if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_wval[warp_id] = best_v;
        s_widx[warp_id] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = -INFINITY;
        int32_t gi = 0;
        for (int w = 0; w < num_warps; ++w) {
            if (s_wval[w] > gv || (s_wval[w] == gv && s_widx[w] < gi)) {
                gv = s_wval[w];
                gi = s_widx[w];
            }
        }
        s_max = gv;
        s_widx[0] = gi;
    }
    __syncthreads();

    if (temp <= 0.0f || !isfinite(s_max)) {
        if (tid == 0) out_token_ids[b * out_s0] = s_widx[0];
        return;
    }

    int32_t tk = top_k_ptr ? top_k_ptr[b * tk_s0] : static_cast<int32_t>(vocab);
    if (tk <= 0 || tk > static_cast<int32_t>(vocab)) tk = static_cast<int32_t>(vocab);

    /* Exact 4-pass radix selection for top-K threshold (descending ordered u32). */
    if (tid == 0) {
        s_prefix = 0u;
        s_k_rem = static_cast<uint32_t>(tk);
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t mask_hi = (shift == 24) ? 0u : (~((1u << (shift + 8)) - 1u));
        const uint32_t cur_pref = s_prefix;
        for (int64_t i = tid; i < vocab; i += blockDim.x) {
            const float v = my_vals[i];
            if (!isfinite(v)) continue;
            const uint32_t ord = float_to_ordered_u32(v);
            if ((ord & mask_hi) == cur_pref) {
                atomicAdd(&s_hist[(ord >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_k_rem;
            uint32_t chosen_bin = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const uint32_t c = s_hist[bin];
                if (rem <= c) {
                    chosen_bin = static_cast<uint32_t>(bin);
                    break;
                }
                rem -= c;
            }
            s_prefix |= (chosen_bin << shift);
            s_k_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh_ord = s_prefix;
    if (tid == 0) {
        s_count = 0;
    }
    __syncthreads();

    /* Compact all strictly greater than thresh_ord into my_idx[0..s_count). */
    for (int64_t i = tid; i < vocab; i += blockDim.x) {
        const float v = my_vals[i];
        if (!isfinite(v)) continue;
        const uint32_t ord = float_to_ordered_u32(v);
        if (ord > thresh_ord) {
            const int32_t pos = atomicAdd(&s_count, 1);
            my_idx[pos] = static_cast<int32_t>(i);
        }
    }
    __syncthreads();

    /* Deterministically append ties == thresh_ord in ascending index order on thread 0. */
    if (tid == 0) {
        int32_t cnt = s_count;
        if (cnt < tk) {
            for (int64_t i = 0; i < vocab && cnt < tk; ++i) {
                const float v = my_vals[i];
                if (isfinite(v) && float_to_ordered_u32(v) == thresh_ord) {
                    my_idx[cnt++] = static_cast<int32_t>(i);
                }
            }
        }
        s_count = cnt;

        /* Insertion/shell sort kept candidates (typically <= 256) by (val desc, idx asc). */
        for (int32_t gap = cnt >> 1; gap > 0; gap >>= 1) {
            for (int32_t i = gap; i < cnt; ++i) {
                const int32_t key_idx = my_idx[i];
                const float key_val = my_vals[key_idx];
                int32_t j = i;
                while (j >= gap) {
                    const int32_t prev_idx = my_idx[j - gap];
                    const float prev_val = my_vals[prev_idx];
                    if (prev_val > key_val || (prev_val == key_val && prev_idx < key_idx)) {
                        break;
                    }
                    my_idx[j] = prev_idx;
                    j -= gap;
                }
                my_idx[j] = key_idx;
            }
        }

        const float mx = my_vals[my_idx[0]] / temp;
        double psum = 0.0;
        for (int32_t i = 0; i < cnt; ++i) {
            const double p = exp(static_cast<double>(my_vals[my_idx[i]] / temp - mx));
            my_vals[my_idx[i]] = static_cast<float>(p);
            psum += p;
        }
        const double inv_p = psum > 0.0 ? (1.0 / psum) : 1.0;
        for (int32_t i = 0; i < cnt; ++i) {
            my_vals[my_idx[i]] = static_cast<float>(static_cast<double>(my_vals[my_idx[i]]) * inv_p);
        }

        int32_t keep = cnt;
        if (min_p_ptr != nullptr) {
            const float mp = min_p_ptr[b * mp_s0];
            const float thresh_p = mp * my_vals[my_idx[0]];
            while (keep > 1 && my_vals[my_idx[keep - 1]] < thresh_p) --keep;
        }
        if (top_p_ptr != nullptr) {
            const float tp = top_p_ptr[b * tp_s0];
            if (tp > 0.0f && tp < 1.0f) {
                double cum = 0.0;
                int32_t new_keep = 0;
                for (int32_t i = 0; i < keep; ++i) {
                    cum += static_cast<double>(my_vals[my_idx[i]]);
                    ++new_keep;
                    if (cum >= static_cast<double>(tp)) break;
                }
                keep = new_keep > 1 ? new_keep : 1;
            }
        }

        double sub_sum = 0.0;
        for (int32_t i = 0; i < keep; ++i) sub_sum += static_cast<double>(my_vals[my_idx[i]]);

        double draw = 0.5;
        if (uniform_draws != nullptr) {
            draw = static_cast<double>(uniform_draws[b * draw_s0]);
        } else {
            uint64_t seed = rng_seeds ? rng_seeds[b * seed_s0] : static_cast<uint64_t>(b + 1);
            seed ^= seed >> 30;
            seed *= 0xbf58476d1ce4e5b9ULL;
            seed ^= seed >> 27;
            draw = static_cast<double>(seed >> 11) * (1.0 / 9007199254740992.0);
        }
        draw = fmax(0.0, fmin(0.999999999, draw));
        const double target = draw * sub_sum;
        double cum = 0.0;
        int32_t chosen = my_idx[0];
        for (int32_t i = 0; i < keep; ++i) {
            cum += static_cast<double>(my_vals[my_idx[i]]);
            if (cum >= target) {
                chosen = my_idx[i];
                break;
            }
        }
        out_token_ids[b * out_s0] = chosen;
    }
}

}  // namespace

int32_t launch_kv_norm_rope_write_cuda(const hg_kv_norm_rope_args_t* args, void* stream) {
    const int64_t n = args->kv->shape[0];
    const int64_t d = args->kv->shape[args->kv->ndim - 1];
    const int32_t gs = args->group_size > 0 ? args->group_size : 32;
    const size_t smem = static_cast<size_t>(8 + d) * sizeof(float);
    const int64_t kv_s_last = args->kv->stride[args->kv->ndim - 1];
    const int64_t out_s0 = args->out ? args->out->stride[0] : 0;
    const int64_t out_s_last = args->out ? args->out->stride[args->out->ndim - 1] : 0;
    const int64_t block_size = (args->kv_cache && args->kv_cache->ndim >= 2) ? args->kv_cache->shape[1] : 1;

    const bool fast_d512 =
        (d == 512) && (gs == 32) && ((args->rope_offset & 7) == 0) && ((args->rope_dim & 7) == 0) &&
        (args->kv->dtype == HG_BF16) && (args->weight->dtype == HG_BF16) &&
        (kv_s_last == 1) && ((args->kv->stride[0] & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(args->kv->data) & 15) == 0) &&
        (args->weight->stride[0] == 1) && ((reinterpret_cast<uintptr_t>(args->weight->data) & 15) == 0) &&
        (!args->out || (args->out->dtype == HG_BF16 && out_s_last == 1 && (out_s0 & 7) == 0 &&
                        (reinterpret_cast<uintptr_t>(args->out->data) & 15) == 0)) &&
        (!args->kv_cache || ((args->kv_cache->stride[0] & 7) == 0 && (args->kv_cache->stride[1] & 7) == 0 &&
                             (reinterpret_cast<uintptr_t>(args->kv_cache->data) & 7) == 0));
    if (fast_d512) {
        kv_norm_rope_write_d512_vec8_kernel<<<static_cast<unsigned>(n), 64, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<const uint16_t*>(args->kv->data),
            static_cast<const uint16_t*>(args->weight->data),
            static_cast<const int32_t*>(args->positions->data),
            static_cast<const float*>(args->cos_sin_cache->data),
            args->out ? static_cast<uint16_t*>(args->out->data) : nullptr,
            args->kv_cache ? static_cast<uint8_t*>(args->kv_cache->data) : nullptr,
            args->slot_mapping ? static_cast<const int32_t*>(args->slot_mapping->data) : nullptr,
            n,
            args->kv->stride[0], args->positions->stride[0],
            args->cos_sin_cache->stride[0], args->cos_sin_cache->stride[1],
            out_s0,
            args->kv_cache ? args->kv_cache->stride[0] : 0,
            args->kv_cache ? args->kv_cache->stride[1] : 0,
            block_size,
            args->slot_mapping ? args->slot_mapping->stride[0] : 0,
            args->norm_eps,
            args->rope_dim, args->rope_offset,
            args->cast_back);
        HG_CUDA_B_CHECK(cudaGetLastError());
        return HG_OK;
    }

    kv_norm_rope_write_kernel<<<static_cast<unsigned>(n), 128, smem, static_cast<cudaStream_t>(stream)>>>(
        args->kv->data,
        args->weight->data,
        static_cast<const int32_t*>(args->positions->data),
        static_cast<const float*>(args->cos_sin_cache->data),
        args->out ? args->out->data : nullptr,
        args->kv_cache ? static_cast<uint8_t*>(args->kv_cache->data) : nullptr,
        args->slot_mapping ? static_cast<const int32_t*>(args->slot_mapping->data) : nullptr,
        n, d,
        args->kv->stride[0], kv_s_last,
        args->weight->stride[0], args->positions->stride[0],
        args->cos_sin_cache->stride[0], args->cos_sin_cache->stride[1],
        out_s0, out_s_last,
        args->kv_cache ? args->kv_cache->stride[0] : 0,
        args->kv_cache ? args->kv_cache->stride[1] : 0,
        block_size,
        args->slot_mapping ? args->slot_mapping->stride[0] : 0,
        args->norm_eps,
        args->rope_dim, args->rope_offset,
        args->cast_back, gs,
        args->kv->dtype == HG_BF16,
        args->weight->dtype == HG_BF16,
        args->out ? (args->out->dtype == HG_BF16) : true);
    HG_CUDA_B_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_router_gemv_f32_cuda(const hg_tensor_t* x, const hg_tensor_t* weight,
                                    float* logits_f32, void* stream) {
    const int64_t tokens = x->shape[0];
    const int64_t hidden = x->shape[1];
    const int64_t experts = weight->shape[0];
    const dim3 grid(static_cast<unsigned>(experts), static_cast<unsigned>(tokens));
    router_gemv_f32_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(x->data),
        static_cast<const uint16_t*>(weight->data),
        logits_f32,
        tokens, experts, hidden,
        x->stride[0], weight->stride[0]);
    HG_CUDA_B_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_router_softplus_topk_cuda(const float* logits_f32, const hg_moe_gate_args_t* args,
                                         void* stream) {
    const int64_t tokens = args->x->shape[0];
    const int64_t experts = args->weight->shape[0];
    const int32_t topk = args->num_topk;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (args->expert_counts != nullptr) {
        HG_CUDA_B_CHECK(cudaMemsetAsync(
            args->expert_counts->data, 0, static_cast<size_t>(experts) * sizeof(int32_t), cs));
    }

    const size_t smem = static_cast<size_t>(2 * experts + 16 + 2 * topk) * sizeof(float);
    router_softplus_topk_kernel<<<static_cast<unsigned>(tokens), 256, smem, cs>>>(
        logits_f32,
        args->bias ? static_cast<const float*>(args->bias->data) : nullptr,
        args->mask ? static_cast<const uint8_t*>(args->mask->data) : nullptr,
        static_cast<int32_t*>(args->topk_idx->data),
        static_cast<float*>(args->topk_weights->data),
        args->expert_counts ? static_cast<int32_t*>(args->expert_counts->data) : nullptr,
        tokens, experts, topk,
        args->bias ? args->bias->stride[0] : 0,
        args->mask ? args->mask->stride[0] : 0,
        args->topk_idx->stride[0], args->topk_idx->stride[1],
        args->topk_weights->stride[0], args->topk_weights->stride[1],
        args->expert_counts ? args->expert_counts->stride[0] : 0,
        args->routed_scaling_factor);
    HG_CUDA_B_CHECK(cudaGetLastError());

    if (args->permute_indices != nullptr) {
        const int64_t n = tokens * topk;
        const int blocks = static_cast<int>((n + 255) / 256);
        router_fill_identity_kernel<<<blocks, 256, 0, cs>>>(
            static_cast<int32_t*>(args->permute_indices->data), n, args->permute_indices->stride[0]);
        HG_CUDA_B_CHECK(cudaGetLastError());
    }
    return HG_OK;
}

int32_t launch_mhc_pre_mix_cuda(const hg_mhc_pre_args_t* args, void* stream) {
    const int64_t n = args->x_trunk->shape[0];
    const int64_t hidden = args->x_trunk->shape[2];
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    const int64_t total_lanes = n * 16;
    const int split_blocks = static_cast<int>((total_lanes + 127) / 128);
    mhc_split_sinkhorn_kernel<<<split_blocks, 128, 0, cs>>>(
        static_cast<const float*>(args->input_mixes->data),
        static_cast<const float*>(args->mhc_scale->data),
        static_cast<const float*>(args->mhc_base->data),
        static_cast<float*>(args->pre_mix->data),
        static_cast<float*>(args->post_mix->data),
        static_cast<float*>(args->comb_sinkhorn->data),
        n,
        args->input_mixes->stride[0], args->input_mixes->stride[1],
        args->mhc_scale->stride[0], args->mhc_base->stride[0],
        args->pre_mix->stride[0], args->pre_mix->stride[1],
        args->post_mix->stride[0], args->post_mix->stride[1],
        args->comb_sinkhorn->stride[0], args->comb_sinkhorn->stride[1], args->comb_sinkhorn->stride[2],
        args->sinkhorn_eps, args->sinkhorn_iters);
    HG_CUDA_B_CHECK(cudaGetLastError());

    const int64_t work_x = ((hidden & 7) == 0) ? (hidden >> 3) : hidden;
    const dim3 grid(static_cast<unsigned>((work_x + 255) / 256), static_cast<unsigned>(n));
    mhc_pre_apply_kernel<<<grid, 256, 0, cs>>>(
        static_cast<const uint16_t*>(args->x_trunk->data),
        static_cast<const float*>(args->pre_mix->data),
        static_cast<uint16_t*>(args->out_mixed->data),
        n, hidden,
        args->x_trunk->stride[0], args->x_trunk->stride[1],
        args->pre_mix->stride[0], args->pre_mix->stride[1],
        args->out_mixed->stride[0]);
    HG_CUDA_B_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_mhc_post_mix_cuda(const hg_mhc_post_args_t* args, void* stream) {
    const int64_t n = args->layer_out->shape[0];
    const int64_t hidden = args->layer_out->shape[1];
    if ((hidden & 7) != 0) {
        return failf(HG_ERR_SHAPE, "mhc_post_mix: hidden=%lld must be multiple of 8", static_cast<long long>(hidden));
    }
    const int64_t h8 = hidden >> 3;
    const dim3 grid(static_cast<unsigned>((h8 + 255) / 256), static_cast<unsigned>(n));
    mhc_post_mix_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(args->comb_sinkhorn->data),
        static_cast<const uint16_t*>(args->residual->data),
        static_cast<const float*>(args->post_mix->data),
        static_cast<const uint16_t*>(args->layer_out->data),
        static_cast<uint16_t*>(args->out_trunk->data),
        n, hidden,
        args->comb_sinkhorn->stride[0], args->comb_sinkhorn->stride[1], args->comb_sinkhorn->stride[2],
        args->residual->stride[0], args->residual->stride[1],
        args->post_mix->stride[0], args->post_mix->stride[1],
        args->layer_out->stride[0],
        args->out_trunk->stride[0], args->out_trunk->stride[1]);
    HG_CUDA_B_CHECK(cudaGetLastError());
    return HG_OK;
}

size_t compute_sampling_top2_workspace(const hg_sampling_top2_args_t* args) {
    return static_cast<size_t>(args->logits->shape[0]) * kTop2Splits * sizeof(PartialTop2);
}

int32_t launch_sampling_top2_cuda(const hg_sampling_top2_args_t* args,
                                  void* workspace, size_t workspace_bytes, void* stream) {
    const size_t need = compute_sampling_top2_workspace(args);
    if (workspace_bytes < need || !workspace) {
        return failf(HG_ERR_WORKSPACE, "sampling_top2: insufficient workspace (%zu < %zu)", workspace_bytes, need);
    }
    const int64_t batch = args->logits->shape[0];
    const int64_t vocab = args->logits->shape[1];
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    auto* partials = static_cast<PartialTop2*>(workspace);

    const dim3 g1(kTop2Splits, static_cast<unsigned>(batch));
    sampling_top2_stage1_kernel<<<g1, 256, 0, cs>>>(
        args->logits->data, partials,
        batch, vocab,
        args->logits->stride[0], args->logits->stride[1],
        args->logits->dtype == HG_BF16);
    HG_CUDA_B_CHECK(cudaGetLastError());

    sampling_top2_stage2_kernel<<<static_cast<unsigned>(batch), 32, 0, cs>>>(
        partials,
        static_cast<int32_t*>(args->top1_index->data),
        static_cast<int32_t*>(args->top2_index->data),
        static_cast<float*>(args->top1_value->data),
        static_cast<float*>(args->top2_value->data),
        static_cast<int32_t*>(args->nonfinite->data),
        batch,
        args->top1_index->stride[0], args->top2_index->stride[0],
        args->top1_value->stride[0], args->top2_value->stride[0],
        args->nonfinite->stride[0]);
    HG_CUDA_B_CHECK(cudaGetLastError());
    return HG_OK;
}

size_t compute_sampling_sample_workspace(const hg_sampling_sample_args_t* args) {
    const int64_t batch = args->logits->shape[0];
    const int64_t vocab = args->logits->shape[1];
    const size_t vals_b = static_cast<size_t>(align_up_i64(batch * vocab * 4, 256));
    const size_t idx_b = static_cast<size_t>(align_up_i64(batch * vocab * 4, 256));
    return vals_b + idx_b;
}

int32_t launch_sampling_sample_cuda(const hg_sampling_sample_args_t* args,
                                    void* workspace, size_t workspace_bytes, void* stream) {
    const size_t need = compute_sampling_sample_workspace(args);
    if (workspace_bytes < need || !workspace) {
        return failf(HG_ERR_WORKSPACE, "sampling_sample: insufficient workspace (%zu < %zu)", workspace_bytes, need);
    }
    const int64_t batch = args->logits->shape[0];
    const int64_t vocab = args->logits->shape[1];
    const size_t vals_b = static_cast<size_t>(align_up_i64(batch * vocab * 4, 256));
    auto* ws_vals = static_cast<float*>(workspace);
    auto* ws_idx = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(workspace) + vals_b);

    sampling_sample_kernel<<<static_cast<unsigned>(batch), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        args->logits->data,
        static_cast<const float*>(args->temperatures->data),
        args->top_k ? static_cast<const int32_t*>(args->top_k->data) : nullptr,
        args->top_p ? static_cast<const float*>(args->top_p->data) : nullptr,
        args->min_p ? static_cast<const float*>(args->min_p->data) : nullptr,
        args->bitmask ? static_cast<const uint32_t*>(args->bitmask->data) : nullptr,
        args->rng_seeds ? static_cast<const uint64_t*>(args->rng_seeds->data) : nullptr,
        args->uniform_draws ? static_cast<const float*>(args->uniform_draws->data) : nullptr,
        static_cast<int32_t*>(args->out_token_ids->data),
        ws_vals, ws_idx,
        batch, vocab,
        args->logits->stride[0], args->logits->stride[1],
        args->logits->dtype == HG_BF16,
        args->temperatures->stride[0],
        args->top_k ? args->top_k->stride[0] : 0,
        args->top_p ? args->top_p->stride[0] : 0,
        args->min_p ? args->min_p->stride[0] : 0,
        args->bitmask ? args->bitmask->stride[0] : 0,
        args->rng_seeds ? args->rng_seeds->stride[0] : 0,
        args->uniform_draws ? args->uniform_draws->stride[0] : 0,
        args->out_token_ids->stride[0]);
    HG_CUDA_B_CHECK(cudaGetLastError());
    return HG_OK;
}

}  // namespace hg_b200
