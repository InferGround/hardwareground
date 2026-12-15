#include "hg_b200_common.hpp"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace hg_b200 {

namespace {

#define HG_CUDA_A_CHECK(call)                                                    \
    do {                                                                         \
        cudaError_t err_ = (call);                                               \
        if (err_ != cudaSuccess) {                                               \
            return failf(HG_ERR_BACKEND, "CUDA error (%s): %s",                  \
                         #call, cudaGetErrorString(err_));                       \
        }                                                                        \
    } while (0)

__device__ __forceinline__ float a_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ __forceinline__ float a_bf16_to_f32(uint16_t raw) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
}

__device__ __forceinline__ uint16_t a_f32_to_bf16(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

/* ========================================================================= *
 * OP-A2: MoE Grouped GEMM Padding / SwiGLU / Unpadding Kernels
 * ========================================================================= */

__global__ void moe_psum_scatter_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t x_s0,
    const int32_t* __restrict__ expert_offsets,
    int64_t off_s0,
    int64_t num_experts,
    int64_t mk_align,
    int64_t total_tokens,
    int64_t hidden,
    uint16_t* __restrict__ x_pad_bf16,
    int32_t* __restrict__ psum_layout,
    int32_t* __restrict__ orig_to_padded) {
    /* 1 block per original token -> zero work on unused padding rows.
     * Block 0 thread 0 also writes psum_layout[0..num_experts-1]. */
    const int64_t t = blockIdx.x;
    if (t >= total_tokens) return;

    __shared__ int32_t s_padded_row;

    if (threadIdx.x == 0) {
        int32_t cur = 0;
        int32_t mapped = -1;
        for (int64_t e = 0; e < num_experts; ++e) {
            const int32_t o0 = expert_offsets[e * off_s0];
            const int32_t o1 = expert_offsets[(e + 1) * off_s0];
            const int32_t cnt = (o1 > o0) ? (o1 - o0) : 0;
            const int32_t end_row = cur + cnt;
            if (t == 0) {
                psum_layout[e] = end_row;
            }
            if (t >= o0 && t < o1) {
                mapped = cur + static_cast<int32_t>(t - o0);
            }
            if (cnt > 0) {
                cur = static_cast<int32_t>(((end_row + mk_align - 1) / mk_align) * mk_align);
            }
        }
        orig_to_padded[t] = mapped;
        s_padded_row = mapped;
    }
    __syncthreads();

    const int32_t dst_row = s_padded_row;
    if (dst_row < 0) return;

    const int64_t h8 = hidden >> 3;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(x_bf16 + t * x_s0);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(x_pad_bf16 + static_cast<int64_t>(dst_row) * hidden);
    for (int64_t idx = threadIdx.x; idx < h8; idx += blockDim.x) {
        dst[idx] = __ldg(src + idx);
    }
}

__global__ void moe_psum_scatter_fp8_kernel(
    const uint8_t* __restrict__ x_fp8,
    int64_t x_s0,
    const uint8_t* __restrict__ sf_u8,
    const float* __restrict__ sf_f32,
    bool sf_is_f32,
    int64_t sf_s0,
    int64_t sf_s1,
    const int32_t* __restrict__ expert_offsets,
    int64_t off_s0,
    int64_t num_experts,
    int64_t mk_align,
    int64_t total_tokens,
    int64_t m_cap,
    int64_t hidden,
    uint8_t* __restrict__ x_pad_fp8,
    int32_t* __restrict__ sfa_x_tma,
    int32_t* __restrict__ psum_layout,
    int32_t* __restrict__ orig_to_padded) {
    /* 1 block per active token: computes psum_layout, scatters FP8 row (uint4 16B),
     * and packs UE8M0/F32 scales directly into column-major TMA I32 sfa_x_tma[kw, m_cap]. */
    const int64_t t = blockIdx.x;
    if (t >= total_tokens) return;

    __shared__ int32_t s_padded_row;
    if (threadIdx.x == 0) {
        int32_t cur = 0;
        int32_t mapped = -1;
        for (int64_t e = 0; e < num_experts; ++e) {
            const int32_t o0 = expert_offsets[e * off_s0];
            const int32_t o1 = expert_offsets[(e + 1) * off_s0];
            const int32_t cnt = (o1 > o0) ? (o1 - o0) : 0;
            const int32_t end_row = cur + cnt;
            if (t == 0) {
                psum_layout[e] = end_row;
            }
            if (t >= o0 && t < o1) {
                mapped = cur + static_cast<int32_t>(t - o0);
            }
            if (cnt > 0) {
                cur = static_cast<int32_t>(((end_row + mk_align - 1) / mk_align) * mk_align);
            }
        }
        orig_to_padded[t] = mapped;
        s_padded_row = mapped;
    }
    __syncthreads();

    const int32_t dst_row = s_padded_row;
    if (dst_row < 0) return;

    const int64_t h16 = hidden >> 4;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(x_fp8 + t * x_s0);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(x_pad_fp8 + static_cast<int64_t>(dst_row) * hidden);
    for (int64_t idx = threadIdx.x; idx < h16; idx += blockDim.x) {
        dst[idx] = __ldg(src + idx);
    }

    const int64_t kb = hidden >> 5;
    const int64_t kw = (kb + 3) >> 2;
    const int64_t sf_base = t * sf_s0;
    for (int64_t kw_idx = threadIdx.x; kw_idx < kw; kw_idx += blockDim.x) {
        uint32_t packed = 0;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int64_t kb_idx = kw_idx * 4 + b;
            uint8_t byte_val = 0;
            if (kb_idx < kb) {
                const int64_t off = sf_base + kb_idx * sf_s1;
                if (!sf_is_f32) {
                    byte_val = sf_u8[off];
                } else {
                    const float v = fmaxf(fabsf(sf_f32[off]), 1e-30f);
                    const uint32_t bits = __float_as_uint(v);
                    const int32_t exp_up = static_cast<int32_t>(((bits - 1u) >> 23) + 1u);
                    byte_val = static_cast<uint8_t>(exp_up < 1 ? 1 : (exp_up > 254 ? 254 : exp_up));
                }
            }
            packed |= static_cast<uint32_t>(byte_val) << (8 * b);
        }
        sfa_x_tma[kw_idx * m_cap + dst_row] = static_cast<int32_t>(packed);
    }
}

__global__ void moe_swiglu_quant_fp8_active_kernel(
    const uint16_t* __restrict__ gate_up,
    const int32_t* __restrict__ orig_to_padded,
    int64_t total_tokens,
    int64_t m_cap,
    int64_t inter,
    bool interleaved,
    float swiglu_limit,
    uint8_t* __restrict__ act_fp8,
    int32_t* __restrict__ sfa_act_tma) {
    /* Fused active-token SwiGLU + dynamic group-32 UE8M0 FP8 quantization +
     * direct TMA I32 scale packing (zero shared memory, 128-bit load, 64-bit FP8 store). */
    const int64_t t = blockIdx.x;
    if (t >= total_tokens) return;
    const int32_t r = orig_to_padded[t];
    if (r < 0) return;

    const int lane = threadIdx.x & 31;
    const int64_t i8 = inter >> 3;
    const int64_t i8_aligned = ((i8 + 31) >> 5) << 5;
    const int64_t kb = inter >> 5;
    const int64_t kw = (kb + 3) >> 2;

    const uint16_t* __restrict__ row = gate_up + static_cast<int64_t>(r) * (2 * inter);
    const uint4* __restrict__ g4 = reinterpret_cast<const uint4*>(row);
    const uint4* __restrict__ u4 = reinterpret_cast<const uint4*>(row + inter);
    uint2* __restrict__ act_v2 = reinterpret_cast<uint2*>(act_fp8 + static_cast<int64_t>(r) * inter);

    for (int64_t iv = threadIdx.x; iv < i8_aligned; iv += blockDim.x) {
        float y[8];
        float t_amax = 0.0f;
        const bool active = (iv < i8);
        if (active) {
            if (!interleaved) {
                const uint4 gw = __ldg(g4 + iv);
                const uint4 uw = __ldg(u4 + iv);
                const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gw);
                const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&uw);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    float gv = __bfloat162float(gb[u]);
                    float uv = __bfloat162float(ub[u]);
                    if (swiglu_limit > 0.0f) {
                        gv = fminf(gv, swiglu_limit);
                        uv = fminf(uv, swiglu_limit);
                    }
                    const float val = (gv / (1.0f + expf(-gv))) * uv;
                    y[u] = val;
                    t_amax = fmaxf(t_amax, fabsf(val));
                }
            } else {
                const uint4 gw = __ldg(reinterpret_cast<const uint4*>(row + (iv << 4)));
                const uint4 uw = __ldg(reinterpret_cast<const uint4*>(row + (iv << 4) + 8));
                const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gw);
                const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&uw);
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    float gv = __bfloat162float(gb[u]);
                    float uv = __bfloat162float(ub[u]);
                    if (swiglu_limit > 0.0f) {
                        gv = fminf(gv, swiglu_limit);
                        uv = fminf(uv, swiglu_limit);
                    }
                    const float val = (gv / (1.0f + expf(-gv))) * uv;
                    y[u] = val;
                    t_amax = fmaxf(t_amax, fabsf(val));
                }
            }
        }

        /* 4 consecutive threads = 32 elements = 1 quantization group. */
        float gmax = fmaxf(t_amax, __shfl_xor_sync(0xffffffffu, t_amax, 1));
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));
        gmax = fmaxf(gmax, 1e-4f);

        const float raw_scale = gmax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(raw_scale);
        const int32_t e = static_cast<int32_t>(((bits - 1u) >> 23) + 1u) - 127;
        const float qscale = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
        const uint32_t sf_byte = active ? static_cast<uint32_t>(static_cast<uint8_t>(e + 127)) : 0u;

        if (active) {
            uint2 fp8_pack{};
            uint8_t* fp8_bytes = reinterpret_cast<uint8_t*>(&fp8_pack);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                fp8_bytes[u] = static_cast<uint8_t>(
                    __nv_cvt_float_to_fp8(y[u] * qscale, __NV_SATFINITE, __NV_E4M3));
            }
            act_v2[iv] = fp8_pack;
        }

        /* Pack 4 consecutive group scales (lanes +0, +4, +8, +12) into 1 TMA int32 word. */
        const uint32_t b0 = sf_byte;
        const uint32_t b1 = __shfl_down_sync(0xffffffffu, sf_byte, 4);
        const uint32_t b2 = __shfl_down_sync(0xffffffffu, sf_byte, 8);
        const uint32_t b3 = __shfl_down_sync(0xffffffffu, sf_byte, 12);
        const int64_t k_word = iv >> 4;
        if ((lane & 15) == 0 && k_word < kw) {
            const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            sfa_act_tma[k_word * m_cap + r] = static_cast<int32_t>(packed);
        }
    }
}

__global__ void moe_swiglu_active_kernel(
    const uint16_t* __restrict__ gate_up,
    const int32_t* __restrict__ orig_to_padded,
    int64_t total_tokens, int64_t inter,
    bool interleaved,
    float swiglu_limit,
    uint16_t* __restrict__ act_bf16) {
    const int64_t t = blockIdx.x;
    if (t >= total_tokens) return;
    const int32_t r = orig_to_padded[t];
    if (r < 0) return;

    const uint16_t* __restrict__ row = gate_up + static_cast<int64_t>(r) * (2 * inter);
    uint16_t* __restrict__ out = act_bf16 + static_cast<int64_t>(r) * inter;

    if (!interleaved && (inter & 7) == 0) {
        const int64_t i8 = inter >> 3;
        const uint4* __restrict__ g4 = reinterpret_cast<const uint4*>(row);
        const uint4* __restrict__ u4 = reinterpret_cast<const uint4*>(row + inter);
        uint4* __restrict__ o4 = reinterpret_cast<uint4*>(out);
        for (int64_t idx = threadIdx.x; idx < i8; idx += blockDim.x) {
            const uint4 gw = __ldg(g4 + idx);
            const uint4 uw = __ldg(u4 + idx);
            const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&gw);
            const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&uw);
            uint4 ow{};
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ow);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float gv = __bfloat162float(gb[u]);
                float uv = __bfloat162float(ub[u]);
                if (swiglu_limit > 0.0f) {
                    gv = fminf(gv, swiglu_limit);
                    uv = fminf(uv, swiglu_limit);
                }
                const float silu = gv / (1.0f + expf(-gv));
                ob[u] = __float2bfloat16_rn(silu * uv);
            }
            o4[idx] = ow;
        }
        return;
    }

    for (int64_t i = threadIdx.x; i < inter; i += blockDim.x) {
        const int64_t gate_col = interleaved ? ((i >> 3) * 16 + (i & 7)) : i;
        const int64_t up_col = interleaved ? (gate_col + 8) : (inter + i);
        float gv = a_bf16_to_f32(row[gate_col]);
        float uv = a_bf16_to_f32(row[up_col]);
        if (swiglu_limit > 0.0f) {
            gv = fminf(gv, swiglu_limit);
            uv = fminf(uv, swiglu_limit);
        }
        const float silu = gv / (1.0f + expf(-gv));
        out[i] = a_f32_to_bf16(silu * uv);
    }
}

__global__ void moe_unpad_active_kernel(
    const uint16_t* __restrict__ out_pad_bf16,
    const int32_t* __restrict__ orig_to_padded,
    int64_t total_tokens, int64_t hidden,
    uint16_t* __restrict__ out_bf16, int64_t out_s0) {
    const int64_t t = blockIdx.x;
    if (t >= total_tokens) return;
    const int32_t r = orig_to_padded[t];
    if (r < 0) return;

    const int64_t h8 = hidden >> 3;
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(out_pad_bf16 + static_cast<int64_t>(r) * hidden);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(out_bf16 + t * out_s0);
    for (int64_t idx = threadIdx.x; idx < h8; idx += blockDim.x) {
        dst[idx] = __ldg(src + idx);
    }
}

/* ========================================================================= *
 * OP-A3: Pre Q-Norm + Interleaved RoPE & Post Conjugate RoPE for FlashMLA
 * ========================================================================= */

__global__ void mla_pre_q_norm_rope_kernel(
    const uint16_t* __restrict__ q_in,
    const int32_t* __restrict__ token_positions,
    const float* __restrict__ cos_sin_cache,
    uint16_t* __restrict__ q_out,
    int64_t total_q, int64_t h_q, int64_t head_dim, int64_t rope_dim,
    int64_t q_s0, int64_t q_s1, int64_t pos_s0, int64_t cs_s0, int64_t cs_s1,
    float rms_norm_eps, int32_t enable_q_norm) {
    const int64_t h = blockIdx.x;
    const int64_t t = blockIdx.y;
    if (h >= h_q || t >= total_q) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    extern __shared__ float smem[];
    float* s_warp = smem;
    float* s_q = smem + 8;

    const uint16_t* src_row = q_in + t * q_s0 + h * q_s1;
    float sq = 0.0f;
    for (int64_t d = tid; d < head_dim; d += blockDim.x) {
        const float v = a_bf16_to_f32(src_row[d]);
        s_q[d] = v;
        sq += v * v;
    }

    float rstd = 1.0f;
    if (enable_q_norm != 0) {
        sq = a_warp_sum(sq);
        if (lane == 0) s_warp[warp_id] = sq;
        __syncthreads();
        if (warp_id == 0) {
            float val = (lane < num_warps) ? s_warp[lane] : 0.0f;
            val = a_warp_sum(val);
            if (lane == 0) s_warp[0] = rsqrtf(val / static_cast<float>(head_dim) + rms_norm_eps);
        }
        __syncthreads();
        rstd = s_warp[0];
    } else {
        __syncthreads();
    }

    const int64_t pos = token_positions[t * pos_s0];
    const float* cs_row = cos_sin_cache + pos * cs_s0;
    const int64_t half_rope = rope_dim >> 1;
    for (int64_t j = tid; j < half_rope; j += blockDim.x) {
        const int64_t d0 = (head_dim - rope_dim) + (j << 1);
        const float x0 = s_q[d0];
        const float x1 = s_q[d0 + 1];
        const float c = cs_row[j * cs_s1];
        const float s = cs_row[(half_rope + j) * cs_s1];
        s_q[d0] = __bfloat162float(__float2bfloat16_rn(x0 * c - x1 * s));
        s_q[d0 + 1] = __bfloat162float(__float2bfloat16_rn(x0 * s + x1 * c));
    }
    __syncthreads();

    uint16_t* dst_row = q_out + (t * h_q + h) * head_dim;
    for (int64_t d = tid; d < head_dim; d += blockDim.x) {
        dst_row[d] = a_f32_to_bf16(s_q[d] * rstd);
    }
}

__global__ void mla_pad_indices_kernel(
    const int32_t* __restrict__ src_idx,
    int64_t total_q, int64_t src_topk, int64_t dst_topk,
    int64_t src_s0, int64_t src_s_last,
    int32_t* __restrict__ dst_idx) {
    const int64_t t = blockIdx.y;
    const int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= total_q || k >= dst_topk) return;
    dst_idx[t * dst_topk + k] = (k < src_topk) ? src_idx[t * src_s0 + k * src_s_last] : -1;
}

__global__ void mla_pre_q_norm_rope_d512_vec8_kernel(
    const uint16_t* __restrict__ q_in,
    const int32_t* __restrict__ token_positions,
    const float* __restrict__ cos_sin_cache,
    uint16_t* __restrict__ q_out,
    int64_t total_q, int64_t h_q, int64_t rope_dim,
    int64_t q_s0, int64_t q_s1,
    int64_t pos_s0, int64_t cs_s0, int64_t cs_s1,
    float rms_norm_eps, int32_t enable_q_norm) {
    /* 64 threads (2 warps) per (token, head) for D=512:
     * 128-bit uint4 coalesced load/store, zero smem row round-trip, zero-shuffle in-register RoPE,
     * 0 __syncthreads() when enable_q_norm==0 and 1 __syncthreads() when enable_q_norm!=0. */
    const int64_t h = blockIdx.x;
    const int64_t t = blockIdx.y;
    if (h >= h_q || t >= total_q) return;

    __shared__ float s_warp[2];

    const int tid = threadIdx.x; /* 0..63 */
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int d_base = tid << 3;

    const uint4* __restrict__ q_v4 = reinterpret_cast<const uint4*>(q_in + t * q_s0 + h * q_s1);
    const uint4 qw = __ldg(q_v4 + tid);
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qw);

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const float fv = __bfloat162float(qb[u]);
        v[u] = fv;
        sq = fmaf(fv, fv, sq);
    }

    float rstd = 1.0f;
    if (enable_q_norm != 0) {
        sq = a_warp_sum(sq);
        if (lane == 0) s_warp[warp_id] = sq;
        __syncthreads();
        rstd = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 512.0f) + rms_norm_eps);
    }

    const int32_t rope_start = 512 - static_cast<int32_t>(rope_dim);
    if (d_base >= rope_start) {
        const int64_t pos = token_positions[t * pos_s0];
        const float* cs_row = cos_sin_cache + pos * cs_s0;
        const int64_t half_rope = rope_dim >> 1;
        const int64_t j_base = (d_base - rope_start) >> 1;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int64_t j = j_base + p;
            const float c = cs_row[j * cs_s1];
            const float s = cs_row[(half_rope + j) * cs_s1];
            const float x0 = v[2 * p];
            const float x1 = v[2 * p + 1];
            v[2 * p] = __bfloat162float(__float2bfloat16_rn(x0 * c - x1 * s));
            v[2 * p + 1] = __bfloat162float(__float2bfloat16_rn(x0 * s + x1 * c));
        }
    }

    uint4 out_w{};
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_w);
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        ob[u] = __float2bfloat16_rn(v[u] * rstd);
    }
    reinterpret_cast<uint4*>(q_out + (t * h_q + h) * 512)[tid] = out_w;
}

__global__ void mla_post_conj_rope_fast_kernel(
    uint16_t* __restrict__ out_bf16,
    const int32_t* __restrict__ token_positions,
    const float* __restrict__ cos_sin_cache,
    int64_t total_q, int64_t h_q, int64_t head_dim, int64_t rope_dim,
    int64_t out_s0, int64_t out_s1, int64_t pos_s0, int64_t cs_s0, int64_t cs_s1) {
    /* 8 warps per block = 8 heads per block, 1 warp (32 lanes) = 32 RoPE pairs (rope_dim=64). */
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int64_t h = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
    const int64_t t = blockIdx.y;
    const int64_t half_rope = rope_dim >> 1;
    if (h >= h_q || t >= total_q || lane >= half_rope) return;

    const int64_t pos = token_positions[t * pos_s0];
    const float* cs_row = cos_sin_cache + pos * cs_s0;
    const float c = cs_row[lane * cs_s1];
    const float s = -cs_row[(half_rope + lane) * cs_s1];

    const int64_t d0 = (head_dim - rope_dim) + (lane << 1);
    auto* pair_ptr = reinterpret_cast<__nv_bfloat162*>(out_bf16 + t * out_s0 + h * out_s1 + d0);
    const __nv_bfloat162 x01 = *pair_ptr;
    const float x0 = __bfloat162float(x01.x);
    const float x1 = __bfloat162float(x01.y);
    __nv_bfloat162 y01;
    y01.x = __float2bfloat16_rn(x0 * c - x1 * s);
    y01.y = __float2bfloat16_rn(x0 * s + x1 * c);
    *pair_ptr = y01;
}

__global__ void mla_post_conj_rope_kernel(
    uint16_t* __restrict__ out_bf16,
    const int32_t* __restrict__ token_positions,
    const float* __restrict__ cos_sin_cache,
    int64_t total_q, int64_t h_q, int64_t head_dim, int64_t rope_dim,
    int64_t out_s0, int64_t out_s1, int64_t pos_s0, int64_t cs_s0, int64_t cs_s1) {
    const int64_t h = blockIdx.x;
    const int64_t t = blockIdx.y;
    const int64_t j = threadIdx.x;
    const int64_t half_rope = rope_dim >> 1;
    if (h >= h_q || t >= total_q || j >= half_rope) return;

    const int64_t pos = token_positions[t * pos_s0];
    const float* cs_row = cos_sin_cache + pos * cs_s0;
    const float c = cs_row[j * cs_s1];
    const float s = -cs_row[(half_rope + j) * cs_s1];

    uint16_t* row = out_bf16 + t * out_s0 + h * out_s1;
    const int64_t d0 = (head_dim - rope_dim) + (j << 1);
    const float x0 = a_bf16_to_f32(row[d0]);
    const float x1 = a_bf16_to_f32(row[d0 + 1]);
    row[d0] = a_f32_to_bf16(x0 * c - x1 * s);
    row[d0 + 1] = a_f32_to_bf16(x0 * s + x1 * c);
}

/* ========================================================================= *
 * OP-A4: Sparse Indexer Scores & Candidate Chain Kernels
 * ========================================================================= */

__global__ void indexer_scores_bf16_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ w_bf16,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ ends,
    uint16_t* __restrict__ scores_bf16,
    int64_t sq, int64_t nh, int64_t skv, int64_t head_dim,
    int64_t q_s0, int64_t q_s1, int64_t k_s0, int64_t w_s0, int64_t w_s1,
    int64_t st_s0, int64_t en_s0, int64_t score_stride,
    float softmax_scale, float head_scale) {
    /* 1 block handles 1 query row and 32 KV tokens (8 warps * 4 tokens/warp). */
    const int64_t row = blockIdx.y;
    const int64_t kv_base = static_cast<int64_t>(blockIdx.x) * 32;
    if (row >= sq) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    extern __shared__ uint16_t s_raw[];
    uint16_t* s_q = s_raw;                                        /* [nh * head_dim] */
    float* s_w = reinterpret_cast<float*>(s_q + nh * head_dim);   /* [nh] */

    const int64_t q_elems = nh * head_dim;
    const uint16_t* q_row = q_bf16 + row * q_s0;
    for (int64_t i = tid; i < q_elems; i += blockDim.x) {
        const int64_t h = i / head_dim;
        const int64_t d = i % head_dim;
        s_q[i] = q_row[h * q_s1 + d];
    }
    if (tid < nh) {
        const float raw = a_bf16_to_f32(w_bf16[row * w_s0 + tid * w_s1]);
        const float scaled = (raw * softmax_scale) * head_scale;
        s_w[tid] = __bfloat162float(__float2bfloat16_rn(scaled));
    }
    __syncthreads();

    const int32_t st = starts[row * st_s0];
    const int32_t en = ends[row * en_s0];
    constexpr uint16_t kNegInfBf16 = 0xff80u;

    for (int sub = 0; sub < 4; ++sub) {
        const int64_t kv = kv_base + warp_id * 4 + sub;
        if (kv >= score_stride) continue;
        if (kv >= skv || kv < st || kv >= en) {
            if (lane == 0) {
                scores_bf16[row * score_stride + kv] = kNegInfBf16;
            }
            continue;
        }

        const uint16_t* k_row = k_bf16 + kv * k_s0;
        /* For head_dim == 128, each lane holds 4 consecutive dims in registers. */
        float kv_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int64_t d_off = lane * 4;
        if (d_off + 3 < head_dim) {
            const uint2 kw = *reinterpret_cast<const uint2*>(k_row + d_off);
            const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
            kv_reg[0] = __bfloat162float(kb[0]);
            kv_reg[1] = __bfloat162float(kb[1]);
            kv_reg[2] = __bfloat162float(kb[2]);
            kv_reg[3] = __bfloat162float(kb[3]);
        } else {
            for (int u = 0; u < 4 && (d_off + u) < head_dim; ++u) {
                kv_reg[u] = a_bf16_to_f32(k_row[d_off + u]);
            }
        }

        float total = 0.0f;
        for (int64_t h = 0; h < nh; ++h) {
            const uint16_t* qh = s_q + h * head_dim;
            float dot = 0.0f;
            if (d_off + 3 < head_dim) {
                const uint2 qw = *reinterpret_cast<const uint2*>(qh + d_off);
                const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qw);
                dot += __bfloat162float(qb[0]) * kv_reg[0];
                dot += __bfloat162float(qb[1]) * kv_reg[1];
                dot += __bfloat162float(qb[2]) * kv_reg[2];
                dot += __bfloat162float(qb[3]) * kv_reg[3];
            } else {
                for (int u = 0; u < 4 && (d_off + u) < head_dim; ++u) {
                    dot += a_bf16_to_f32(qh[d_off + u]) * kv_reg[u];
                }
            }
            dot = a_warp_sum(dot);
            if (dot > 0.0f) {
                total += dot * s_w[h];
            }
        }
        if (lane == 0) {
            scores_bf16[row * score_stride + kv] = a_f32_to_bf16(total);
        }
    }
}

__global__ void candidate_chain_simple_kernel(
    const uint16_t* __restrict__ scores,
    const int32_t* __restrict__ valid_lens,
    int32_t* __restrict__ blocks,
    int32_t* __restrict__ valid_blocks,
    int32_t* __restrict__ indices,
    int32_t* __restrict__ selected,
    int64_t rows, int64_t max_cols,
    int64_t sc_s0, int64_t sc_s1,
    int64_t vl_s0, int64_t blk_s0, int64_t blk_s1,
    int64_t vb_s0, int64_t idx_s0, int64_t idx_s1, int64_t sel_s0,
    int32_t mode, int32_t block_size, int32_t topk_blocks, int32_t top_k) {
    const int64_t r = blockIdx.x;
    if (r >= rows || threadIdx.x != 0) return;

    const int32_t vlen = min(static_cast<int32_t>(max_cols), max(0, valid_lens[r * vl_s0]));
    const int32_t n_blocks = (vlen + block_size - 1) / block_size;
    int32_t* blk_row = blocks + r * blk_s0;

    int32_t vb = 0;
    if (mode == 1) {
        vb = valid_blocks[r * vb_s0];
    } else {
        vb = n_blocks;
        valid_blocks[r * vb_s0] = vb;
        const int32_t keep_b = min(topk_blocks, n_blocks);
        /* Deterministic selection of top keep_b blocks. */
        for (int32_t k = 0; k < keep_b; ++k) {
            float best_v = -INFINITY;
            int32_t best_b = -1;
            for (int32_t b = 0; b < n_blocks; ++b) {
                bool used = false;
                for (int32_t p = 0; p < k; ++p) {
                    if (blk_row[p * blk_s1] == b) { used = true; break; }
                }
                if (used) continue;
                float mx = -INFINITY;
                if (b + 1 == n_blocks) {
                    mx = INFINITY;
                } else {
                    const int32_t t0 = b * block_size;
                    const int32_t t1 = min(vlen, t0 + block_size);
                    for (int32_t t = t0; t < t1; ++t) {
                        mx = fmaxf(mx, a_bf16_to_f32(scores[r * sc_s0 + t * sc_s1]));
                    }
                }
                if (best_b < 0 || mx > best_v || (mx == best_v && b < best_b)) {
                    best_v = mx;
                    best_b = b;
                }
            }
            blk_row[k * blk_s1] = best_b;
        }
        for (int32_t i = 1; i < keep_b; ++i) {
            const int32_t key = blk_row[i * blk_s1];
            int32_t j = i - 1;
            while (j >= 0 && blk_row[j * blk_s1] > key) {
                blk_row[(j + 1) * blk_s1] = blk_row[j * blk_s1];
                --j;
            }
            blk_row[(j + 1) * blk_s1] = key;
        }
        for (int32_t k = keep_b; k < topk_blocks; ++k) {
            blk_row[k * blk_s1] = -1;
        }
    }

    const int32_t inspect_b = min(topk_blocks, vb);
    int32_t* dst = indices + r * idx_s0;
    int32_t keep_t = 0;
    for (int32_t k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        int32_t best_t = -1;
        for (int32_t bi = 0; bi < inspect_b; ++bi) {
            const int32_t b = blk_row[bi * blk_s1];
            if (b < 0) continue;
            const int32_t t0 = b * block_size;
            const int32_t t1 = min(vlen, t0 + block_size);
            for (int32_t t = t0; t < t1; ++t) {
                bool used = false;
                for (int32_t p = 0; p < keep_t; ++p) {
                    if (dst[p * idx_s1] == t) { used = true; break; }
                }
                if (used) continue;
                const float sv = a_bf16_to_f32(scores[r * sc_s0 + t * sc_s1]);
                if (best_t < 0 || sv > best_v || (sv == best_v && t < best_t)) {
                    best_v = sv;
                    best_t = t;
                }
            }
        }
        if (best_t < 0) break;
        dst[keep_t++ * idx_s1] = best_t;
    }
    for (int32_t i = 1; i < keep_t; ++i) {
        const int32_t key = dst[i * idx_s1];
        int32_t j = i - 1;
        while (j >= 0 && dst[j * idx_s1] > key) {
            dst[(j + 1) * idx_s1] = dst[j * idx_s1];
            --j;
        }
        dst[(j + 1) * idx_s1] = key;
    }
    for (int32_t k = keep_t; k < top_k; ++k) {
        dst[k * idx_s1] = -1;
    }
    selected[r * sel_s0] = keep_t;
}

__global__ void indexer_relu_reduce_kernel(
    const float* __restrict__ dots_f32,
    const uint16_t* __restrict__ w_bf16,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ ends,
    uint16_t* __restrict__ scores_bf16,
    int64_t sq, int64_t nh, int64_t skv,
    int64_t w_s0, int64_t w_s1,
    int64_t st_s0, int64_t en_s0,
    int64_t score_stride,
    float softmax_scale, float head_scale) {
    const int64_t row = blockIdx.y;
    const int64_t kv = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= sq) return;

    extern __shared__ float s_w[];
    if (threadIdx.x < nh) {
        const float raw = a_bf16_to_f32(w_bf16[row * w_s0 + threadIdx.x * w_s1]);
        const float scaled = (raw * softmax_scale) * head_scale;
        s_w[threadIdx.x] = __bfloat162float(__float2bfloat16_rn(scaled));
    }
    __syncthreads();

    if (kv >= score_stride) return;
    const int32_t st = starts[row * st_s0];
    const int32_t en = ends[row * en_s0];
    constexpr uint16_t kNegInfBf16 = 0xff80u;
    if (kv >= skv || kv < st || kv >= en) {
        scores_bf16[row * score_stride + kv] = kNegInfBf16;
        return;
    }

    const float* __restrict__ base = dots_f32 + row * nh * skv + kv;
    float acc = 0.0f;
    #pragma unroll 4
    for (int64_t h = 0; h < nh; ++h) {
        const float d = __ldg(base + h * skv);
        if (d > 0.0f) {
            acc = fmaf(d, s_w[h], acc);
        }
    }
    scores_bf16[row * score_stride + kv] = a_f32_to_bf16(acc);
}

}  // namespace

int32_t launch_moe_psum_scatter_cuda(const hg_tensor_t* x, const hg_tensor_t* expert_offsets,
                                     int64_t num_experts, int64_t mk_align,
                                     void* x_pad_bf16, int32_t* psum_layout, int32_t* orig_to_padded,
                                     void* stream) {
    const int64_t total_tokens = x->shape[0];
    if (total_tokens <= 0) return HG_OK;
    const int64_t hidden = x->shape[1];
    moe_psum_scatter_kernel<<<static_cast<unsigned>(total_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(x->data), x->stride[0],
        static_cast<const int32_t*>(expert_offsets->data),
        expert_offsets->stride[0],
        num_experts, mk_align, total_tokens, hidden,
        static_cast<uint16_t*>(x_pad_bf16), psum_layout, orig_to_padded);
    HG_CUDA_A_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_moe_psum_scatter_fp8_cuda(const hg_tensor_t* x, const hg_tensor_t* expert_offsets,
                                         int64_t num_experts, int64_t mk_align, int64_t m_cap,
                                         void* x_pad_fp8, int32_t* sfa_x_tma,
                                         int32_t* psum_layout, int32_t* orig_to_padded,
                                         void* stream) {
    const int64_t total_tokens = x->shape[0];
    if (total_tokens <= 0) return HG_OK;
    const int64_t hidden = x->shape[1];
    moe_psum_scatter_fp8_kernel<<<static_cast<unsigned>(total_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(x->data), x->stride[0],
        static_cast<const uint8_t*>(x->scale_data),
        static_cast<const float*>(x->scale_data),
        x->scale_dtype == HG_F32,
        x->scale_stride[0], x->scale_stride[1],
        static_cast<const int32_t*>(expert_offsets->data),
        expert_offsets->stride[0],
        num_experts, mk_align, total_tokens, m_cap, hidden,
        static_cast<uint8_t*>(x_pad_fp8), sfa_x_tma, psum_layout, orig_to_padded);
    HG_CUDA_A_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_moe_swiglu_active_cuda(const void* gate_up_bf16, const int32_t* orig_to_padded,
                                      int64_t total_tokens, int64_t inter, bool interleaved,
                                      float swiglu_limit, void* act_bf16, void* stream) {
    if (total_tokens <= 0) return HG_OK;
    moe_swiglu_active_kernel<<<static_cast<unsigned>(total_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(gate_up_bf16),
        orig_to_padded, total_tokens, inter, interleaved, swiglu_limit,
        static_cast<uint16_t*>(act_bf16));
    HG_CUDA_A_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_moe_swiglu_quant_fp8_active_cuda(const void* gate_up_bf16, const int32_t* orig_to_padded,
                                                int64_t total_tokens, int64_t m_cap, int64_t inter,
                                                bool interleaved, float swiglu_limit,
                                                void* act_fp8, int32_t* sfa_act_tma, void* stream) {
    if (total_tokens <= 0) return HG_OK;
    const int threads = (inter == 2304) ? 288 : 256;
    moe_swiglu_quant_fp8_active_kernel<<<static_cast<unsigned>(total_tokens), threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(gate_up_bf16),
        orig_to_padded, total_tokens, m_cap, inter, interleaved, swiglu_limit,
        static_cast<uint8_t*>(act_fp8), sfa_act_tma);
    HG_CUDA_A_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_moe_unpad_active_cuda(const void* out_pad_bf16, const int32_t* orig_to_padded,
                                     int64_t total_tokens, int64_t hidden,
                                     hg_tensor_t* out, void* stream) {
    if (total_tokens <= 0) return HG_OK;
    moe_unpad_active_kernel<<<static_cast<unsigned>(total_tokens), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(out_pad_bf16),
        orig_to_padded, total_tokens, hidden,
        static_cast<uint16_t*>(out->data), out->stride[0]);
    HG_CUDA_A_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_mla_pre_q_norm_rope_cuda(const hg_mla_args_t* args, void* q_out_bf16,
                                        int32_t* padded_indices, int64_t padded_topk,
                                        void* stream) {
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int64_t total_q = args->q->shape[0];
    const int64_t h_q = args->q->shape[1];
    const int64_t head_dim = args->q->shape[2];
    const int64_t rope_dim = args->rope_dim > 0 ? args->rope_dim : 64;
    const size_t smem = static_cast<size_t>(8 + head_dim) * sizeof(float);

    const dim3 grid_q(static_cast<unsigned>(h_q), static_cast<unsigned>(total_q));
    const bool fast_q =
        (head_dim == 512) && ((rope_dim & 7) == 0) &&
        (args->q->stride[2] == 1) && ((args->q->stride[1] & 7) == 0) && ((args->q->stride[0] & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(args->q->data) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(q_out_bf16) & 15) == 0);
    if (fast_q) {
        mla_pre_q_norm_rope_d512_vec8_kernel<<<grid_q, 64, 0, cs>>>(
            static_cast<const uint16_t*>(args->q->data),
            static_cast<const int32_t*>(args->token_positions->data),
            static_cast<const float*>(args->cos_sin_cache->data),
            static_cast<uint16_t*>(q_out_bf16),
            total_q, h_q, rope_dim,
            args->q->stride[0], args->q->stride[1],
            args->token_positions->stride[0],
            args->cos_sin_cache->stride[0], args->cos_sin_cache->stride[1],
            args->rms_norm_eps, args->enable_q_norm);
    } else {
        mla_pre_q_norm_rope_kernel<<<grid_q, 128, smem, cs>>>(
            static_cast<const uint16_t*>(args->q->data),
            static_cast<const int32_t*>(args->token_positions->data),
            static_cast<const float*>(args->cos_sin_cache->data),
            static_cast<uint16_t*>(q_out_bf16),
            total_q, h_q, head_dim, rope_dim,
            args->q->stride[0], args->q->stride[1],
            args->token_positions->stride[0],
            args->cos_sin_cache->stride[0], args->cos_sin_cache->stride[1],
            args->rms_norm_eps, args->enable_q_norm);
    }
    HG_CUDA_A_CHECK(cudaGetLastError());

    if (padded_indices != nullptr) {
        const int64_t src_topk = args->indices->shape[args->indices->ndim - 1];
        const int64_t src_s_last = args->indices->stride[args->indices->ndim - 1];
        const dim3 grid_i(static_cast<unsigned>((padded_topk + 127) / 128), static_cast<unsigned>(total_q));
        mla_pad_indices_kernel<<<grid_i, 128, 0, cs>>>(
            static_cast<const int32_t*>(args->indices->data),
            total_q, src_topk, padded_topk,
            args->indices->stride[0], src_s_last,
            padded_indices);
        HG_CUDA_A_CHECK(cudaGetLastError());
    }
    return HG_OK;
}

int32_t launch_mla_post_conj_rope_cuda(const hg_mla_args_t* args, void* stream) {
    const int64_t total_q = args->out->shape[0];
    const int64_t h_q = args->out->shape[1];
    const int64_t head_dim = args->out->shape[2];
    const int64_t rope_dim = args->rope_dim > 0 ? args->rope_dim : 64;
    const bool fast_post =
        (rope_dim <= 64) && ((rope_dim & 1) == 0) &&
        (args->out->stride[2] == 1) && ((args->out->stride[1] & 1) == 0) && ((args->out->stride[0] & 1) == 0) &&
        ((reinterpret_cast<uintptr_t>(args->out->data) & 3) == 0);
    if (fast_post) {
        const dim3 grid(static_cast<unsigned>((h_q + 7) / 8), static_cast<unsigned>(total_q));
        mla_post_conj_rope_fast_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<uint16_t*>(args->out->data),
            static_cast<const int32_t*>(args->token_positions->data),
            static_cast<const float*>(args->cos_sin_cache->data),
            total_q, h_q, head_dim, rope_dim,
            args->out->stride[0], args->out->stride[1],
            args->token_positions->stride[0],
            args->cos_sin_cache->stride[0], args->cos_sin_cache->stride[1]);
    } else {
        const dim3 grid(static_cast<unsigned>(h_q), static_cast<unsigned>(total_q));
        const int threads = static_cast<int>(rope_dim >> 1);
        mla_post_conj_rope_kernel<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
            static_cast<uint16_t*>(args->out->data),
            static_cast<const int32_t*>(args->token_positions->data),
            static_cast<const float*>(args->cos_sin_cache->data),
            total_q, h_q, head_dim, rope_dim,
            args->out->stride[0], args->out->stride[1],
            args->token_positions->stride[0],
            args->cos_sin_cache->stride[0], args->cos_sin_cache->stride[1]);
    }
    HG_CUDA_A_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_indexer_scores_cuda(const hg_indexer_args_t* args,
                                   uint16_t* scores_bf16, int64_t score_stride, void* stream) {
    const int64_t sq = args->q->shape[0];
    const int64_t nh = args->q->shape[1];
    const int64_t skv = args->k->shape[0];
    const int64_t head_dim = args->q->shape[2];
    const dim3 grid(static_cast<unsigned>((score_stride + 31) / 32), static_cast<unsigned>(sq));
    const size_t smem = static_cast<size_t>(nh * head_dim) * sizeof(uint16_t) +
                        static_cast<size_t>(nh) * sizeof(float);
    indexer_scores_bf16_kernel<<<grid, 256, smem, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(args->q->data),
        static_cast<const uint16_t*>(args->k->data),
        static_cast<const uint16_t*>(args->weights->data),
        static_cast<const int32_t*>(args->cu_seq_len_k_start->data),
        static_cast<const int32_t*>(args->cu_seq_len_k_end->data),
        scores_bf16,
        sq, nh, skv, head_dim,
        args->q->stride[0], args->q->stride[1],
        args->k->stride[0],
        args->weights->stride[0], args->weights->stride[1],
        args->cu_seq_len_k_start->stride[0],
        args->cu_seq_len_k_end->stride[0],
        score_stride,
        args->softmax_scale, args->head_scale);
    HG_CUDA_A_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_indexer_relu_reduce_cuda(const hg_indexer_args_t* args,
                                        const float* dots_f32,
                                        uint16_t* scores_bf16, int64_t score_stride, void* stream) {
    const int64_t sq = args->q->shape[0];
    const int64_t nh = args->q->shape[1];
    const int64_t skv = args->k->shape[0];
    const dim3 grid(static_cast<unsigned>((score_stride + 255) / 256), static_cast<unsigned>(sq));
    const size_t smem = static_cast<size_t>(nh) * sizeof(float);
    indexer_relu_reduce_kernel<<<grid, 256, smem, static_cast<cudaStream_t>(stream)>>>(
        dots_f32,
        static_cast<const uint16_t*>(args->weights->data),
        static_cast<const int32_t*>(args->cu_seq_len_k_start->data),
        static_cast<const int32_t*>(args->cu_seq_len_k_end->data),
        scores_bf16,
        sq, nh, skv,
        args->weights->stride[0], args->weights->stride[1],
        args->cu_seq_len_k_start->stride[0],
        args->cu_seq_len_k_end->stride[0],
        score_stride,
        args->softmax_scale, args->head_scale);
    HG_CUDA_A_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_candidate_chain_cuda(const hg_candidate_chain_args_t* args, void* stream) {
    const int64_t rows = args->scores->shape[0];
    const int64_t max_cols = args->scores->shape[1];
    candidate_chain_simple_kernel<<<static_cast<unsigned>(rows), 1, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(args->scores->data),
        static_cast<const int32_t*>(args->valid_lens->data),
        static_cast<int32_t*>(args->blocks->data),
        static_cast<int32_t*>(args->valid_blocks->data),
        static_cast<int32_t*>(args->indices->data),
        static_cast<int32_t*>(args->selected->data),
        rows, max_cols,
        args->scores->stride[0], args->scores->stride[1],
        args->valid_lens->stride[0],
        args->blocks->stride[0], args->blocks->stride[1],
        args->valid_blocks->stride[0],
        args->indices->stride[0], args->indices->stride[1],
        args->selected->stride[0],
        args->mode, args->block_size, args->topk_blocks, args->top_k);
    HG_CUDA_A_CHECK(cudaGetLastError());
    return HG_OK;
}

}  // namespace hg_b200
