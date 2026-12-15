#include "hg_b200_common.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cmath>
#include <cstdint>

namespace hg_b200 {

namespace {

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float round_bf16_dev(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_dev(float v) {
    __nv_fp8_e4m3 q(v);
    return *reinterpret_cast<const uint8_t*>(&q);
}

__device__ __forceinline__ float fp8_e4m3_to_f32_dev(uint8_t b) {
    return static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&b));
}

__device__ __forceinline__ int32_t ue8m0_neg_exp_dev(float scale) {
    uint32_t bits = __float_as_uint(scale);
    uint32_t exponent = (((bits - 1u) >> 23) + 1u) - 127u;
    return -static_cast<int32_t>(exponent);
}

__device__ __forceinline__ float exp_to_f32_dev(int32_t exponent) {
    int32_t biased = exponent + 127;
    if (biased < 0) biased = 0;
    if (biased > 254) biased = 254;
    return __uint_as_float(static_cast<uint32_t>(biased) << 23);
}

__device__ __forceinline__ uint8_t exp_to_ue8m0_dev(int32_t exponent) {
    int32_t biased = exponent + 127;
    if (biased < 0) biased = 0;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

__device__ __forceinline__ int64_t mxfp8_swizzle_offset_dev(int64_t r, int64_t b, int64_t kb_tiles) {
    const int64_t tile_r = r >> 7;
    const int64_t in_r = r & 127;
    const int64_t row_group = in_r & 31;
    const int64_t quad = in_r >> 5;
    const int64_t tile_c = b >> 2;
    const int64_t in_c = b & 3;
    return ((tile_r * kb_tiles + tile_c) * 32 + row_group) * 16 + quad * 4 + in_c;
}

/* ========================================================================= *
 * OP-C4a: Multimodal AdaLN-Zero Fused RMSNorm + Indexed Scale/Shift
 * ========================================================================= */

__global__ void adaln_modulate_vec8_kernel(
    const uint16_t* __restrict__ x,
    int64_t x_row_stride,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ mod_table,
    int64_t mod_row_stride,
    int64_t num_mod_rows,
    int64_t shift_col_offset,
    int64_t scale_col_offset,
    const int32_t* __restrict__ indices,
    int64_t idx_stride,
    uint16_t* __restrict__ out,
    int64_t out_row_stride,
    int64_t hidden,
    float eps,
    int32_t do_rmsnorm) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    int32_t mi = indices[r * idx_stride];
    if (mi < 0) mi = 0;
    if (mi >= num_mod_rows) mi = static_cast<int32_t>(num_mod_rows - 1);

    const uint16_t* xr = x + r * x_row_stride;
    uint16_t* orow = out + r * out_row_stride;
    const uint16_t* sh_row = mod_table + static_cast<int64_t>(mi) * mod_row_stride + shift_col_offset;
    const uint16_t* sc_row = mod_table + static_cast<int64_t>(mi) * mod_row_stride + scale_col_offset;

    const int64_t vec_n = hidden >> 3;
    const bool vec_aligned =
        ((hidden & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(orow) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(sh_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u) &&
        (weight == nullptr || (reinterpret_cast<uintptr_t>(weight) & 15u) == 0u);

    __shared__ float smem[16];
    float rstd = 1.0f;

    if (do_rmsnorm != 0) {
        float sum_sq = 0.0f;
        if (vec_aligned) {
            const uint4* xv = reinterpret_cast<const uint4*>(xr);
            for (int64_t vi = tid; vi < vec_n; vi += blockDim.x) {
                uint4 u = xv[vi];
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = __bfloat1622float2(b2[k]);
                    sum_sq = fmaf(f.x, f.x, sum_sq);
                    sum_sq = fmaf(f.y, f.y, sum_sq);
                }
            }
        } else {
            for (int64_t j = tid; j < hidden; j += blockDim.x) {
                float v = bf16_bits_to_f32(xr[j]);
                sum_sq = fmaf(v, v, sum_sq);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        }
        if (lane == 0) smem[warp] = sum_sq;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < nwarps) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                s += __shfl_xor_sync(0xffffffffu, s, off);
            }
            if (lane == 0) {
                smem[0] = rsqrtf(s / static_cast<float>(hidden) + eps);
            }
        }
        __syncthreads();
        rstd = smem[0];
    }

    if (vec_aligned) {
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        const uint4* wv = weight ? reinterpret_cast<const uint4*>(weight) : nullptr;
        const uint4* shv = reinterpret_cast<const uint4*>(sh_row);
        const uint4* scv = reinterpret_cast<const uint4*>(sc_row);
        uint4* ov = reinterpret_cast<uint4*>(orow);
        for (int64_t vi = tid; vi < vec_n; vi += blockDim.x) {
            uint4 ux = xv[vi];
            uint4 ush = shv[vi];
            uint4 usc = scv[vi];
            uint4 uw;
            if (wv) uw = wv[vi];
            uint4 uo;
            const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&ux);
            const __nv_bfloat162* bsh = reinterpret_cast<const __nv_bfloat162*>(&ush);
            const __nv_bfloat162* bsc = reinterpret_cast<const __nv_bfloat162*>(&usc);
            const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&uw);
            __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fx = __bfloat1622float2(bx[k]);
                float2 fsh = __bfloat1622float2(bsh[k]);
                float2 fsc = __bfloat1622float2(bsc[k]);
                float x0 = fx.x;
                float x1 = fx.y;
                if (do_rmsnorm != 0) {
                    float2 fw = wv ? __bfloat1622float2(bw[k]) : make_float2(1.0f, 1.0f);
                    x0 = round_bf16_dev(x0 * rstd * fw.x);
                    x1 = round_bf16_dev(x1 * rstd * fw.y);
                }
                float y0 = x0 * (1.0f + fsc.x) + fsh.x;
                float y1 = x1 * (1.0f + fsc.y) + fsh.y;
                bo[k] = __floats2bfloat162_rn(y0, y1);
            }
            ov[vi] = uo;
        }
    } else {
        for (int64_t j = tid; j < hidden; j += blockDim.x) {
            float xv = bf16_bits_to_f32(xr[j]);
            float xn = xv;
            if (do_rmsnorm != 0) {
                float w = weight ? bf16_bits_to_f32(weight[j]) : 1.0f;
                xn = round_bf16_dev(xv * rstd * w);
            }
            float sh = bf16_bits_to_f32(sh_row[j]);
            float sc = bf16_bits_to_f32(sc_row[j]);
            orow[j] = f32_to_bf16_bits(xn * (1.0f + sc) + sh);
        }
    }
}

/* ========================================================================= *
 * OP-C4b: Multimodal AdaLN-Zero Indexed Gate-Residual
 * ========================================================================= */

__global__ void adaln_gate_residual_vec8_kernel(
    const uint16_t* __restrict__ residual,
    int64_t res_stride,
    const uint16_t* __restrict__ other,
    int64_t oth_stride,
    const uint16_t* __restrict__ mod_table,
    int64_t mod_stride,
    int64_t num_mod_rows,
    int64_t gate_col_offset,
    const int32_t* __restrict__ indices,
    int64_t idx_stride,
    uint16_t* __restrict__ out,
    int64_t out_stride,
    int64_t rows,
    int64_t hidden) {
    const int64_t vec_n = hidden >> 3;
    const bool vec_ok = ((hidden & 7) == 0) &&
                        ((res_stride & 7) == 0) && ((oth_stride & 7) == 0) &&
                        ((out_stride & 7) == 0) && ((mod_stride & 7) == 0) &&
                        ((gate_col_offset & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(residual) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(other) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(mod_table) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);

    if (vec_ok) {
        const int64_t total_vec = rows * vec_n;
        for (int64_t gidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             gidx < total_vec;
             gidx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int64_t r = gidx / vec_n;
            const int64_t vi = gidx - r * vec_n;
            int32_t mi = indices[r * idx_stride];
            if (mi < 0) mi = 0;
            if (mi >= num_mod_rows) mi = static_cast<int32_t>(num_mod_rows - 1);

            const uint4 ur = reinterpret_cast<const uint4*>(residual + r * res_stride)[vi];
            const uint4 uo_in = reinterpret_cast<const uint4*>(other + r * oth_stride)[vi];
            const uint4 ug = reinterpret_cast<const uint4*>(
                mod_table + static_cast<int64_t>(mi) * mod_stride + gate_col_offset)[vi];

            uint4 uout;
            const __nv_bfloat162* br = reinterpret_cast<const __nv_bfloat162*>(&ur);
            const __nv_bfloat162* bo_in = reinterpret_cast<const __nv_bfloat162*>(&uo_in);
            const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&ug);
            __nv_bfloat162* bout = reinterpret_cast<__nv_bfloat162*>(&uout);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fr = __bfloat1622float2(br[k]);
                float2 fo = __bfloat1622float2(bo_in[k]);
                float2 fg = __bfloat1622float2(bg[k]);
                float s0 = round_bf16_dev(fg.x * fo.x);
                float s1 = round_bf16_dev(fg.y * fo.y);
                bout[k] = __floats2bfloat162_rn(fr.x + s0, fr.y + s1);
            }
            reinterpret_cast<uint4*>(out + r * out_stride)[vi] = uout;
        }
    } else {
        const int64_t total = rows * hidden;
        for (int64_t gidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             gidx < total;
             gidx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int64_t r = gidx / hidden;
            const int64_t j = gidx - r * hidden;
            int32_t mi = indices[r * idx_stride];
            if (mi < 0) mi = 0;
            if (mi >= num_mod_rows) mi = static_cast<int32_t>(num_mod_rows - 1);
            const float fr = bf16_bits_to_f32(residual[r * res_stride + j]);
            const float fo = bf16_bits_to_f32(other[r * oth_stride + j]);
            const float fg = bf16_bits_to_f32(
                mod_table[static_cast<int64_t>(mi) * mod_stride + gate_col_offset + j]);
            out[r * out_stride + j] = f32_to_bf16_bits(fr + round_bf16_dev(fg * fo));
        }
    }
}

/* ========================================================================= *
 * OP-C5: Fused Per-Head QK-RMSNorm + Partial 3D Axial NeoX RoPE
 * ========================================================================= */

template <int HD>
__global__ void qknorm_rope_3d_warp_kernel(
    const uint16_t* __restrict__ q_in,
    int64_t q_s0, int64_t q_s1,
    const uint16_t* __restrict__ k_in,
    int64_t k_s0, int64_t k_s1,
    const uint16_t* __restrict__ q_w,
    const uint16_t* __restrict__ k_w,
    const uint16_t* __restrict__ cos_sin,
    int64_t cs_s0, int64_t max_pos,
    const int32_t* __restrict__ positions,
    int64_t pos_s0,
    uint16_t* __restrict__ q_out,
    int64_t qo_s0, int64_t qo_s1,
    uint16_t* __restrict__ k_out,
    int64_t ko_s0, int64_t ko_s1,
    int64_t tokens, int64_t hq, int64_t hk,
    int32_t rot_dim, float eps) {
    constexpr int kElemsPerLane = HD / 32;
    const int64_t total_heads = hq + hk;
    const int64_t warp_global = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp_global >= tokens * total_heads) return;

    const int lane = threadIdx.x & 31;
    const int64_t t = warp_global / total_heads;
    const int64_t hid = warp_global - t * total_heads;
    const bool is_q = (hid < hq);
    const int64_t h = is_q ? hid : (hid - hq);

    const uint16_t* src = is_q ? (q_in + t * q_s0 + h * q_s1) : (k_in + t * k_s0 + h * k_s1);
    uint16_t* dst = is_q ? (q_out + t * qo_s0 + h * qo_s1) : (k_out + t * ko_s0 + h * ko_s1);
    const uint16_t* w = is_q ? q_w : k_w;

    float vals[kElemsPerLane];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane + i * 32;
        float v = bf16_bits_to_f32(src[d]);
        vals[i] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    const float rstd = rsqrtf(sum_sq / static_cast<float>(HD) + eps);

    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane + i * 32;
        const float wd = w ? bf16_bits_to_f32(w[d]) : 1.0f;
        vals[i] = vals[i] * rstd * wd;
    }

    int32_t p = positions[t * pos_s0];
    if (p < 0) p = 0;
    if (p >= max_pos) p = static_cast<int32_t>(max_pos - 1);
    const uint16_t* cs = cos_sin + static_cast<int64_t>(p) * cs_s0;
    const int half = rot_dim >> 1;

    /* Exchange values across lanes via shared memory for arbitrary rot_dim (96, 48, 64, 128). */
    __shared__ float s_norm[8][HD];
    const int local_warp = threadIdx.x >> 5;
    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        s_norm[local_warp][lane + i * 32] = vals[i];
    }
    __syncwarp();

    #pragma unroll
    for (int i = 0; i < kElemsPerLane; ++i) {
        const int d = lane + i * 32;
        float out_v = s_norm[local_warp][d];
        if (d < half) {
            const float c = bf16_bits_to_f32(cs[d]);
            const float s = bf16_bits_to_f32(cs[half + d]);
            const float x0 = s_norm[local_warp][d];
            const float x1 = s_norm[local_warp][d + half];
            out_v = x0 * c - x1 * s;
        } else if (d < rot_dim) {
            const int j = d - half;
            const float c = bf16_bits_to_f32(cs[j]);
            const float s = bf16_bits_to_f32(cs[half + j]);
            const float x0 = s_norm[local_warp][j];
            const float x1 = s_norm[local_warp][d];
            out_v = x1 * c + x0 * s;
        }
        dst[d] = f32_to_bf16_bits(out_v);
    }
}

/* ========================================================================= *
 * OP-C6: Bidirectional / Causal Packed Varlen Attention (SM100 WMMA FlashAttn)
 * Supports HD=128 & HD=64, BF16 & FP8-E4M3 per-tensor, GQA, arbitrary cu_seqlens
 * ========================================================================= */

__device__ __forceinline__ int find_segment_dev(const int32_t* cu, int num_segs, int tok) {
    int lo = 0;
    int hi = num_segs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cu[mid] <= tok) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

template <int HD, bool IS_FP8>
__global__ void dit_attn_varlen_wmma_kernel(
    const void* __restrict__ q_ptr, int64_t q_s0, int64_t q_s1,
    const void* __restrict__ k_ptr, int64_t k_s0, int64_t k_s1,
    const void* __restrict__ v_ptr, int64_t v_s0, int64_t v_s1,
    const int32_t* __restrict__ cu_seqlens, int num_segs,
    uint16_t* __restrict__ out_ptr, int64_t o_s0, int64_t o_s1,
    int64_t total_tokens, int64_t hq, int64_t gqa,
    float eff_scale, float descale_v, int32_t is_causal) {
    using namespace nvcuda;
    constexpr int Br = 64;
    constexpr int Bc = 32;
    constexpr int kQStride = HD + 8;
    constexpr int kKVStride = HD + 8;

    const int q_block_base = static_cast<int>(blockIdx.x) * Br;
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / static_cast<int>(gqa);
    if (q_block_base >= static_cast<int>(total_tokens)) return;

    const int tid = threadIdx.x;        // 0..127
    const int warp = tid >> 5;          // 0..3
    const int lane = tid & 31;          // 0..31

    extern __shared__ char smem_raw[];
    __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sKV = sQ + Br * kQStride;
    float* sO = reinterpret_cast<float*>(sKV + Bc * kKVStride);
    float* sS = sO + Br * HD;
    __nv_bfloat16* sP = reinterpret_cast<__nv_bfloat16*>(sS + Br * Bc);
    float* sPV = reinterpret_cast<float*>(sP + Br * Bc);

    const int q_block_end = min(q_block_base + Br, static_cast<int>(total_tokens));
    const int first_seg = find_segment_dev(cu_seqlens, num_segs, q_block_base);
    const int last_seg = find_segment_dev(cu_seqlens, num_segs, q_block_end - 1);

    /* Iterate over every segment overlapped by this 64-row query block (almost always 1). */
    for (int seg = first_seg; seg <= last_seg; ++seg) {
        const int seg_start = cu_seqlens[seg];
        const int seg_end = cu_seqlens[seg + 1];
        const int seg_len = seg_end - seg_start;
        if (seg_len <= 0) continue;

        /* 1. Cooperatively load Q tile for rows belonging to `seg`; zero others. */
        const int total_q_elems = Br * HD;
        for (int idx = tid; idx < total_q_elems; idx += 128) {
            const int r = idx / HD;
            const int d = idx - r * HD;
            const int q_tok = q_block_base + r;
            __nv_bfloat16 val = __float2bfloat16_rn(0.0f);
            if (q_tok >= seg_start && q_tok < seg_end && q_tok < static_cast<int>(total_tokens)) {
                const int64_t off = static_cast<int64_t>(q_tok) * q_s0 + static_cast<int64_t>(q_head) * q_s1 + d;
                if constexpr (IS_FP8) {
                    val = __float2bfloat16_rn(fp8_e4m3_to_f32_dev(static_cast<const uint8_t*>(q_ptr)[off]));
                } else {
                    val = reinterpret_cast<const __nv_bfloat16*>(q_ptr)[off];
                }
            }
            sQ[r * kQStride + d] = val;
            sO[r * HD + d] = 0.0f;
        }

        float m_row[16];
        float l_row[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            m_row[r] = -1e30f;
            l_row[r] = 0.0f;
        }
        __syncthreads();

        /* Determine K/V upper bound for this warp block under causal masking. */
        const int max_q_in_seg = min(q_block_end, seg_end) - 1;
        const int k_max_len = (is_causal != 0) ? (max_q_in_seg - seg_start + 1) : seg_len;

        for (int k_rel = 0; k_rel < k_max_len; k_rel += Bc) {
            const int k_tile_valid = min(Bc, seg_len - k_rel);

            /* 2. Load K tile [Bc, HD] into sKV. */
            const int total_kv_elems = Bc * HD;
            for (int idx = tid; idx < total_kv_elems; idx += 128) {
                const int c = idx / HD;
                const int d = idx - c * HD;
                __nv_bfloat16 val = __float2bfloat16_rn(0.0f);
                if (c < k_tile_valid) {
                    const int k_tok = seg_start + k_rel + c;
                    const int64_t off = static_cast<int64_t>(k_tok) * k_s0 + static_cast<int64_t>(kv_head) * k_s1 + d;
                    if constexpr (IS_FP8) {
                        val = __float2bfloat16_rn(fp8_e4m3_to_f32_dev(static_cast<const uint8_t*>(k_ptr)[off]));
                    } else {
                        val = reinterpret_cast<const __nv_bfloat16*>(k_ptr)[off];
                    }
                }
                sKV[c * kKVStride + d] = val;
            }
            __syncthreads();

            /* 3. Compute S[16, 32] = Q[warp*16..+15, HD] @ K[0..32, HD]^T via Tensor Cores. */
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s0;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s1;
            wmma::fill_fragment(acc_s0, 0.0f);
            wmma::fill_fragment(acc_s1, 0.0f);
            #pragma unroll
            for (int kd = 0; kd < HD; kd += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_q;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_k0;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_k1;
                wmma::load_matrix_sync(frag_q, sQ + (warp * 16) * kQStride + kd, kQStride);
                wmma::load_matrix_sync(frag_k0, sKV + 0 * kKVStride + kd, kKVStride);
                wmma::load_matrix_sync(frag_k1, sKV + 16 * kKVStride + kd, kKVStride);
                wmma::mma_sync(acc_s0, frag_q, frag_k0, acc_s0);
                wmma::mma_sync(acc_s1, frag_q, frag_k1, acc_s1);
            }
            wmma::store_matrix_sync(sS + (warp * 16) * Bc + 0, acc_s0, Bc, wmma::mem_row_major);
            wmma::store_matrix_sync(sS + (warp * 16) * Bc + 16, acc_s1, Bc, wmma::mem_row_major);
            __syncwarp();

            /* 4. Online softmax per warp (lane 0..31 maps 1-to-1 to Bc=32 columns!). */
            float alpha_row[16];
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int q_tok = q_block_base + warp * 16 + r;
                const int k_tok = seg_start + k_rel + lane;
                const bool q_in_seg = (q_tok >= seg_start && q_tok < seg_end);
                const bool valid = q_in_seg && (lane < k_tile_valid) &&
                                   (is_causal == 0 || k_tok <= q_tok);
                float val = valid ? (sS[(warp * 16 + r) * Bc + lane] * eff_scale) : -1e30f;

                float tmax = val;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
                }
                float new_m = fmaxf(m_row[r], tmax);
                float alpha = (m_row[r] > -1e20f) ? expf(m_row[r] - new_m) : 0.0f;
                float p = (valid && new_m > -1e20f) ? expf(val - new_m) : 0.0f;
                float tsum = p;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tsum += __shfl_xor_sync(0xffffffffu, tsum, off);
                }
                m_row[r] = new_m;
                l_row[r] = l_row[r] * alpha + tsum;
                alpha_row[r] = alpha;
                sP[(warp * 16 + r) * Bc + lane] = __float2bfloat16_rn(p);
            }
            __syncthreads();

            /* 5. Load V tile [Bc, HD] into sKV (reusing K's SMEM). */
            for (int idx = tid; idx < total_kv_elems; idx += 128) {
                const int c = idx / HD;
                const int d = idx - c * HD;
                __nv_bfloat16 val = __float2bfloat16_rn(0.0f);
                if (c < k_tile_valid) {
                    const int v_tok = seg_start + k_rel + c;
                    const int64_t off = static_cast<int64_t>(v_tok) * v_s0 + static_cast<int64_t>(kv_head) * v_s1 + d;
                    if constexpr (IS_FP8) {
                        val = __float2bfloat16_rn(fp8_e4m3_to_f32_dev(static_cast<const uint8_t*>(v_ptr)[off]));
                    } else {
                        val = reinterpret_cast<const __nv_bfloat16*>(v_ptr)[off];
                    }
                }
                sKV[c * kKVStride + d] = val;
            }
            __syncthreads();

            /* 6. Compute PV[16, HD] = P[16, 32] @ V[32, HD] and accumulate into sO. */
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_p0;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_p1;
            wmma::load_matrix_sync(frag_p0, sP + (warp * 16) * Bc + 0, Bc);
            wmma::load_matrix_sync(frag_p1, sP + (warp * 16) * Bc + 16, Bc);

            float* warp_pv = sPV + warp * 256;
            #pragma unroll
            for (int d0 = 0; d0 < HD; d0 += 16) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_v0;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_v1;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_pv;
                wmma::fill_fragment(acc_pv, 0.0f);
                wmma::load_matrix_sync(frag_v0, sKV + 0 * kKVStride + d0, kKVStride);
                wmma::load_matrix_sync(frag_v1, sKV + 16 * kKVStride + d0, kKVStride);
                wmma::mma_sync(acc_pv, frag_p0, frag_v0, acc_pv);
                wmma::mma_sync(acc_pv, frag_p1, frag_v1, acc_pv);
                wmma::store_matrix_sync(warp_pv, acc_pv, 16, wmma::mem_row_major);
                __syncwarp();

                /* 32 lanes update 16x16 = 256 floats (8 elements per lane). */
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int flat = k * 32 + lane;
                    const int r = flat >> 4;
                    const int c = flat & 15;
                    const int o_idx = (warp * 16 + r) * HD + (d0 + c);
                    sO[o_idx] = sO[o_idx] * alpha_row[r] + warp_pv[flat];
                }
                __syncwarp();
            }
            __syncthreads();
        }

        /* 7. Normalize and write output for rows belonging to `seg`. */
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int q_tok = q_block_base + warp * 16 + r;
            if (q_tok >= seg_start && q_tok < seg_end && q_tok < static_cast<int>(total_tokens)) {
                const float inv_l = (l_row[r] > 0.0f) ? (descale_v / l_row[r]) : 0.0f;
                uint16_t* dst = out_ptr + static_cast<int64_t>(q_tok) * o_s0 + static_cast<int64_t>(q_head) * o_s1;
                #pragma unroll
                for (int d = lane; d < HD; d += 32) {
                    dst[d] = f32_to_bf16_bits(sO[(warp * 16 + r) * HD + d] * inv_l);
                }
            }
        }
        __syncthreads();
    }
}

/* ========================================================================= *
 * OP-C7a & OP-C7c: Ulysses SP Destination-Major QKV Pack & Head Merge
 * ========================================================================= */

__global__ void ulysses_pack_qkv_kernel(
    const uint16_t* __restrict__ q, int64_t q_s0, int64_t q_s1,
    const uint16_t* __restrict__ k, int64_t k_s0, int64_t k_s1,
    const uint16_t* __restrict__ v, int64_t v_s0, int64_t v_s1,
    uint16_t* __restrict__ packed_out,
    int64_t rows, int64_t world_size, int64_t h_local, int64_t hd) {
    const int64_t task = static_cast<int64_t>(blockIdx.x);
    const int64_t total_tasks = rows * world_size * h_local;
    if (task >= total_tasks) return;

    const int64_t nh = world_size * h_local;
    const int64_t r = task / nh;
    const int64_t h = task - r * nh;
    const int64_t w = h / h_local;
    const int64_t lh = h - w * h_local;

    const uint16_t* srcs[3] = {
        q + r * q_s0 + h * q_s1,
        k + r * k_s0 + h * k_s1,
        v + r * v_s0 + h * v_s1
    };
    const int64_t dst_base = ((w * rows + r) * h_local + lh) * 3 * hd;

    for (int p = 0; p < 3; ++p) {
        const uint16_t* s = srcs[p];
        uint16_t* d = packed_out + dst_base + p * hd;
        if (((hd & 7) == 0) &&
            ((reinterpret_cast<uintptr_t>(s) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(d) & 15u) == 0u)) {
            const int64_t vn = hd >> 3;
            for (int64_t vi = threadIdx.x; vi < vn; vi += blockDim.x) {
                reinterpret_cast<uint4*>(d)[vi] = reinterpret_cast<const uint4*>(s)[vi];
            }
        } else {
            for (int64_t j = threadIdx.x; j < hd; j += blockDim.x) {
                d[j] = s[j];
            }
        }
    }
}

__global__ void ulysses_merge_heads_kernel(
    const uint16_t* __restrict__ recv_buf,
    uint16_t* __restrict__ out,
    int64_t o_s0, int64_t o_s1,
    int64_t rows, int64_t world_size, int64_t h_local, int64_t hd) {
    const int64_t nh = world_size * h_local;
    const int64_t task = static_cast<int64_t>(blockIdx.x);
    if (task >= rows * nh) return;

    const int64_t r = task / nh;
    const int64_t h = task - r * nh;
    const int64_t w = h / h_local;
    const int64_t lh = h - w * h_local;

    const uint16_t* s = recv_buf + ((w * rows + r) * h_local + lh) * hd;
    uint16_t* d = out + r * o_s0 + h * o_s1;

    if (((hd & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(s) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d) & 15u) == 0u)) {
        const int64_t vn = hd >> 3;
        for (int64_t vi = threadIdx.x; vi < vn; vi += blockDim.x) {
            reinterpret_cast<uint4*>(d)[vi] = reinterpret_cast<const uint4*>(s)[vi];
        }
    } else {
        for (int64_t j = threadIdx.x; j < hd; j += blockDim.x) {
            d[j] = s[j];
        }
    }
}

/* ========================================================================= *
 * OP-C8: Dense Fused SwiGLU + Optional MXFP8 Block-32 Quantization
 * ========================================================================= */

__global__ void swiglu_bf16_vec8_kernel(
    const uint16_t* __restrict__ gate_up,
    int64_t gu_stride,
    uint16_t* __restrict__ out,
    int64_t out_stride,
    int64_t rows,
    int64_t ffn) {
    const int64_t vec_n = ffn >> 3;
    const bool vec_ok = ((ffn & 7) == 0) &&
                        ((gu_stride & 7) == 0) && ((out_stride & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec_ok) {
        const int64_t total_vec = rows * vec_n;
        for (int64_t gidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             gidx < total_vec;
             gidx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int64_t r = gidx / vec_n;
            const int64_t vi = gidx - r * vec_n;
            const uint4 ug = reinterpret_cast<const uint4*>(gate_up + r * gu_stride)[vi];
            const uint4 uu = reinterpret_cast<const uint4*>(gate_up + r * gu_stride + ffn)[vi];
            uint4 uo;
            const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&ug);
            const __nv_bfloat162* bu = reinterpret_cast<const __nv_bfloat162*>(&uu);
            __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&uo);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fg = __bfloat1622float2(bg[k]);
                float2 fu = __bfloat1622float2(bu[k]);
                float s0 = round_bf16_dev(fg.x / (1.0f + expf(-fg.x)));
                float s1 = round_bf16_dev(fg.y / (1.0f + expf(-fg.y)));
                bo[k] = __floats2bfloat162_rn(s0 * fu.x, s1 * fu.y);
            }
            reinterpret_cast<uint4*>(out + r * out_stride)[vi] = uo;
        }
    } else {
        const int64_t total = rows * ffn;
        for (int64_t gidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             gidx < total;
             gidx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            const int64_t r = gidx / ffn;
            const int64_t j = gidx - r * ffn;
            float g = bf16_bits_to_f32(gate_up[r * gu_stride + j]);
            float u = bf16_bits_to_f32(gate_up[r * gu_stride + ffn + j]);
            float s = round_bf16_dev(g / (1.0f + expf(-g)));
            out[r * out_stride + j] = f32_to_bf16_bits(s * u);
        }
    }
}

__global__ void swiglu_mxfp8_vec8_kernel(
    const uint16_t* __restrict__ gate_up,
    int64_t gu_stride,
    uint8_t* __restrict__ out_fp8,
    int64_t out_stride,
    uint8_t* __restrict__ out_scale,
    int64_t sf_stride,
    int64_t rows,
    int64_t ffn,
    int32_t swizzle_32_4_4) {
    /* 4 threads per group of 32 elements (8 elements per thread via uint4). */
    const int64_t kb = ffn >> 5;
    const int64_t kb_tiles = (kb + 3) >> 2;
    const int64_t total_sub = rows * (ffn >> 3);  // 4 threads per group-32
    const int64_t gidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gidx >= total_sub) return;

    const int64_t sub_per_row = ffn >> 3;
    const int64_t r = gidx / sub_per_row;
    const int64_t vi = gidx - r * sub_per_row;
    const int64_t b = vi >> 2;
    const int sub_in_grp = static_cast<int>(vi & 3);

    const uint4 ug = reinterpret_cast<const uint4*>(gate_up + r * gu_stride)[vi];
    const uint4 uu = reinterpret_cast<const uint4*>(gate_up + r * gu_stride + ffn)[vi];
    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&ug);
    const __nv_bfloat162* bu = reinterpret_cast<const __nv_bfloat162*>(&uu);

    float vals[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 fg = __bfloat1622float2(bg[k]);
        float2 fu = __bfloat1622float2(bu[k]);
        float s0 = round_bf16_dev(fg.x / (1.0f + expf(-fg.x)));
        float s1 = round_bf16_dev(fg.y / (1.0f + expf(-fg.y)));
        float y0 = round_bf16_dev(s0 * fu.x);
        float y1 = round_bf16_dev(s1 * fu.y);
        vals[2 * k] = y0;
        vals[2 * k + 1] = y1;
        amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
    }
    /* Reduce amax across the 4 threads belonging to this 32-element block. */
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    const float safe_amax = fmaxf(amax, 1e-4f);
    const int32_t neg_exp = ue8m0_neg_exp_dev(safe_amax / 448.0f);
    const float inv_scale = exp_to_f32_dev(neg_exp);

    uint8_t q8[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        q8[k] = f32_to_fp8_e4m3_dev(vals[k] * inv_scale);
    }
    uint2 qpack;
    memcpy(&qpack, q8, sizeof(uint2));
    reinterpret_cast<uint2*>(out_fp8 + r * out_stride)[vi] = qpack;

    if (sub_in_grp == 0) {
        const uint8_t sf_byte = exp_to_ue8m0_dev(-neg_exp);
        if (swizzle_32_4_4 != 0) {
            out_scale[mxfp8_swizzle_offset_dev(r, b, kb_tiles)] = sf_byte;
        } else {
            out_scale[r * sf_stride + b] = sf_byte;
        }
    }
}

/* ========================================================================= *
 * OP-C9: Video VAE Temporal-Isolated GroupNorm + Optional SiLU
 * ========================================================================= */

template <bool IS_BF16>
__global__ void temporal_groupnorm_silu_kernel(
    const void* __restrict__ x_ptr,
    int64_t x_s0, int64_t x_s1,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    void* __restrict__ out_ptr,
    int64_t o_s0, int64_t o_s1,
    int64_t c_dim, int64_t s_dim, int64_t num_groups,
    float eps, int32_t do_silu) {
    const int64_t t = static_cast<int64_t>(blockIdx.y);
    const int64_t g = static_cast<int64_t>(blockIdx.x);
    const int64_t cpg = c_dim / num_groups;
    const int64_t c0 = g * cpg;
    const int64_t group_elems = cpg * s_dim;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    double sum = 0.0;
    double sum_sq = 0.0;
    const bool f32_vec4 = (!IS_BF16) && ((s_dim & 3) == 0) && (x_s1 == s_dim) && (o_s1 == s_dim) &&
                          ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u);
    if (f32_vec4) {
        const float4* xv = reinterpret_cast<const float4*>(
            static_cast<const float*>(x_ptr) + t * x_s0 + c0 * x_s1);
        const int64_t vn = group_elems >> 2;
        for (int64_t vi = tid; vi < vn; vi += blockDim.x) {
            const float4 u = xv[vi];
            sum += static_cast<double>(u.x) + static_cast<double>(u.y) +
                   static_cast<double>(u.z) + static_cast<double>(u.w);
            sum_sq += static_cast<double>(u.x) * static_cast<double>(u.x) +
                      static_cast<double>(u.y) * static_cast<double>(u.y) +
                      static_cast<double>(u.z) * static_cast<double>(u.z) +
                      static_cast<double>(u.w) * static_cast<double>(u.w);
        }
    } else {
        for (int64_t idx = tid; idx < group_elems; idx += blockDim.x) {
            const int64_t ci = idx / s_dim;
            const int64_t s = idx - ci * s_dim;
            const int64_t off = t * x_s0 + (c0 + ci) * x_s1 + s;
            float v;
            if constexpr (IS_BF16) {
                v = bf16_bits_to_f32(static_cast<const uint16_t*>(x_ptr)[off]);
            } else {
                v = static_cast<const float*>(x_ptr)[off];
            }
            const double dv = static_cast<double>(v);
            sum += dv;
            sum_sq += dv * dv;
        }
    }

    __shared__ double sm_sum[16];
    __shared__ double sm_sq[16];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    if (lane == 0) {
        sm_sum[warp] = sum;
        sm_sq[warp] = sum_sq;
    }
    __syncthreads();
    if (warp == 0) {
        double s1 = (lane < nwarps) ? sm_sum[lane] : 0.0;
        double s2 = (lane < nwarps) ? sm_sq[lane] : 0.0;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            s1 += __shfl_xor_sync(0xffffffffu, s1, off);
            s2 += __shfl_xor_sync(0xffffffffu, s2, off);
        }
        if (lane == 0) {
            const double inv_n = 1.0 / static_cast<double>(group_elems);
            const double mean = s1 * inv_n;
            double var = s2 * inv_n - mean * mean;
            if (var < 0.0) var = 0.0;
            sm_sum[0] = mean;
            sm_sq[0] = 1.0 / sqrt(var + static_cast<double>(eps));
        }
    }
    __syncthreads();

    const float mean = static_cast<float>(sm_sum[0]);
    const float inv_std = static_cast<float>(sm_sq[0]);

    if (f32_vec4) {
        const float4* xv = reinterpret_cast<const float4*>(
            static_cast<const float*>(x_ptr) + t * x_s0 + c0 * x_s1);
        float4* ov = reinterpret_cast<float4*>(
            static_cast<float*>(out_ptr) + t * o_s0 + c0 * o_s1);
        const int64_t s_vec = s_dim >> 2;
        const int64_t vn = group_elems >> 2;
        for (int64_t vi = tid; vi < vn; vi += blockDim.x) {
            const int64_t c = c0 + (vi / s_vec);
            const float w = weight ? weight[c] : 1.0f;
            const float b = bias ? bias[c] : 0.0f;
            const float scale = inv_std * w;
            const float4 u = xv[vi];
            float y0 = (u.x - mean) * scale + b;
            float y1 = (u.y - mean) * scale + b;
            float y2 = (u.z - mean) * scale + b;
            float y3 = (u.w - mean) * scale + b;
            if (do_silu != 0) {
                y0 = y0 / (1.0f + expf(-y0));
                y1 = y1 / (1.0f + expf(-y1));
                y2 = y2 / (1.0f + expf(-y2));
                y3 = y3 / (1.0f + expf(-y3));
            }
            ov[vi] = make_float4(y0, y1, y2, y3);
        }
    } else {
        for (int64_t idx = tid; idx < group_elems; idx += blockDim.x) {
            const int64_t ci = idx / s_dim;
            const int64_t s = idx - ci * s_dim;
            const int64_t c = c0 + ci;
            const int64_t in_off = t * x_s0 + c * x_s1 + s;
            const int64_t out_off = t * o_s0 + c * o_s1 + s;
            float v;
            if constexpr (IS_BF16) {
                v = bf16_bits_to_f32(static_cast<const uint16_t*>(x_ptr)[in_off]);
            } else {
                v = static_cast<const float*>(x_ptr)[in_off];
            }
            const float w = weight ? weight[c] : 1.0f;
            const float b = bias ? bias[c] : 0.0f;
            float y = (v - mean) * inv_std * w + b;
            if (do_silu != 0) {
                y = y / (1.0f + expf(-y));
            }
            if constexpr (IS_BF16) {
                static_cast<uint16_t*>(out_ptr)[out_off] = f32_to_bf16_bits(y);
            } else {
                static_cast<float*>(out_ptr)[out_off] = y;
            }
        }
    }
}

}  // namespace

/* ========================================================================= *
 * Host Launch Entrypoints
 * ========================================================================= */

int32_t launch_adaln_modulate_cuda(const hg_adaln_modulate_args_t* args, void* stream) {
    const int64_t rows = args->x->shape[0];
    const int64_t hidden = args->x->shape[1];
    if (rows == 0 || hidden == 0) return HG_OK;
    const int threads = (hidden >= 2048) ? 256 : 128;
    adaln_modulate_vec8_kernel<<<static_cast<unsigned int>(rows), threads, 0,
                                 static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(args->x->data), args->x->stride[0],
        args->weight ? static_cast<const uint16_t*>(args->weight->data) : nullptr,
        static_cast<const uint16_t*>(args->mod_table->data), args->mod_table->stride[0],
        args->mod_table->shape[0], args->shift_col_offset, args->scale_col_offset,
        static_cast<const int32_t*>(args->indices->data), args->indices->stride[0],
        static_cast<uint16_t*>(args->out->data), args->out->stride[0],
        hidden, args->eps, args->do_rmsnorm);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "adaln_modulate launch failed: %s", cudaGetErrorString(err));
    }
    return HG_OK;
}

int32_t launch_adaln_gate_residual_cuda(const hg_adaln_gate_residual_args_t* args, void* stream) {
    const int64_t rows = args->residual->shape[0];
    const int64_t hidden = args->residual->shape[1];
    if (rows == 0 || hidden == 0) return HG_OK;
    const int64_t work = ((hidden & 7) == 0) ? (rows * (hidden >> 3)) : (rows * hidden);
    const int threads = 256;
    unsigned int blocks = static_cast<unsigned int>((work + threads - 1) / threads);
    if (blocks > 65535u) blocks = 65535u;
    adaln_gate_residual_vec8_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(args->residual->data), args->residual->stride[0],
        static_cast<const uint16_t*>(args->other->data), args->other->stride[0],
        static_cast<const uint16_t*>(args->mod_table->data), args->mod_table->stride[0],
        args->mod_table->shape[0], args->gate_col_offset,
        static_cast<const int32_t*>(args->indices->data), args->indices->stride[0],
        static_cast<uint16_t*>(args->out->data), args->out->stride[0],
        rows, hidden);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "adaln_gate_residual launch failed: %s", cudaGetErrorString(err));
    }
    return HG_OK;
}

int32_t launch_qknorm_rope_3d_cuda(const hg_qknorm_rope_3d_args_t* args, void* stream) {
    const int64_t tokens = args->q->shape[0];
    const int64_t hq = args->q->shape[1];
    const int64_t hk = args->k->shape[1];
    const int64_t hd = args->q->shape[2];
    if (tokens == 0) return HG_OK;
    const int64_t total_warps = tokens * (hq + hk);
    constexpr int kWarpsPerBlock = 8;
    const unsigned int blocks = static_cast<unsigned int>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (hd == 128) {
        qknorm_rope_3d_warp_kernel<128><<<blocks, kWarpsPerBlock * 32, 0, cs>>>(
            static_cast<const uint16_t*>(args->q->data), args->q->stride[0], args->q->stride[1],
            static_cast<const uint16_t*>(args->k->data), args->k->stride[0], args->k->stride[1],
            args->q_weight ? static_cast<const uint16_t*>(args->q_weight->data) : nullptr,
            args->k_weight ? static_cast<const uint16_t*>(args->k_weight->data) : nullptr,
            static_cast<const uint16_t*>(args->cos_sin_cache->data),
            args->cos_sin_cache->stride[0], args->cos_sin_cache->shape[0],
            static_cast<const int32_t*>(args->positions->data), args->positions->stride[0],
            static_cast<uint16_t*>(args->q_out->data), args->q_out->stride[0], args->q_out->stride[1],
            static_cast<uint16_t*>(args->k_out->data), args->k_out->stride[0], args->k_out->stride[1],
            tokens, hq, hk, args->rot_dim, args->eps);
    } else if (hd == 64) {
        qknorm_rope_3d_warp_kernel<64><<<blocks, kWarpsPerBlock * 32, 0, cs>>>(
            static_cast<const uint16_t*>(args->q->data), args->q->stride[0], args->q->stride[1],
            static_cast<const uint16_t*>(args->k->data), args->k->stride[0], args->k->stride[1],
            args->q_weight ? static_cast<const uint16_t*>(args->q_weight->data) : nullptr,
            args->k_weight ? static_cast<const uint16_t*>(args->k_weight->data) : nullptr,
            static_cast<const uint16_t*>(args->cos_sin_cache->data),
            args->cos_sin_cache->stride[0], args->cos_sin_cache->shape[0],
            static_cast<const int32_t*>(args->positions->data), args->positions->stride[0],
            static_cast<uint16_t*>(args->q_out->data), args->q_out->stride[0], args->q_out->stride[1],
            static_cast<uint16_t*>(args->k_out->data), args->k_out->stride[0], args->k_out->stride[1],
            tokens, hq, hk, args->rot_dim, args->eps);
    } else {
        return failf(HG_ERR_UNSUPPORTED, "qknorm_rope_3d: unsupported head_dim=%lld (expects 64 or 128)",
                     static_cast<long long>(hd));
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "qknorm_rope_3d launch failed: %s", cudaGetErrorString(err));
    }
    return HG_OK;
}

template <int HD, bool IS_FP8>
static int32_t dispatch_dit_attn_wmma(const hg_dit_attn_varlen_args_t* args, cudaStream_t cs) {
    constexpr int Br = 64;
    constexpr int Bc = 32;
    constexpr size_t smem_bytes =
        static_cast<size_t>(Br * (HD + 8)) * sizeof(__nv_bfloat16) +
        static_cast<size_t>(Bc * (HD + 8)) * sizeof(__nv_bfloat16) +
        static_cast<size_t>(Br * HD) * sizeof(float) +
        static_cast<size_t>(Br * Bc) * sizeof(float) +
        static_cast<size_t>(Br * Bc) * sizeof(__nv_bfloat16) +
        static_cast<size_t>(4 * 256) * sizeof(float);

    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t aerr = cudaFuncSetAttribute(
            dit_attn_varlen_wmma_kernel<HD, IS_FP8>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
        if (aerr != cudaSuccess) {
            return failf(HG_ERR_BACKEND, "dit_attn_varlen smem attr failed: %s", cudaGetErrorString(aerr));
        }
        attr_set = true;
    }

    const int64_t total = args->q->shape[0];
    const int64_t hq = args->q->shape[1];
    const int64_t hkv = args->k->shape[1];
    const int64_t gqa = hq / hkv;
    const int num_segs = static_cast<int>(args->cu_seqlens->shape[0] - 1);
    const float eff_scale = IS_FP8 ? (args->softmax_scale * args->descale_q * args->descale_k)
                                   : args->softmax_scale;
    const float dv = IS_FP8 ? args->descale_v : 1.0f;

    dim3 grid(static_cast<unsigned int>((total + Br - 1) / Br), static_cast<unsigned int>(hq), 1);
    dit_attn_varlen_wmma_kernel<HD, IS_FP8><<<grid, 128, smem_bytes, cs>>>(
        args->q->data, args->q->stride[0], args->q->stride[1],
        args->k->data, args->k->stride[0], args->k->stride[1],
        args->v->data, args->v->stride[0], args->v->stride[1],
        static_cast<const int32_t*>(args->cu_seqlens->data), num_segs,
        static_cast<uint16_t*>(args->out->data), args->out->stride[0], args->out->stride[1],
        total, hq, gqa, eff_scale, dv, args->is_causal);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "dit_attn_varlen launch failed: %s", cudaGetErrorString(err));
    }
    return HG_OK;
}

int32_t launch_dit_attn_varlen_cuda(const hg_dit_attn_varlen_args_t* args, void* stream) {
    if (args->q->shape[0] == 0) return HG_OK;
    const int64_t hd = args->q->shape[2];
    const bool is_fp8 = (args->q->dtype == HG_FP8_E4M3);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (hd == 128 && !is_fp8) return dispatch_dit_attn_wmma<128, false>(args, cs);
    if (hd == 128 && is_fp8) return dispatch_dit_attn_wmma<128, true>(args, cs);
    if (hd == 64 && !is_fp8) return dispatch_dit_attn_wmma<64, false>(args, cs);
    if (hd == 64 && is_fp8) return dispatch_dit_attn_wmma<64, true>(args, cs);
    return failf(HG_ERR_UNSUPPORTED, "dit_attn_varlen: unsupported head_dim=%lld", static_cast<long long>(hd));
}

int32_t launch_ulysses_pack_qkv_cuda(const hg_ulysses_pack_qkv_args_t* args, void* stream) {
    const int64_t rows = args->q->shape[0];
    const int64_t nh = args->q->shape[1];
    const int64_t hd = args->q->shape[2];
    if (rows == 0) return HG_OK;
    const int64_t h_local = nh / args->world_size;
    const int threads = (hd >= 128) ? 32 : 16;
    ulysses_pack_qkv_kernel<<<static_cast<unsigned int>(rows * nh), threads, 0,
                              static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(args->q->data), args->q->stride[0], args->q->stride[1],
        static_cast<const uint16_t*>(args->k->data), args->k->stride[0], args->k->stride[1],
        static_cast<const uint16_t*>(args->v->data), args->v->stride[0], args->v->stride[1],
        static_cast<uint16_t*>(args->packed_out->data),
        rows, args->world_size, h_local, hd);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "ulysses_pack_qkv launch failed: %s", cudaGetErrorString(err));
    }
    return HG_OK;
}

int32_t launch_ulysses_merge_heads_cuda(const hg_ulysses_merge_heads_args_t* args, void* stream) {
    const int64_t ws = args->recv_buf->shape[0];
    const int64_t rows = args->recv_buf->shape[1];
    const int64_t hl = args->recv_buf->shape[2];
    const int64_t hd = args->recv_buf->shape[3];
    if (rows == 0) return HG_OK;
    const int threads = (hd >= 128) ? 32 : 16;
    ulysses_merge_heads_kernel<<<static_cast<unsigned int>(rows * ws * hl), threads, 0,
                                 static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint16_t*>(args->recv_buf->data),
        static_cast<uint16_t*>(args->out->data), args->out->stride[0], args->out->stride[1],
        rows, ws, hl, hd);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "ulysses_merge_heads launch failed: %s", cudaGetErrorString(err));
    }
    return HG_OK;
}

int32_t launch_swiglu_quant_cuda(const hg_swiglu_quant_args_t* args, void* stream) {
    const int64_t rows = args->gate_up->shape[0];
    const int64_t ffn = args->out->shape[1];
    if (rows == 0 || ffn == 0) return HG_OK;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (args->out->dtype == HG_BF16) {
        const int64_t work = ((ffn & 7) == 0) ? (rows * (ffn >> 3)) : (rows * ffn);
        const int threads = 256;
        unsigned int blocks = static_cast<unsigned int>((work + threads - 1) / threads);
        if (blocks > 65535u) blocks = 65535u;
        swiglu_bf16_vec8_kernel<<<blocks, threads, 0, cs>>>(
            static_cast<const uint16_t*>(args->gate_up->data), args->gate_up->stride[0],
            static_cast<uint16_t*>(args->out->data), args->out->stride[0],
            rows, ffn);
    } else {
        if (args->swizzle_32_4_4 != 0) {
            const int64_t r_pad = ((rows + 127) / 128) * 128;
            const int64_t kb_pad = (((ffn / 32) + 3) / 4) * 4;
            cudaMemsetAsync(args->out_scale->data, 0, static_cast<size_t>(r_pad * kb_pad), cs);
        }
        const int64_t total_sub = rows * (ffn >> 3);
        const int threads = 256;
        const unsigned int blocks = static_cast<unsigned int>((total_sub + threads - 1) / threads);
        swiglu_mxfp8_vec8_kernel<<<blocks, threads, 0, cs>>>(
            static_cast<const uint16_t*>(args->gate_up->data), args->gate_up->stride[0],
            static_cast<uint8_t*>(args->out->data), args->out->stride[0],
            static_cast<uint8_t*>(args->out_scale->data), args->out_scale->stride[0],
            rows, ffn, args->swizzle_32_4_4);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "swiglu_quant launch failed: %s", cudaGetErrorString(err));
    }
    return HG_OK;
}

int32_t launch_temporal_groupnorm_silu_cuda(const hg_temporal_groupnorm_silu_args_t* args, void* stream) {
    const int64_t t_dim = args->x->shape[0];
    const int64_t c_dim = args->x->shape[1];
    const int64_t s_dim = args->x->shape[2];
    if (t_dim == 0 || c_dim == 0 || s_dim == 0) return HG_OK;
    dim3 grid(static_cast<unsigned int>(args->num_groups), static_cast<unsigned int>(t_dim), 1);
    const int threads = 256;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (args->x->dtype == HG_BF16) {
        temporal_groupnorm_silu_kernel<true><<<grid, threads, 0, cs>>>(
            args->x->data, args->x->stride[0], args->x->stride[1],
            args->weight ? static_cast<const float*>(args->weight->data) : nullptr,
            args->bias ? static_cast<const float*>(args->bias->data) : nullptr,
            args->out->data, args->out->stride[0], args->out->stride[1],
            c_dim, s_dim, args->num_groups, args->eps, args->do_silu);
    } else {
        temporal_groupnorm_silu_kernel<false><<<grid, threads, 0, cs>>>(
            args->x->data, args->x->stride[0], args->x->stride[1],
            args->weight ? static_cast<const float*>(args->weight->data) : nullptr,
            args->bias ? static_cast<const float*>(args->bias->data) : nullptr,
            args->out->data, args->out->stride[0], args->out->stride[1],
            c_dim, s_dim, args->num_groups, args->eps, args->do_silu);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "temporal_groupnorm_silu launch failed: %s", cudaGetErrorString(err));
    }
    return HG_OK;
}

}  // namespace hg_b200
