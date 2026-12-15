#include "hg_b200_common.hpp"

#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace hg_b200 {

namespace {

#define HG_CUDA_CHECK(call)                                                      \
    do {                                                                         \
        cudaError_t err_ = (call);                                               \
        if (err_ != cudaSuccess) {                                               \
            return failf(HG_ERR_BACKEND, "CUDA error (%s): %s",                  \
                         #call, cudaGetErrorString(err_));                       \
        }                                                                        \
    } while (0)

__global__ void hbm_bw_read_kernel(const float4* __restrict__ ptr, size_t n_vec4, float* __restrict__ sink) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    size_t i = tid;
    for (; i + stride * 3 < n_vec4; i += stride * 4) {
        const float4 a = __ldcg(&ptr[i]);
        const float4 b = __ldcg(&ptr[i + stride]);
        const float4 c = __ldcg(&ptr[i + stride * 2]);
        const float4 d = __ldcg(&ptr[i + stride * 3]);
        s0 += a.x + a.y + a.z + a.w;
        s1 += b.x + b.y + b.z + b.w;
        s2 += c.x + c.y + c.z + c.w;
        s3 += d.x + d.y + d.z + d.w;
    }
    for (; i < n_vec4; i += stride) {
        const float4 a = __ldcg(&ptr[i]);
        s0 += a.x + a.y + a.z + a.w;
    }
    const float tot = (s0 + s1) + (s2 + s3);
    if (tot == -1.2345e30f) {
        sink[0] = tot;
    }
}

__global__ void pack_sf_to_tma_i32_kernel(const uint8_t* __restrict__ u8_sf,
                                          const float* __restrict__ f32_sf,
                                          bool is_f32,
                                          int64_t mn,
                                          int64_t kb,
                                          int64_t kw,
                                          int64_t ldm,
                                          int64_t gran_mn,
                                          int64_t sf_s0,
                                          int64_t sf_s1,
                                          int32_t* __restrict__ dst) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = ldm * kw;
    if (idx >= total) return;

    const int64_t kw_idx = idx / ldm;
    const int64_t row = idx % ldm;
    if (row >= mn) {
        dst[kw_idx * ldm + row] = 0;
        return;
    }

    const int64_t sf_row = row / gran_mn;
    uint32_t packed = 0;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int64_t kb_idx = kw_idx * 4 + b;
        uint8_t byte_val = 0;
        if (kb_idx < kb) {
            const int64_t off = sf_row * sf_s0 + kb_idx * sf_s1;
            if (!is_f32) {
                byte_val = u8_sf[off];
            } else {
                const float v = fmaxf(fabsf(f32_sf[off]), 1e-30f);
                const uint32_t bits = __float_as_uint(v);
                const int32_t exp_up = static_cast<int32_t>(((bits - 1u) >> 23) + 1u);
                byte_val = static_cast<uint8_t>(exp_up < 1 ? 1 : (exp_up > 254 ? 254 : exp_up));
            }
        }
        packed |= static_cast<uint32_t>(byte_val) << (8 * b);
    }
    dst[kw_idx * ldm + row] = static_cast<int32_t>(packed);
}

__global__ void pack_sf_3d_to_tma_i32_kernel(
    const uint8_t* __restrict__ u8_sf,
    const float* __restrict__ f32_sf,
    bool is_f32,
    int64_t num_groups,
    int64_t n,
    int64_t kb,
    int64_t kw,
    int64_t gran_n,
    int64_t sf_s0,
    int64_t sf_s1,
    int64_t sf_s2,
    int64_t ldm,
    int32_t* __restrict__ dst) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t kw_idx = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const int64_t g = static_cast<int64_t>(blockIdx.z);
    if (g >= num_groups || row >= ldm || kw_idx >= kw) return;

    if (row >= n) {
        dst[(g * kw + kw_idx) * ldm + row] = 0;
        return;
    }

    const int64_t sf_row = row / gran_n;
    const int64_t base_off = g * sf_s0 + sf_row * sf_s1;
    uint32_t packed = 0;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int64_t kb_idx = kw_idx * 4 + b;
        uint8_t byte_val = 0;
        if (kb_idx < kb) {
            const int64_t off = base_off + kb_idx * sf_s2;
            if (!is_f32) {
                byte_val = u8_sf[off];
            } else {
                const float v = fmaxf(fabsf(f32_sf[off]), 1e-30f);
                const uint32_t bits = __float_as_uint(v);
                const int32_t exp_up = static_cast<int32_t>(((bits - 1u) >> 23) + 1u);
                byte_val = static_cast<uint8_t>(exp_up < 1 ? 1 : (exp_up > 254 ? 254 : exp_up));
            }
        }
        packed |= static_cast<uint32_t>(byte_val) << (8 * b);
    }
    dst[(g * kw + kw_idx) * ldm + row] = static_cast<int32_t>(packed);
}

__device__ __forceinline__ float read_elem_f32(const void* ptr, int64_t off, bool is_bf16) {
    if (is_bf16) {
        const uint16_t raw = reinterpret_cast<const uint16_t*>(ptr)[off];
        return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
    }
    return reinterpret_cast<const float*>(ptr)[off];
}

__device__ __forceinline__ void write_elem_from_f32(void* ptr, int64_t off, float v, bool is_bf16) {
    if (is_bf16) {
        const __nv_bfloat16 b = __float2bfloat16_rn(v);
        reinterpret_cast<uint16_t*>(ptr)[off] = *reinterpret_cast<const uint16_t*>(&b);
    } else {
        reinterpret_cast<float*>(ptr)[off] = v;
    }
}

__device__ __forceinline__ float round_to_x_dtype(float v, bool is_bf16) {
    if (!is_bf16) return v;
    return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

template <int NUM_WARPS, int PASSES>
__global__ void rmsnorm_bf16_fp8_g32_vec8_kernel(
    const uint16_t* __restrict__ x_ptr,
    const uint16_t* __restrict__ w_ptr,
    const uint16_t* __restrict__ res_ptr,
    uint8_t* __restrict__ y_fp8_ptr,
    uint8_t* __restrict__ sf_u8_ptr,
    uint16_t* __restrict__ res_out_ptr,
    uint16_t* __restrict__ y_origin_ptr,
    int64_t m,
    int64_t d,
    int64_t x_s0,
    int64_t r_s0,
    int64_t y_s0,
    int64_t sf_s0,
    int64_t ro_s0,
    int64_t yo_s0,
    float eps,
    float out_scale) {
    /* 128-bit uint4 BF16 loads/stores + 64-bit uint2 FP8 stores + 4-thread-per-group32 warp reduce.
     * Single __syncthreads(), zero smem row round-trip, zero register spills. */
    const int64_t row = blockIdx.x;
    if (row >= m) return;

    __shared__ float s_warp[NUM_WARPS];

    constexpr int kBlockThreads = NUM_WARPS * 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int64_t d_vec8 = d >> 3;

    const uint4* __restrict__ x_v4 = reinterpret_cast<const uint4*>(x_ptr + row * x_s0);
    const uint4* __restrict__ w_v4 = reinterpret_cast<const uint4*>(w_ptr);
    const uint4* __restrict__ r_v4 = res_ptr ? reinterpret_cast<const uint4*>(res_ptr + row * r_s0) : nullptr;
    uint4* __restrict__ ro_v4 = res_out_ptr ? reinterpret_cast<uint4*>(res_out_ptr + row * ro_s0) : nullptr;
    uint4* __restrict__ yo_v4 = y_origin_ptr ? reinterpret_cast<uint4*>(y_origin_ptr + row * yo_s0) : nullptr;
    uint2* __restrict__ y_v2 = reinterpret_cast<uint2*>(y_fp8_ptr + row * y_s0);
    uint8_t* __restrict__ sf_row = sf_u8_ptr + row * sf_s0;

    /* Phase 1: 128-bit coalesced load (+ optional residual add/store) kept in registers. */
    float reg_v[PASSES][8];
    float sq_local = 0.0f;

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int64_t iv = static_cast<int64_t>(p) * kBlockThreads + tid;
        if (iv < d_vec8) {
            const uint4 xw = __ldg(x_v4 + iv);
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xw);
            uint4 rw{};
            if (r_v4) rw = __ldg(r_v4 + iv);
            const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rw);
            uint4 ro_w{};
            __nv_bfloat16* rob = reinterpret_cast<__nv_bfloat16*>(&ro_w);

            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float fv = __bfloat162float(xb[u]);
                if (r_v4) {
                    const __nv_bfloat16 sb = __float2bfloat16_rn(fv + __bfloat162float(rb[u]));
                    fv = __bfloat162float(sb);
                    rob[u] = sb;
                }
                reg_v[p][u] = fv;
                sq_local = fmaf(fv, fv, sq_local);
            }
            if (ro_v4) {
                ro_v4[iv] = ro_w;
            }
        }
    }

    sq_local = warp_reduce_sum(sq_local);
    if (lane == 0) s_warp[warp_id] = sq_local;
    __syncthreads();

    /* Every warp reduces s_warp[0..NUM_WARPS-1] directly -> eliminates second __syncthreads(). */
    float total_sq = (lane < NUM_WARPS) ? s_warp[lane] : 0.0f;
    total_sq = warp_reduce_sum(total_sq);
    const float rstd = rsqrtf(total_sq / static_cast<float>(d) + eps);

    /* Phase 2: 128-bit weight load + 4-thread group-32 amax + 64-bit coalesced FP8 store. */
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int64_t iv = static_cast<int64_t>(p) * kBlockThreads + tid;
        if (iv < d_vec8) {
            const uint4 ww = __ldg(w_v4 + iv);
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&ww);
            float yr[8];
            float t_amax = 0.0f;
            uint4 yo_w{};
            __nv_bfloat16* yob = reinterpret_cast<__nv_bfloat16*>(&yo_w);

            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float wv_f = __bfloat162float(wb[u]);
                const __nv_bfloat16 y_bf16 = __float2bfloat16_rn(reg_v[p][u] * rstd * (wv_f * out_scale));
                const float y_f = __bfloat162float(y_bf16);
                yr[u] = y_f;
                t_amax = fmaxf(t_amax, fabsf(y_f));
                yob[u] = y_bf16;
            }
            if (yo_v4) {
                yo_v4[iv] = yo_w;
            }

            /* 4 consecutive threads = 32 elements = 1 quantization group. */
            float gmax = fmaxf(t_amax, __shfl_xor_sync(0xffffffffu, t_amax, 1));
            gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 2));
            gmax = fmaxf(gmax, 1e-4f);

            const float raw_scale = gmax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(raw_scale);
            const int32_t e = static_cast<int32_t>(((bits - 1u) >> 23) + 1u) - 127;
            const float qscale = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
            if ((lane & 3) == 0) {
                sf_row[iv >> 2] = static_cast<uint8_t>(e + 127);
            }

            uint2 fp8_pack{};
            uint8_t* fp8_bytes = reinterpret_cast<uint8_t*>(&fp8_pack);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                fp8_bytes[u] = static_cast<uint8_t>(
                    __nv_cvt_float_to_fp8(yr[u] * qscale, __NV_SATFINITE, __NV_E4M3));
            }
            y_v2[iv] = fp8_pack;
        }
    }
}

__global__ void rmsnorm_quant_kernel(
    const void* __restrict__ x_ptr,
    const void* __restrict__ w_ptr,
    const void* __restrict__ res_ptr,
    void* __restrict__ y_ptr,
    void* __restrict__ sf_ptr,
    void* __restrict__ res_out_ptr,
    void* __restrict__ y_origin_ptr,
    int64_t m,
    int64_t d,
    int64_t x_s0, int64_t x_s1,
    int64_t w_s0,
    int64_t r_s0, int64_t r_s1,
    int64_t y_s0, int64_t y_s1,
    int64_t sf_s0, int64_t sf_s1,
    int64_t ro_s0, int64_t ro_s1,
    int64_t yo_s0, int64_t yo_s1,
    float eps,
    float out_scale,
    int32_t group_size,
    int32_t round_sf_ue8m0,
    bool x_is_bf16,
    bool w_is_bf16,
    bool y_is_bf16,
    bool y_is_fp8,
    bool sf_is_ue8m0,
    bool ro_is_bf16,
    bool yo_is_bf16) {
    const int64_t row = blockIdx.x;
    if (row >= m) return;

    extern __shared__ float smem[];
    float* s_warp = smem;          /* first 8 floats = warp reduction scratch */
    float* s_row = smem + 8;       /* next d floats = cached normalized inputs */

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int num_warps = blockDim.x >> 5;

    float sq_local = 0.0f;
    const bool use_vec4 = x_is_bf16 && (x_s1 == 1) && ((x_s0 & 7) == 0) &&
                          (!res_ptr || (r_s1 == 1 && (r_s0 & 7) == 0 && (reinterpret_cast<uintptr_t>(res_ptr) & 15) == 0)) &&
                          (!res_out_ptr || (ro_s1 == 1 && ro_is_bf16 && (ro_s0 & 7) == 0 && (reinterpret_cast<uintptr_t>(res_out_ptr) & 15) == 0)) &&
                          ((d & 7) == 0) && ((reinterpret_cast<uintptr_t>(x_ptr) & 15) == 0);
    if (use_vec4) {
        const int64_t d_vec8 = d >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(x_ptr) + row * x_s0);
        const uint4* rv = res_ptr ? reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(res_ptr) + row * r_s0) : nullptr;
        uint4* rov = res_out_ptr ? reinterpret_cast<uint4*>(
            reinterpret_cast<uint16_t*>(res_out_ptr) + row * ro_s0) : nullptr;

        for (int64_t iv = tid; iv < d_vec8; iv += blockDim.x) {
            const uint4 xw = xv[iv];
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xw);
            uint4 row_out{};
            __nv_bfloat16* rob = reinterpret_cast<__nv_bfloat16*>(&row_out);
            const uint4 rw = rv ? rv[iv] : uint4{};
            const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rw);

            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float v = __bfloat162float(xb[u]);
                if (rv) {
                    const __nv_bfloat16 sb = __float2bfloat16_rn(v + __bfloat162float(rb[u]));
                    v = __bfloat162float(sb);
                    rob[u] = sb;
                }
                s_row[(iv << 3) + u] = v;
                sq_local += v * v;
            }
            if (rov) {
                rov[iv] = row_out;
            }
        }
    } else {
        for (int64_t c = tid; c < d; c += blockDim.x) {
            float v = read_elem_f32(x_ptr, row * x_s0 + c * x_s1, x_is_bf16);
            if (res_ptr != nullptr) {
                const float rval = read_elem_f32(res_ptr, row * r_s0 + c * r_s1, x_is_bf16);
                v = round_to_x_dtype(v + rval, x_is_bf16);
                if (res_out_ptr != nullptr) {
                    write_elem_from_f32(res_out_ptr, row * ro_s0 + c * ro_s1, v, ro_is_bf16);
                }
            }
            s_row[c] = v;
            sq_local += v * v;
        }
    }

    sq_local = warp_reduce_sum(sq_local);
    if (lane == 0) {
        s_warp[warp_id] = sq_local;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < num_warps) ? s_warp[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) {
            s_warp[0] = rsqrtf(val / static_cast<float>(d) + eps);
        }
    }
    __syncthreads();

    const float rstd = s_warp[0];

    /* Fast single-pass fused norm + group-32 FP8 quantization without second smem round-trip. */
    if (y_is_fp8 && group_size == 32) {
        const int64_t groups = d >> 5;
        auto* y_fp8 = reinterpret_cast<uint8_t*>(y_ptr);
        for (int64_t g = warp_id; g < groups; g += num_warps) {
            const int64_t c = (g << 5) + lane;
            const float wv = read_elem_f32(w_ptr, c * w_s0, w_is_bf16);
            const float yr = round_to_x_dtype(s_row[c] * rstd * (wv * out_scale), x_is_bf16);
            if (y_origin_ptr != nullptr) {
                write_elem_from_f32(y_origin_ptr, row * yo_s0 + c * yo_s1, yr, yo_is_bf16);
            }
            float amax = warp_reduce_max(fabsf(yr));
            amax = fmaxf(amax, 1e-4f);
            const float raw_scale = amax / 448.0f;

            float qscale = 1.0f / raw_scale;
            float store_f32 = raw_scale;
            uint8_t store_u8 = 127u;
            if (round_sf_ue8m0 != 0 || sf_is_ue8m0) {
                const uint32_t bits = __float_as_uint(raw_scale);
                const int32_t e = static_cast<int32_t>(((bits - 1u) >> 23) + 1u) - 127;
                qscale = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
                store_u8 = static_cast<uint8_t>(e + 127);
                store_f32 = __uint_as_float(static_cast<uint32_t>(store_u8) << 23);
            }
            if (lane == 0) {
                const int64_t sf_off = row * sf_s0 + g * sf_s1;
                if (sf_is_ue8m0) {
                    reinterpret_cast<uint8_t*>(sf_ptr)[sf_off] = store_u8;
                } else {
                    reinterpret_cast<float*>(sf_ptr)[sf_off] = store_f32;
                }
            }
            const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(yr * qscale, __NV_SATFINITE, __NV_E4M3);
            y_fp8[row * y_s0 + c * y_s1] = static_cast<uint8_t>(q);
        }
        return;
    }

    /* Non-quantized vectorized BF16 fast path. */
    if (!y_is_fp8 && x_is_bf16 && w_is_bf16 && y_is_bf16 && y_s1 == 1 && (y_s0 & 7) == 0 &&
        w_s0 == 1 && ((d & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(y_ptr) & 15) == 0) &&
        (!y_origin_ptr || (yo_is_bf16 && yo_s1 == 1 && (yo_s0 & 7) == 0 &&
                           ((reinterpret_cast<uintptr_t>(y_origin_ptr) & 15) == 0)))) {
        const int64_t d_vec8 = d >> 3;
        const uint4* wv_ptr = reinterpret_cast<const uint4*>(w_ptr);
        uint4* yv_ptr = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(y_ptr) + row * y_s0);
        uint4* yov_ptr = y_origin_ptr ? reinterpret_cast<uint4*>(
            reinterpret_cast<uint16_t*>(y_origin_ptr) + row * yo_s0) : nullptr;
        for (int64_t iv = tid; iv < d_vec8; iv += blockDim.x) {
            const uint4 ww = wv_ptr[iv];
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&ww);
            uint4 yw{};
            __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yw);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float yn = s_row[(iv << 3) + u] * rstd * (__bfloat162float(wb[u]) * out_scale);
                yb[u] = __float2bfloat16_rn(yn);
            }
            yv_ptr[iv] = yw;
            if (yov_ptr) yov_ptr[iv] = yw;
        }
        return;
    }

    /* General fallback (F32 or group_size == 128). */
    for (int64_t c = tid; c < d; c += blockDim.x) {
        const float wv = read_elem_f32(w_ptr, c * w_s0, w_is_bf16);
        const float yn = s_row[c] * rstd * (wv * out_scale);
        const float yr = round_to_x_dtype(yn, x_is_bf16);
        s_row[c] = yr;
        if (y_origin_ptr != nullptr) {
            write_elem_from_f32(y_origin_ptr, row * yo_s0 + c * yo_s1, yr, yo_is_bf16);
        }
        if (!y_is_fp8) {
            write_elem_from_f32(y_ptr, row * y_s0 + c * y_s1, yr, y_is_bf16);
        }
    }

    if (!y_is_fp8) {
        return;
    }
    __syncthreads();

    const int64_t groups = d / group_size;
    auto* y_fp8 = reinterpret_cast<uint8_t*>(y_ptr);
    /* group_size == 128: blockDim.x == 128 processes 1 full group per iteration cleanly. */
    for (int64_t g = 0; g < groups; ++g) {
        const int64_t c = g * 128 + tid;
        if (c < d) {
            const float yr = s_row[c];
            float wmax = warp_reduce_max(fabsf(yr));
            if (lane == 0) s_warp[warp_id] = wmax;
        }
        __syncthreads();
        if (warp_id == 0) {
            float bm = (lane < num_warps) ? s_warp[lane] : 0.0f;
            bm = warp_reduce_max(bm);
            if (lane == 0) s_warp[0] = fmaxf(bm, 1e-4f);
        }
        __syncthreads();
        const float raw_scale = s_warp[0] / 448.0f;
        float qscale = 1.0f / raw_scale;
        float store_f32 = raw_scale;
        uint8_t store_u8 = 127u;
        if (round_sf_ue8m0 != 0 || sf_is_ue8m0) {
            const uint32_t bits = __float_as_uint(raw_scale);
            const int32_t e = static_cast<int32_t>(((bits - 1u) >> 23) + 1u) - 127;
            qscale = __uint_as_float(static_cast<uint32_t>(127 - e) << 23);
            store_u8 = static_cast<uint8_t>(e + 127);
            store_f32 = __uint_as_float(static_cast<uint32_t>(store_u8) << 23);
        }
        if (tid == 0) {
            const int64_t sf_off = row * sf_s0 + g * sf_s1;
            if (sf_is_ue8m0) {
                reinterpret_cast<uint8_t*>(sf_ptr)[sf_off] = store_u8;
            } else {
                reinterpret_cast<float*>(sf_ptr)[sf_off] = store_f32;
            }
        }
        if (c < d) {
            const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(s_row[c] * qscale, __NV_SATFINITE, __NV_E4M3);
            y_fp8[row * y_s0 + c * y_s1] = static_cast<uint8_t>(q);
        }
        __syncthreads();
    }
}

}  // namespace

int32_t launch_hbm_read_bw_probe(int32_t device_id, size_t bytes, int32_t iters, double* out_gbs) {
    if (!out_gbs || bytes < sizeof(float4) || iters <= 0) {
        return failf(HG_ERR_INVALID, "rt_probe_hbm_read_bw: invalid arguments");
    }
    HG_CUDA_CHECK(cudaSetDevice(device_id));
    void* buf = nullptr;
    float* sink = nullptr;
    HG_CUDA_CHECK(cudaMalloc(&buf, bytes));
    if (cudaMalloc(&sink, sizeof(float)) != cudaSuccess) {
        cudaFree(buf);
        return failf(HG_ERR_BACKEND, "rt_probe_hbm_read_bw: failed allocating sink");
    }
    cudaMemset(buf, 0x3c, bytes);
    cudaMemset(sink, 0, sizeof(float));

    cudaStream_t stream = nullptr;
    cudaEvent_t e0 = nullptr;
    cudaEvent_t e1 = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    const size_t n_vec4 = bytes / sizeof(float4);
    const int threads = 256;
    const int blocks = 2048;

    hbm_bw_read_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const float4*>(buf), n_vec4, sink);
    cudaStreamSynchronize(stream);

    cudaEventRecord(e0, stream);
    for (int32_t i = 0; i < iters; ++i) {
        hbm_bw_read_kernel<<<blocks, threads, 0, stream>>>(
            static_cast<const float4*>(buf), n_vec4, sink);
    }
    cudaEventRecord(e1, stream);
    cudaError_t sync_err = cudaStreamSynchronize(stream);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(stream);
    cudaFree(sink);
    cudaFree(buf);

    if (sync_err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "rt_probe_hbm_read_bw kernel failed: %s", cudaGetErrorString(sync_err));
    }
    const double sec = static_cast<double>(ms) * 1e-3;
    *out_gbs = (static_cast<double>(bytes) * static_cast<double>(iters)) / (sec > 0.0 ? sec : 1e-9) / 1e9;
    return HG_OK;
}

int32_t launch_pack_sf_to_tma_i32(const void* src_sf, int32_t scale_dtype,
                                  int64_t mn, int64_t kb, int64_t gran_mn,
                                  int64_t sf_stride0, int64_t sf_stride1,
                                  int32_t* dst_i32, int64_t ldm, void* stream) {
    if (!src_sf || !dst_i32) {
        return failf(HG_ERR_INVALID, "pack_sf_to_tma_i32: null pointer");
    }
    const int64_t kw = ceil_div_i64(kb, 4);
    const int64_t total = ldm * kw;
    const int threads = 128;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    const bool is_f32 = (scale_dtype == HG_F32);
    pack_sf_to_tma_i32_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(src_sf),
        static_cast<const float*>(src_sf),
        is_f32,
        mn, kb, kw, ldm, gran_mn, sf_stride0, sf_stride1, dst_i32);
    HG_CUDA_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_pack_sf_3d_to_tma_i32(const void* src_sf, int32_t scale_dtype,
                                     int64_t num_groups, int64_t n, int64_t kb, int64_t gran_n,
                                     int64_t sf_stride0, int64_t sf_stride1, int64_t sf_stride2,
                                     int32_t* dst_i32, int64_t ldm, void* stream) {
    if (!src_sf || !dst_i32) {
        return failf(HG_ERR_INVALID, "pack_sf_3d_to_tma_i32: null pointer");
    }
    const int64_t kw = ceil_div_i64(kb, 4);
    const dim3 block(32, 8);
    const dim3 grid(static_cast<unsigned>(ceil_div_i64(ldm, 32)),
                    static_cast<unsigned>(ceil_div_i64(kw, 8)),
                    static_cast<unsigned>(num_groups));
    pack_sf_3d_to_tma_i32_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(src_sf),
        static_cast<const float*>(src_sf),
        scale_dtype == HG_F32,
        num_groups, n, kb, kw, gran_n, sf_stride0, sf_stride1, sf_stride2, ldm, dst_i32);
    HG_CUDA_CHECK(cudaGetLastError());
    return HG_OK;
}

int32_t launch_rmsnorm_quant_cuda(const hg_rmsnorm_quant_args_t* args, void* stream) {
    const int64_t m = args->x->shape[0];
    const int64_t d = args->x->shape[1];
    const size_t smem_bytes = static_cast<size_t>(8 + d) * sizeof(float);
    const bool is_g128 = (args->y->dtype == HG_FP8_E4M3 && args->group_size == 128);
    const int threads = is_g128 ? 128 : 256;
    const dim3 grid(static_cast<unsigned>(m));

    if (smem_bytes > 48 * 1024) {
        HG_CUDA_CHECK(cudaFuncSetAttribute(
            rmsnorm_quant_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)));
    }

    const void* res_ptr = args->residual ? args->residual->data : nullptr;
    const int64_t r_s0 = args->residual ? args->residual->stride[0] : 0;
    const int64_t r_s1 = args->residual ? args->residual->stride[1] : 0;
    void* ro_ptr = args->residual_out ? args->residual_out->data : nullptr;
    const int64_t ro_s0 = args->residual_out ? args->residual_out->stride[0] : 0;
    const int64_t ro_s1 = args->residual_out ? args->residual_out->stride[1] : 0;
    void* yo_ptr = args->y_origin ? args->y_origin->data : nullptr;
    const int64_t yo_s0 = args->y_origin ? args->y_origin->stride[0] : 0;
    const int64_t yo_s1 = args->y_origin ? args->y_origin->stride[1] : 0;
    const bool y_fp8 = (args->y->dtype == HG_FP8_E4M3);
    void* sf_ptr = y_fp8 ? args->y->scale_data : nullptr;
    const int64_t sf_s0 = y_fp8 ? args->y->scale_stride[0] : 0;
    const int64_t sf_s1 = y_fp8 ? args->y->scale_stride[1] : 0;

    const bool fast_bf16_fp8 =
        y_fp8 && (args->group_size == 32) && ((d & 31) == 0) && (d <= 8192) &&
        (args->x->dtype == HG_BF16) && (args->w->dtype == HG_BF16) &&
        (args->y->scale_dtype == HG_UE8M0) &&
        (args->x->stride[1] == 1) && ((args->x->stride[0] & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(args->x->data) & 15) == 0) &&
        (args->w->stride[0] == 1) && ((reinterpret_cast<uintptr_t>(args->w->data) & 15) == 0) &&
        (args->y->stride[1] == 1) && ((args->y->stride[0] & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(args->y->data) & 7) == 0) &&
        (sf_s1 == 1) &&
        (!res_ptr || (r_s1 == 1 && (r_s0 & 7) == 0 && (reinterpret_cast<uintptr_t>(res_ptr) & 15) == 0)) &&
        (!ro_ptr || (args->residual_out->dtype == HG_BF16 && ro_s1 == 1 && (ro_s0 & 7) == 0 &&
                     (reinterpret_cast<uintptr_t>(ro_ptr) & 15) == 0)) &&
        (!yo_ptr || (args->y_origin->dtype == HG_BF16 && yo_s1 == 1 && (yo_s0 & 7) == 0 &&
                     (reinterpret_cast<uintptr_t>(yo_ptr) & 15) == 0));

    if (fast_bf16_fp8) {
        auto cs = static_cast<cudaStream_t>(stream);
        if (d == 5120) {
            rmsnorm_bf16_fp8_g32_vec8_kernel<10, 2><<<grid, 320, 0, cs>>>(
                static_cast<const uint16_t*>(args->x->data), static_cast<const uint16_t*>(args->w->data),
                static_cast<const uint16_t*>(res_ptr), static_cast<uint8_t*>(args->y->data),
                static_cast<uint8_t*>(sf_ptr), static_cast<uint16_t*>(ro_ptr), static_cast<uint16_t*>(yo_ptr),
                m, d, args->x->stride[0], r_s0, args->y->stride[0], sf_s0, ro_s0, yo_s0,
                args->eps, args->out_scale);
        } else if (d == 6144) {
            rmsnorm_bf16_fp8_g32_vec8_kernel<12, 2><<<grid, 384, 0, cs>>>(
                static_cast<const uint16_t*>(args->x->data), static_cast<const uint16_t*>(args->w->data),
                static_cast<const uint16_t*>(res_ptr), static_cast<uint8_t*>(args->y->data),
                static_cast<uint8_t*>(sf_ptr), static_cast<uint16_t*>(ro_ptr), static_cast<uint16_t*>(yo_ptr),
                m, d, args->x->stride[0], r_s0, args->y->stride[0], sf_s0, ro_s0, yo_s0,
                args->eps, args->out_scale);
        } else if (d == 5376) {
            rmsnorm_bf16_fp8_g32_vec8_kernel<7, 3><<<grid, 224, 0, cs>>>(
                static_cast<const uint16_t*>(args->x->data), static_cast<const uint16_t*>(args->w->data),
                static_cast<const uint16_t*>(res_ptr), static_cast<uint8_t*>(args->y->data),
                static_cast<uint8_t*>(sf_ptr), static_cast<uint16_t*>(ro_ptr), static_cast<uint16_t*>(yo_ptr),
                m, d, args->x->stride[0], r_s0, args->y->stride[0], sf_s0, ro_s0, yo_s0,
                args->eps, args->out_scale);
        } else if (d == 2048) {
            rmsnorm_bf16_fp8_g32_vec8_kernel<4, 2><<<grid, 128, 0, cs>>>(
                static_cast<const uint16_t*>(args->x->data), static_cast<const uint16_t*>(args->w->data),
                static_cast<const uint16_t*>(res_ptr), static_cast<uint8_t*>(args->y->data),
                static_cast<uint8_t*>(sf_ptr), static_cast<uint16_t*>(ro_ptr), static_cast<uint16_t*>(yo_ptr),
                m, d, args->x->stride[0], r_s0, args->y->stride[0], sf_s0, ro_s0, yo_s0,
                args->eps, args->out_scale);
        } else if (d <= 1280) {
            rmsnorm_bf16_fp8_g32_vec8_kernel<5, 1><<<grid, 160, 0, cs>>>(
                static_cast<const uint16_t*>(args->x->data), static_cast<const uint16_t*>(args->w->data),
                static_cast<const uint16_t*>(res_ptr), static_cast<uint8_t*>(args->y->data),
                static_cast<uint8_t*>(sf_ptr), static_cast<uint16_t*>(ro_ptr), static_cast<uint16_t*>(yo_ptr),
                m, d, args->x->stride[0], r_s0, args->y->stride[0], sf_s0, ro_s0, yo_s0,
                args->eps, args->out_scale);
        } else {
            rmsnorm_bf16_fp8_g32_vec8_kernel<8, 4><<<grid, 256, 0, cs>>>(
                static_cast<const uint16_t*>(args->x->data), static_cast<const uint16_t*>(args->w->data),
                static_cast<const uint16_t*>(res_ptr), static_cast<uint8_t*>(args->y->data),
                static_cast<uint8_t*>(sf_ptr), static_cast<uint16_t*>(ro_ptr), static_cast<uint16_t*>(yo_ptr),
                m, d, args->x->stride[0], r_s0, args->y->stride[0], sf_s0, ro_s0, yo_s0,
                args->eps, args->out_scale);
        }
        HG_CUDA_CHECK(cudaGetLastError());
        return HG_OK;
    }

    rmsnorm_quant_kernel<<<grid, threads, smem_bytes, static_cast<cudaStream_t>(stream)>>>(
        args->x->data,
        args->w->data,
        res_ptr,
        args->y->data,
        sf_ptr,
        ro_ptr,
        yo_ptr,
        m,
        d,
        args->x->stride[0], args->x->stride[1],
        args->w->stride[0],
        r_s0, r_s1,
        args->y->stride[0], args->y->stride[1],
        sf_s0, sf_s1,
        ro_s0, ro_s1,
        yo_s0, yo_s1,
        args->eps,
        args->out_scale,
        args->group_size > 0 ? args->group_size : 32,
        args->round_sf_ue8m0,
        args->x->dtype == HG_BF16,
        args->w->dtype == HG_BF16,
        args->y->dtype == HG_BF16,
        y_fp8,
        y_fp8 && (args->y->scale_dtype == HG_UE8M0),
        args->residual_out ? (args->residual_out->dtype == HG_BF16) : true,
        args->y_origin ? (args->y_origin->dtype == HG_BF16) : true);
    HG_CUDA_CHECK(cudaGetLastError());
    return HG_OK;
}

}  // namespace hg_b200
