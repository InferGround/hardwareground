#pragma once

#include "../../../spec/dsv41f/v1/hg_abi.h"

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace hg_cpu {

void set_error(const char* fmt, ...);
int32_t failf(int32_t code, const char* fmt, ...);
const char* last_error_str();

inline float bf16_to_f32(uint16_t bits) {
    uint32_t w = static_cast<uint32_t>(bits) << 16;
    float v = 0.0f;
    std::memcpy(&v, &w, sizeof(v));
    return v;
}

inline uint16_t f32_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

inline float e4m3_to_f32(uint8_t bits) {
    int sign = (bits >> 7) & 1;
    int exp = (bits >> 3) & 0xf;
    int mant = bits & 0x7;
    float mag = 0.0f;
    if (exp == 0) {
        mag = std::ldexp(static_cast<float>(mant), -9);
    } else if (exp == 0xf && mant == 0x7) {
        mag = std::nanf("");
    } else {
        mag = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
    }
    return sign ? -mag : mag;
}

inline int round_half_even(float v) {
    float base = std::floor(v);
    float frac = v - base;
    int res = static_cast<int>(base);
    if (frac > 0.5f || (frac == 0.5f && (res & 1) != 0)) {
        res += 1;
    }
    return res;
}

inline uint8_t f32_to_fp8_e4m3(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    uint8_t sign = (bits >> 31) ? 0x80u : 0x00u;
    float mag = std::fabs(value);
    if (std::isnan(mag)) {
        return static_cast<uint8_t>(sign | 0x7fu);
    }
    if (mag == 0.0f) {
        return sign;
    }
    int e8 = std::ilogb(mag);
    if (e8 < -6) {
        e8 = -6;
    }
    float quantum = std::ldexp(1.0f, e8 - 3);
    int q = round_half_even(mag / quantum);
    if (q >= 16) {
        q = 8;
        e8 += 1;
    }
    if (e8 > 8 || (e8 == 8 && q > 14)) {
        return static_cast<uint8_t>(sign | 0x7eu);
    }
    int exp_field = 0;
    int mant_field = 0;
    if (e8 == -6 && q < 8) {
        exp_field = 0;
        mant_field = q;
    } else {
        exp_field = e8 + 7;
        mant_field = q - 8;
    }
    return static_cast<uint8_t>(sign | (exp_field << 3) | mant_field);
}

inline float ue8m0_to_f32(uint8_t byte) {
    if (byte == 0xffu) {
        return std::nanf("");
    }
    uint32_t bits = static_cast<uint32_t>(byte) << 23;
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline int32_t ue8m0_exp_scale(float scale) {
    uint32_t bits = 0;
    std::memcpy(&bits, &scale, sizeof(bits));
    uint32_t exponent = (((bits - 1u) >> 23) + 1u) - 127u;
    return -static_cast<int32_t>(exponent);
}

inline float exp_to_f32(int32_t exponent) {
    uint32_t bits = static_cast<uint32_t>(exponent + 127) << 23;
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

inline uint8_t exp_to_ue8m0_byte(int32_t exponent) {
    return static_cast<uint8_t>(-exponent + 127);
}

inline float e2m1_to_f32(uint8_t nibble) {
    static const float kMags[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float m = kMags[nibble & 0x7u];
    return (nibble & 0x8u) ? -m : m;
}

inline int32_t check_tensor_basic(const hg_tensor_t* t, const char* role, int32_t expected_ndim) {
    if (t == nullptr) {
        return failf(HG_ERR_INVALID, "%s: tensor descriptor is null", role);
    }
    if (t->data == nullptr) {
        return failf(HG_ERR_INVALID, "%s: tensor data pointer is null", role);
    }
    if (t->ndim < 1 || t->ndim > 4) {
        return failf(HG_ERR_SHAPE, "%s: invalid ndim %d", role, t->ndim);
    }
    if (expected_ndim > 0 && t->ndim != expected_ndim) {
        return failf(HG_ERR_SHAPE, "%s: expected %d-D tensor, got %d-D", role, expected_ndim, t->ndim);
    }
    for (int32_t i = 0; i < t->ndim; ++i) {
        if (t->shape[i] <= 0 || t->stride[i] < 0) {
            return failf(HG_ERR_SHAPE, "%s: invalid shape/stride on axis %d", role, i);
        }
    }
    return HG_OK;
}

inline size_t dtype_size_bytes(int32_t dtype) {
    switch (dtype) {
        case HG_F32:
        case HG_I32:
        case HG_U32:
            return 4;
        case HG_BF16:
        case HG_FP16:
            return 2;
        case HG_I64:
        case HG_U64:
            return 8;
        default:
            return 1;
    }
}

/* Runtime & Weight Repack (hg_cpu_rt.cpp) */
int32_t cpu_query_caps(hg_caps_t* out);
int32_t cpu_backend_init(const hg_backend_config_t* cfg);
int32_t cpu_backend_shutdown(void);
const char* cpu_last_error(void);

int32_t cpu_rt_malloc(int32_t device_id, size_t bytes, void** out_ptr);
int32_t cpu_rt_free(int32_t device_id, void* ptr);
int32_t cpu_rt_malloc_host_pinned(size_t bytes, void** out_ptr);
int32_t cpu_rt_free_host_pinned(void* ptr);
int32_t cpu_rt_mem_info(int32_t device_id, size_t* out_free_bytes, size_t* out_total_bytes);

int32_t cpu_rt_stream_create(int32_t device_id, void** out_stream);
int32_t cpu_rt_stream_destroy(void* stream);
int32_t cpu_rt_stream_sync(void* stream);
int32_t cpu_rt_event_create(int32_t device_id, void** out_event);
int32_t cpu_rt_event_destroy(void* event);
int32_t cpu_rt_event_record(void* event, void* stream);
int32_t cpu_rt_event_elapsed_ms(void* start_event, void* end_event, float* out_ms);
int32_t cpu_rt_stream_wait_event(void* stream, void* event);
int32_t cpu_rt_memcpy_async(void* dst, const void* src, size_t bytes, int32_t kind, void* stream);
int32_t cpu_rt_probe_hbm_read_bw(int32_t device_id, size_t bytes, int32_t iters, double* out_gbs);
int32_t cpu_rt_probe_p2p_bw(int32_t src_device, int32_t dst_device, size_t bytes,
                            int32_t iters, hg_p2p_probe_result_t* out_result);
int32_t cpu_weight_repack_query(const hg_tensor_t* src_w, int32_t op_kind,
                                size_t* out_data_bytes, size_t* out_scale_bytes,
                                int32_t* out_layout_tag, int32_t* out_scale_layout_tag,
                                hg_tensor_t* out_dst_template);
int32_t cpu_weight_repack(const hg_tensor_t* src_w, hg_tensor_t* dst_w, int32_t op_kind, void* stream);

/* Group A (hg_cpu_ops_a.cpp) */
int32_t cpu_gemm_nt_workspace(const hg_tensor_t* a, const hg_tensor_t* b,
                              const hg_tensor_t* d, size_t* out_bytes);
int32_t cpu_gemm_nt(const hg_tensor_t* a, const hg_tensor_t* b, hg_tensor_t* d,
                    void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_moe_grouped_gemm_workspace(const hg_tensor_t* x, const hg_tensor_t* w_gate_up,
                                       const hg_tensor_t* w_down, const hg_tensor_t* expert_offsets,
                                       const hg_tensor_t* out, size_t* out_bytes);
int32_t cpu_moe_grouped_gemm(const hg_tensor_t* x, const hg_tensor_t* w_gate_up,
                             const hg_tensor_t* w_down, const hg_tensor_t* expert_offsets,
                             hg_tensor_t* out, float swiglu_limit,
                             void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_mla_prefill_workspace(const hg_mla_args_t* args, size_t* out_bytes);
int32_t cpu_mla_prefill(const hg_mla_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
int32_t cpu_mla_decode_workspace(const hg_mla_args_t* args, size_t* out_bytes);
int32_t cpu_mla_decode(const hg_mla_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_indexer_topk_workspace(const hg_indexer_args_t* args, size_t* out_bytes);
int32_t cpu_indexer_topk(const hg_indexer_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
int32_t cpu_candidate_chain_workspace(const hg_candidate_chain_args_t* args, size_t* out_bytes);
int32_t cpu_candidate_chain(const hg_candidate_chain_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_ep_create(const hg_ep_config_t* cfg, hg_ep_handle_t* out_handle);
int32_t cpu_ep_destroy(hg_ep_handle_t handle);
int32_t cpu_ep_selftest(hg_ep_handle_t handle, int32_t round);
int32_t cpu_ep_dispatch_workspace(hg_ep_handle_t handle, const hg_tensor_t* x,
                                  const hg_tensor_t* topk_idx, size_t* out_bytes);
int32_t cpu_ep_dispatch(hg_ep_handle_t handle, const hg_tensor_t* x, const hg_tensor_t* topk_idx,
                        hg_tensor_t* out_recv_x, hg_tensor_t* out_recv_topk_idx,
                        hg_tensor_t* out_expert_counts, hg_tensor_t* out_expert_offsets,
                        void* workspace, size_t workspace_bytes, void* stream);
int32_t cpu_ep_combine_workspace(hg_ep_handle_t handle, const hg_tensor_t* expert_out,
                                 const hg_tensor_t* topk_idx, size_t* out_bytes);
int32_t cpu_ep_combine(hg_ep_handle_t handle, const hg_tensor_t* expert_out,
                       const hg_tensor_t* topk_idx, const hg_tensor_t* topk_weights,
                       const hg_tensor_t* bias, hg_tensor_t* out_tokens,
                       void* workspace, size_t workspace_bytes, void* stream);

/* Group B (hg_cpu_ops_b.cpp) */
int32_t cpu_rmsnorm_quant_workspace(const hg_rmsnorm_quant_args_t* args, size_t* out_bytes);
int32_t cpu_rmsnorm_quant(const hg_rmsnorm_quant_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_kv_norm_rope_write_workspace(const hg_kv_norm_rope_args_t* args, size_t* out_bytes);
int32_t cpu_kv_norm_rope_write(const hg_kv_norm_rope_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_moe_router_gate_workspace(const hg_moe_gate_args_t* args, size_t* out_bytes);
int32_t cpu_moe_router_gate(const hg_moe_gate_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_mhc_pre_mix_workspace(const hg_mhc_pre_args_t* args, size_t* out_bytes);
int32_t cpu_mhc_pre_mix(const hg_mhc_pre_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
int32_t cpu_mhc_post_mix_workspace(const hg_mhc_post_args_t* args, size_t* out_bytes);
int32_t cpu_mhc_post_mix(const hg_mhc_post_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_sampling_top2_workspace(const hg_sampling_top2_args_t* args, size_t* out_bytes);
int32_t cpu_sampling_top2(const hg_sampling_top2_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
int32_t cpu_sampling_sample_workspace(const hg_sampling_sample_args_t* args, size_t* out_bytes);
int32_t cpu_sampling_sample(const hg_sampling_sample_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

/* Group C: Phase 2 Extensions (hg_cpu_ops_c.cpp) */
int32_t cpu_engram_gate_workspace(const hg_engram_gate_args_t* args, size_t* out_bytes);
int32_t cpu_engram_gate(const hg_engram_gate_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_draft_confidence_workspace(const hg_draft_confidence_args_t* args, size_t* out_bytes);
int32_t cpu_draft_confidence(const hg_draft_confidence_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_vision_rope_2d_workspace(const hg_vision_rope_2d_args_t* args, size_t* out_bytes);
int32_t cpu_vision_rope_2d(const hg_vision_rope_2d_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
int32_t cpu_vision_attn_varlen_workspace(const hg_vision_attn_args_t* args, size_t* out_bytes);
int32_t cpu_vision_attn_varlen(const hg_vision_attn_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

/* Group C Video Extensions (hg_cpu_ops_video.cpp) */
int32_t cpu_adaln_modulate_workspace(const hg_adaln_modulate_args_t* args, size_t* out_bytes);
int32_t cpu_adaln_modulate(const hg_adaln_modulate_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
int32_t cpu_adaln_gate_residual_workspace(const hg_adaln_gate_residual_args_t* args, size_t* out_bytes);
int32_t cpu_adaln_gate_residual(const hg_adaln_gate_residual_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_qknorm_rope_3d_workspace(const hg_qknorm_rope_3d_args_t* args, size_t* out_bytes);
int32_t cpu_qknorm_rope_3d(const hg_qknorm_rope_3d_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_dit_attn_varlen_workspace(const hg_dit_attn_varlen_args_t* args, size_t* out_bytes);
int32_t cpu_dit_attn_varlen(const hg_dit_attn_varlen_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_ulysses_pack_qkv_workspace(const hg_ulysses_pack_qkv_args_t* args, size_t* out_bytes);
int32_t cpu_ulysses_pack_qkv(const hg_ulysses_pack_qkv_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
int32_t cpu_ulysses_a2a_workspace(const hg_ulysses_a2a_args_t* args, size_t* out_bytes);
int32_t cpu_ulysses_a2a(const hg_ulysses_a2a_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
int32_t cpu_ulysses_merge_heads_workspace(const hg_ulysses_merge_heads_args_t* args, size_t* out_bytes);
int32_t cpu_ulysses_merge_heads(const hg_ulysses_merge_heads_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_swiglu_quant_workspace(const hg_swiglu_quant_args_t* args, size_t* out_bytes);
int32_t cpu_swiglu_quant(const hg_swiglu_quant_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

int32_t cpu_temporal_groupnorm_silu_workspace(const hg_temporal_groupnorm_silu_args_t* args, size_t* out_bytes);
int32_t cpu_temporal_groupnorm_silu(const hg_temporal_groupnorm_silu_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

}  // namespace hg_cpu
