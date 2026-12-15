#pragma once

#include "../../../spec/dsv41f/v1/hg_abi.h"

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace hg_b200 {

void set_error(const char* fmt, ...);
int32_t failf(int32_t code, const char* fmt, ...);
const char* last_error_str();

inline int64_t align_up_i64(int64_t v, int64_t a) {
    return ((v + a - 1) / a) * a;
}

inline int64_t ceil_div_i64(int64_t v, int64_t d) {
    return (v + d - 1) / d;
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

/* DeepGEMM JIT & cached device properties (hg_b200_ops.cpp). */
int32_t b200_init_jit(const hg_backend_config_t* cfg);
void b200_shutdown_jit();
int32_t b200_cached_num_sms();
size_t b200_cached_smem_per_sm();

/* Core CUDA kernels (hg_b200_kernels.cu). */
int32_t launch_hbm_read_bw_probe(int32_t device_id, size_t bytes, int32_t iters, double* out_gbs);

int32_t launch_pack_sf_to_tma_i32(const void* src_sf, int32_t scale_dtype,
                                  int64_t mn, int64_t kb, int64_t gran_mn,
                                  int64_t sf_stride0, int64_t sf_stride1,
                                  int32_t* dst_i32, int64_t ldm, void* stream);
int32_t launch_pack_sf_3d_to_tma_i32(const void* src_sf, int32_t scale_dtype,
                                     int64_t num_groups, int64_t n, int64_t kb, int64_t gran_n,
                                     int64_t sf_stride0, int64_t sf_stride1, int64_t sf_stride2,
                                     int32_t* dst_i32, int64_t ldm, void* stream);

int32_t launch_rmsnorm_quant_cuda(const hg_rmsnorm_quant_args_t* args, void* stream);

/* Group B CUDA kernels (hg_b200_kernels_b.cu). */
int32_t launch_kv_norm_rope_write_cuda(const hg_kv_norm_rope_args_t* args, void* stream);

int32_t launch_router_gemv_f32_cuda(const hg_tensor_t* x, const hg_tensor_t* weight,
                                    float* logits_f32, void* stream);
int32_t launch_router_softplus_topk_cuda(const float* logits_f32, const hg_moe_gate_args_t* args,
                                         void* stream);

int32_t launch_mhc_pre_mix_cuda(const hg_mhc_pre_args_t* args, void* stream);
int32_t launch_mhc_post_mix_cuda(const hg_mhc_post_args_t* args, void* stream);

size_t compute_sampling_top2_workspace(const hg_sampling_top2_args_t* args);
int32_t launch_sampling_top2_cuda(const hg_sampling_top2_args_t* args,
                                  void* workspace, size_t workspace_bytes, void* stream);
size_t compute_sampling_sample_workspace(const hg_sampling_sample_args_t* args);
int32_t launch_sampling_sample_cuda(const hg_sampling_sample_args_t* args,
                                    void* workspace, size_t workspace_bytes, void* stream);

/* Group C: Phase 2 Extension CUDA kernels (hg_b200_kernels_c.cu & hg_b200_kernels_video.cu). */
int32_t launch_engram_gate_cuda(const hg_engram_gate_args_t* args, void* stream);
int32_t launch_draft_confidence_cuda(const hg_draft_confidence_args_t* args, void* stream);
int32_t launch_vision_rope_2d_cuda(const hg_vision_rope_2d_args_t* args, void* stream);
int32_t launch_vision_attn_varlen_cuda(const hg_vision_attn_args_t* args, void* stream);

int32_t launch_adaln_modulate_cuda(const hg_adaln_modulate_args_t* args, void* stream);
int32_t launch_adaln_gate_residual_cuda(const hg_adaln_gate_residual_args_t* args, void* stream);
int32_t launch_qknorm_rope_3d_cuda(const hg_qknorm_rope_3d_args_t* args, void* stream);
int32_t launch_dit_attn_varlen_cuda(const hg_dit_attn_varlen_args_t* args, void* stream);
int32_t launch_ulysses_pack_qkv_cuda(const hg_ulysses_pack_qkv_args_t* args, void* stream);
int32_t launch_ulysses_merge_heads_cuda(const hg_ulysses_merge_heads_args_t* args, void* stream);
int32_t launch_swiglu_quant_cuda(const hg_swiglu_quant_args_t* args, void* stream);
int32_t launch_temporal_groupnorm_silu_cuda(const hg_temporal_groupnorm_silu_args_t* args, void* stream);

/* Group A helper CUDA kernels (hg_b200_kernels_a.cu). */
int32_t launch_moe_psum_scatter_cuda(const hg_tensor_t* x, const hg_tensor_t* expert_offsets,
                                     int64_t num_experts, int64_t mk_align,
                                     void* x_pad_bf16, int32_t* psum_layout, int32_t* orig_to_padded,
                                     void* stream);
int32_t launch_moe_psum_scatter_fp8_cuda(const hg_tensor_t* x, const hg_tensor_t* expert_offsets,
                                         int64_t num_experts, int64_t mk_align, int64_t m_cap,
                                         void* x_pad_fp8, int32_t* sfa_x_tma,
                                         int32_t* psum_layout, int32_t* orig_to_padded,
                                         void* stream);
int32_t launch_moe_swiglu_active_cuda(const void* gate_up_bf16, const int32_t* orig_to_padded,
                                      int64_t total_tokens, int64_t inter, bool interleaved,
                                      float swiglu_limit, void* act_bf16, void* stream);
int32_t launch_moe_swiglu_quant_fp8_active_cuda(const void* gate_up_bf16, const int32_t* orig_to_padded,
                                                int64_t total_tokens, int64_t m_cap, int64_t inter,
                                                bool interleaved, float swiglu_limit,
                                                void* act_fp8, int32_t* sfa_act_tma, void* stream);
int32_t launch_moe_unpad_active_cuda(const void* out_pad_bf16, const int32_t* orig_to_padded,
                                     int64_t total_tokens, int64_t hidden,
                                     hg_tensor_t* out, void* stream);

int32_t launch_mla_pre_q_norm_rope_cuda(const hg_mla_args_t* args, void* q_out_bf16,
                                        int32_t* padded_indices, int64_t padded_topk,
                                        void* stream);
int32_t launch_mla_post_conj_rope_cuda(const hg_mla_args_t* args, void* stream);

int32_t launch_indexer_scores_cuda(const hg_indexer_args_t* args,
                                   uint16_t* scores_bf16, int64_t score_stride, void* stream);
int32_t launch_indexer_relu_reduce_cuda(const hg_indexer_args_t* args,
                                        const float* dots_f32,
                                        uint16_t* scores_bf16, int64_t score_stride, void* stream);
int32_t launch_candidate_chain_cuda(const hg_candidate_chain_args_t* args, void* stream);

/* OP-A3 FlashMLA wrapper (hg_b200_mla.cu). */
int32_t b200_mla_workspace_impl(const hg_mla_args_t* args, size_t* out_bytes);
int32_t b200_mla_run_impl(const hg_mla_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

/* OP-A4 DeepSelect wrapper (hg_b200_indexer.cu). */
int32_t b200_deepselect_topk_cuda(const hg_indexer_args_t* args,
                                  uint16_t* scores_buf, int64_t score_stride, bool direct_scores,
                                  int32_t* out_idx_buf, int64_t out_idx_stride, void* stream);
int32_t b200_candidate_chain_workspace_impl(const hg_candidate_chain_args_t* args, size_t* out_bytes);
int32_t b200_candidate_chain_run_impl(const hg_candidate_chain_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

/* OP-A5 NVLink P2P EP8 (hg_b200_ep.cu). */
int32_t b200_ep_create(const hg_ep_config_t* cfg, hg_ep_handle_t* out_handle);
int32_t b200_ep_destroy(hg_ep_handle_t handle);
int32_t b200_ep_selftest(hg_ep_handle_t handle, int32_t round);
int32_t b200_ep_dispatch_workspace(hg_ep_handle_t handle, const hg_tensor_t* x,
                                   const hg_tensor_t* topk_idx, size_t* out_bytes);
int32_t b200_ep_dispatch(hg_ep_handle_t handle, const hg_tensor_t* x, const hg_tensor_t* topk_idx,
                         hg_tensor_t* out_recv_x, hg_tensor_t* out_recv_topk_idx,
                         hg_tensor_t* out_expert_counts, hg_tensor_t* out_expert_offsets,
                         void* workspace, size_t workspace_bytes, void* stream);
int32_t b200_ep_combine_workspace(hg_ep_handle_t handle, const hg_tensor_t* expert_out,
                                  const hg_tensor_t* topk_idx, size_t* out_bytes);
int32_t b200_ep_combine(hg_ep_handle_t handle, const hg_tensor_t* expert_out,
                        const hg_tensor_t* topk_idx, const hg_tensor_t* topk_weights,
                        const hg_tensor_t* bias, hg_tensor_t* out_tokens,
                        void* workspace, size_t workspace_bytes, void* stream);
int32_t b200_ulysses_a2a_workspace(const hg_ulysses_a2a_args_t* args, size_t* out_bytes);
int32_t b200_ulysses_a2a(const hg_ulysses_a2a_args_t* args,
                         void* workspace, size_t workspace_bytes, void* stream);

/* Runtime vtable functions implemented in hg_b200_rt.cu. */
int32_t b200_query_caps(hg_caps_t* out);
int32_t b200_backend_init(const hg_backend_config_t* cfg);
int32_t b200_backend_shutdown(void);
const char* b200_last_error(void);

int32_t b200_rt_malloc(int32_t device_id, size_t bytes, void** out_ptr);
int32_t b200_rt_free(int32_t device_id, void* ptr);
int32_t b200_rt_malloc_host_pinned(size_t bytes, void** out_ptr);
int32_t b200_rt_free_host_pinned(void* ptr);
int32_t b200_rt_mem_info(int32_t device_id, size_t* out_free_bytes, size_t* out_total_bytes);

int32_t b200_rt_stream_create(int32_t device_id, void** out_stream);
int32_t b200_rt_stream_destroy(void* stream);
int32_t b200_rt_stream_sync(void* stream);
int32_t b200_rt_event_create(int32_t device_id, void** out_event);
int32_t b200_rt_event_destroy(void* event);
int32_t b200_rt_event_record(void* event, void* stream);
int32_t b200_rt_event_elapsed_ms(void* start_event, void* end_event, float* out_ms);
int32_t b200_rt_stream_wait_event(void* stream, void* event);
int32_t b200_rt_memcpy_async(void* dst, const void* src, size_t bytes, int32_t kind, void* stream);

int32_t b200_rt_graph_capture_begin(void* stream);
int32_t b200_rt_graph_capture_end(void* stream, void** out_graph);
int32_t b200_rt_graph_instantiate(void* graph, void** out_graph_exec);
int32_t b200_rt_graph_launch(void* graph_exec, void* stream);
int32_t b200_rt_graph_destroy(void* graph, void* graph_exec);
int32_t b200_rt_graph_node_count(void* graph, size_t* out_nodes);

int32_t b200_rt_probe_hbm_read_bw(int32_t device_id, size_t bytes, int32_t iters, double* out_gbs);
int32_t b200_rt_probe_p2p_bw(int32_t src_device, int32_t dst_device, size_t bytes,
                             int32_t iters, hg_p2p_probe_result_t* out_result);

}  // namespace hg_b200
