#include "hg_b200_common.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "cuda_kernels/sm100/prefill/sparse/fwd/head64/phase1.h"
#include "params.h"

#include <algorithm>
#include <cstdint>

namespace hg_b200 {

namespace {

int32_t validate_mla_args(const hg_mla_args_t* args) {
    if (!args || !args->q || !args->kv || !args->indices || !args->token_positions ||
        !args->cos_sin_cache || !args->out) {
        return failf(HG_ERR_INVALID, "mla: null required argument");
    }
    if (args->q->ndim != 3 || args->out->ndim != 3) {
        return failf(HG_ERR_SHAPE, "mla: q and out must be 3-D [total_q, H_q, 512]");
    }
    if (args->q->dtype != HG_BF16 || args->kv->dtype != HG_BF16 || args->out->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "mla: b200 FlashMLA path requires BF16 q/kv/out");
    }
    if (args->q->shape[0] != args->out->shape[0] ||
        args->q->shape[1] != args->out->shape[1] ||
        args->q->shape[2] != args->out->shape[2]) {
        return failf(HG_ERR_SHAPE, "mla: q and out shapes must match");
    }
    const int64_t h_q = args->q->shape[1];
    const int64_t head_dim = args->q->shape[2];
    if (h_q < 1 || h_q > 64 || head_dim != 512) {
        return failf(HG_ERR_UNSUPPORTED, "mla: head64 FlashMLA requires 1 <= H_q <= 64 and D=512 (got H_q=%lld, D=%lld)",
                     static_cast<long long>(h_q), static_cast<long long>(head_dim));
    }
    if (args->indices->dtype != HG_I32 || (args->indices->ndim != 2 && args->indices->ndim != 3)) {
        return failf(HG_ERR_SHAPE, "mla: indices must be 2-D or 3-D I32");
    }
    return HG_OK;
}

bool mla_needs_padded_indices(const hg_mla_args_t* args, int64_t* out_padded_topk) {
    const int64_t topk = args->indices->shape[args->indices->ndim - 1];
    const int64_t padded = std::max<int64_t>(128, align_up_i64(topk, 64));
    *out_padded_topk = padded;
    const bool contig = (args->indices->stride[args->indices->ndim - 1] == 1);
    const bool aligned_ptr = (reinterpret_cast<uintptr_t>(args->indices->data) % 16) == 0;
    const bool aligned_stride = (args->indices->stride[0] % 4) == 0;
    return (padded != topk) || !contig || !aligned_ptr || !aligned_stride;
}

}  // namespace

int32_t b200_mla_workspace_impl(const hg_mla_args_t* args, size_t* out_bytes) {
    if (!out_bytes) {
        return failf(HG_ERR_INVALID, "mla_workspace: out_bytes is null");
    }
    int32_t rc = validate_mla_args(args);
    if (rc != HG_OK) return rc;

    const int64_t total_q = args->q->shape[0];
    const int64_t h_q = args->q->shape[1];
    const int64_t head_dim = args->q->shape[2];

    size_t total = 0;
    /* q_work: [total_q, h_q, 512] BF16 */
    total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
    total += static_cast<size_t>(total_q) * static_cast<size_t>(h_q) *
             static_cast<size_t>(head_dim) * sizeof(uint16_t);
    /* max_logits: [total_q, h_q] F32 */
    total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
    total += static_cast<size_t>(total_q) * static_cast<size_t>(h_q) * sizeof(float);
    /* lse scratch if args->softmax_lse is null or non-contiguous */
    total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
    total += static_cast<size_t>(total_q) * static_cast<size_t>(h_q) * sizeof(float);
    /* padded indices if needed */
    int64_t padded_topk = 0;
    if (mla_needs_padded_indices(args, &padded_topk)) {
        total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
        total += static_cast<size_t>(total_q) * static_cast<size_t>(padded_topk) * sizeof(int32_t);
    }

    *out_bytes = total;
    return HG_OK;
}

int32_t b200_mla_run_impl(const hg_mla_args_t* args,
                          void* workspace, size_t workspace_bytes, void* stream) {
    int32_t rc = validate_mla_args(args);
    if (rc != HG_OK) return rc;

    size_t needed = 0;
    rc = b200_mla_workspace_impl(args, &needed);
    if (rc != HG_OK) return rc;
    if (!workspace || workspace_bytes < needed) {
        return failf(HG_ERR_INVALID, "mla: workspace too small (%zu < %zu)", workspace_bytes, needed);
    }

    const int64_t total_q = args->q->shape[0];
    const int64_t h_q = args->q->shape[1];
    const int64_t head_dim = args->q->shape[2];
    const int64_t s_kv = args->kv->shape[0];
    int64_t padded_topk = 0;
    const bool need_pad = mla_needs_padded_indices(args, &padded_topk);

    auto* base = static_cast<uint8_t*>(workspace);
    size_t off = 0;

    off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
    auto* q_work = reinterpret_cast<bf16*>(base + off);
    off += static_cast<size_t>(total_q) * static_cast<size_t>(h_q) *
           static_cast<size_t>(head_dim) * sizeof(uint16_t);

    off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
    auto* max_logits_buf = reinterpret_cast<float*>(base + off);
    off += static_cast<size_t>(total_q) * static_cast<size_t>(h_q) * sizeof(float);

    off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
    auto* lse_scratch = reinterpret_cast<float*>(base + off);
    off += static_cast<size_t>(total_q) * static_cast<size_t>(h_q) * sizeof(float);

    int32_t* padded_idx_buf = nullptr;
    if (need_pad) {
        off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
        padded_idx_buf = reinterpret_cast<int32_t*>(base + off);
    }

    /* 1. Pre-Q-RMSNorm + interleaved YaRN RoPE (+ index padding if needed). */
    rc = launch_mla_pre_q_norm_rope_cuda(args, q_work, padded_idx_buf, padded_topk, stream);
    if (rc != HG_OK) return rc;

    /* 2. Run vendor FlashMLA SM100 head64 sparse attention forward kernel via POD params. */
    float* lse_ptr = lse_scratch;
    if (args->softmax_lse != nullptr &&
        args->softmax_lse->dtype == HG_F32 &&
        args->softmax_lse->stride[1] == 1 &&
        args->softmax_lse->stride[0] == h_q) {
        lse_ptr = static_cast<float*>(args->softmax_lse->data);
    }

    const int64_t kv_s0 = args->kv->stride[0];
    const int64_t kv_s1 = (args->kv->ndim == 3) ? args->kv->stride[1] : head_dim;

    SparseAttnFwdParams params{};
    params.s_q = static_cast<int>(total_q);
    params.s_kv = static_cast<int>(s_kv);
    params.h_q = static_cast<int>(h_q);
    params.h_kv = 1;
    params.d_qk = static_cast<int>(head_dim);
    params.d_v = static_cast<int>(head_dim);
    params.topk = static_cast<int>(padded_topk);
    params.sm_scale = args->sm_scale;
    params.sm_scale_div_log2 = args->sm_scale * 1.4426950408889634f;
    params.q = q_work;
    params.kv = static_cast<bf16*>(args->kv->data);
    params.indices = need_pad ? padded_idx_buf
                              : const_cast<int32_t*>(static_cast<const int32_t*>(args->indices->data));
    params.attn_sink = args->attn_sink
                           ? const_cast<float*>(static_cast<const float*>(args->attn_sink->data))
                           : nullptr;
    params.topk_length = args->topk_length
                             ? const_cast<int32_t*>(static_cast<const int32_t*>(args->topk_length->data))
                             : nullptr;
    params.stride_q_s_q = static_cast<int>(h_q * head_dim);
    params.stride_q_h_q = static_cast<int>(head_dim);
    params.stride_kv_s_kv = static_cast<int>(kv_s0);
    params.stride_kv_h_kv = static_cast<int>(kv_s1);
    params.stride_indices_s_q = need_pad ? static_cast<int>(padded_topk)
                                         : static_cast<int>(args->indices->stride[0]);
    params.stride_indices_h_kv = static_cast<int>(padded_topk);
    params.out = static_cast<bf16*>(args->out->data);
    params.max_logits = max_logits_buf;
    params.lse = lse_ptr;
    params.mode = (args->is_decode != 0) ? SparseAttnFwdMode::Decode : SparseAttnFwdMode::Prefill;
    params.num_sm = b200_cached_num_sms();
    params.stream = static_cast<cudaStream_t>(stream);

    sm100::prefill::sparse_fwd::head64::run_sparse_fwd_phase1_kernel(params);

    /* 3. Post conjugate RoPE (-sin) in-place on output trailing rope_dim elements. */
    rc = launch_mla_post_conj_rope_cuda(args, stream);
    if (rc != HG_OK) return rc;

    return HG_OK;
}

}  // namespace hg_b200
