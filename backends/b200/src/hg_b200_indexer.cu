#include "hg_b200_common.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "cuda_kernels/config.h"
#include "cuda_kernels/v3/topk_select.h"
#include "structs.h"

#include <algorithm>
#include <cstdint>

namespace hg_b200 {

namespace {

using DeepSelectBf16Config = TopkSelectConfig<
    nv_bfloat16, int32_t,
    false, /* sorted_value */
    true,  /* sorted_index */
    false, /* return_value */
    512,   /* max_topk */
    256,   /* num_threads */
    2,     /* target_occupancy */
    4096,  /* elements_per_round */
    4096,  /* reconstruct_threshold */
    4,     /* tma_buffer_depth */
    512,   /* elements_per_segment */
    1      /* cluster_size */
>;

__global__ void copy_scores_strided_kernel(
    const uint16_t* __restrict__ src,
    int64_t src_stride,
    uint16_t* __restrict__ dst,
    int64_t dst_stride0,
    int64_t dst_stride1,
    int64_t rows,
    int64_t cols) {
    const int64_t r = blockIdx.y;
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;
    dst[r * dst_stride0 + c * dst_stride1] = src[r * src_stride + c];
}

__global__ void copy_topk_and_mask_kernel(
    const int32_t* __restrict__ src_idx,
    int64_t src_stride,
    const int32_t* __restrict__ starts,
    int64_t st_s0,
    const int32_t* __restrict__ ends,
    int64_t en_s0,
    int32_t* __restrict__ dst_idx,
    int64_t dst_s0,
    int64_t dst_s1,
    int64_t rows,
    int32_t topk,
    int32_t skv) {
    const int64_t r = blockIdx.x;
    if (r >= rows || threadIdx.x != 0) return;
    const int32_t st = max(0, starts[r * st_s0]);
    const int32_t en = min(skv, ends[r * en_s0]);
    const int32_t* srow = src_idx + r * src_stride;
    int32_t* drow = dst_idx + r * dst_s0;

    int32_t w = 0;
    for (int32_t i = 0; i < topk; ++i) {
        int32_t idx = srow[i];
        if (idx >= st && idx < en) {
            drow[w * dst_s1] = idx;
            ++w;
        }
    }
    for (int32_t i = w; i < topk; ++i) {
        drow[i * dst_s1] = -1;
    }
}

int32_t validate_indexer_args(const hg_indexer_args_t* args) {
    if (!args || !args->q || !args->k || !args->weights ||
        !args->cu_seq_len_k_start || !args->cu_seq_len_k_end || !args->topk_indices) {
        return failf(HG_ERR_INVALID, "indexer_topk: null required argument");
    }
    if (args->q->ndim != 3 || args->k->ndim != 2 || args->weights->ndim != 2 ||
        args->topk_indices->ndim != 2) {
        return failf(HG_ERR_SHAPE, "indexer_topk: unexpected tensor rank");
    }
    if (args->q->dtype != HG_BF16 || args->k->dtype != HG_BF16 || args->weights->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "indexer_topk: only BF16 q/k/weights supported on b200");
    }
    if (args->topk_indices->dtype != HG_I32) {
        return failf(HG_ERR_UNSUPPORTED, "indexer_topk: topk_indices must be I32");
    }
    if (args->top_k <= 0 || args->top_k > 512) {
        return failf(HG_ERR_UNSUPPORTED, "indexer_topk: top_k=%d must be in [1, 512]", args->top_k);
    }
    return HG_OK;
}

bool scores_can_use_direct(const hg_indexer_args_t* args) {
    if (!args->scores || args->scores->dtype != HG_BF16 || args->scores->ndim != 2) {
        return false;
    }
    if (args->scores->stride[1] != 1) {
        return false;
    }
    if ((args->scores->stride[0] % 512) != 0) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(args->scores->data) % 16) != 0) {
        return false;
    }
    return true;
}

bool out_idx_can_use_direct(const hg_indexer_args_t* args) {
    if (args->topk_indices->stride[1] != 1) {
        return false;
    }
    if ((args->topk_indices->stride[0] % 8) != 0) {
        return false;
    }
    return true;
}

}  // namespace

int32_t b200_indexer_topk_workspace_impl(const hg_indexer_args_t* args, size_t* out_bytes) {
    if (!out_bytes) {
        return failf(HG_ERR_INVALID, "indexer_topk_workspace: out_bytes is null");
    }
    int32_t rc = validate_indexer_args(args);
    if (rc != HG_OK) return rc;

    const int64_t sq = args->q->shape[0];
    const int64_t skv = args->k->shape[0];
    size_t total = 0;

    if (!scores_can_use_direct(args)) {
        const int64_t score_stride = align_up_i64(skv, 512);
        total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 1024));
        total += static_cast<size_t>(sq) * static_cast<size_t>(score_stride) * sizeof(uint16_t);
    }
    if (!out_idx_can_use_direct(args)) {
        const int64_t idx_stride = align_up_i64(args->top_k, 8);
        total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
        total += static_cast<size_t>(sq) * static_cast<size_t>(idx_stride) * sizeof(int32_t);
    }
    *out_bytes = total;
    return HG_OK;
}

int32_t b200_indexer_topk_run_impl(const hg_indexer_args_t* args,
                                   void* workspace, size_t workspace_bytes, void* stream) {
    int32_t rc = validate_indexer_args(args);
    if (rc != HG_OK) return rc;

    size_t needed = 0;
    rc = b200_indexer_topk_workspace_impl(args, &needed);
    if (rc != HG_OK) return rc;
    if (needed > 0 && (!workspace || workspace_bytes < needed)) {
        return failf(HG_ERR_INVALID, "indexer_topk: workspace too small (%zu < %zu)",
                     workspace_bytes, needed);
    }

    const int64_t sq = args->q->shape[0];
    const int64_t skv = args->k->shape[0];
    const bool direct_scores = scores_can_use_direct(args);
    const bool direct_out_idx = out_idx_can_use_direct(args);
    auto* cs = static_cast<cudaStream_t>(stream);

    auto* base = static_cast<uint8_t*>(workspace);
    size_t off = 0;

    uint16_t* scores_buf = nullptr;
    int64_t score_stride = 0;
    if (direct_scores) {
        scores_buf = static_cast<uint16_t*>(args->scores->data);
        score_stride = args->scores->stride[0];
    } else {
        score_stride = align_up_i64(skv, 512);
        off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 1024));
        scores_buf = reinterpret_cast<uint16_t*>(base + off);
        off += static_cast<size_t>(sq) * static_cast<size_t>(score_stride) * sizeof(uint16_t);
    }

    int32_t* out_idx_buf = nullptr;
    int64_t out_idx_stride = 0;
    if (direct_out_idx) {
        out_idx_buf = static_cast<int32_t*>(args->topk_indices->data);
        out_idx_stride = args->topk_indices->stride[0];
    } else {
        out_idx_stride = align_up_i64(args->top_k, 8);
        off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
        out_idx_buf = reinterpret_cast<int32_t*>(base + off);
        off += static_cast<size_t>(sq) * static_cast<size_t>(out_idx_stride) * sizeof(int32_t);
    }

    /* 1. Compute BF16 indexer scores with -inf outside [start, end). */
    rc = launch_indexer_scores_cuda(args, scores_buf, score_stride, stream);
    if (rc != HG_OK) return rc;

    if (!direct_scores && args->scores != nullptr) {
        dim3 grid(static_cast<unsigned int>(ceil_div_i64(skv, 256)),
                  static_cast<unsigned int>(sq));
        copy_scores_strided_kernel<<<grid, 256, 0, cs>>>(
            scores_buf, score_stride,
            static_cast<uint16_t*>(args->scores->data),
            args->scores->stride[0], args->scores->stride[1], sq, skv);
    }

    /* 2. Run vendor DeepSelect SM100 BF16 Top-K kernel directly via POD TopkSelectArgs. */
    TopkSelectArgs ds_args{};
    ds_args.batch_size = static_cast<uint32_t>(sq);
    ds_args.vocab_size = static_cast<uint32_t>(skv);
    ds_args.topk = static_cast<uint32_t>(args->top_k);
    ds_args.input = scores_buf;
    ds_args.output_value = nullptr;
    ds_args.output_index = out_idx_buf;
    ds_args.begin_ptr = nullptr;
    ds_args.end_ptr = (args->cu_seq_len_k_end->stride[0] == 1)
                          ? const_cast<int32_t*>(static_cast<const int32_t*>(args->cu_seq_len_k_end->data))
                          : nullptr;
    ds_args.output_idx_offset = nullptr;
    ds_args.stride_input_batch = static_cast<uint64_t>(score_stride);
    ds_args.stride_output_value_batch = 0;
    ds_args.stride_output_index_batch = static_cast<uint64_t>(out_idx_stride);
    ds_args.sorted_value = false;
    ds_args.sorted_index = true;
    ds_args.return_value = false;
    ds_args.idx_oob_fill_value = -1;
    ds_args.value_oob_fill_value = 0.0f;
    ds_args.abort_when_nan_found = false;
    ds_args.shared_memory_size_per_sm = static_cast<uint64_t>(b200_cached_smem_per_sm());
    ds_args.stream = cs;

    topk_select_bf16_normal::run_topk_select_kernel<DeepSelectBf16Config>(ds_args);

    /* 3. Mask any out-of-window indices (when start > 0 or end - start < top_k) and copy if needed. */
    copy_topk_and_mask_kernel<<<static_cast<unsigned int>(sq), 1, 0, cs>>>(
        out_idx_buf, out_idx_stride,
        static_cast<const int32_t*>(args->cu_seq_len_k_start->data),
        args->cu_seq_len_k_start->stride[0],
        static_cast<const int32_t*>(args->cu_seq_len_k_end->data),
        args->cu_seq_len_k_end->stride[0],
        static_cast<int32_t*>(args->topk_indices->data),
        args->topk_indices->stride[0], args->topk_indices->stride[1],
        sq, args->top_k, static_cast<int32_t>(skv));

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "indexer_topk: CUDA launch failed: %s", cudaGetErrorString(err));
    }
    return HG_OK;
}

int32_t b200_candidate_chain_workspace_impl(const hg_candidate_chain_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) {
        return failf(HG_ERR_INVALID, "candidate_chain_workspace: null pointer");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t b200_candidate_chain_run_impl(const hg_candidate_chain_args_t* args,
                                      void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    return launch_candidate_chain_cuda(args, stream);
}

}  // namespace hg_b200
