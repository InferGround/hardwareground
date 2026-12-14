#include "hg_b200_common.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "cuda_kernels/config.h"
#include "cuda_kernels/v3/topk_select.h"
#include "structs.h"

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

}  // namespace

int32_t b200_deepselect_topk_cuda(const hg_indexer_args_t* args,
                                  uint16_t* scores_buf, int64_t score_stride, bool direct_scores,
                                  int32_t* out_idx_buf, int64_t out_idx_stride, void* stream) {
    const int64_t sq = args->q->shape[0];
    const int64_t skv = args->k->shape[0];
    auto* cs = static_cast<cudaStream_t>(stream);

    if (!direct_scores && args->scores != nullptr) {
        dim3 grid(static_cast<unsigned int>(ceil_div_i64(skv, 256)),
                  static_cast<unsigned int>(sq));
        copy_scores_strided_kernel<<<grid, 256, 0, cs>>>(
            scores_buf, score_stride,
            static_cast<uint16_t*>(args->scores->data),
            args->scores->stride[0], args->scores->stride[1], sq, skv);
    }

    /* Run vendor DeepSelect SM100 BF16 Top-K kernel directly via POD TopkSelectArgs. */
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
