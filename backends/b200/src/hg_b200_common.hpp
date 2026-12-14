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

/* DeepGEMM JIT initialization implemented in hg_b200_ops.cpp. */
int32_t b200_init_jit(const hg_backend_config_t* cfg);
void b200_shutdown_jit();

/* CUDA kernel launchers implemented in hg_b200_kernels.cu. */
int32_t launch_hbm_read_bw_probe(int32_t device_id, size_t bytes, int32_t iters, double* out_gbs);

int32_t launch_pack_sf_to_tma_i32(const void* src_sf, int32_t scale_dtype,
                                  int64_t mn, int64_t kb, int64_t gran_mn,
                                  int64_t sf_stride0, int64_t sf_stride1,
                                  int32_t* dst_i32, int64_t ldm, void* stream);

int32_t launch_rmsnorm_quant_cuda(const hg_rmsnorm_quant_args_t* args, void* stream);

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
