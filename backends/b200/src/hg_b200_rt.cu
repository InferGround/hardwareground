#include "hg_b200_common.hpp"

#include <cstring>
#include <cuda_runtime.h>

namespace hg_b200 {

static thread_local char g_err_buf[512] = "";

void set_error(const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(g_err_buf, sizeof(g_err_buf), fmt, args);
    va_end(args);
}

int32_t failf(int32_t code, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(g_err_buf, sizeof(g_err_buf), fmt, args);
    va_end(args);
    return code;
}

const char* last_error_str() {
    return g_err_buf;
}

#define HG_CUDA_RT_CHECK(call)                                                   \
    do {                                                                         \
        cudaError_t err_ = (call);                                               \
        if (err_ != cudaSuccess) {                                               \
            return failf(HG_ERR_BACKEND, "CUDA error (%s): %s",                  \
                         #call, cudaGetErrorString(err_));                       \
        }                                                                        \
    } while (0)

int32_t b200_query_caps(hg_caps_t* out) {
    if (!out) {
        return failf(HG_ERR_INVALID, "query_caps: out_caps is null");
    }
    std::memset(out, 0, sizeof(*out));
    out->abi_version = HG_ABI_VERSION;
    std::snprintf(out->backend_name, sizeof(out->backend_name), "b200-pure-source");
    std::snprintf(out->arch_name, sizeof(out->arch_name), "sm_100a");

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        cudaGetLastError();
        count = 0;
    }
    out->num_devices = count;
    if (count > 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
            std::strncpy(out->device_name, prop.name, sizeof(out->device_name) - 1);
            out->device_name[sizeof(out->device_name) - 1] = '\0';
        } else {
            cudaGetLastError();
            std::snprintf(out->device_name, sizeof(out->device_name), "NVIDIA B200");
        }
    } else {
        std::snprintf(out->device_name, sizeof(out->device_name), "NVIDIA B200 (no GPU visible)");
    }

    int can_p2p = 0;
    if (count > 1) {
        if (cudaDeviceCanAccessPeer(&can_p2p, 0, 1) != cudaSuccess) {
            cudaGetLastError();
            can_p2p = 0;
        }
    }

    out->supported_quants = HG_QUANT_BF16 | HG_QUANT_FP8_UE8M0_32X32 | HG_QUANT_MXFP4_FP8;
    out->preferred_quant = HG_QUANT_FP8_UE8M0_32X32;
    out->supports_graph = 1;
    out->supports_p2p = (can_p2p != 0 || count == 1) ? 1 : 0;
    out->supports_deterministic = 1;
    out->is_reference_cpu = 0;
    out->spec_hbm_bw_gbs = 8000.0;
    out->spec_fp8_tflops = 4500.0;
    out->spec_fp4_tflops = 9000.0;
    out->spec_bf16_tflops = 2250.0;
    return HG_OK;
}

int32_t b200_backend_init(const hg_backend_config_t* cfg) {
    g_err_buf[0] = '\0';
    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    if (err != cudaSuccess || dev_count <= 0) {
        cudaGetLastError();
        return failf(HG_ERR_BACKEND, "backend_init: no CUDA B200 device visible");
    }
    const int dev = (cfg && cfg->device_id >= 0 && cfg->device_id < dev_count) ? cfg->device_id : 0;
    HG_CUDA_RT_CHECK(cudaSetDevice(dev));
    HG_CUDA_RT_CHECK(cudaFree(nullptr));
    return b200_init_jit(cfg);
}

int32_t b200_backend_shutdown(void) {
    b200_shutdown_jit();
    return HG_OK;
}

const char* b200_last_error(void) {
    return last_error_str();
}

int32_t b200_rt_malloc(int32_t device_id, size_t bytes, void** out_ptr) {
    if (!out_ptr) return failf(HG_ERR_INVALID, "rt_malloc: out_ptr is null");
    HG_CUDA_RT_CHECK(cudaSetDevice(device_id));
    HG_CUDA_RT_CHECK(cudaMalloc(out_ptr, bytes > 0 ? bytes : 16));
    return HG_OK;
}

int32_t b200_rt_free(int32_t device_id, void* ptr) {
    if (!ptr) return HG_OK;
    cudaSetDevice(device_id);
    HG_CUDA_RT_CHECK(cudaFree(ptr));
    return HG_OK;
}

int32_t b200_rt_malloc_host_pinned(size_t bytes, void** out_ptr) {
    if (!out_ptr) return failf(HG_ERR_INVALID, "rt_malloc_host_pinned: out_ptr is null");
    HG_CUDA_RT_CHECK(cudaMallocHost(out_ptr, bytes > 0 ? bytes : 16));
    return HG_OK;
}

int32_t b200_rt_free_host_pinned(void* ptr) {
    if (!ptr) return HG_OK;
    HG_CUDA_RT_CHECK(cudaFreeHost(ptr));
    return HG_OK;
}

int32_t b200_rt_mem_info(int32_t device_id, size_t* out_free_bytes, size_t* out_total_bytes) {
    if (!out_free_bytes || !out_total_bytes) {
        return failf(HG_ERR_INVALID, "rt_mem_info: null output pointer");
    }
    HG_CUDA_RT_CHECK(cudaSetDevice(device_id));
    HG_CUDA_RT_CHECK(cudaMemGetInfo(out_free_bytes, out_total_bytes));
    return HG_OK;
}

int32_t b200_rt_stream_create(int32_t device_id, void** out_stream) {
    if (!out_stream) return failf(HG_ERR_INVALID, "rt_stream_create: out_stream is null");
    HG_CUDA_RT_CHECK(cudaSetDevice(device_id));
    cudaStream_t s = nullptr;
    HG_CUDA_RT_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    *out_stream = static_cast<void*>(s);
    return HG_OK;
}

int32_t b200_rt_stream_destroy(void* stream) {
    if (!stream) return HG_OK;
    HG_CUDA_RT_CHECK(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
    return HG_OK;
}

int32_t b200_rt_stream_sync(void* stream) {
    HG_CUDA_RT_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    return HG_OK;
}

int32_t b200_rt_event_create(int32_t device_id, void** out_event) {
    if (!out_event) return failf(HG_ERR_INVALID, "rt_event_create: out_event is null");
    HG_CUDA_RT_CHECK(cudaSetDevice(device_id));
    cudaEvent_t e = nullptr;
    HG_CUDA_RT_CHECK(cudaEventCreate(&e));
    *out_event = static_cast<void*>(e);
    return HG_OK;
}

int32_t b200_rt_event_destroy(void* event) {
    if (!event) return HG_OK;
    HG_CUDA_RT_CHECK(cudaEventDestroy(static_cast<cudaEvent_t>(event)));
    return HG_OK;
}

int32_t b200_rt_event_record(void* event, void* stream) {
    if (!event) return failf(HG_ERR_INVALID, "rt_event_record: event is null");
    HG_CUDA_RT_CHECK(cudaEventRecord(static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(stream)));
    return HG_OK;
}

int32_t b200_rt_event_elapsed_ms(void* start_event, void* end_event, float* out_ms) {
    if (!start_event || !end_event || !out_ms) {
        return failf(HG_ERR_INVALID, "rt_event_elapsed_ms: null argument");
    }
    HG_CUDA_RT_CHECK(cudaEventElapsedTime(
        out_ms, static_cast<cudaEvent_t>(start_event), static_cast<cudaEvent_t>(end_event)));
    return HG_OK;
}

int32_t b200_rt_stream_wait_event(void* stream, void* event) {
    if (!event) return failf(HG_ERR_INVALID, "rt_stream_wait_event: event is null");
    HG_CUDA_RT_CHECK(cudaStreamWaitEvent(
        static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(event), 0));
    return HG_OK;
}

int32_t b200_rt_memcpy_async(void* dst, const void* src, size_t bytes, int32_t kind, void* stream) {
    if (!dst || !src) return failf(HG_ERR_INVALID, "rt_memcpy_async: null pointer");
    cudaMemcpyKind ck = cudaMemcpyDefault;
    if (kind == HG_MEMCPY_H2D) ck = cudaMemcpyHostToDevice;
    else if (kind == HG_MEMCPY_D2H) ck = cudaMemcpyDeviceToHost;
    else if (kind == HG_MEMCPY_D2D) ck = cudaMemcpyDeviceToDevice;
    HG_CUDA_RT_CHECK(cudaMemcpyAsync(dst, src, bytes, ck, static_cast<cudaStream_t>(stream)));
    return HG_OK;
}

int32_t b200_rt_graph_capture_begin(void* stream) {
    HG_CUDA_RT_CHECK(cudaStreamBeginCapture(
        static_cast<cudaStream_t>(stream), cudaStreamCaptureModeThreadLocal));
    return HG_OK;
}

int32_t b200_rt_graph_capture_end(void* stream, void** out_graph) {
    if (!out_graph) return failf(HG_ERR_INVALID, "rt_graph_capture_end: out_graph is null");
    cudaGraph_t g = nullptr;
    HG_CUDA_RT_CHECK(cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &g));
    *out_graph = static_cast<void*>(g);
    return HG_OK;
}

int32_t b200_rt_graph_instantiate(void* graph, void** out_graph_exec) {
    if (!graph || !out_graph_exec) {
        return failf(HG_ERR_INVALID, "rt_graph_instantiate: null argument");
    }
    cudaGraphExec_t exec = nullptr;
    HG_CUDA_RT_CHECK(cudaGraphInstantiate(&exec, static_cast<cudaGraph_t>(graph), 0));
    *out_graph_exec = static_cast<void*>(exec);
    return HG_OK;
}

int32_t b200_rt_graph_launch(void* graph_exec, void* stream) {
    if (!graph_exec) return failf(HG_ERR_INVALID, "rt_graph_launch: graph_exec is null");
    HG_CUDA_RT_CHECK(cudaGraphLaunch(
        static_cast<cudaGraphExec_t>(graph_exec), static_cast<cudaStream_t>(stream)));
    return HG_OK;
}

int32_t b200_rt_graph_destroy(void* graph, void* graph_exec) {
    if (graph_exec) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(graph_exec));
    if (graph) cudaGraphDestroy(static_cast<cudaGraph_t>(graph));
    return HG_OK;
}

int32_t b200_rt_graph_node_count(void* graph, size_t* out_nodes) {
    if (!graph || !out_nodes) return failf(HG_ERR_INVALID, "rt_graph_node_count: null argument");
    size_t n = 0;
    HG_CUDA_RT_CHECK(cudaGraphGetNodes(static_cast<cudaGraph_t>(graph), nullptr, &n));
    *out_nodes = n;
    return HG_OK;
}

int32_t b200_rt_probe_hbm_read_bw(int32_t device_id, size_t bytes, int32_t iters, double* out_gbs) {
    return launch_hbm_read_bw_probe(device_id, bytes, iters, out_gbs);
}

int32_t b200_rt_probe_p2p_bw(int32_t src_device, int32_t dst_device, size_t bytes,
                             int32_t iters, hg_p2p_probe_result_t* out_result) {
    if (!out_result || bytes == 0 || iters <= 0) {
        return failf(HG_ERR_INVALID, "rt_probe_p2p_bw: invalid arguments");
    }
    std::memset(out_result, 0, sizeof(*out_result));

    int count = 0;
    HG_CUDA_RT_CHECK(cudaGetDeviceCount(&count));
    if (src_device < 0 || src_device >= count || dst_device < 0 || dst_device >= count) {
        return failf(HG_ERR_SHAPE, "rt_probe_p2p_bw: invalid device id");
    }

    int can_peer = 1;
    if (src_device != dst_device) {
        HG_CUDA_RT_CHECK(cudaDeviceCanAccessPeer(&can_peer, src_device, dst_device));
        if (can_peer) {
            cudaSetDevice(src_device);
            cudaError_t pe = cudaDeviceEnablePeerAccess(dst_device, 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                return failf(HG_ERR_BACKEND, "enable peer access failed: %s", cudaGetErrorString(pe));
            }
            cudaGetLastError();
            cudaSetDevice(dst_device);
            pe = cudaDeviceEnablePeerAccess(src_device, 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                return failf(HG_ERR_BACKEND, "enable peer access reverse failed: %s", cudaGetErrorString(pe));
            }
            cudaGetLastError();
        }
    }
    out_result->p2p_accessible = can_peer;

    void* src_buf = nullptr;
    void* dst_buf = nullptr;
    void* src_ret = nullptr;
    void* dst_ret = nullptr;
    cudaSetDevice(src_device);
    HG_CUDA_RT_CHECK(cudaMalloc(&src_buf, bytes));
    HG_CUDA_RT_CHECK(cudaMalloc(&src_ret, bytes));
    cudaSetDevice(dst_device);
    HG_CUDA_RT_CHECK(cudaMalloc(&dst_buf, bytes));
    HG_CUDA_RT_CHECK(cudaMalloc(&dst_ret, bytes));

    int prev_dev = src_device;
    cudaGetDevice(&prev_dev);

    cudaStream_t s_fwd = nullptr;
    cudaStream_t s_rev = nullptr;
    cudaEvent_t e0 = nullptr;
    cudaEvent_t e1 = nullptr;
    cudaEvent_t e_rev_done = nullptr;
    cudaSetDevice(src_device);
    cudaStreamCreateWithFlags(&s_fwd, cudaStreamNonBlocking);
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaSetDevice(dst_device);
    cudaStreamCreateWithFlags(&s_rev, cudaStreamNonBlocking);
    cudaEventCreate(&e_rev_done);

    cudaSetDevice(src_device);
    /* Warmup */
    if (src_device == dst_device) {
        cudaMemcpyAsync(dst_buf, src_buf, bytes, cudaMemcpyDeviceToDevice, s_fwd);
    } else {
        cudaMemcpyPeerAsync(dst_buf, dst_device, src_buf, src_device, bytes, s_fwd);
    }
    cudaStreamSynchronize(s_fwd);

    /* Unidirectional */
    cudaEventRecord(e0, s_fwd);
    for (int32_t i = 0; i < iters; ++i) {
        if (src_device == dst_device) {
            cudaMemcpyAsync(dst_buf, src_buf, bytes, cudaMemcpyDeviceToDevice, s_fwd);
        } else {
            cudaMemcpyPeerAsync(dst_buf, dst_device, src_buf, src_device, bytes, s_fwd);
        }
    }
    cudaEventRecord(e1, s_fwd);
    cudaStreamSynchronize(s_fwd);
    float uni_ms = 0.0f;
    cudaEventElapsedTime(&uni_ms, e0, e1);
    out_result->p2p_unidir_gbs = (static_cast<double>(bytes) * iters) / (uni_ms > 0.0f ? uni_ms * 1e-3 : 1e-9) / 1e9;

    /* Bidirectional */
    cudaSetDevice(src_device);
    cudaEventRecord(e0, s_fwd);
    cudaSetDevice(dst_device);
    cudaStreamWaitEvent(s_rev, e0, 0);
    for (int32_t i = 0; i < iters; ++i) {
        if (src_device == dst_device) {
            cudaMemcpyAsync(dst_buf, src_buf, bytes, cudaMemcpyDeviceToDevice, s_fwd);
            cudaMemcpyAsync(src_ret, dst_ret, bytes, cudaMemcpyDeviceToDevice, s_rev);
        } else {
            cudaSetDevice(src_device);
            cudaMemcpyPeerAsync(dst_buf, dst_device, src_buf, src_device, bytes, s_fwd);
            cudaSetDevice(dst_device);
            cudaMemcpyPeerAsync(src_ret, src_device, dst_ret, dst_device, bytes, s_rev);
        }
    }
    cudaSetDevice(dst_device);
    cudaEventRecord(e_rev_done, s_rev);
    cudaSetDevice(src_device);
    cudaStreamWaitEvent(s_fwd, e_rev_done, 0);
    cudaEventRecord(e1, s_fwd);
    cudaStreamSynchronize(s_fwd);
    cudaSetDevice(dst_device);
    cudaStreamSynchronize(s_rev);
    cudaSetDevice(src_device);
    float bi_ms = 0.0f;
    cudaEventElapsedTime(&bi_ms, e0, e1);
    out_result->p2p_bidir_gbs = (2.0 * static_cast<double>(bytes) * iters) / (bi_ms > 0.0f ? bi_ms * 1e-3 : 1e-9) / 1e9;

    /* 4 KB small message latency */
    const size_t msg4k = bytes >= 4096 ? 4096 : bytes;
    cudaEventRecord(e0, s_fwd);
    for (int i = 0; i < 100; ++i) {
        if (src_device == dst_device) {
            cudaMemcpyAsync(dst_buf, src_buf, msg4k, cudaMemcpyDeviceToDevice, s_fwd);
        } else {
            cudaMemcpyPeerAsync(dst_buf, dst_device, src_buf, src_device, msg4k, s_fwd);
        }
    }
    cudaEventRecord(e1, s_fwd);
    cudaStreamSynchronize(s_fwd);
    float msg_ms = 0.0f;
    cudaEventElapsedTime(&msg_ms, e0, e1);
    out_result->small_msg_us = (static_cast<double>(msg_ms) * 1000.0) / 100.0;

    cudaSetDevice(src_device);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(s_fwd);
    cudaFree(src_buf);
    cudaFree(src_ret);
    cudaSetDevice(dst_device);
    cudaEventDestroy(e_rev_done);
    cudaStreamDestroy(s_rev);
    cudaFree(dst_buf);
    cudaFree(dst_ret);
    cudaSetDevice(prev_dev);
    cudaError_t perr = cudaGetLastError();
    if (perr != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "rt_probe_p2p_bw CUDA error: %s", cudaGetErrorString(perr));
    }
    return HG_OK;
}

}  // namespace hg_b200
