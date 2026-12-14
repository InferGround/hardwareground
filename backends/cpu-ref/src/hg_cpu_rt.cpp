#include "hg_cpu_common.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace hg_cpu {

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

static std::mutex g_alloc_mu;
static std::unordered_map<void*, size_t> g_alloc_sizes;
static size_t g_used_bytes = 0;
static constexpr size_t kVirtualTotalBytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;

struct CpuEvent {
    std::chrono::steady_clock::time_point ts;
};

struct CpuStream {
    int32_t device_id;
};

int32_t cpu_query_caps(hg_caps_t* out) {
    if (!out) {
        return failf(HG_ERR_INVALID, "query_caps: out_caps is null");
    }
    std::memset(out, 0, sizeof(*out));
    out->abi_version = HG_ABI_VERSION;
    std::snprintf(out->backend_name, sizeof(out->backend_name), "cpu-ref");
    std::snprintf(out->device_name, sizeof(out->device_name), "Host CPU Reference (FP32/BF16)");
    std::snprintf(out->arch_name, sizeof(out->arch_name), "x86_64");
    out->num_devices = 1;
    out->supported_quants = HG_QUANT_BF16 | HG_QUANT_FP8_UE8M0_32X32 | HG_QUANT_MXFP4_FP8;
    out->preferred_quant = HG_QUANT_BF16;
    out->supports_graph = 0;
    out->supports_p2p = 0;
    out->supports_deterministic = 1;
    out->is_reference_cpu = 1;
    out->spec_hbm_bw_gbs = 50.0;
    out->spec_bf16_tflops = 0.5;
    return HG_OK;
}

int32_t cpu_backend_init(const hg_backend_config_t* cfg) {
    (void)cfg;
    g_err_buf[0] = '\0';
    return HG_OK;
}

int32_t cpu_backend_shutdown(void) {
    return HG_OK;
}

const char* cpu_last_error(void) {
    return last_error_str();
}

int32_t cpu_rt_malloc(int32_t device_id, size_t bytes, void** out_ptr) {
    (void)device_id;
    if (!out_ptr) {
        return failf(HG_ERR_INVALID, "rt_malloc: out_ptr is null");
    }
    size_t sz = bytes > 0 ? bytes : 16;
    void* p = nullptr;
    if (posix_memalign(&p, 64, sz) != 0 || !p) {
        return failf(HG_ERR_BACKEND, "rt_malloc: posix_memalign(%zu) failed", sz);
    }
    std::memset(p, 0, sz);
    {
        std::lock_guard<std::mutex> lk(g_alloc_mu);
        g_alloc_sizes[p] = sz;
        g_used_bytes += sz;
    }
    *out_ptr = p;
    return HG_OK;
}

int32_t cpu_rt_free(int32_t device_id, void* ptr) {
    (void)device_id;
    if (!ptr) {
        return HG_OK;
    }
    {
        std::lock_guard<std::mutex> lk(g_alloc_mu);
        auto it = g_alloc_sizes.find(ptr);
        if (it != g_alloc_sizes.end()) {
            g_used_bytes -= it->second;
            g_alloc_sizes.erase(it);
        }
    }
    std::free(ptr);
    return HG_OK;
}

int32_t cpu_rt_malloc_host_pinned(size_t bytes, void** out_ptr) {
    return cpu_rt_malloc(0, bytes, out_ptr);
}

int32_t cpu_rt_free_host_pinned(void* ptr) {
    return cpu_rt_free(0, ptr);
}

int32_t cpu_rt_mem_info(int32_t device_id, size_t* out_free, size_t* out_total) {
    (void)device_id;
    if (!out_free || !out_total) {
        return failf(HG_ERR_INVALID, "rt_mem_info: output pointer is null");
    }
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    *out_total = kVirtualTotalBytes;
    *out_free = kVirtualTotalBytes > g_used_bytes ? (kVirtualTotalBytes - g_used_bytes) : 0;
    return HG_OK;
}

int32_t cpu_rt_stream_create(int32_t device_id, void** out_stream) {
    if (!out_stream) {
        return failf(HG_ERR_INVALID, "rt_stream_create: out_stream is null");
    }
    *out_stream = new CpuStream{device_id};
    return HG_OK;
}

int32_t cpu_rt_stream_destroy(void* stream) {
    delete static_cast<CpuStream*>(stream);
    return HG_OK;
}

int32_t cpu_rt_stream_sync(void* stream) {
    (void)stream;
    return HG_OK;
}

int32_t cpu_rt_event_create(int32_t device_id, void** out_event) {
    (void)device_id;
    if (!out_event) {
        return failf(HG_ERR_INVALID, "rt_event_create: out_event is null");
    }
    *out_event = new CpuEvent{std::chrono::steady_clock::now()};
    return HG_OK;
}

int32_t cpu_rt_event_destroy(void* event) {
    delete static_cast<CpuEvent*>(event);
    return HG_OK;
}

int32_t cpu_rt_event_record(void* event, void* stream) {
    (void)stream;
    if (!event) {
        return failf(HG_ERR_INVALID, "rt_event_record: event is null");
    }
    static_cast<CpuEvent*>(event)->ts = std::chrono::steady_clock::now();
    return HG_OK;
}

int32_t cpu_rt_event_elapsed_ms(void* start_event, void* end_event, float* out_ms) {
    if (!start_event || !end_event || !out_ms) {
        return failf(HG_ERR_INVALID, "rt_event_elapsed_ms: null pointer");
    }
    auto* s = static_cast<CpuEvent*>(start_event);
    auto* e = static_cast<CpuEvent*>(end_event);
    *out_ms = std::chrono::duration<float, std::milli>(e->ts - s->ts).count();
    return HG_OK;
}

int32_t cpu_rt_stream_wait_event(void* stream, void* event) {
    (void)stream;
    (void)event;
    return HG_OK;
}

int32_t cpu_rt_memcpy_async(void* dst, const void* src, size_t bytes, int32_t kind, void* stream) {
    (void)kind;
    (void)stream;
    if (!dst || !src) {
        return failf(HG_ERR_INVALID, "rt_memcpy_async: null pointer");
    }
    if (bytes > 0) {
        std::memcpy(dst, src, bytes);
    }
    return HG_OK;
}

int32_t cpu_rt_probe_hbm_read_bw(int32_t device_id, size_t bytes, int32_t iters, double* out_gbs) {
    (void)device_id;
    if (!out_gbs || bytes == 0 || iters <= 0) {
        return failf(HG_ERR_INVALID, "rt_probe_hbm_read_bw: invalid arguments");
    }
    void* buf = nullptr;
    int32_t rc = cpu_rt_malloc(0, bytes, &buf);
    if (rc != HG_OK) {
        return rc;
    }
    auto* p = static_cast<const uint64_t*>(buf);
    size_t n = bytes / sizeof(uint64_t);
    volatile uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        acc += p[i];
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int32_t it = 0; it < iters; ++it) {
        for (size_t i = 0; i < n; ++i) {
            acc += p[i];
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    *out_gbs = (static_cast<double>(bytes) * static_cast<double>(iters)) / (sec > 0.0 ? sec : 1e-9) / 1e9;
    (void)acc;
    cpu_rt_free(0, buf);
    return HG_OK;
}

int32_t cpu_rt_probe_p2p_bw(int32_t src_dev, int32_t dst_dev, size_t bytes, int32_t iters, hg_p2p_probe_result_t* out) {
    (void)src_dev;
    (void)dst_dev;
    if (!out || bytes == 0 || iters <= 0) {
        return failf(HG_ERR_INVALID, "rt_probe_p2p_bw: invalid arguments");
    }
    void* a = nullptr;
    void* b = nullptr;
    if (cpu_rt_malloc(0, bytes, &a) != HG_OK || cpu_rt_malloc(0, bytes, &b) != HG_OK) {
        cpu_rt_free(0, a);
        cpu_rt_free(0, b);
        return HG_ERR_BACKEND;
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int32_t i = 0; i < iters; ++i) {
        std::memcpy(b, a, bytes);
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double gbs = (static_cast<double>(bytes) * iters) / (sec > 0.0 ? sec : 1e-9) / 1e9;

    auto l0 = std::chrono::steady_clock::now();
    for (int32_t i = 0; i < 100; ++i) {
        std::memcpy(b, a, 4096);
    }
    auto l1 = std::chrono::steady_clock::now();
    double lat_us = std::chrono::duration<double, std::micro>(l1 - l0).count() / 100.0;

    out->p2p_unidir_gbs = gbs;
    out->p2p_bidir_gbs = gbs;
    out->small_msg_us = lat_us;
    out->p2p_accessible = 1;
    out->reserved = 0;
    cpu_rt_free(0, a);
    cpu_rt_free(0, b);
    return HG_OK;
}

int32_t cpu_weight_repack_query(const hg_tensor_t* src_w, int32_t op_kind,
                                size_t* out_data_bytes, size_t* out_scale_bytes,
                                int32_t* out_layout_tag, int32_t* out_scale_layout_tag,
                                hg_tensor_t* out_dst_template) {
    (void)op_kind;
    if (!src_w || !out_data_bytes || !out_scale_bytes || !out_layout_tag || !out_scale_layout_tag || !out_dst_template) {
        return failf(HG_ERR_INVALID, "weight_repack_query: null pointer");
    }
    *out_data_bytes = 0;
    *out_scale_bytes = 0;
    *out_layout_tag = src_w->layout_tag;
    *out_scale_layout_tag = src_w->scale_layout_tag;
    *out_dst_template = *src_w;
    return HG_OK;
}

int32_t cpu_weight_repack(const hg_tensor_t* src_w, hg_tensor_t* dst_w, int32_t op_kind, void* stream) {
    (void)op_kind;
    (void)stream;
    if (!src_w || !dst_w) {
        return failf(HG_ERR_INVALID, "weight_repack: null pointer");
    }
    return HG_OK;
}

}  // namespace hg_cpu
