/* HardwareGround Vendor Backend Onboarding Template (dsv41f/v1)
 *
 * Replace the minimal runtime stubs below with your native SDK / driver calls
 * and populate the hg_vtable_t function pointers as each operator comes online.
 * Unimplemented optional entries must remain NULL so `hg-verify` marks them SKIPPED.
 */

#include "../../../spec/dsv41f/v1/hg_abi.h"

#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace hg_vendor {

static thread_local char g_err_buf[512] = "";

static int32_t failf(int32_t code, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(g_err_buf, sizeof(g_err_buf), fmt, args);
    va_end(args);
    return code;
}

static std::mutex g_mu;
static std::unordered_map<void*, size_t> g_allocs;
static size_t g_used_bytes = 0;
static constexpr size_t kTotalBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;

struct VendorStream {
    int32_t device_id;
};

struct VendorEvent {
    std::chrono::steady_clock::time_point ts;
};

static int32_t tmpl_query_caps(hg_caps_t* out) {
    if (!out) {
        return failf(HG_ERR_INVALID, "query_caps: out_caps is null");
    }
    std::memset(out, 0, sizeof(*out));
    out->abi_version = HG_ABI_VERSION;
    std::snprintf(out->backend_name, sizeof(out->backend_name), "template-vendor");
    std::snprintf(out->device_name, sizeof(out->device_name), "Vendor NPU/GPU Onboarding Skeleton");
    std::snprintf(out->arch_name, sizeof(out->arch_name), "vendor-arch-v1");
    out->num_devices = 1;
    out->supported_quants = HG_QUANT_BF16;
    out->preferred_quant = HG_QUANT_BF16;
    out->supports_graph = 0;
    out->supports_p2p = 0;
    out->supports_deterministic = 1;
    out->is_reference_cpu = 0;
    out->spec_hbm_bw_gbs = 100.0;
    out->spec_bf16_tflops = 1.0;
    return HG_OK;
}

static int32_t tmpl_backend_init(const hg_backend_config_t* cfg) {
    (void)cfg;
    g_err_buf[0] = '\0';
    /* TODO: initialize your device driver context and JIT/kernel handles once here. */
    return HG_OK;
}

static int32_t tmpl_backend_shutdown(void) {
    return HG_OK;
}

static const char* tmpl_last_error(void) {
    return g_err_buf;
}

static int32_t tmpl_rt_malloc(int32_t device_id, size_t bytes, void** out_ptr) {
    (void)device_id;
    if (!out_ptr) {
        return failf(HG_ERR_INVALID, "rt_malloc: out_ptr is null");
    }
    size_t sz = bytes > 0 ? bytes : 16;
    void* p = nullptr;
    if (posix_memalign(&p, 64, sz) != 0 || !p) {
        return failf(HG_ERR_BACKEND, "rt_malloc: allocation failed (%zu bytes)", sz);
    }
    std::memset(p, 0, sz);
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_allocs[p] = sz;
        g_used_bytes += sz;
    }
    *out_ptr = p;
    return HG_OK;
}

static int32_t tmpl_rt_free(int32_t device_id, void* ptr) {
    (void)device_id;
    if (!ptr) return HG_OK;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_allocs.find(ptr);
        if (it != g_allocs.end()) {
            g_used_bytes -= it->second;
            g_allocs.erase(it);
        }
    }
    std::free(ptr);
    return HG_OK;
}

static int32_t tmpl_rt_malloc_host_pinned(size_t bytes, void** out_ptr) {
    return tmpl_rt_malloc(0, bytes, out_ptr);
}

static int32_t tmpl_rt_free_host_pinned(void* ptr) {
    return tmpl_rt_free(0, ptr);
}

static int32_t tmpl_rt_mem_info(int32_t device_id, size_t* out_free, size_t* out_total) {
    (void)device_id;
    if (!out_free || !out_total) {
        return failf(HG_ERR_INVALID, "rt_mem_info: output pointer is null");
    }
    std::lock_guard<std::mutex> lk(g_mu);
    *out_total = kTotalBytes;
    *out_free = kTotalBytes > g_used_bytes ? (kTotalBytes - g_used_bytes) : 0;
    return HG_OK;
}

static int32_t tmpl_rt_stream_create(int32_t device_id, void** out_stream) {
    if (!out_stream) return failf(HG_ERR_INVALID, "rt_stream_create: out_stream is null");
    *out_stream = new VendorStream{device_id};
    return HG_OK;
}

static int32_t tmpl_rt_stream_destroy(void* stream) {
    delete static_cast<VendorStream*>(stream);
    return HG_OK;
}

static int32_t tmpl_rt_stream_sync(void* stream) {
    (void)stream;
    return HG_OK;
}

static int32_t tmpl_rt_event_create(int32_t device_id, void** out_event) {
    (void)device_id;
    if (!out_event) return failf(HG_ERR_INVALID, "rt_event_create: out_event is null");
    *out_event = new VendorEvent{std::chrono::steady_clock::now()};
    return HG_OK;
}

static int32_t tmpl_rt_event_destroy(void* event) {
    delete static_cast<VendorEvent*>(event);
    return HG_OK;
}

static int32_t tmpl_rt_event_record(void* event, void* stream) {
    (void)stream;
    if (!event) return failf(HG_ERR_INVALID, "rt_event_record: event is null");
    static_cast<VendorEvent*>(event)->ts = std::chrono::steady_clock::now();
    return HG_OK;
}

static int32_t tmpl_rt_event_elapsed_ms(void* start_event, void* end_event, float* out_ms) {
    if (!start_event || !end_event || !out_ms) {
        return failf(HG_ERR_INVALID, "rt_event_elapsed_ms: null argument");
    }
    auto* s = static_cast<VendorEvent*>(start_event);
    auto* e = static_cast<VendorEvent*>(end_event);
    *out_ms = std::chrono::duration<float, std::milli>(e->ts - s->ts).count();
    return HG_OK;
}

static int32_t tmpl_rt_stream_wait_event(void* stream, void* event) {
    (void)stream;
    (void)event;
    return HG_OK;
}

static int32_t tmpl_rt_memcpy_async(void* dst, const void* src, size_t bytes, int32_t kind, void* stream) {
    (void)kind;
    (void)stream;
    if (!dst || !src) return failf(HG_ERR_INVALID, "rt_memcpy_async: null pointer");
    if (bytes > 0) std::memcpy(dst, src, bytes);
    return HG_OK;
}

static int32_t tmpl_weight_repack_query(const hg_tensor_t* src_w, int32_t op_kind,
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

static int32_t tmpl_weight_repack(const hg_tensor_t* src_w, hg_tensor_t* dst_w, int32_t op_kind, void* stream) {
    (void)op_kind;
    (void)stream;
    if (!src_w || !dst_w) return failf(HG_ERR_INVALID, "weight_repack: null pointer");
    return HG_OK;
}

static const hg_vtable_t kVendorTemplateVtable = {
    .abi_version = HG_ABI_VERSION,
    .struct_size = sizeof(hg_vtable_t),

    .query_caps = tmpl_query_caps,
    .backend_init = tmpl_backend_init,
    .backend_shutdown = tmpl_backend_shutdown,
    .last_error = tmpl_last_error,

    .rt_malloc = tmpl_rt_malloc,
    .rt_free = tmpl_rt_free,
    .rt_malloc_host_pinned = tmpl_rt_malloc_host_pinned,
    .rt_free_host_pinned = tmpl_rt_free_host_pinned,
    .rt_mem_info = tmpl_rt_mem_info,

    .rt_stream_create = tmpl_rt_stream_create,
    .rt_stream_destroy = tmpl_rt_stream_destroy,
    .rt_stream_sync = tmpl_rt_stream_sync,
    .rt_event_create = tmpl_rt_event_create,
    .rt_event_destroy = tmpl_rt_event_destroy,
    .rt_event_record = tmpl_rt_event_record,
    .rt_event_elapsed_ms = tmpl_rt_event_elapsed_ms,
    .rt_stream_wait_event = tmpl_rt_stream_wait_event,
    .rt_memcpy_async = tmpl_rt_memcpy_async,

    /* TODO: implement RT-03..05 and OP-A1..B5 as your backend matures. */
    .rt_graph_capture_begin = nullptr,
    .rt_graph_capture_end = nullptr,
    .rt_graph_instantiate = nullptr,
    .rt_graph_launch = nullptr,
    .rt_graph_destroy = nullptr,
    .rt_graph_node_count = nullptr,
    .rt_probe_hbm_read_bw = nullptr,
    .rt_probe_p2p_bw = nullptr,

    .weight_repack_query = tmpl_weight_repack_query,
    .weight_repack = tmpl_weight_repack,

    .gemm_nt_workspace = nullptr,
    .gemm_nt = nullptr,
    .moe_grouped_gemm_workspace = nullptr,
    .moe_grouped_gemm = nullptr,
    .mla_prefill_workspace = nullptr,
    .mla_prefill = nullptr,
    .mla_decode_workspace = nullptr,
    .mla_decode = nullptr,
    .indexer_topk_workspace = nullptr,
    .indexer_topk = nullptr,
    .candidate_chain_workspace = nullptr,
    .candidate_chain = nullptr,
    .ep_create = nullptr,
    .ep_destroy = nullptr,
    .ep_selftest = nullptr,
    .ep_dispatch_workspace = nullptr,
    .ep_dispatch = nullptr,
    .ep_combine_workspace = nullptr,
    .ep_combine = nullptr,
    .rmsnorm_quant_workspace = nullptr,
    .rmsnorm_quant = nullptr,
    .kv_norm_rope_write_workspace = nullptr,
    .kv_norm_rope_write = nullptr,
    .moe_router_gate_workspace = nullptr,
    .moe_router_gate = nullptr,
    .mhc_pre_mix_workspace = nullptr,
    .mhc_pre_mix = nullptr,
    .mhc_post_mix_workspace = nullptr,
    .mhc_post_mix = nullptr,
    .sampling_top2_workspace = nullptr,
    .sampling_top2 = nullptr,
    .sampling_sample_workspace = nullptr,
    .sampling_sample = nullptr,

    // Phase 2 optional extension slots (NULL = skipped cleanly on Phase 1 backends)
    .engram_gate_workspace = nullptr,
    .engram_gate = nullptr,
    .draft_confidence_workspace = nullptr,
    .draft_confidence = nullptr,
    .vision_rope_2d_workspace = nullptr,
    .vision_rope_2d = nullptr,
    .vision_attn_varlen_workspace = nullptr,
    .vision_attn_varlen = nullptr,

    // Phase 2 video model optional slots (OP-C4..C9; NULL = skipped on LLM-only backends)
    .adaln_modulate_workspace = nullptr,
    .adaln_modulate = nullptr,
    .adaln_gate_residual_workspace = nullptr,
    .adaln_gate_residual = nullptr,
    .qknorm_rope_3d_workspace = nullptr,
    .qknorm_rope_3d = nullptr,
    .dit_attn_varlen_workspace = nullptr,
    .dit_attn_varlen = nullptr,
    .ulysses_pack_qkv_workspace = nullptr,
    .ulysses_pack_qkv = nullptr,
    .ulysses_a2a_workspace = nullptr,
    .ulysses_a2a = nullptr,
    .ulysses_merge_heads_workspace = nullptr,
    .ulysses_merge_heads = nullptr,
    .swiglu_quant_workspace = nullptr,
    .swiglu_quant = nullptr,
    .temporal_groupnorm_silu_workspace = nullptr,
    .temporal_groupnorm_silu = nullptr,
};

}  // namespace hg_vendor

extern "C" const hg_vtable_t* hg_get_vtable(uint32_t abi_version) {
    if (abi_version != HG_ABI_VERSION) {
        return nullptr;
    }
    return &hg_vendor::kVendorTemplateVtable;
}
