#include "hg_b200_common.hpp"

#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cutlass/version.h>
#include <deep_jit/backend/cuda/backend.hpp>
#include <exception>
#include <filesystem>
#include <jit_kernels/heuristics/runtime.hpp>
#include <jit_kernels/impls/sm100_bf16_gemm.hpp>
#include <jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp>
#include <mutex>
#include <optional>
#include <runtime/jit.hpp>
#include <string>
#include <sys/stat.h>
#include <utils/compatibility.hpp>
#include <utils/exception.hpp>
#include <utils/layout.hpp>
#include <utils/math.hpp>
#include <vector>

#ifndef HG_DEFAULT_DEEPGEMM_ROOT
#define HG_DEFAULT_DEEPGEMM_ROOT ""
#endif
#ifndef HG_DEFAULT_CUTLASS_DIR
#define HG_DEFAULT_CUTLASS_DIR ""
#endif
#ifndef HG_DEFAULT_CUDA_HOME
#define HG_DEFAULT_CUDA_HOME "/usr/local/cuda"
#endif

namespace hg_b200 {

namespace {

std::mutex g_jit_mu;
bool g_jit_ready = false;

bool is_dir(const std::string& p) {
    if (p.empty()) return false;
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string pick_env(const char* explicit_val, const char* env1, const char* env2, const char* fallback) {
    if (explicit_val && explicit_val[0] != '\0') return explicit_val;
    if (env1) {
        if (const char* v = std::getenv(env1); v && v[0] != '\0') return v;
    }
    if (env2) {
        if (const char* v = std::getenv(env2); v && v[0] != '\0') return v;
    }
    return fallback ? fallback : "";
}

int32_t validate_gemm_nt(const hg_tensor_t* a, const hg_tensor_t* b, const hg_tensor_t* d) {
    int32_t rc = check_tensor_basic(a, "gemm_nt.a", 2);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(b, "gemm_nt.b", 2);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(d, "gemm_nt.d", 2);
    if (rc != HG_OK) return rc;

    const bool bf16_pair = (a->dtype == HG_BF16 && b->dtype == HG_BF16);
    const bool fp8_pair = (a->dtype == HG_FP8_E4M3 && b->dtype == HG_FP8_E4M3);
    if (!bf16_pair && !fp8_pair) {
        return failf(HG_ERR_UNSUPPORTED, "gemm_nt: unsupported input dtype pair (%d, %d)", a->dtype, b->dtype);
    }
    if (d->dtype != HG_BF16 && d->dtype != HG_F32) {
        return failf(HG_ERR_UNSUPPORTED, "gemm_nt: unsupported output dtype %d", d->dtype);
    }

    const int64_t m = a->shape[0];
    const int64_t k = a->shape[1];
    const int64_t n = b->shape[0];
    if (b->shape[1] != k) {
        return failf(HG_ERR_SHAPE, "gemm_nt: K mismatch (A=%lld, B=%lld)",
                     static_cast<long long>(k), static_cast<long long>(b->shape[1]));
    }
    if (d->shape[0] != m || d->shape[1] != n) {
        return failf(HG_ERR_SHAPE, "gemm_nt: D shape [%lld, %lld] != [%lld, %lld]",
                     static_cast<long long>(d->shape[0]), static_cast<long long>(d->shape[1]),
                     static_cast<long long>(m), static_cast<long long>(n));
    }
    if (a->stride[1] != 1 || b->stride[1] != 1 || d->stride[1] != 1) {
        return failf(HG_ERR_SHAPE, "gemm_nt: inner contiguous stride[1]==1 required for A, B, D");
    }
    if (fp8_pair) {
        if (!a->scale_data || !b->scale_data) {
            return failf(HG_ERR_INVALID, "gemm_nt: FP8 requires scale_data on A and B");
        }
        if (k % 32 != 0) {
            return failf(HG_ERR_SHAPE, "gemm_nt: K=%lld must be divisible by 32", static_cast<long long>(k));
        }
    }
    return HG_OK;
}

size_t compute_gemm_workspace(const hg_tensor_t* a, const hg_tensor_t* b) {
    if (a->dtype == HG_BF16) return 0;
    const int64_t m = a->shape[0];
    const int64_t n = b->shape[0];
    const int64_t kw = ceil_div_i64(a->shape[1] / 32, 4);
    size_t need = 0;
    if (a->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
        need += static_cast<size_t>(align_up_i64(align_up_i64(m, 4) * kw * 4, 256));
    }
    if (b->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
        need += static_cast<size_t>(align_up_i64(align_up_i64(n, 4) * kw * 4, 256));
    }
    return need;
}

int32_t validate_rmsnorm_quant(const hg_rmsnorm_quant_args_t* args) {
    if (!args) return failf(HG_ERR_INVALID, "rmsnorm_quant: args is null");
    int32_t rc = check_tensor_basic(args->x, "rmsnorm_quant.x", 2);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->w, "rmsnorm_quant.w", 1);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->y, "rmsnorm_quant.y", 2);
    if (rc != HG_OK) return rc;

    if (args->x->dtype != HG_BF16 && args->x->dtype != HG_F32) {
        return failf(HG_ERR_UNSUPPORTED, "rmsnorm_quant: x dtype %d must be BF16 or F32", args->x->dtype);
    }
    if (args->w->dtype != HG_BF16 && args->w->dtype != HG_F32) {
        return failf(HG_ERR_UNSUPPORTED, "rmsnorm_quant: w dtype %d must be BF16 or F32", args->w->dtype);
    }
    const int64_t m = args->x->shape[0];
    const int64_t d = args->x->shape[1];
    if (args->w->shape[0] != d || args->y->shape[0] != m || args->y->shape[1] != d) {
        return failf(HG_ERR_SHAPE, "rmsnorm_quant: shape mismatch across x, w, y");
    }
    if (args->residual != nullptr) {
        rc = check_tensor_basic(args->residual, "rmsnorm_quant.residual", 2);
        if (rc != HG_OK) return rc;
        if (!args->residual_out) {
            return failf(HG_ERR_INVALID, "rmsnorm_quant: residual_out required when residual != NULL");
        }
        rc = check_tensor_basic(args->residual_out, "rmsnorm_quant.residual_out", 2);
        if (rc != HG_OK) return rc;
        if (args->residual->shape[0] != m || args->residual->shape[1] != d ||
            args->residual_out->shape[0] != m || args->residual_out->shape[1] != d) {
            return failf(HG_ERR_SHAPE, "rmsnorm_quant: residual shape mismatch");
        }
    }
    if (args->y->dtype == HG_FP8_E4M3) {
        if (args->group_size != 32 && args->group_size != 128) {
            return failf(HG_ERR_UNSUPPORTED, "rmsnorm_quant: group_size must be 32 or 128 for FP8");
        }
        if ((d % args->group_size) != 0) {
            return failf(HG_ERR_SHAPE, "rmsnorm_quant: D=%lld not divisible by group_size=%d",
                         static_cast<long long>(d), args->group_size);
        }
        if (!args->y->scale_data) {
            return failf(HG_ERR_INVALID, "rmsnorm_quant: y.scale_data required for FP8");
        }
        if (args->y->scale_dtype != HG_UE8M0 && args->y->scale_dtype != HG_F32) {
            return failf(HG_ERR_UNSUPPORTED, "rmsnorm_quant: y.scale_dtype must be UE8M0 or F32");
        }
    } else if (args->y->dtype != HG_BF16 && args->y->dtype != HG_F32) {
        return failf(HG_ERR_UNSUPPORTED, "rmsnorm_quant: unsupported y dtype %d", args->y->dtype);
    }
    return HG_OK;
}

}  // namespace

int32_t b200_init_jit(const hg_backend_config_t* cfg) {
    std::lock_guard<std::mutex> lk(g_jit_mu);
    if (g_jit_ready) {
        return HG_OK;
    }

    std::string dg_root = pick_env(nullptr,
                                   "HG_DEEPGEMM_ROOT", "DS41F_DEEPGEMM_ROOT",
                                   HG_DEFAULT_DEEPGEMM_ROOT);
    if (!is_dir(dg_root + "/include") && is_dir(dg_root + "/deep_gemm/include")) {
        dg_root += "/deep_gemm";
    }
    if (!is_dir(dg_root + "/include")) {
        return failf(HG_ERR_BACKEND, "backend_init: invalid DeepGEMM include root (%s)", dg_root.c_str());
    }

    const std::string cutlass_inc = pick_env(nullptr, "HG_CUTLASS_DIR", "DS41F_CUTLASS_DIR", HG_DEFAULT_CUTLASS_DIR);
    if (!is_dir(cutlass_inc)) {
        return failf(HG_ERR_BACKEND, "backend_init: invalid CUTLASS include dir (%s)", cutlass_inc.c_str());
    }

    const std::string cuda_home = pick_env(nullptr, "HG_CUDA_HOME", "CUDA_HOME", HG_DEFAULT_CUDA_HOME);
    if (!is_dir(cuda_home + "/include")) {
        return failf(HG_ERR_BACKEND, "backend_init: invalid CUDA_HOME (%s)", cuda_home.c_str());
    }

    std::string default_cache = "/tmp/hg_dg_jit";
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        default_cache = std::string(home) + "/.cache/hardwareground/dg_jit";
    }
    const std::string cache_dir = pick_env(cfg ? cfg->cache_dir : nullptr,
                                           "DG_JIT_CACHE_DIR", "HG_JIT_CACHE_DIR", default_cache.c_str());
    std::error_code ec;
    std::filesystem::create_directories(cache_dir, ec);
    if (ec) {
        return failf(HG_ERR_BACKEND, "backend_init: cannot create JIT cache dir %s: %s",
                     cache_dir.c_str(), ec.message().c_str());
    }

    ::setenv("DG_JIT_CACHE_DIR", cache_dir.c_str(), 1);
    ::setenv("CUDA_HOME", cuda_home.c_str(), 1);

    try {
        const std::string signature = "cutlass-" + std::to_string(CUTLASS_VERSION);
        const std::vector<std::filesystem::path> include_dirs = {
            std::filesystem::path(dg_root) / "include",
            std::filesystem::path(cutlass_inc),
            std::filesystem::path(cuda_home) / "include",
            std::filesystem::path(cuda_home) / "include" / "cccl",
        };
        auto jit_config = deep_jit::Config(
            std::filesystem::absolute(dg_root), "DG", signature, include_dirs, {"deep_gemm/"});
        deep_gemm::jit = deep_jit::LazyInit<deep_jit::Runtime<deep_jit::CUDA>>([jit_config] {
            auto rt = std::make_shared<deep_jit::Runtime<deep_jit::CUDA>>(jit_config);
            rt->default_compiler_options.nvcc_flags->emplace_back("--diag-suppress=39,161,174,177,186,940");
            rt->default_compiler_options.nvcc_flags->emplace_back(
                "--compiler-options=-Wno-deprecated-declarations,-Wno-abi");
            return rt;
        });

        /* Force deterministic DeepGEMM SM100 path and disallow cuBLASLt fallback. */
        const bool det = !cfg || cfg->deterministic != 0;
        deep_gemm::heuristics_runtime->use_deterministic_algorithms(true);
        (void)det;
        const int align_mk = deep_gemm::HeuristicsRuntime::get_theoretical_mk_alignment_for_contiguous_layout(std::nullopt);
        deep_gemm::heuristics_runtime->set_mk_alignment_for_contiguous_layout(align_mk);
        deep_gemm::jit->default_launch_options.enable_pdl = true;

        g_jit_ready = true;
    } catch (const std::exception& e) {
        return failf(HG_ERR_BACKEND, "backend_init DeepGEMM JIT failed: %s", e.what());
    }
    return HG_OK;
}

void b200_shutdown_jit() {
    /* Library is linked with -Wl,-z,nodelete so DeepGEMM JIT cache remains intact across reloads. */
}

static int32_t b200_weight_repack_query(const hg_tensor_t* src_w, int32_t op_kind,
                                        size_t* out_data_bytes, size_t* out_scale_bytes,
                                        int32_t* out_layout_tag, int32_t* out_scale_layout_tag,
                                        hg_tensor_t* out_dst_template) {
    if (!src_w || !out_data_bytes || !out_scale_bytes ||
        !out_layout_tag || !out_scale_layout_tag || !out_dst_template) {
        return failf(HG_ERR_INVALID, "weight_repack_query: null argument");
    }
    *out_dst_template = *src_w;
    if (op_kind == HG_OP_GEMM_NT && src_w->ndim == 2 && src_w->dtype == HG_FP8_E4M3 &&
        src_w->scale_data != nullptr && src_w->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
        const int64_t n = src_w->shape[0];
        const int64_t k = src_w->shape[1];
        if (k % 32 != 0) {
            return failf(HG_ERR_SHAPE, "weight_repack_query: K=%lld must be divisible by 32", static_cast<long long>(k));
        }
        const int64_t kw = ceil_div_i64(k / 32, 4);
        const int64_t ldm = align_up_i64(n, 4);
        *out_data_bytes = static_cast<size_t>(n * k);
        *out_scale_bytes = static_cast<size_t>(ldm * kw * 4);
        *out_layout_tag = HG_LAYOUT_ROW_MAJOR;
        *out_scale_layout_tag = HG_LAYOUT_SF_TMA_PACKED;

        out_dst_template->stride[0] = k;
        out_dst_template->stride[1] = 1;
        out_dst_template->layout_tag = HG_LAYOUT_ROW_MAJOR;
        out_dst_template->scale_ndim = 2;
        out_dst_template->scale_dtype = HG_I32;
        out_dst_template->scale_layout_tag = HG_LAYOUT_SF_TMA_PACKED;
        out_dst_template->scale_shape[0] = n;
        out_dst_template->scale_shape[1] = kw;
        out_dst_template->scale_shape[2] = 0;
        out_dst_template->scale_shape[3] = 0;
        out_dst_template->scale_stride[0] = 1;
        out_dst_template->scale_stride[1] = ldm;
        out_dst_template->scale_stride[2] = 0;
        out_dst_template->scale_stride[3] = 0;
        return HG_OK;
    }

    *out_data_bytes = 0;
    *out_scale_bytes = 0;
    *out_layout_tag = src_w->layout_tag;
    *out_scale_layout_tag = src_w->scale_layout_tag;
    return HG_OK;
}

static int32_t b200_weight_repack(const hg_tensor_t* src_w, hg_tensor_t* dst_w, int32_t op_kind, void* stream) {
    if (!src_w || !dst_w) {
        return failf(HG_ERR_INVALID, "weight_repack: null argument");
    }
    if (op_kind == HG_OP_GEMM_NT && src_w->ndim == 2 && src_w->dtype == HG_FP8_E4M3 &&
        src_w->scale_data != nullptr && src_w->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
        const int64_t n = src_w->shape[0];
        const int64_t k = src_w->shape[1];
        const int64_t kb = k / 32;
        const int64_t ldm = dst_w->scale_stride[1];
        if (!dst_w->data || !dst_w->scale_data) {
            return failf(HG_ERR_INVALID, "weight_repack: dst data/scale_data is null");
        }
        if (dst_w->data != src_w->data) {
            cudaError_t err = cudaMemcpyAsync(
                dst_w->data, src_w->data, static_cast<size_t>(n * k),
                cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream));
            if (err != cudaSuccess) {
                return failf(HG_ERR_BACKEND, "weight_repack memcpy failed: %s", cudaGetErrorString(err));
            }
        }
        const int64_t gran_mn = (src_w->scale_shape[0] == n) ? 1 : 32;
        return launch_pack_sf_to_tma_i32(
            src_w->scale_data, src_w->scale_dtype, n, kb, gran_mn,
            src_w->scale_stride[0], src_w->scale_stride[1],
            static_cast<int32_t*>(dst_w->scale_data), ldm, stream);
    }
    return HG_OK;
}

static int32_t b200_gemm_nt_workspace(const hg_tensor_t* a, const hg_tensor_t* b,
                                      const hg_tensor_t* d, size_t* out_bytes) {
    if (!out_bytes) return failf(HG_ERR_INVALID, "gemm_nt_workspace: out_bytes is null");
    int32_t rc = validate_gemm_nt(a, b, d);
    if (rc != HG_OK) return rc;
    *out_bytes = compute_gemm_workspace(a, b);
    return HG_OK;
}

static int32_t b200_gemm_nt(const hg_tensor_t* a, const hg_tensor_t* b, hg_tensor_t* d,
                            void* workspace, size_t workspace_bytes, void* stream) {
    int32_t rc = validate_gemm_nt(a, b, d);
    if (rc != HG_OK) return rc;

    const size_t needed = compute_gemm_workspace(a, b);
    if (workspace_bytes < needed || (needed > 0 && workspace == nullptr)) {
        return failf(HG_ERR_WORKSPACE, "gemm_nt: insufficient workspace (%zu < %zu)", workspace_bytes, needed);
    }
    if (!g_jit_ready) {
        rc = b200_init_jit(nullptr);
        if (rc != HG_OK) return rc;
    }

    const int dev = c10::cuda::current_device();
    c10::cuda::CUDAStreamGuard guard(
        at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), dev));

    const int64_t m = a->shape[0];
    const int64_t k = a->shape[1];
    const int64_t n = b->shape[0];
    const torch::Device cdev(torch::kCUDA, static_cast<int16_t>(dev));

    try {
        static const auto kIdentityEpilogue = std::make_shared<deep_gemm::IdentityEpilogue>();

        if (a->dtype == HG_BF16) {
            auto opts_ab = torch::TensorOptions().dtype(torch::kBFloat16).device(cdev);
            auto opts_d = torch::TensorOptions().dtype(d->dtype == HG_F32 ? torch::kFloat : torch::kBFloat16).device(cdev);
            torch::Tensor ta = torch::from_blob(a->data, {m, k}, {a->stride[0], a->stride[1]}, opts_ab);
            torch::Tensor tb = torch::from_blob(b->data, {n, k}, {b->stride[0], b->stride[1]}, opts_ab);
            torch::Tensor td = torch::from_blob(d->data, {m, n}, {d->stride[0], d->stride[1]}, opts_d);

            deep_gemm::sm100_bf16_gemm(
                ta, tb, std::nullopt, td,
                static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
                cute::UMMA::Major::K, cute::UMMA::Major::K, "nk", kIdentityEpilogue);
            return HG_OK;
        }

        const int64_t kb = k / 32;
        const int64_t kw = ceil_div_i64(kb, 4);
        size_t ws_off = 0;

        void* sfa_ptr = a->scale_data;
        int64_t ldm_a = a->scale_stride[1];
        if (a->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
            ldm_a = align_up_i64(m, 4);
            sfa_ptr = static_cast<uint8_t*>(workspace) + ws_off;
            ws_off += static_cast<size_t>(align_up_i64(ldm_a * kw * 4, 256));
            const int64_t gran_a = (a->scale_shape[0] == m) ? 1 : 32;
            rc = launch_pack_sf_to_tma_i32(
                a->scale_data, a->scale_dtype, m, kb, gran_a,
                a->scale_stride[0], a->scale_stride[1],
                static_cast<int32_t*>(sfa_ptr), ldm_a, stream);
            if (rc != HG_OK) return rc;
        }

        void* sfb_ptr = b->scale_data;
        int64_t ldm_b = b->scale_stride[1];
        if (b->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
            ldm_b = align_up_i64(n, 4);
            sfb_ptr = static_cast<uint8_t*>(workspace) + ws_off;
            const int64_t gran_b = (b->scale_shape[0] == n) ? 1 : 32;
            rc = launch_pack_sf_to_tma_i32(
                b->scale_data, b->scale_dtype, n, kb, gran_b,
                b->scale_stride[0], b->scale_stride[1],
                static_cast<int32_t*>(sfb_ptr), ldm_b, stream);
            if (rc != HG_OK) return rc;
        }

        auto opts_fp8 = torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(cdev);
        auto opts_sf = torch::TensorOptions().dtype(torch::kInt).device(cdev);
        auto opts_d = torch::TensorOptions().dtype(d->dtype == HG_F32 ? torch::kFloat : torch::kBFloat16).device(cdev);

        torch::Tensor ta = torch::from_blob(a->data, {m, k}, {a->stride[0], a->stride[1]}, opts_fp8);
        torch::Tensor tb = torch::from_blob(b->data, {n, k}, {b->stride[0], b->stride[1]}, opts_fp8);
        torch::Tensor td = torch::from_blob(d->data, {m, n}, {d->stride[0], d->stride[1]}, opts_d);
        torch::Tensor sfa = torch::from_blob(sfa_ptr, {m, kw}, {1, ldm_a}, opts_sf);
        torch::Tensor sfb = torch::from_blob(sfb_ptr, {n, kw}, {1, ldm_b}, opts_sf);

        deep_gemm::sm100_fp8_fp4_gemm_1d1d(
            ta, sfa, tb, sfb, std::nullopt, td,
            static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
            32, 32, cute::UMMA::Major::K, cute::UMMA::Major::K, "nk", kIdentityEpilogue);
    } catch (const std::exception& e) {
        return failf(HG_ERR_BACKEND, "gemm_nt DeepGEMM SM100 error: %s", e.what());
    }
    return HG_OK;
}

static int32_t b200_rmsnorm_quant_workspace(const hg_rmsnorm_quant_args_t* args, size_t* out_bytes) {
    if (!out_bytes) return failf(HG_ERR_INVALID, "rmsnorm_quant_workspace: out_bytes is null");
    int32_t rc = validate_rmsnorm_quant(args);
    if (rc != HG_OK) return rc;
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_rmsnorm_quant(const hg_rmsnorm_quant_args_t* args,
                                  void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    int32_t rc = validate_rmsnorm_quant(args);
    if (rc != HG_OK) return rc;
    return launch_rmsnorm_quant_cuda(args, stream);
}

static const hg_vtable_t kB200Vtable = {
    .abi_version = HG_ABI_VERSION,
    .struct_size = sizeof(hg_vtable_t),

    .query_caps = b200_query_caps,
    .backend_init = b200_backend_init,
    .backend_shutdown = b200_backend_shutdown,
    .last_error = b200_last_error,

    .rt_malloc = b200_rt_malloc,
    .rt_free = b200_rt_free,
    .rt_malloc_host_pinned = b200_rt_malloc_host_pinned,
    .rt_free_host_pinned = b200_rt_free_host_pinned,
    .rt_mem_info = b200_rt_mem_info,

    .rt_stream_create = b200_rt_stream_create,
    .rt_stream_destroy = b200_rt_stream_destroy,
    .rt_stream_sync = b200_rt_stream_sync,
    .rt_event_create = b200_rt_event_create,
    .rt_event_destroy = b200_rt_event_destroy,
    .rt_event_record = b200_rt_event_record,
    .rt_event_elapsed_ms = b200_rt_event_elapsed_ms,
    .rt_stream_wait_event = b200_rt_stream_wait_event,
    .rt_memcpy_async = b200_rt_memcpy_async,

    .rt_graph_capture_begin = b200_rt_graph_capture_begin,
    .rt_graph_capture_end = b200_rt_graph_capture_end,
    .rt_graph_instantiate = b200_rt_graph_instantiate,
    .rt_graph_launch = b200_rt_graph_launch,
    .rt_graph_destroy = b200_rt_graph_destroy,
    .rt_graph_node_count = b200_rt_graph_node_count,

    .rt_probe_hbm_read_bw = b200_rt_probe_hbm_read_bw,
    .rt_probe_p2p_bw = b200_rt_probe_p2p_bw,

    .weight_repack_query = b200_weight_repack_query,
    .weight_repack = b200_weight_repack,

    .gemm_nt_workspace = b200_gemm_nt_workspace,
    .gemm_nt = b200_gemm_nt,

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

    .rmsnorm_quant_workspace = b200_rmsnorm_quant_workspace,
    .rmsnorm_quant = b200_rmsnorm_quant,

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
};

}  // namespace hg_b200

extern "C" const hg_vtable_t* hg_get_vtable(uint32_t abi_version) {
    if (abi_version != HG_ABI_VERSION) {
        return nullptr;
    }
    return &hg_b200::kB200Vtable;
}
