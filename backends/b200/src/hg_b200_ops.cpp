#include "hg_b200_common.hpp"

#include <algorithm>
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
#include <tuple>
#include <unordered_map>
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
int32_t g_num_sms = 148;
size_t g_smem_per_sm = 232448;
int64_t g_moe_mk_align = 128;

struct Bf16GemmKey {
    int m;
    int n;
    int k;
    int cd_dtype;
    bool operator==(const Bf16GemmKey& o) const {
        return m == o.m && n == o.n && k == o.k && cd_dtype == o.cd_dtype;
    }
};

struct Bf16GemmKeyHash {
    size_t operator()(const Bf16GemmKey& key) const {
        size_t h = static_cast<size_t>(key.m);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.n);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.k);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.cd_dtype);
        return h;
    }
};

struct MGroupedKey {
    int num_groups;
    int m;
    int n;
    int k;
    int cd_dtype;
    int expected_m;
    bool operator==(const MGroupedKey& o) const {
        return num_groups == o.num_groups && m == o.m && n == o.n &&
               k == o.k && cd_dtype == o.cd_dtype && expected_m == o.expected_m;
    }
};

struct MGroupedKeyHash {
    size_t operator()(const MGroupedKey& key) const {
        size_t h = static_cast<size_t>(key.num_groups);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.m);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.n);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.k);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.cd_dtype);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.expected_m);
        return h;
    }
};

using DeepGemmKernelHandle = decltype(deep_gemm::jit->compile(std::string{}, std::string{}, {}));

struct CachedGemmEntry {
    deep_gemm::GemmConfig config;
    deep_jit::cuda::LaunchOptions options;
    DeepGemmKernelHandle kernel;
};

std::mutex g_bf16_cache_mu;
std::unordered_map<Bf16GemmKey, CachedGemmEntry, Bf16GemmKeyHash> g_bf16_cache;

std::mutex g_mgrouped_cache_mu;
std::unordered_map<MGroupedKey, CachedGemmEntry, MGroupedKeyHash> g_mgrouped_cache;

std::string build_sm100_bf16_gemm_code(
    const deep_gemm::GemmDesc& desc,
    const deep_gemm::GemmConfig& config,
    const std::shared_ptr<deep_gemm::IdentityEpilogue>& epilogue) {
    return std::format(R"(
#include <deep_gemm/impls/sm100_bf16_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_bf16_gemm_impl<
        {}, {},
        {}, {}, {},
        {}, {}, {},
        {},
        {}, {}, {},
        {},
        {}, {},
        {}, {},
        {},
        {},
        {}, {},
        {}, {}, {},
        {},
        {}
    >);
}};
)",
        deep_gemm::to_string(desc.major_a), deep_gemm::to_string(desc.major_b),
        deep_gemm::get_compiled_dim(desc.m, 'm', desc.compiled_dims),
        deep_gemm::get_compiled_dim(desc.n, 'n', desc.compiled_dims),
        deep_gemm::get_compiled_dim(desc.k, 'k', desc.compiled_dims),
        config.layout.block_m, config.layout.block_n, config.layout.block_k,
        desc.num_groups,
        config.storage_config.swizzle_a_mode, config.storage_config.swizzle_b_mode, config.storage_config.swizzle_cd_mode,
        config.pipeline_config.num_stages,
        config.launch_config.num_non_epilogue_threads, config.launch_config.num_epilogue_threads,
        config.layout.get_cluster_size(), config.layout.cluster_n > 1,
        config.launch_config.num_sms,
        deep_gemm::heuristics_runtime->get_mk_alignment_for_contiguous_layout(),
        config.layout.swap_ab, desc.ensure_zero_padding,
        deep_gemm::to_string(desc.gemm_type), desc.with_accumulation,
        deep_gemm::to_string(desc.cd_dtype),
        epilogue->get_epilogue_operator_type(),
        desc.tc_util);
}

void launch_bf16_gemm_cached(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& d,
    int m, int n, int k) {
    static const auto kIdentityEpilogue = std::make_shared<deep_gemm::IdentityEpilogue>();
    const Bf16GemmKey key{m, n, k, static_cast<int>(d.scalar_type())};

    const CachedGemmEntry* entry = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_bf16_cache_mu);
        auto it = g_bf16_cache.find(key);
        if (it != g_bf16_cache.end()) {
            entry = &it->second;
        }
    }

    if (entry == nullptr) {
        deep_gemm::GemmDesc desc{};
        desc.gemm_type = deep_gemm::GemmType::Normal;
        desc.kernel_type = deep_gemm::KernelType::KernelNoSF;
        desc.m = m;
        desc.n = n;
        desc.k = k;
        desc.num_groups = 1;
        desc.a_dtype = a.scalar_type();
        desc.b_dtype = b.scalar_type();
        desc.cd_dtype = d.scalar_type();
        desc.major_a = cute::UMMA::Major::K;
        desc.major_b = cute::UMMA::Major::K;
        desc.with_accumulation = false;
        desc.num_sms = deep_gemm::runtime->get_num_sms();
        desc.tc_util = deep_gemm::runtime->get_tc_util();
        desc.compiled_dims = "nk";
        desc.ensure_zero_padding = false;
        desc.expected_m = m;
        desc.expected_n = n;
        desc.expected_k = k;
        desc.expected_num_groups = 1;

        const auto config = deep_gemm::get_best_config<deep_gemm::SM100ArchSpec>(desc);
        const auto code = build_sm100_bf16_gemm_code(desc, config, kIdentityEpilogue);
        auto kernel = deep_gemm::jit->compile("sm100_bf16_gemm", code,
                                              kIdentityEpilogue->compiler_options());
        deep_jit::cuda::LaunchOptions opts{};
        opts.num_smem_bytes = config.pipeline_config.smem_size;
        opts.grid_dim = dim3(config.launch_config.num_sms, 1, 1);
        opts.block_dim = dim3(config.launch_config.num_threads, 1, 1);
        opts.cluster_dim = dim3(config.layout.get_cluster_size(), 1, 1);

        std::lock_guard<std::mutex> lk(g_bf16_cache_mu);
        auto [it, _] = g_bf16_cache.emplace(key, CachedGemmEntry{config, opts, kernel});
        entry = &it->second;
    }

    const auto& cfg = entry->config;
    const auto tensor_map_a = deep_gemm::make_tma_a_desc(
        cute::UMMA::Major::K, a, m, k,
        cfg.storage_config.load_block_m, cfg.layout.block_k,
        static_cast<int>(a.stride(0)), 1, cfg.storage_config.swizzle_a_mode);
    const auto tensor_map_b = deep_gemm::make_tma_b_desc(
        cute::UMMA::Major::K, b, n, k,
        cfg.storage_config.load_block_n, cfg.layout.block_k,
        static_cast<int>(b.stride(0)), 1, cfg.storage_config.swizzle_b_mode);
    const auto tensor_map_cd = deep_gemm::make_tma_cd_desc(
        d, m, n,
        cfg.storage_config.store_block_m, cfg.storage_config.store_block_n,
        static_cast<int>(d.stride(0)), 1, cfg.storage_config.swizzle_cd_mode);

    deep_gemm::jit->launch(
        entry->kernel, entry->options,
        static_cast<void*>(nullptr), m, n, k,
        kIdentityEpilogue->make_epilogue_operator_args(m, n),
        tensor_map_a, tensor_map_b, tensor_map_cd);
}

void launch_m_grouped_bf16_psum_cached(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& d,
    void* psum_layout,
    int num_groups, int m, int n, int k, int expected_m) {
    static const auto kIdentityEpilogue = std::make_shared<deep_gemm::IdentityEpilogue>();
    const MGroupedKey key{num_groups, m, n, k, static_cast<int>(d.scalar_type()), expected_m};

    const CachedGemmEntry* entry = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mgrouped_cache_mu);
        auto it = g_mgrouped_cache.find(key);
        if (it != g_mgrouped_cache.end()) {
            entry = &it->second;
        }
    }

    if (entry == nullptr) {
        deep_gemm::GemmDesc desc{};
        desc.gemm_type = deep_gemm::GemmType::MGroupedContiguousWithPsumLayout;
        desc.kernel_type = deep_gemm::KernelType::KernelNoSF;
        desc.m = m;
        desc.n = n;
        desc.k = k;
        desc.num_groups = num_groups;
        desc.a_dtype = a.scalar_type();
        desc.b_dtype = b.scalar_type();
        desc.cd_dtype = d.scalar_type();
        desc.major_a = cute::UMMA::Major::K;
        desc.major_b = cute::UMMA::Major::K;
        desc.with_accumulation = false;
        desc.num_sms = deep_gemm::runtime->get_num_sms();
        desc.tc_util = deep_gemm::runtime->get_tc_util();
        desc.compiled_dims = "nk";
        desc.ensure_zero_padding = false;
        desc.expected_m = expected_m;
        desc.expected_n = n;
        desc.expected_k = k;
        desc.expected_num_groups = num_groups;

        const auto config = deep_gemm::get_best_config<deep_gemm::SM100ArchSpec>(desc);
        const auto code = build_sm100_bf16_gemm_code(desc, config, kIdentityEpilogue);
        auto kernel = deep_gemm::jit->compile("sm100_bf16_m_grouped_gemm_psum", code,
                                              kIdentityEpilogue->compiler_options());
        deep_jit::cuda::LaunchOptions opts{};
        opts.num_smem_bytes = config.pipeline_config.smem_size;
        opts.grid_dim = dim3(config.launch_config.num_sms, 1, 1);
        opts.block_dim = dim3(config.launch_config.num_threads, 1, 1);
        opts.cluster_dim = dim3(config.layout.get_cluster_size(), 1, 1);

        std::lock_guard<std::mutex> lk(g_mgrouped_cache_mu);
        auto [it, _] = g_mgrouped_cache.emplace(key, CachedGemmEntry{config, opts, kernel});
        entry = &it->second;
    }

    const auto& cfg = entry->config;
    const auto tensor_map_a = deep_gemm::make_tma_a_desc(
        cute::UMMA::Major::K, a, m, k,
        cfg.storage_config.load_block_m, cfg.layout.block_k,
        static_cast<int>(a.stride(0)), 1, cfg.storage_config.swizzle_a_mode);
    const auto tensor_map_b = deep_gemm::make_tma_b_desc(
        cute::UMMA::Major::K, b, n, k,
        cfg.storage_config.load_block_n, cfg.layout.block_k,
        static_cast<int>(b.stride(1)), num_groups, cfg.storage_config.swizzle_b_mode);
    const auto tensor_map_cd = deep_gemm::make_tma_cd_desc(
        d, m, n,
        cfg.storage_config.store_block_m, cfg.storage_config.store_block_n,
        static_cast<int>(d.stride(0)), 1, cfg.storage_config.swizzle_cd_mode);

    deep_gemm::jit->launch(
        entry->kernel, entry->options,
        psum_layout, m, n, k,
        kIdentityEpilogue->make_epilogue_operator_args(m, n),
        tensor_map_a, tensor_map_b, tensor_map_cd);
}

struct MGroupedFp8Fp4Key {
    int num_groups;
    int m;
    int n;
    int k;
    int a_dtype;
    int b_dtype;
    int cd_dtype;
    int expected_m;
    bool operator==(const MGroupedFp8Fp4Key& o) const {
        return num_groups == o.num_groups && m == o.m && n == o.n && k == o.k &&
               a_dtype == o.a_dtype && b_dtype == o.b_dtype &&
               cd_dtype == o.cd_dtype && expected_m == o.expected_m;
    }
};

struct MGroupedFp8Fp4KeyHash {
    size_t operator()(const MGroupedFp8Fp4Key& key) const {
        size_t h = static_cast<size_t>(key.num_groups);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.m);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.n);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.k);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.a_dtype);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.b_dtype);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.cd_dtype);
        h = (h * 1315423911u) ^ static_cast<size_t>(key.expected_m);
        return h;
    }
};

struct CachedFp8Fp4MGroupedEntry {
    deep_gemm::GemmConfig config;
    deep_jit::cuda::LaunchOptions options;
    DeepGemmKernelHandle kernel;
    int sf_block_mn_a;
    int sf_block_mn_b;
    int sf_block_k;
    bool is_mxf4_mma;
    /* 1-slot TMA descriptor cache keyed by all buffer pointers and strides. */
    bool tma_valid = false;
    const void* last_a = nullptr;
    const void* last_b = nullptr;
    const void* last_sfa = nullptr;
    const void* last_sfb = nullptr;
    const void* last_d = nullptr;
    int last_sa = 0;
    int last_sb = 0;
    int last_sd = 0;
    int last_ssfa = 0;
    int last_ssfb = 0;
    CUtensorMap tm_a{};
    CUtensorMap tm_b{};
    CUtensorMap tm_sfa{};
    CUtensorMap tm_sfb{};
    CUtensorMap tm_cd{};
};

std::mutex g_mgrouped_fp8_cache_mu;
std::unordered_map<MGroupedFp8Fp4Key, CachedFp8Fp4MGroupedEntry, MGroupedFp8Fp4KeyHash> g_mgrouped_fp8_cache;

void launch_m_grouped_fp8_fp4_psum_cached(
    const torch::Tensor& a, const torch::Tensor& sfa,
    const torch::Tensor& b, const torch::Tensor& sfb,
    const torch::Tensor& d,
    void* psum_layout,
    int num_groups, int m, int n, int k, int expected_m) {
    static const auto kIdentityEpilogue = std::make_shared<deep_gemm::IdentityEpilogue>();
    const MGroupedFp8Fp4Key key{
        num_groups, m, n, k,
        static_cast<int>(a.scalar_type()),
        static_cast<int>(b.scalar_type()),
        static_cast<int>(d.scalar_type()),
        expected_m};

    const int sa = static_cast<int>(a.stride(0));
    const int sb = static_cast<int>(b.stride(1));
    const int sd = static_cast<int>(d.stride(0));
    const int ssfa = static_cast<int>(sfa.stride(-1));
    const int ssfb = static_cast<int>(sfb.stride(-1));

    CachedFp8Fp4MGroupedEntry* entry = nullptr;
    CUtensorMap tensor_map_a{};
    CUtensorMap tensor_map_b{};
    CUtensorMap tensor_map_sfa{};
    CUtensorMap tensor_map_sfb{};
    CUtensorMap tensor_map_cd{};
    bool tma_hit = false;
    {
        std::lock_guard<std::mutex> lk(g_mgrouped_fp8_cache_mu);
        auto it = g_mgrouped_fp8_cache.find(key);
        if (it != g_mgrouped_fp8_cache.end()) {
            entry = &it->second;
            if (entry->tma_valid &&
                entry->last_a == a.data_ptr() && entry->last_b == b.data_ptr() &&
                entry->last_sfa == sfa.data_ptr() && entry->last_sfb == sfb.data_ptr() &&
                entry->last_d == d.data_ptr() &&
                entry->last_sa == sa && entry->last_sb == sb && entry->last_sd == sd &&
                entry->last_ssfa == ssfa && entry->last_ssfb == ssfb) {
                tensor_map_a = entry->tm_a;
                tensor_map_b = entry->tm_b;
                tensor_map_sfa = entry->tm_sfa;
                tensor_map_sfb = entry->tm_sfb;
                tensor_map_cd = entry->tm_cd;
                tma_hit = true;
            }
        }
    }

    if (entry == nullptr) {
        deep_gemm::GemmDesc desc{};
        desc.gemm_type = deep_gemm::GemmType::MGroupedContiguousWithPsumLayout;
        desc.kernel_type = deep_gemm::KernelType::Kernel1D1D;
        desc.m = m;
        desc.n = n;
        desc.k = k;
        desc.num_groups = num_groups;
        desc.a_dtype = a.scalar_type();
        desc.b_dtype = b.scalar_type();
        desc.cd_dtype = d.scalar_type();
        desc.major_a = cute::UMMA::Major::K;
        desc.major_b = cute::UMMA::Major::K;
        desc.with_accumulation = false;
        desc.num_sms = deep_gemm::runtime->get_num_sms();
        desc.tc_util = deep_gemm::runtime->get_tc_util();
        desc.compiled_dims = "nk";
        desc.ensure_zero_padding = false;
        desc.expected_m = expected_m;
        desc.expected_n = n;
        desc.expected_k = k;
        desc.expected_num_groups = num_groups;

        const auto config = deep_gemm::get_best_config<deep_gemm::SM100ArchSpec>(desc);
        const auto [sf_block_mn_a, sf_block_mn_b, sf_block_k] = deep_gemm::get_sf_block_config(config, desc);
        const bool is_mxf4_mma = desc.is_mxf4_mma();
        const auto a_dtype_str = deep_gemm::to_string(desc.a_dtype, !is_mxf4_mma);
        const auto b_dtype_str = deep_gemm::to_string(desc.b_dtype, !is_mxf4_mma);

        const auto code = std::format(R"(
#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {{
    auto ptr = reinterpret_cast<void*>(&sm100_fp8_fp4_gemm_1d1d_impl<
        {}, {},
        {}, {}, {},
        {}, {}, {},
        {}, {}, {},
        {},
        {}, {}, {},
        {}, {},
        {}, {},
        {}, {},
        {},
        {}, {},
        {}, {},
        {}, {}, {},
        {}
    >);
}};
)",
            deep_gemm::to_string(desc.major_a), deep_gemm::to_string(desc.major_b),
            32, 32, 32,
            deep_gemm::get_compiled_dim(desc.m, 'm', desc.compiled_dims),
            deep_gemm::get_compiled_dim(desc.n, 'n', desc.compiled_dims),
            deep_gemm::get_compiled_dim(desc.k, 'k', desc.compiled_dims),
            config.layout.block_m, config.layout.block_n, config.layout.block_k,
            desc.num_groups,
            config.storage_config.swizzle_a_mode, config.storage_config.swizzle_b_mode, config.storage_config.swizzle_cd_mode,
            config.pipeline_config.num_stages, config.pipeline_config.num_tma_store_stages,
            config.launch_config.num_non_epilogue_threads, config.launch_config.num_epilogue_threads,
            config.layout.get_cluster_size(), config.layout.cluster_n > 1,
            config.launch_config.num_sms,
            config.layout.swap_ab, desc.ensure_zero_padding,
            deep_gemm::to_string(desc.gemm_type), desc.with_accumulation,
            a_dtype_str, b_dtype_str, deep_gemm::to_string(desc.cd_dtype),
            kIdentityEpilogue->get_epilogue_operator_type());

        auto kernel = deep_gemm::jit->compile("sm100_m_grouped_fp8_fp4_gemm_psum_1d1d", code,
                                              kIdentityEpilogue->compiler_options());
        deep_jit::cuda::LaunchOptions opts{};
        opts.num_smem_bytes = config.pipeline_config.smem_size;
        opts.grid_dim = dim3(config.launch_config.num_sms, 1, 1);
        opts.block_dim = dim3(config.launch_config.num_threads, 1, 1);
        opts.cluster_dim = dim3(config.layout.get_cluster_size(), 1, 1);

        CachedFp8Fp4MGroupedEntry new_entry{};
        new_entry.config = config;
        new_entry.options = opts;
        new_entry.kernel = kernel;
        new_entry.sf_block_mn_a = sf_block_mn_a;
        new_entry.sf_block_mn_b = sf_block_mn_b;
        new_entry.sf_block_k = sf_block_k;
        new_entry.is_mxf4_mma = is_mxf4_mma;

        std::lock_guard<std::mutex> lk(g_mgrouped_fp8_cache_mu);
        auto [it, _] = g_mgrouped_fp8_cache.emplace(key, std::move(new_entry));
        entry = &it->second;
    }

    if (!tma_hit) {
        const auto& cfg = entry->config;
        tensor_map_a = deep_gemm::make_tma_a_desc(
            cute::UMMA::Major::K, a, m, k,
            cfg.storage_config.load_block_m, cfg.layout.block_k,
            sa, 1,
            cfg.storage_config.swizzle_a_mode, 0, false, !entry->is_mxf4_mma);
        tensor_map_b = deep_gemm::make_tma_b_desc(
            cute::UMMA::Major::K, b, n, k,
            cfg.storage_config.load_block_n, cfg.layout.block_k,
            sb, num_groups,
            cfg.storage_config.swizzle_b_mode, 0, false, !entry->is_mxf4_mma);
        tensor_map_cd = deep_gemm::make_tma_cd_desc(
            d, m, n,
            cfg.storage_config.store_block_m, cfg.storage_config.store_block_n,
            sd, 1,
            cfg.storage_config.swizzle_cd_mode);
        tensor_map_sfa = deep_gemm::make_tma_sf_desc(
            cute::UMMA::Major::MN, sfa, m, k,
            entry->sf_block_mn_a, 32, 1, 0, 0, false, entry->sf_block_k, ssfa);
        tensor_map_sfb = deep_gemm::make_tma_sf_desc(
            cute::UMMA::Major::MN, sfb, n, k,
            entry->sf_block_mn_b, 32, num_groups, 0, 0, false, entry->sf_block_k, ssfb);

        std::lock_guard<std::mutex> lk(g_mgrouped_fp8_cache_mu);
        entry->last_a = a.data_ptr();
        entry->last_b = b.data_ptr();
        entry->last_sfa = sfa.data_ptr();
        entry->last_sfb = sfb.data_ptr();
        entry->last_d = d.data_ptr();
        entry->last_sa = sa;
        entry->last_sb = sb;
        entry->last_sd = sd;
        entry->last_ssfa = ssfa;
        entry->last_ssfb = ssfb;
        entry->tm_a = tensor_map_a;
        entry->tm_b = tensor_map_b;
        entry->tm_sfa = tensor_map_sfa;
        entry->tm_sfb = tensor_map_sfb;
        entry->tm_cd = tensor_map_cd;
        entry->tma_valid = true;
    }

    deep_gemm::jit->launch(
        entry->kernel, entry->options,
        psum_layout, m, n, k,
        kIdentityEpilogue->make_epilogue_operator_args(m, n),
        tensor_map_a, tensor_map_b, tensor_map_sfa, tensor_map_sfb, tensor_map_cd);
}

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
    const bool fp8_pair = (a->dtype == HG_FP8_E4M3 && (b->dtype == HG_FP8_E4M3 || b->dtype == HG_MXFP4));
    if (!bf16_pair && !fp8_pair) {
        return failf(HG_ERR_UNSUPPORTED, "gemm_nt: unsupported input dtype pair (%d, %d)", a->dtype, b->dtype);
    }
    if (d->dtype != HG_BF16 && d->dtype != HG_F32) {
        return failf(HG_ERR_UNSUPPORTED, "gemm_nt: unsupported output dtype %d", d->dtype);
    }

    const int64_t m = a->shape[0];
    const int64_t k = a->shape[1];
    const int64_t n = b->shape[0];
    const bool b_fp4 = (b->dtype == HG_MXFP4);
    const int64_t exp_b_cols = b_fp4 ? (k / 2) : k;
    if ((b_fp4 && (k % 128 != 0)) || b->shape[1] != exp_b_cols) {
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

int32_t validate_moe(const hg_tensor_t* x, const hg_tensor_t* w_gate_up,
                     const hg_tensor_t* w_down, const hg_tensor_t* expert_offsets,
                     const hg_tensor_t* out) {
    int32_t rc = check_tensor_basic(x, "moe.x", 2);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(w_gate_up, "moe.w_gate_up", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(w_down, "moe.w_down", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(expert_offsets, "moe.expert_offsets", 1);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(out, "moe.out", 2);
    if (rc != HG_OK) return rc;

    const bool bf16_moe = (x->dtype == HG_BF16 && w_gate_up->dtype == HG_BF16 && w_down->dtype == HG_BF16);
    const bool fp8_moe = (x->dtype == HG_FP8_E4M3 && w_gate_up->dtype == HG_FP8_E4M3 && w_down->dtype == HG_FP8_E4M3);
    const bool fp4_moe = (x->dtype == HG_FP8_E4M3 && w_gate_up->dtype == HG_MXFP4 && w_down->dtype == HG_MXFP4);
    if ((!bf16_moe && !fp8_moe && !fp4_moe) || (out->dtype != HG_BF16 && out->dtype != HG_F32)) {
        return failf(HG_ERR_UNSUPPORTED,
                     "moe: b200 grouped GEMM expects BF16, FP8xFP8, or FP8xMXFP4 operands and BF16/F32 output");
    }
    if (expert_offsets->dtype != HG_I32) {
        return failf(HG_ERR_UNSUPPORTED, "moe: expert_offsets must be I32");
    }
    const int64_t total_tokens = x->shape[0];
    const int64_t hidden = x->shape[1];
    const int64_t num_experts = w_gate_up->shape[0];
    const int64_t inter2 = w_gate_up->shape[1];
    if (inter2 % 2 != 0) {
        return failf(HG_ERR_SHAPE, "moe: w_gate_up shape[1]=%lld must be even", static_cast<long long>(inter2));
    }
    const int64_t inter = inter2 / 2;
    const int64_t exp_w1_cols = fp4_moe ? (hidden / 2) : hidden;
    const int64_t exp_w2_cols = fp4_moe ? (inter / 2) : inter;
    if (w_gate_up->shape[2] != exp_w1_cols ||
        w_down->shape[0] != num_experts || w_down->shape[1] != hidden || w_down->shape[2] != exp_w2_cols ||
        expert_offsets->shape[0] != num_experts + 1 ||
        out->shape[0] != total_tokens || out->shape[1] != hidden) {
        return failf(HG_ERR_SHAPE, "moe: dimension mismatch across operands");
    }
    if (w_gate_up->stride[2] != 1 || w_down->stride[2] != 1) {
        return failf(HG_ERR_SHAPE, "moe: weights must have contiguous inner dimension");
    }
    if (fp8_moe || fp4_moe) {
        if (!x->scale_data || !w_gate_up->scale_data || !w_down->scale_data) {
            return failf(HG_ERR_INVALID, "moe: FP8/MXFP4 requires scale_data on x, w_gate_up, w_down");
        }
        if ((hidden % 128 != 0) || (inter % 128 != 0)) {
            return failf(HG_ERR_SHAPE, "moe: hidden=%lld and inter=%lld must be multiples of 128 for SM100 1D1D",
                         static_cast<long long>(hidden), static_cast<long long>(inter));
        }
    }
    return HG_OK;
}

size_t compute_moe_workspace(const hg_tensor_t* x, const hg_tensor_t* w_gate_up,
                             const hg_tensor_t* w_down, int64_t* out_m_cap) {
    const int64_t total_tokens = x->shape[0];
    const int64_t hidden = x->shape[1];
    const int64_t num_experts = w_gate_up->shape[0];
    const int64_t inter2 = w_gate_up->shape[1];
    const int64_t inter = inter2 / 2;
    const int64_t m_cap = align_up_i64(total_tokens + num_experts * g_moe_mk_align, g_moe_mk_align);
    if (out_m_cap) *out_m_cap = m_cap;

    const bool is_quant = (x->dtype == HG_FP8_E4M3);
    size_t total = 0;
    if (!is_quant) {
        /* x_pad: [m_cap, hidden] BF16 */
        total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
        total += static_cast<size_t>(m_cap) * static_cast<size_t>(hidden) * sizeof(uint16_t);
        /* gate_up: [m_cap, 2 * inter] BF16 */
        total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
        total += static_cast<size_t>(m_cap) * static_cast<size_t>(inter2) * sizeof(uint16_t);
        /* act: [m_cap, inter] BF16 */
        total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
        total += static_cast<size_t>(m_cap) * static_cast<size_t>(inter) * sizeof(uint16_t);
        /* out_pad: [m_cap, hidden] BF16 */
        total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
        total += static_cast<size_t>(m_cap) * static_cast<size_t>(hidden) * sizeof(uint16_t);
        /* psum_layout: [num_experts] I32 */
        total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
        total += static_cast<size_t>(num_experts) * sizeof(int32_t);
        /* orig_to_padded: [total_tokens] I32 */
        total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
        total += static_cast<size_t>(total_tokens) * sizeof(int32_t);
        return total;
    }

    const int64_t kw_h = ceil_div_i64(hidden / 32, 4);
    const int64_t kw_i = ceil_div_i64(inter / 32, 4);
    /* x_pad_fp8: [m_cap, hidden] FP8 */
    total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
    total += static_cast<size_t>(m_cap) * static_cast<size_t>(hidden);
    /* sfa_x_tma: [kw_h, m_cap] I32 */
    total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
    total += static_cast<size_t>(m_cap) * static_cast<size_t>(kw_h) * sizeof(int32_t);
    /* gate_up: [m_cap, 2 * inter] BF16 */
    total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
    total += static_cast<size_t>(m_cap) * static_cast<size_t>(inter2) * sizeof(uint16_t);
    /* act_fp8: [m_cap, inter] FP8 */
    total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
    total += static_cast<size_t>(m_cap) * static_cast<size_t>(inter);
    /* sfa_act_tma: [kw_i, m_cap] I32 */
    total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
    total += static_cast<size_t>(m_cap) * static_cast<size_t>(kw_i) * sizeof(int32_t);
    /* out_pad: [m_cap, hidden] BF16 */
    total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
    total += static_cast<size_t>(m_cap) * static_cast<size_t>(hidden) * sizeof(uint16_t);
    /* psum_layout: [num_experts] I32 */
    total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
    total += static_cast<size_t>(num_experts) * sizeof(int32_t);
    /* orig_to_padded: [total_tokens] I32 */
    total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
    total += static_cast<size_t>(total_tokens) * sizeof(int32_t);
    if (w_gate_up->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
        const int64_t ldm1 = align_up_i64(inter2, 4);
        total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
        total += static_cast<size_t>(num_experts) * static_cast<size_t>(kw_h) * static_cast<size_t>(ldm1) * sizeof(int32_t);
    }
    if (w_down->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
        const int64_t ldm2 = align_up_i64(hidden, 4);
        total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
        total += static_cast<size_t>(num_experts) * static_cast<size_t>(kw_i) * static_cast<size_t>(ldm2) * sizeof(int32_t);
    }
    return total;
}

int32_t validate_indexer(const hg_indexer_args_t* args) {
    if (!args) return failf(HG_ERR_INVALID, "indexer_topk: args is null");
    int32_t rc = check_tensor_basic(args->q, "indexer_topk.q", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->k, "indexer_topk.k", 2);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->weights, "indexer_topk.weights", 2);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->cu_seq_len_k_start, "indexer_topk.cu_seq_len_k_start", 1);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->cu_seq_len_k_end, "indexer_topk.cu_seq_len_k_end", 1);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->topk_indices, "indexer_topk.topk_indices", 2);
    if (rc != HG_OK) return rc;

    if (args->q->dtype != HG_BF16 || args->k->dtype != HG_BF16 || args->weights->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "indexer_topk: b200 expects BF16 q, k, weights");
    }
    if (args->cu_seq_len_k_start->dtype != HG_I32 || args->cu_seq_len_k_end->dtype != HG_I32 ||
        args->topk_indices->dtype != HG_I32) {
        return failf(HG_ERR_UNSUPPORTED, "indexer_topk: starts/ends/topk_indices must be I32");
    }
    const int64_t sq = args->q->shape[0];
    const int64_t nh = args->q->shape[1];
    const int64_t hd = args->q->shape[2];
    const int64_t skv = args->k->shape[0];
    if (args->k->shape[1] != hd || args->weights->shape[0] != sq || args->weights->shape[1] != nh ||
        args->cu_seq_len_k_start->shape[0] != sq || args->cu_seq_len_k_end->shape[0] != sq ||
        args->topk_indices->shape[0] != sq || args->topk_indices->shape[1] != args->top_k) {
        return failf(HG_ERR_SHAPE, "indexer_topk: dimension mismatch");
    }
    if (args->top_k <= 0 || args->top_k > 512) {
        return failf(HG_ERR_UNSUPPORTED, "indexer_topk: top_k=%d out of [1, 512]", args->top_k);
    }
    if (args->scores != nullptr) {
        rc = check_tensor_basic(args->scores, "indexer_topk.scores", 2);
        if (rc != HG_OK) return rc;
        if (args->scores->dtype != HG_BF16 || args->scores->shape[0] != sq || args->scores->shape[1] != skv) {
            return failf(HG_ERR_SHAPE, "indexer_topk: scores must be BF16 [S_q, S_kv]");
        }
    }
    return HG_OK;
}

bool can_use_tc_indexer(const hg_indexer_args_t* args) {
    const int64_t nh = args->q->shape[1];
    const int64_t hd = args->q->shape[2];
    const int64_t skv = args->k->shape[0];
    return args->q->stride[2] == 1 && args->q->stride[1] == hd && args->q->stride[0] == nh * hd &&
           args->k->stride[1] == 1 && (args->k->stride[0] % 8 == 0) &&
           (hd % 64 == 0) && (skv % 4 == 0);
}

size_t compute_indexer_workspace(const hg_indexer_args_t* args,
                                 bool* out_use_tc,
                                 bool* out_direct_scores,
                                 int64_t* out_score_stride,
                                 int64_t* out_idx_stride) {
    const int64_t sq = args->q->shape[0];
    const int64_t nh = args->q->shape[1];
    const int64_t skv = args->k->shape[0];
    const bool use_tc = can_use_tc_indexer(args);
    const bool direct_scores = (args->scores != nullptr &&
                                args->scores->stride[1] == 1 &&
                                (args->scores->stride[0] % 64 == 0));
    const int64_t score_stride = direct_scores ? args->scores->stride[0] : align_up_i64(skv, 64);
    const int64_t idx_stride = align_up_i64(args->top_k, 16);

    if (out_use_tc) *out_use_tc = use_tc;
    if (out_direct_scores) *out_direct_scores = direct_scores;
    if (out_score_stride) *out_score_stride = score_stride;
    if (out_idx_stride) *out_idx_stride = idx_stride;

    size_t total = 0;
    if (use_tc) {
        total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
        total += static_cast<size_t>(sq * nh * skv) * sizeof(float);
    }
    if (!direct_scores) {
        total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
        total += static_cast<size_t>(sq * score_stride) * sizeof(uint16_t);
    }
    total = static_cast<size_t>(align_up_i64(static_cast<int64_t>(total), 256));
    total += static_cast<size_t>(sq * idx_stride) * sizeof(int32_t);
    return total;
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

int32_t validate_moe_router(const hg_moe_gate_args_t* args) {
    if (!args) return failf(HG_ERR_INVALID, "moe_router_gate: args is null");
    int32_t rc = check_tensor_basic(args->x, "moe_router_gate.x", 2);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->weight, "moe_router_gate.weight", 2);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->topk_idx, "moe_router_gate.topk_idx", 2);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->topk_weights, "moe_router_gate.topk_weights", 2);
    if (rc != HG_OK) return rc;

    if (args->x->dtype != HG_BF16 || args->weight->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "moe_router_gate: x and weight must be BF16");
    }
    if (args->topk_idx->dtype != HG_I32 || args->topk_weights->dtype != HG_F32) {
        return failf(HG_ERR_UNSUPPORTED, "moe_router_gate: topk_idx must be I32 and topk_weights must be F32");
    }
    if (args->x->shape[1] != args->weight->shape[1] ||
        args->topk_idx->shape[0] != args->x->shape[0] ||
        args->topk_weights->shape[0] != args->x->shape[0] ||
        args->topk_idx->shape[1] != args->num_topk ||
        args->topk_weights->shape[1] != args->num_topk) {
        return failf(HG_ERR_SHAPE, "moe_router_gate: shape mismatch");
    }
    if (args->num_topk <= 0 || args->num_topk > 16) {
        return failf(HG_ERR_UNSUPPORTED, "moe_router_gate: num_topk=%d out of [1, 16]", args->num_topk);
    }
    return HG_OK;
}

}  // namespace

int32_t b200_cached_num_sms() {
    return g_num_sms;
}

size_t b200_cached_smem_per_sm() {
    return g_smem_per_sm;
}

int32_t b200_init_jit(const hg_backend_config_t* cfg) {
    std::lock_guard<std::mutex> lk(g_jit_mu);
    if (g_jit_ready) {
        return HG_OK;
    }

    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            if (prop.multiProcessorCount > 0) g_num_sms = prop.multiProcessorCount;
            if (prop.sharedMemPerBlockOptin > 0) g_smem_per_sm = prop.sharedMemPerBlockOptin;
        }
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
        g_moe_mk_align = std::max<int64_t>(128, align_mk);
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

/* ========================================================================= *
 * Weight Repack & OP-A1: Dense Quantized GEMM
 * ========================================================================= */

static int32_t b200_weight_repack_query(const hg_tensor_t* src_w, int32_t op_kind,
                                        size_t* out_data_bytes, size_t* out_scale_bytes,
                                        int32_t* out_layout_tag, int32_t* out_scale_layout_tag,
                                        hg_tensor_t* out_dst_template) {
    if (!src_w || !out_data_bytes || !out_scale_bytes ||
        !out_layout_tag || !out_scale_layout_tag || !out_dst_template) {
        return failf(HG_ERR_INVALID, "weight_repack_query: null argument");
    }
    *out_dst_template = *src_w;
    if (op_kind == HG_OP_GEMM_NT && src_w->ndim == 2 &&
        (src_w->dtype == HG_FP8_E4M3 || src_w->dtype == HG_MXFP4) &&
        src_w->scale_data != nullptr && src_w->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
        const int64_t n = src_w->shape[0];
        const int64_t k_bytes = src_w->shape[1];
        const int64_t k = (src_w->dtype == HG_MXFP4) ? (k_bytes * 2) : k_bytes;
        if (k % 32 != 0) {
            return failf(HG_ERR_SHAPE, "weight_repack_query: K=%lld must be divisible by 32", static_cast<long long>(k));
        }
        const int64_t kw = ceil_div_i64(k / 32, 4);
        const int64_t ldm = align_up_i64(n, 4);
        *out_data_bytes = static_cast<size_t>(n * k_bytes);
        *out_scale_bytes = static_cast<size_t>(ldm * kw * 4);
        *out_layout_tag = HG_LAYOUT_ROW_MAJOR;
        *out_scale_layout_tag = HG_LAYOUT_SF_TMA_PACKED;

        out_dst_template->stride[0] = k_bytes;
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

    if (op_kind == HG_OP_MOE_GROUPED_GEMM && src_w->ndim == 3 &&
        (src_w->dtype == HG_FP8_E4M3 || src_w->dtype == HG_MXFP4) &&
        src_w->scale_data != nullptr && src_w->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
        const int64_t e = src_w->shape[0];
        const int64_t n = src_w->shape[1];
        const int64_t k_bytes = src_w->shape[2];
        const int64_t k = (src_w->dtype == HG_MXFP4) ? (k_bytes * 2) : k_bytes;
        if (k % 32 != 0) {
            return failf(HG_ERR_SHAPE, "weight_repack_query: MoE K=%lld must be divisible by 32", static_cast<long long>(k));
        }
        const int64_t kw = ceil_div_i64(k / 32, 4);
        const int64_t ldm = align_up_i64(n, 4);
        *out_data_bytes = static_cast<size_t>(e) * static_cast<size_t>(n) * static_cast<size_t>(k_bytes);
        *out_scale_bytes = static_cast<size_t>(e) * static_cast<size_t>(kw) * static_cast<size_t>(ldm) * 4;
        *out_layout_tag = src_w->layout_tag;
        *out_scale_layout_tag = HG_LAYOUT_SF_TMA_PACKED;

        out_dst_template->stride[0] = n * k_bytes;
        out_dst_template->stride[1] = k_bytes;
        out_dst_template->stride[2] = 1;
        out_dst_template->layout_tag = src_w->layout_tag;
        out_dst_template->scale_ndim = 3;
        out_dst_template->scale_dtype = HG_I32;
        out_dst_template->scale_layout_tag = HG_LAYOUT_SF_TMA_PACKED;
        out_dst_template->scale_shape[0] = e;
        out_dst_template->scale_shape[1] = n;
        out_dst_template->scale_shape[2] = kw;
        out_dst_template->scale_shape[3] = 0;
        out_dst_template->scale_stride[0] = kw * ldm;
        out_dst_template->scale_stride[1] = 1;
        out_dst_template->scale_stride[2] = ldm;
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
    if (op_kind == HG_OP_GEMM_NT && src_w->ndim == 2 &&
        (src_w->dtype == HG_FP8_E4M3 || src_w->dtype == HG_MXFP4) &&
        src_w->scale_data != nullptr && src_w->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
        const int64_t n = src_w->shape[0];
        const int64_t k_bytes = src_w->shape[1];
        const int64_t k = (src_w->dtype == HG_MXFP4) ? (k_bytes * 2) : k_bytes;
        const int64_t kb = k / 32;
        const int64_t ldm = dst_w->scale_stride[1];
        if (!dst_w->data || !dst_w->scale_data) {
            return failf(HG_ERR_INVALID, "weight_repack: dst data/scale_data is null");
        }
        if (dst_w->data != src_w->data) {
            cudaError_t err = cudaMemcpyAsync(
                dst_w->data, src_w->data, static_cast<size_t>(n * k_bytes),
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
    if (op_kind == HG_OP_MOE_GROUPED_GEMM && src_w->ndim == 3 &&
        (src_w->dtype == HG_FP8_E4M3 || src_w->dtype == HG_MXFP4) &&
        src_w->scale_data != nullptr && src_w->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
        const int64_t e = src_w->shape[0];
        const int64_t n = src_w->shape[1];
        const int64_t k_bytes = src_w->shape[2];
        const int64_t k = (src_w->dtype == HG_MXFP4) ? (k_bytes * 2) : k_bytes;
        const int64_t kb = k / 32;
        const int64_t ldm = dst_w->scale_stride[2];
        if (!dst_w->data || !dst_w->scale_data) {
            return failf(HG_ERR_INVALID, "weight_repack: dst MoE data/scale_data is null");
        }
        if (dst_w->data != src_w->data) {
            cudaError_t err = cudaMemcpyAsync(
                dst_w->data, src_w->data,
                static_cast<size_t>(e) * static_cast<size_t>(n) * static_cast<size_t>(k_bytes),
                cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream));
            if (err != cudaSuccess) {
                return failf(HG_ERR_BACKEND, "weight_repack MoE memcpy failed: %s", cudaGetErrorString(err));
            }
        }
        const int64_t gran_n = (src_w->scale_shape[1] == n) ? 1 : 32;
        return launch_pack_sf_3d_to_tma_i32(
            src_w->scale_data, src_w->scale_dtype, e, n, kb, gran_n,
            src_w->scale_stride[0], src_w->scale_stride[1], src_w->scale_stride[2],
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

            launch_bf16_gemm_cached(ta, tb, td, static_cast<int>(m), static_cast<int>(n), static_cast<int>(k));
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
        auto opts_b = torch::TensorOptions()
            .dtype(b->dtype == HG_MXFP4 ? deep_gemm::kPackedFP4 : torch::kFloat8_e4m3fn)
            .device(cdev);
        auto opts_sf = torch::TensorOptions().dtype(torch::kInt).device(cdev);
        auto opts_d = torch::TensorOptions().dtype(d->dtype == HG_F32 ? torch::kFloat : torch::kBFloat16).device(cdev);

        torch::Tensor ta = torch::from_blob(a->data, {m, k}, {a->stride[0], a->stride[1]}, opts_fp8);
        torch::Tensor tb = torch::from_blob(b->data, {n, b->shape[1]}, {b->stride[0], b->stride[1]}, opts_b);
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

/* ========================================================================= *
 * OP-A2: MoE Grouped GEMM (Pure DeepGEMM SM100 M-Grouped Contiguous BF16)
 * ========================================================================= */

static int32_t b200_moe_grouped_gemm_workspace(const hg_tensor_t* x, const hg_tensor_t* w_gate_up,
                                               const hg_tensor_t* w_down, const hg_tensor_t* expert_offsets,
                                               const hg_tensor_t* out, size_t* out_bytes) {
    if (!out_bytes) return failf(HG_ERR_INVALID, "moe_grouped_gemm_workspace: out_bytes is null");
    int32_t rc = validate_moe(x, w_gate_up, w_down, expert_offsets, out);
    if (rc != HG_OK) return rc;
    *out_bytes = compute_moe_workspace(x, w_gate_up, w_down, nullptr);
    return HG_OK;
}

static int32_t b200_moe_grouped_gemm(const hg_tensor_t* x, const hg_tensor_t* w_gate_up,
                                     const hg_tensor_t* w_down, const hg_tensor_t* expert_offsets,
                                     hg_tensor_t* out, float swiglu_limit,
                                     void* workspace, size_t workspace_bytes, void* stream) {
    int32_t rc = validate_moe(x, w_gate_up, w_down, expert_offsets, out);
    if (rc != HG_OK) return rc;

    int64_t m_cap = 0;
    const size_t needed = compute_moe_workspace(x, w_gate_up, w_down, &m_cap);
    if (workspace_bytes < needed || workspace == nullptr) {
        return failf(HG_ERR_WORKSPACE, "moe_grouped_gemm: insufficient workspace (%zu < %zu)",
                     workspace_bytes, needed);
    }
    if (!g_jit_ready) {
        rc = b200_init_jit(nullptr);
        if (rc != HG_OK) return rc;
    }

    const int64_t total_tokens = x->shape[0];
    const int64_t hidden = x->shape[1];
    const int64_t num_experts = w_gate_up->shape[0];
    const int64_t inter2 = w_gate_up->shape[1];
    const int64_t inter = inter2 / 2;
    const bool is_quant = (x->dtype == HG_FP8_E4M3);
    const bool is_fp4 = (w_gate_up->dtype == HG_MXFP4);
    const bool interleaved = (w_gate_up->layout_tag == HG_LAYOUT_MOE_INTERLEAVED);
    const int expected_m = std::max<int>(1, static_cast<int>(ceil_div_i64(total_tokens, num_experts)));

    auto* base = static_cast<uint8_t*>(workspace);
    size_t off = 0;

    if (!is_quant) {
        off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
        void* x_pad_bf16 = base + off;
        off += static_cast<size_t>(m_cap) * static_cast<size_t>(hidden) * sizeof(uint16_t);

        off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
        void* gate_up_bf16 = base + off;
        off += static_cast<size_t>(m_cap) * static_cast<size_t>(inter2) * sizeof(uint16_t);

        off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
        void* act_bf16 = base + off;
        off += static_cast<size_t>(m_cap) * static_cast<size_t>(inter) * sizeof(uint16_t);

        off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
        void* out_pad_bf16 = base + off;
        off += static_cast<size_t>(m_cap) * static_cast<size_t>(hidden) * sizeof(uint16_t);

        off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
        auto* psum_layout = reinterpret_cast<int32_t*>(base + off);
        off += static_cast<size_t>(num_experts) * sizeof(int32_t);

        off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
        auto* orig_to_padded = reinterpret_cast<int32_t*>(base + off);

        rc = launch_moe_psum_scatter_cuda(x, expert_offsets, num_experts, g_moe_mk_align,
                                          x_pad_bf16, psum_layout, orig_to_padded, stream);
        if (rc != HG_OK) return rc;

        const int dev = c10::cuda::current_device();
        c10::cuda::CUDAStreamGuard guard(
            at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), dev));
        const torch::Device cdev(torch::kCUDA, static_cast<int16_t>(dev));

        try {
            auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(cdev);

            torch::Tensor t_x_pad = torch::from_blob(x_pad_bf16, {m_cap, hidden}, {hidden, 1}, opts_bf16);
            torch::Tensor t_w1 = torch::from_blob(
                w_gate_up->data, {num_experts, inter2, hidden},
                {w_gate_up->stride[0], w_gate_up->stride[1], w_gate_up->stride[2]}, opts_bf16);
            torch::Tensor t_gu = torch::from_blob(gate_up_bf16, {m_cap, inter2}, {inter2, 1}, opts_bf16);

            launch_m_grouped_bf16_psum_cached(
                t_x_pad, t_w1, t_gu, psum_layout,
                static_cast<int>(num_experts), static_cast<int>(m_cap),
                static_cast<int>(inter2), static_cast<int>(hidden), expected_m);

            rc = launch_moe_swiglu_active_cuda(gate_up_bf16, orig_to_padded, total_tokens, inter,
                                               interleaved, swiglu_limit, act_bf16, stream);
            if (rc != HG_OK) return rc;

            torch::Tensor t_act = torch::from_blob(act_bf16, {m_cap, inter}, {inter, 1}, opts_bf16);
            torch::Tensor t_w2 = torch::from_blob(
                w_down->data, {num_experts, hidden, inter},
                {w_down->stride[0], w_down->stride[1], w_down->stride[2]}, opts_bf16);
            torch::Tensor t_out_pad = torch::from_blob(out_pad_bf16, {m_cap, hidden}, {hidden, 1}, opts_bf16);

            launch_m_grouped_bf16_psum_cached(
                t_act, t_w2, t_out_pad, psum_layout,
                static_cast<int>(num_experts), static_cast<int>(m_cap),
                static_cast<int>(hidden), static_cast<int>(inter), expected_m);
        } catch (const std::exception& e) {
            return failf(HG_ERR_BACKEND, "moe_grouped_gemm DeepGEMM SM100 BF16 error: %s", e.what());
        }

        return launch_moe_unpad_active_cuda(out_pad_bf16, orig_to_padded, total_tokens, hidden, out, stream);
    }

    /* Quantized SM100 1D1D grouped MoE path: FP8xFP8 and FP8xMXFP4. */
    const int64_t kw_h = ceil_div_i64(hidden / 32, 4);
    const int64_t kw_i = ceil_div_i64(inter / 32, 4);

    off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
    void* x_pad_fp8 = base + off;
    off += static_cast<size_t>(m_cap) * static_cast<size_t>(hidden);

    off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
    auto* sfa_x_tma = reinterpret_cast<int32_t*>(base + off);
    off += static_cast<size_t>(m_cap) * static_cast<size_t>(kw_h) * sizeof(int32_t);

    off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
    void* gate_up_bf16 = base + off;
    off += static_cast<size_t>(m_cap) * static_cast<size_t>(inter2) * sizeof(uint16_t);

    off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
    void* act_fp8 = base + off;
    off += static_cast<size_t>(m_cap) * static_cast<size_t>(inter);

    off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
    auto* sfa_act_tma = reinterpret_cast<int32_t*>(base + off);
    off += static_cast<size_t>(m_cap) * static_cast<size_t>(kw_i) * sizeof(int32_t);

    off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
    void* out_pad_bf16 = base + off;
    off += static_cast<size_t>(m_cap) * static_cast<size_t>(hidden) * sizeof(uint16_t);

    off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
    auto* psum_layout = reinterpret_cast<int32_t*>(base + off);
    off += static_cast<size_t>(num_experts) * sizeof(int32_t);

    off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
    auto* orig_to_padded = reinterpret_cast<int32_t*>(base + off);
    off += static_cast<size_t>(total_tokens) * sizeof(int32_t);

    void* sfb_w1_ptr = w_gate_up->scale_data;
    int64_t ldm_w1 = w_gate_up->scale_stride[2];
    if (w_gate_up->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
        ldm_w1 = align_up_i64(inter2, 4);
        off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
        sfb_w1_ptr = base + off;
        off += static_cast<size_t>(num_experts) * static_cast<size_t>(kw_h) * static_cast<size_t>(ldm_w1) * sizeof(int32_t);
        const int64_t gran_w1 = (w_gate_up->scale_shape[1] == inter2) ? 1 : 32;
        rc = launch_pack_sf_3d_to_tma_i32(
            w_gate_up->scale_data, w_gate_up->scale_dtype, num_experts, inter2, hidden / 32, gran_w1,
            w_gate_up->scale_stride[0], w_gate_up->scale_stride[1], w_gate_up->scale_stride[2],
            static_cast<int32_t*>(sfb_w1_ptr), ldm_w1, stream);
        if (rc != HG_OK) return rc;
    }

    void* sfb_w2_ptr = w_down->scale_data;
    int64_t ldm_w2 = w_down->scale_stride[2];
    if (w_down->scale_layout_tag != HG_LAYOUT_SF_TMA_PACKED) {
        ldm_w2 = align_up_i64(hidden, 4);
        off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
        sfb_w2_ptr = base + off;
        const int64_t gran_w2 = (w_down->scale_shape[1] == hidden) ? 1 : 32;
        rc = launch_pack_sf_3d_to_tma_i32(
            w_down->scale_data, w_down->scale_dtype, num_experts, hidden, inter / 32, gran_w2,
            w_down->scale_stride[0], w_down->scale_stride[1], w_down->scale_stride[2],
            static_cast<int32_t*>(sfb_w2_ptr), ldm_w2, stream);
        if (rc != HG_OK) return rc;
    }

    /* 1. Scatter active FP8 tokens + pack x UE8M0 scales into TMA I32 + build psum_layout. */
    rc = launch_moe_psum_scatter_fp8_cuda(x, expert_offsets, num_experts, g_moe_mk_align, m_cap,
                                          x_pad_fp8, sfa_x_tma, psum_layout, orig_to_padded, stream);
    if (rc != HG_OK) return rc;

    const int dev = c10::cuda::current_device();
    c10::cuda::CUDAStreamGuard guard(
        at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), dev));
    const torch::Device cdev(torch::kCUDA, static_cast<int16_t>(dev));

    try {
        auto opts_fp8 = torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(cdev);
        auto opts_w = torch::TensorOptions()
            .dtype(is_fp4 ? deep_gemm::kPackedFP4 : torch::kFloat8_e4m3fn)
            .device(cdev);
        auto opts_sf = torch::TensorOptions().dtype(torch::kInt).device(cdev);
        auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(cdev);

        /* 2. Gate/Up grouped 1D1D GEMM (FP8xFP8 or FP8xMXFP4) -> BF16. */
        torch::Tensor t_x_pad = torch::from_blob(x_pad_fp8, {m_cap, hidden}, {hidden, 1}, opts_fp8);
        torch::Tensor t_sfa_x = torch::from_blob(sfa_x_tma, {m_cap, kw_h}, {1, m_cap}, opts_sf);
        torch::Tensor t_w1 = torch::from_blob(
            w_gate_up->data, {num_experts, inter2, w_gate_up->shape[2]},
            {w_gate_up->stride[0], w_gate_up->stride[1], w_gate_up->stride[2]}, opts_w);
        torch::Tensor t_sfb1 = torch::from_blob(sfb_w1_ptr, {num_experts, inter2, kw_h}, {kw_h * ldm_w1, 1, ldm_w1}, opts_sf);
        torch::Tensor t_gu = torch::from_blob(gate_up_bf16, {m_cap, inter2}, {inter2, 1}, opts_bf16);

        launch_m_grouped_fp8_fp4_psum_cached(
            t_x_pad, t_sfa_x, t_w1, t_sfb1, t_gu, psum_layout,
            static_cast<int>(num_experts), static_cast<int>(m_cap),
            static_cast<int>(inter2), static_cast<int>(hidden), expected_m);

        /* 3. Fused active-token SwiGLU + dynamic group-32 UE8M0 FP8 quantization + TMA scale pack. */
        rc = launch_moe_swiglu_quant_fp8_active_cuda(
            gate_up_bf16, orig_to_padded, total_tokens, m_cap, inter,
            interleaved, swiglu_limit, act_fp8, sfa_act_tma, stream);
        if (rc != HG_OK) return rc;

        /* 4. Down grouped 1D1D GEMM (FP8xFP8 or FP8xMXFP4) -> BF16. */
        torch::Tensor t_act = torch::from_blob(act_fp8, {m_cap, inter}, {inter, 1}, opts_fp8);
        torch::Tensor t_sfa_act = torch::from_blob(sfa_act_tma, {m_cap, kw_i}, {1, m_cap}, opts_sf);
        torch::Tensor t_w2 = torch::from_blob(
            w_down->data, {num_experts, hidden, w_down->shape[2]},
            {w_down->stride[0], w_down->stride[1], w_down->stride[2]}, opts_w);
        torch::Tensor t_sfb2 = torch::from_blob(sfb_w2_ptr, {num_experts, hidden, kw_i}, {kw_i * ldm_w2, 1, ldm_w2}, opts_sf);
        torch::Tensor t_out_pad = torch::from_blob(out_pad_bf16, {m_cap, hidden}, {hidden, 1}, opts_bf16);

        launch_m_grouped_fp8_fp4_psum_cached(
            t_act, t_sfa_act, t_w2, t_sfb2, t_out_pad, psum_layout,
            static_cast<int>(num_experts), static_cast<int>(m_cap),
            static_cast<int>(hidden), static_cast<int>(inter), expected_m);
    } catch (const std::exception& e) {
        return failf(HG_ERR_BACKEND, "moe_grouped_gemm DeepGEMM SM100 FP8/MXFP4 error: %s", e.what());
    }

    /* 5. Gather active padded rows back into [total_tokens, hidden]. */
    return launch_moe_unpad_active_cuda(out_pad_bf16, orig_to_padded, total_tokens, hidden, out, stream);
}

/* ========================================================================= *
 * OP-A4: Sparse Lightning Indexer Top-K (SM100 Tensor Core QK^T + DeepSelect)
 * ========================================================================= */

static int32_t b200_indexer_topk_workspace(const hg_indexer_args_t* args, size_t* out_bytes) {
    if (!out_bytes) return failf(HG_ERR_INVALID, "indexer_topk_workspace: out_bytes is null");
    int32_t rc = validate_indexer(args);
    if (rc != HG_OK) return rc;
    *out_bytes = compute_indexer_workspace(args, nullptr, nullptr, nullptr, nullptr);
    return HG_OK;
}

static int32_t b200_indexer_topk(const hg_indexer_args_t* args,
                                 void* workspace, size_t workspace_bytes, void* stream) {
    int32_t rc = validate_indexer(args);
    if (rc != HG_OK) return rc;

    bool use_tc = false;
    bool direct_scores = false;
    int64_t score_stride = 0;
    int64_t out_idx_stride = 0;
    const size_t needed = compute_indexer_workspace(args, &use_tc, &direct_scores, &score_stride, &out_idx_stride);
    if (workspace_bytes < needed || (needed > 0 && workspace == nullptr)) {
        return failf(HG_ERR_WORKSPACE, "indexer_topk: insufficient workspace (%zu < %zu)",
                     workspace_bytes, needed);
    }

    const int64_t sq = args->q->shape[0];
    const int64_t nh = args->q->shape[1];
    const int64_t hd = args->q->shape[2];
    const int64_t skv = args->k->shape[0];

    auto* base = static_cast<uint8_t*>(workspace);
    size_t off = 0;
    float* dots_f32 = nullptr;
    if (use_tc) {
        off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
        dots_f32 = reinterpret_cast<float*>(base + off);
        off += static_cast<size_t>(sq * nh * skv) * sizeof(float);
    }
    uint16_t* scores_buf = nullptr;
    if (direct_scores) {
        scores_buf = static_cast<uint16_t*>(args->scores->data);
    } else {
        off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
        scores_buf = reinterpret_cast<uint16_t*>(base + off);
        off += static_cast<size_t>(sq * score_stride) * sizeof(uint16_t);
    }
    off = static_cast<size_t>(align_up_i64(static_cast<int64_t>(off), 256));
    auto* out_idx_buf = reinterpret_cast<int32_t*>(base + off);

    if (use_tc) {
        if (!g_jit_ready) {
            rc = b200_init_jit(nullptr);
            if (rc != HG_OK) return rc;
        }
        const int dev = c10::cuda::current_device();
        c10::cuda::CUDAStreamGuard guard(
            at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), dev));
        const torch::Device cdev(torch::kCUDA, static_cast<int16_t>(dev));
        try {
            auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(cdev);
            auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat).device(cdev);
            torch::Tensor t_q = torch::from_blob(args->q->data, {sq * nh, hd}, {hd, 1}, opts_bf16);
            torch::Tensor t_k = torch::from_blob(args->k->data, {skv, hd}, {args->k->stride[0], 1}, opts_bf16);
            torch::Tensor t_dots = torch::from_blob(dots_f32, {sq * nh, skv}, {skv, 1}, opts_f32);
            launch_bf16_gemm_cached(t_q, t_k, t_dots,
                                    static_cast<int>(sq * nh), static_cast<int>(skv), static_cast<int>(hd));
        } catch (const std::exception& e) {
            return failf(HG_ERR_BACKEND, "indexer_topk DeepGEMM SM100 error: %s", e.what());
        }
        rc = launch_indexer_relu_reduce_cuda(args, dots_f32, scores_buf, score_stride, stream);
        if (rc != HG_OK) return rc;
    } else {
        rc = launch_indexer_scores_cuda(args, scores_buf, score_stride, stream);
        if (rc != HG_OK) return rc;
    }

    return b200_deepselect_topk_cuda(args, scores_buf, score_stride, direct_scores,
                                     out_idx_buf, out_idx_stride, stream);
}

/* ========================================================================= *
 * OP-B1: RMSNorm + Dynamic Block Quantization
 * ========================================================================= */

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

/* ========================================================================= *
 * OP-B2: KV Norm + YaRN RoPE + Paged KV Write
 * ========================================================================= */

static int32_t b200_kv_norm_rope_write_workspace(const hg_kv_norm_rope_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "kv_norm_rope_write_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_kv_norm_rope_write(const hg_kv_norm_rope_args_t* args,
                                       void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    return launch_kv_norm_rope_write_cuda(args, stream);
}

/* ========================================================================= *
 * OP-B3: MoE Router Gate
 * ========================================================================= */

static int32_t b200_moe_router_gate_workspace(const hg_moe_gate_args_t* args, size_t* out_bytes) {
    if (!out_bytes) return failf(HG_ERR_INVALID, "moe_router_gate_workspace: out_bytes is null");
    int32_t rc = validate_moe_router(args);
    if (rc != HG_OK) return rc;
    const int64_t t = args->x->shape[0];
    const int64_t e = args->weight->shape[0];
    *out_bytes = static_cast<size_t>(align_up_i64(t * e * static_cast<int64_t>(sizeof(float)), 256));
    return HG_OK;
}

static int32_t b200_moe_router_gate(const hg_moe_gate_args_t* args,
                                    void* workspace, size_t workspace_bytes, void* stream) {
    int32_t rc = validate_moe_router(args);
    if (rc != HG_OK) return rc;

    const int64_t t = args->x->shape[0];
    const int64_t h = args->x->shape[1];
    const int64_t e = args->weight->shape[0];
    const size_t needed = static_cast<size_t>(t * e) * sizeof(float);
    if (!workspace || workspace_bytes < needed) {
        return failf(HG_ERR_WORKSPACE, "moe_router_gate: insufficient workspace (%zu < %zu)",
                     workspace_bytes, needed);
    }

    auto* logits_f32 = static_cast<float*>(workspace);
    const bool use_tc_router = (t > 4) && (h % 64 == 0) && (e % 4 == 0) &&
                               args->x->stride[1] == 1 && (args->x->stride[0] % 8 == 0) &&
                               args->weight->stride[1] == 1 && (args->weight->stride[0] % 8 == 0);
    if (!use_tc_router) {
        rc = launch_router_gemv_f32_cuda(args->x, args->weight, logits_f32, stream);
        if (rc != HG_OK) return rc;
    } else {
        if (!g_jit_ready) {
            rc = b200_init_jit(nullptr);
            if (rc != HG_OK) return rc;
        }
        const int dev = c10::cuda::current_device();
        c10::cuda::CUDAStreamGuard guard(
            at::cuda::getStreamFromExternal(static_cast<cudaStream_t>(stream), dev));
        const torch::Device cdev(torch::kCUDA, static_cast<int16_t>(dev));
        try {
            auto opts_bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(cdev);
            auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat).device(cdev);
            torch::Tensor ta = torch::from_blob(
                args->x->data, {t, h}, {args->x->stride[0], args->x->stride[1]}, opts_bf16);
            torch::Tensor tb = torch::from_blob(
                args->weight->data, {e, h}, {args->weight->stride[0], args->weight->stride[1]}, opts_bf16);
            torch::Tensor td = torch::from_blob(logits_f32, {t, e}, {e, 1}, opts_f32);
            launch_bf16_gemm_cached(ta, tb, td, static_cast<int>(t), static_cast<int>(e), static_cast<int>(h));
        } catch (const std::exception& ex) {
            return failf(HG_ERR_BACKEND, "moe_router_gate DeepGEMM error: %s", ex.what());
        }
    }

    return launch_router_softplus_topk_cuda(logits_f32, args, stream);
}

/* ========================================================================= *
 * OP-B4: mHC Mixing & Sinkhorn-20
 * ========================================================================= */

static int32_t b200_mhc_pre_mix_workspace(const hg_mhc_pre_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "mhc_pre_mix_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_mhc_pre_mix(const hg_mhc_pre_args_t* args,
                                void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    return launch_mhc_pre_mix_cuda(args, stream);
}

static int32_t b200_mhc_post_mix_workspace(const hg_mhc_post_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "mhc_post_mix_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_mhc_post_mix(const hg_mhc_post_args_t* args,
                                 void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    return launch_mhc_post_mix_cuda(args, stream);
}

/* ========================================================================= *
 * OP-B5: Device Sampling & Greedy Top-2
 * ========================================================================= */

static int32_t b200_sampling_top2_workspace(const hg_sampling_top2_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "sampling_top2_workspace: null pointer");
    *out_bytes = compute_sampling_top2_workspace(args);
    return HG_OK;
}

static int32_t b200_sampling_top2(const hg_sampling_top2_args_t* args,
                                  void* workspace, size_t workspace_bytes, void* stream) {
    return launch_sampling_top2_cuda(args, workspace, workspace_bytes, stream);
}

static int32_t b200_sampling_sample_workspace(const hg_sampling_sample_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "sampling_sample_workspace: null pointer");
    *out_bytes = compute_sampling_sample_workspace(args);
    return HG_OK;
}

static int32_t b200_sampling_sample(const hg_sampling_sample_args_t* args,
                                    void* workspace, size_t workspace_bytes, void* stream) {
    return launch_sampling_sample_cuda(args, workspace, workspace_bytes, stream);
}

/* ========================================================================= *
 * Phase 2 Extension Operators: OP-C1 (Engram), OP-C2 (Draft), OP-C3 (Vision)
 * ========================================================================= */

static int32_t b200_engram_gate_workspace(const hg_engram_gate_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "engram_gate_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_engram_gate(const hg_engram_gate_args_t* args,
                                void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    return launch_engram_gate_cuda(args, stream);
}

static int32_t b200_draft_confidence_workspace(const hg_draft_confidence_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "draft_confidence_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_draft_confidence(const hg_draft_confidence_args_t* args,
                                     void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    return launch_draft_confidence_cuda(args, stream);
}

static int32_t b200_vision_rope_2d_workspace(const hg_vision_rope_2d_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "vision_rope_2d_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_vision_rope_2d(const hg_vision_rope_2d_args_t* args,
                                   void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    return launch_vision_rope_2d_cuda(args, stream);
}

static int32_t b200_vision_attn_varlen_workspace(const hg_vision_attn_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "vision_attn_varlen_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_vision_attn_varlen(const hg_vision_attn_args_t* args,
                                       void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    return launch_vision_attn_varlen_cuda(args, stream);
}

/* ========================================================================= *
 * Phase 2 Video Model Extensions (OP-C4..C9)
 * ========================================================================= */

static int32_t b200_adaln_modulate_workspace(const hg_adaln_modulate_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "adaln_modulate_workspace: null pointer");
    if (!args->x || !args->mod_table || !args->indices || !args->out) {
        return failf(HG_ERR_INVALID, "adaln_modulate_workspace: null required tensor");
    }
    if (args->x->ndim != 2 || args->out->ndim != 2 || args->mod_table->ndim != 2 || args->indices->ndim != 1) {
        return failf(HG_ERR_SHAPE, "adaln_modulate_workspace: invalid tensor rank");
    }
    const int64_t rows = args->x->shape[0];
    const int64_t hidden = args->x->shape[1];
    if (args->out->shape[0] != rows || args->out->shape[1] != hidden || args->indices->shape[0] != rows ||
        args->shift_col_offset < 0 || args->scale_col_offset < 0 ||
        args->shift_col_offset + hidden > args->mod_table->shape[1] ||
        args->scale_col_offset + hidden > args->mod_table->shape[1]) {
        return failf(HG_ERR_SHAPE, "adaln_modulate_workspace: shape or column offset mismatch");
    }
    if (args->x->dtype != HG_BF16 || args->out->dtype != HG_BF16 ||
        args->mod_table->dtype != HG_BF16 || args->indices->dtype != HG_I32) {
        return failf(HG_ERR_UNSUPPORTED, "adaln_modulate_workspace: expects BF16 and I32");
    }
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_adaln_modulate(const hg_adaln_modulate_args_t* args,
                                   void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    size_t req = 0;
    int32_t st = b200_adaln_modulate_workspace(args, &req);
    if (st != HG_OK) return st;
    return launch_adaln_modulate_cuda(args, stream);
}

static int32_t b200_adaln_gate_residual_workspace(const hg_adaln_gate_residual_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "adaln_gate_residual_workspace: null pointer");
    if (!args->residual || !args->other || !args->mod_table || !args->indices || !args->out) {
        return failf(HG_ERR_INVALID, "adaln_gate_residual_workspace: null required tensor");
    }
    const int64_t rows = args->residual->shape[0];
    const int64_t hidden = args->residual->shape[1];
    if (args->residual->ndim != 2 || args->other->ndim != 2 || args->out->ndim != 2 ||
        args->mod_table->ndim != 2 || args->indices->ndim != 1 ||
        args->other->shape[0] != rows || args->other->shape[1] != hidden ||
        args->out->shape[0] != rows || args->out->shape[1] != hidden ||
        args->indices->shape[0] != rows ||
        args->gate_col_offset < 0 || args->gate_col_offset + hidden > args->mod_table->shape[1]) {
        return failf(HG_ERR_SHAPE, "adaln_gate_residual_workspace: shape mismatch");
    }
    if (args->residual->dtype != HG_BF16 || args->other->dtype != HG_BF16 ||
        args->mod_table->dtype != HG_BF16 || args->out->dtype != HG_BF16 ||
        args->indices->dtype != HG_I32) {
        return failf(HG_ERR_UNSUPPORTED, "adaln_gate_residual_workspace: expects BF16 and I32");
    }
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_adaln_gate_residual(const hg_adaln_gate_residual_args_t* args,
                                        void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    size_t req = 0;
    int32_t st = b200_adaln_gate_residual_workspace(args, &req);
    if (st != HG_OK) return st;
    return launch_adaln_gate_residual_cuda(args, stream);
}

static int32_t b200_qknorm_rope_3d_workspace(const hg_qknorm_rope_3d_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "qknorm_rope_3d_workspace: null pointer");
    if (!args->q || !args->k || !args->cos_sin_cache || !args->positions || !args->q_out || !args->k_out) {
        return failf(HG_ERR_INVALID, "qknorm_rope_3d_workspace: null required tensor");
    }
    if (args->q->ndim != 3 || args->k->ndim != 3 || args->q_out->ndim != 3 || args->k_out->ndim != 3 ||
        args->cos_sin_cache->ndim != 2 || args->positions->ndim != 1) {
        return failf(HG_ERR_SHAPE, "qknorm_rope_3d_workspace: invalid rank");
    }
    const int64_t tokens = args->q->shape[0];
    const int64_t hd = args->q->shape[2];
    if (args->k->shape[0] != tokens || args->k->shape[2] != hd ||
        args->q_out->shape[0] != tokens || args->q_out->shape[1] != args->q->shape[1] || args->q_out->shape[2] != hd ||
        args->k_out->shape[0] != tokens || args->k_out->shape[1] != args->k->shape[1] || args->k_out->shape[2] != hd ||
        args->positions->shape[0] != tokens ||
        args->rot_dim < 0 || (args->rot_dim & 1) != 0 || args->rot_dim > hd ||
        args->cos_sin_cache->shape[1] != args->rot_dim) {
        return failf(HG_ERR_SHAPE, "qknorm_rope_3d_workspace: shape mismatch");
    }
    if (args->q->dtype != HG_BF16 || args->k->dtype != HG_BF16 ||
        args->q_out->dtype != HG_BF16 || args->k_out->dtype != HG_BF16 ||
        args->cos_sin_cache->dtype != HG_BF16 || args->positions->dtype != HG_I32) {
        return failf(HG_ERR_UNSUPPORTED, "qknorm_rope_3d_workspace: expects BF16 and I32");
    }
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_qknorm_rope_3d(const hg_qknorm_rope_3d_args_t* args,
                                   void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    size_t req = 0;
    int32_t st = b200_qknorm_rope_3d_workspace(args, &req);
    if (st != HG_OK) return st;
    return launch_qknorm_rope_3d_cuda(args, stream);
}

static int32_t b200_dit_attn_varlen_workspace(const hg_dit_attn_varlen_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "dit_attn_varlen_workspace: null pointer");
    if (!args->q || !args->k || !args->v || !args->cu_seqlens || !args->out) {
        return failf(HG_ERR_INVALID, "dit_attn_varlen_workspace: null required tensor");
    }
    if (args->q->ndim != 3 || args->k->ndim != 3 || args->v->ndim != 3 ||
        args->out->ndim != 3 || args->cu_seqlens->ndim != 1) {
        return failf(HG_ERR_SHAPE, "dit_attn_varlen_workspace: invalid rank");
    }
    const int64_t total = args->q->shape[0];
    const int64_t hq = args->q->shape[1];
    const int64_t hkv = args->k->shape[1];
    const int64_t hd = args->q->shape[2];
    if (args->k->shape[0] != total || args->v->shape[0] != total || args->out->shape[0] != total ||
        args->v->shape[1] != hkv || args->out->shape[1] != hq ||
        args->k->shape[2] != hd || args->v->shape[2] != hd || args->out->shape[2] != hd ||
        hkv <= 0 || (hq % hkv) != 0) {
        return failf(HG_ERR_SHAPE, "dit_attn_varlen_workspace: shape or GQA mismatch");
    }
    const bool qkv_ok = (args->q->dtype == HG_BF16 && args->k->dtype == HG_BF16 && args->v->dtype == HG_BF16) ||
                        (args->q->dtype == HG_FP8_E4M3 && args->k->dtype == HG_FP8_E4M3 && args->v->dtype == HG_FP8_E4M3);
    if (!qkv_ok || args->out->dtype != HG_BF16 || args->cu_seqlens->dtype != HG_I32) {
        return failf(HG_ERR_UNSUPPORTED, "dit_attn_varlen_workspace: expects BF16/FP8 QKV, BF16 out, I32 cu_seqlens");
    }
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_dit_attn_varlen(const hg_dit_attn_varlen_args_t* args,
                                    void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    size_t req = 0;
    int32_t st = b200_dit_attn_varlen_workspace(args, &req);
    if (st != HG_OK) return st;
    return launch_dit_attn_varlen_cuda(args, stream);
}

static int32_t b200_ulysses_pack_qkv_workspace(const hg_ulysses_pack_qkv_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "ulysses_pack_qkv_workspace: null pointer");
    if (!args->q || !args->k || !args->v || !args->packed_out || args->world_size <= 0) {
        return failf(HG_ERR_INVALID, "ulysses_pack_qkv_workspace: invalid argument");
    }
    if (args->q->ndim != 3 || args->k->ndim != 3 || args->v->ndim != 3 ||
        args->k->shape[0] != args->q->shape[0] || args->k->shape[1] != args->q->shape[1] ||
        args->k->shape[2] != args->q->shape[2] ||
        args->v->shape[0] != args->q->shape[0] || args->v->shape[1] != args->q->shape[1] ||
        args->v->shape[2] != args->q->shape[2] ||
        (args->q->shape[1] % args->world_size) != 0) {
        return failf(HG_ERR_SHAPE, "ulysses_pack_qkv_workspace: shape mismatch");
    }
    if (args->q->dtype != HG_BF16 || args->k->dtype != HG_BF16 ||
        args->v->dtype != HG_BF16 || args->packed_out->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "ulysses_pack_qkv_workspace: expects BF16");
    }
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_ulysses_pack_qkv(const hg_ulysses_pack_qkv_args_t* args,
                                     void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    size_t req = 0;
    int32_t st = b200_ulysses_pack_qkv_workspace(args, &req);
    if (st != HG_OK) return st;
    return launch_ulysses_pack_qkv_cuda(args, stream);
}

static int32_t b200_ulysses_merge_heads_workspace(const hg_ulysses_merge_heads_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "ulysses_merge_heads_workspace: null pointer");
    if (!args->recv_buf || !args->out || args->world_size <= 0) {
        return failf(HG_ERR_INVALID, "ulysses_merge_heads_workspace: invalid argument");
    }
    if (args->recv_buf->ndim != 4 || args->out->ndim != 3 ||
        args->recv_buf->shape[0] != args->world_size ||
        args->out->shape[0] != args->recv_buf->shape[1] ||
        args->out->shape[1] != args->recv_buf->shape[0] * args->recv_buf->shape[2] ||
        args->out->shape[2] != args->recv_buf->shape[3]) {
        return failf(HG_ERR_SHAPE, "ulysses_merge_heads_workspace: shape mismatch");
    }
    if (args->recv_buf->dtype != HG_BF16 || args->out->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "ulysses_merge_heads_workspace: expects BF16");
    }
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_ulysses_merge_heads(const hg_ulysses_merge_heads_args_t* args,
                                        void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    size_t req = 0;
    int32_t st = b200_ulysses_merge_heads_workspace(args, &req);
    if (st != HG_OK) return st;
    return launch_ulysses_merge_heads_cuda(args, stream);
}

static int32_t b200_swiglu_quant_workspace(const hg_swiglu_quant_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "swiglu_quant_workspace: null pointer");
    if (!args->gate_up || !args->out) return failf(HG_ERR_INVALID, "swiglu_quant_workspace: null tensor");
    if (args->gate_up->ndim != 2 || args->out->ndim != 2 ||
        args->out->shape[0] != args->gate_up->shape[0] ||
        args->gate_up->shape[1] != 2 * args->out->shape[1]) {
        return failf(HG_ERR_SHAPE, "swiglu_quant_workspace: shape mismatch");
    }
    if (args->gate_up->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "swiglu_quant_workspace: gate_up must be BF16");
    }
    if (args->out->dtype == HG_FP8_E4M3) {
        if (!args->out_scale || args->out_scale->dtype != HG_UE8M0 || args->group_size != 32 ||
            (args->out->shape[1] % 32) != 0) {
            return failf(HG_ERR_SHAPE, "swiglu_quant_workspace: FP8 requires UE8M0 scale and group_size=32");
        }
    } else if (args->out->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "swiglu_quant_workspace: out must be BF16 or FP8_E4M3");
    }
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_swiglu_quant(const hg_swiglu_quant_args_t* args,
                                 void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    size_t req = 0;
    int32_t st = b200_swiglu_quant_workspace(args, &req);
    if (st != HG_OK) return st;
    return launch_swiglu_quant_cuda(args, stream);
}

static int32_t b200_temporal_groupnorm_silu_workspace(const hg_temporal_groupnorm_silu_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "temporal_groupnorm_silu_workspace: null pointer");
    if (!args->x || !args->out) return failf(HG_ERR_INVALID, "temporal_groupnorm_silu_workspace: null tensor");
    if (args->x->ndim != 3 || args->out->ndim != 3 || args->num_groups <= 0 ||
        args->out->shape[0] != args->x->shape[0] || args->out->shape[1] != args->x->shape[1] ||
        args->out->shape[2] != args->x->shape[2] || (args->x->shape[1] % args->num_groups) != 0) {
        return failf(HG_ERR_SHAPE, "temporal_groupnorm_silu_workspace: shape or group mismatch");
    }
    if ((args->x->dtype != HG_F32 && args->x->dtype != HG_BF16) || args->out->dtype != args->x->dtype) {
        return failf(HG_ERR_UNSUPPORTED, "temporal_groupnorm_silu_workspace: expects matching F32 or BF16");
    }
    *out_bytes = 0;
    return HG_OK;
}

static int32_t b200_temporal_groupnorm_silu(const hg_temporal_groupnorm_silu_args_t* args,
                                            void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    size_t req = 0;
    int32_t st = b200_temporal_groupnorm_silu_workspace(args, &req);
    if (st != HG_OK) return st;
    return launch_temporal_groupnorm_silu_cuda(args, stream);
}

/* ========================================================================= *
 * Unified Vtable (All 5 Phase 0 Primitives + All 10 Phase 1 Operators)
 * ========================================================================= */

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

    .moe_grouped_gemm_workspace = b200_moe_grouped_gemm_workspace,
    .moe_grouped_gemm = b200_moe_grouped_gemm,

    .mla_prefill_workspace = b200_mla_workspace_impl,
    .mla_prefill = b200_mla_run_impl,
    .mla_decode_workspace = b200_mla_workspace_impl,
    .mla_decode = b200_mla_run_impl,

    .indexer_topk_workspace = b200_indexer_topk_workspace,
    .indexer_topk = b200_indexer_topk,
    .candidate_chain_workspace = b200_candidate_chain_workspace_impl,
    .candidate_chain = b200_candidate_chain_run_impl,

    .ep_create = b200_ep_create,
    .ep_destroy = b200_ep_destroy,
    .ep_selftest = b200_ep_selftest,
    .ep_dispatch_workspace = b200_ep_dispatch_workspace,
    .ep_dispatch = b200_ep_dispatch,
    .ep_combine_workspace = b200_ep_combine_workspace,
    .ep_combine = b200_ep_combine,

    .rmsnorm_quant_workspace = b200_rmsnorm_quant_workspace,
    .rmsnorm_quant = b200_rmsnorm_quant,

    .kv_norm_rope_write_workspace = b200_kv_norm_rope_write_workspace,
    .kv_norm_rope_write = b200_kv_norm_rope_write,

    .moe_router_gate_workspace = b200_moe_router_gate_workspace,
    .moe_router_gate = b200_moe_router_gate,

    .mhc_pre_mix_workspace = b200_mhc_pre_mix_workspace,
    .mhc_pre_mix = b200_mhc_pre_mix,
    .mhc_post_mix_workspace = b200_mhc_post_mix_workspace,
    .mhc_post_mix = b200_mhc_post_mix,

    .sampling_top2_workspace = b200_sampling_top2_workspace,
    .sampling_top2 = b200_sampling_top2,
    .sampling_sample_workspace = b200_sampling_sample_workspace,
    .sampling_sample = b200_sampling_sample,

    .engram_gate_workspace = b200_engram_gate_workspace,
    .engram_gate = b200_engram_gate,
    .draft_confidence_workspace = b200_draft_confidence_workspace,
    .draft_confidence = b200_draft_confidence,
    .vision_rope_2d_workspace = b200_vision_rope_2d_workspace,
    .vision_rope_2d = b200_vision_rope_2d,
    .vision_attn_varlen_workspace = b200_vision_attn_varlen_workspace,
    .vision_attn_varlen = b200_vision_attn_varlen,

    .adaln_modulate_workspace = b200_adaln_modulate_workspace,
    .adaln_modulate = b200_adaln_modulate,
    .adaln_gate_residual_workspace = b200_adaln_gate_residual_workspace,
    .adaln_gate_residual = b200_adaln_gate_residual,
    .qknorm_rope_3d_workspace = b200_qknorm_rope_3d_workspace,
    .qknorm_rope_3d = b200_qknorm_rope_3d,
    .dit_attn_varlen_workspace = b200_dit_attn_varlen_workspace,
    .dit_attn_varlen = b200_dit_attn_varlen,
    .ulysses_pack_qkv_workspace = b200_ulysses_pack_qkv_workspace,
    .ulysses_pack_qkv = b200_ulysses_pack_qkv,
    .ulysses_a2a_workspace = b200_ulysses_a2a_workspace,
    .ulysses_a2a = b200_ulysses_a2a,
    .ulysses_merge_heads_workspace = b200_ulysses_merge_heads_workspace,
    .ulysses_merge_heads = b200_ulysses_merge_heads,
    .swiglu_quant_workspace = b200_swiglu_quant_workspace,
    .swiglu_quant = b200_swiglu_quant,
    .temporal_groupnorm_silu_workspace = b200_temporal_groupnorm_silu_workspace,
    .temporal_groupnorm_silu = b200_temporal_groupnorm_silu,
};

}  // namespace hg_b200

extern "C" const hg_vtable_t* hg_get_vtable(uint32_t abi_version) {
    if (abi_version != HG_ABI_VERSION) {
        return nullptr;
    }
    return &hg_b200::kB200Vtable;
}
