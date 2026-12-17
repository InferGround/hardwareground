#include "hg_b200_common.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace hg_b200 {

namespace {

bool mkdir_p(const std::string& dir) {
    if (dir.empty()) return false;
    std::string cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' || i + 1 == dir.size()) {
            if (cur.size() > 1) {
                ::mkdir(cur.c_str(), 0755);
            }
        }
    }
    struct stat st {};
    return ::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool write_file_atomic(const std::string& path, const void* data, size_t bytes) {
    std::string tmp = path + ".tmp." + std::to_string(::getpid());
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) return false;
        if (bytes > 0) {
            ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
            if (!ofs.good()) return false;
        }
        ofs.flush();
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

bool read_file_when_ready(const std::string& path, int32_t timeout_ms, std::vector<uint8_t>* out) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (true) {
        struct stat st {};
        if (::stat(path.c_str(), &st) == 0) {
            std::ifstream ifs(path, std::ios::binary);
            if (ifs.is_open()) {
                out->resize(static_cast<size_t>(st.st_size));
                if (st.st_size > 0) {
                    ifs.read(reinterpret_cast<char*>(out->data()), st.st_size);
                }
                if (ifs.good() || ifs.eof()) return true;
            }
        }
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

void cleanup_session_dir_on_destroy(const std::string& session_dir,
                                    int32_t rank,
                                    int32_t num_ranks,
                                    const std::vector<std::string>& created_files) {
    if (session_dir.empty()) {
        return;
    }
    if (num_ranks <= 1) {
        for (const auto& f : created_files) {
            ::unlink(f.c_str());
        }
        ::rmdir(session_dir.c_str());
        return;
    }

    uint8_t marker = 1;
    std::string my_leave = session_dir + "/leave_r" + std::to_string(rank) + ".bin";
    if (!write_file_atomic(my_leave, &marker, sizeof(marker))) {
        return;
    }

    for (int32_t r = 0; r < num_ranks; ++r) {
        std::string p = session_dir + "/leave_r" + std::to_string(r) + ".bin";
        struct stat st {};
        if (::stat(p.c_str(), &st) != 0) {
            return;
        }
    }

    std::vector<std::string> non_leave;
    std::vector<std::string> leave_files;
    DIR* dir = ::opendir(session_dir.c_str());
    if (dir != nullptr) {
        while (struct dirent* ent = ::readdir(dir)) {
            const char* name = ent->d_name;
            if (std::strcmp(name, ".") == 0 || std::strcmp(name, "..") == 0) {
                continue;
            }
            std::string full = session_dir + "/" + name;
            if (std::strncmp(name, "leave_r", 7) == 0) {
                leave_files.push_back(std::move(full));
            } else {
                non_leave.push_back(std::move(full));
            }
        }
        ::closedir(dir);
    }
    for (const auto& f : non_leave) {
        ::unlink(f.c_str());
    }
    for (const auto& f : leave_files) {
        ::unlink(f.c_str());
    }
    ::rmdir(session_dir.c_str());
}

struct EpIpcRecord {
    int32_t device_id;
    int32_t reserved;
    uint64_t comb_offset_bytes;
    cudaIpcMemHandle_t handle;
};

struct EpMetaEntry {
    int32_t local_expert;
    int32_t src_rank;
    int32_t src_token;
    int32_t slot;
};

struct EpDispatchTask {
    int32_t exp_row;
    int32_t src_rank;
    int32_t src_token;
    int32_t global_expert;
};

struct EpCombRecord {
    int32_t src_rank;
    int32_t src_token;
    int32_t slot;
};

struct EpCombSource {
    int32_t peer_rank;
    int32_t peer_row;
};

struct EpContext {
    std::string session_dir;
    std::string tag;
    int32_t num_ranks = 1;
    int32_t rank = 0;
    int32_t device_id = 0;
    int32_t num_experts = 0;
    int32_t num_topk = 0;
    int32_t hidden = 0;
    int32_t max_tokens_per_rank = 0;
    int32_t max_comb_rows = 0;
    int32_t expert_alignment = 128;
    int32_t timeout_ms = 30000;
    int64_t dispatch_epoch = 0;
    int64_t combine_epoch = 0;
    int64_t ulysses_epoch = 0;

    /* Device IPC staging buffer and peer mappings. */
    void* d_ipc_base = nullptr;
    size_t ipc_total_bytes = 0;
    size_t comb_offset_bytes = 0;
    std::vector<void*> peer_ipc_bases;
    std::vector<float*> peer_send_ptrs;
    std::vector<float*> peer_comb_ptrs;
    float** d_peer_send_ptrs = nullptr;
    float** d_peer_comb_ptrs = nullptr;

    /* Reusable scratch device buffers for task tables. */
    EpDispatchTask* d_disp_tasks = nullptr;
    size_t d_disp_tasks_cap = 0;
    int32_t* d_pack_rows = nullptr;
    size_t d_pack_rows_cap = 0;
    EpCombSource* d_comb_sources = nullptr;
    size_t d_comb_sources_cap = 0;

    /* Per-dispatch metadata retained for subsequent combine. */
    std::vector<EpMetaEntry> expanded_meta;
    std::vector<int32_t> row_to_expanded_idx;
    std::vector<std::string> created_files;
};

/* ========================================================================= *
 * CUDA Kernels for NVLink P2P Dispatch & Combine
 * ========================================================================= */

__device__ __forceinline__ float ep_read_elem(const void* data, int32_t dtype, int64_t idx) {
    if (dtype == HG_BF16) {
        const uint16_t bits = static_cast<const uint16_t*>(data)[idx];
        return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
    }
    return static_cast<const float*>(data)[idx];
}

__device__ __forceinline__ void ep_write_elem(void* data, int32_t dtype, int64_t idx, float val) {
    if (dtype == HG_BF16) {
        const __nv_bfloat16 b = __float2bfloat16_rn(val);
        static_cast<uint16_t*>(data)[idx] = *reinterpret_cast<const uint16_t*>(&b);
    } else {
        static_cast<float*>(data)[idx] = val;
    }
}

__global__ void ep_stage_send_x_kernel(
    const void* __restrict__ src_x,
    int32_t src_dtype,
    int64_t src_s0,
    int64_t src_s1,
    float* __restrict__ dst_send_x,
    int32_t tokens,
    int32_t hidden) {
    const int32_t t = blockIdx.x;
    if (t >= tokens) return;
    float* drow = dst_send_x + static_cast<int64_t>(t) * hidden;
    for (int32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        drow[h] = ep_read_elem(src_x, src_dtype, static_cast<int64_t>(t) * src_s0 + static_cast<int64_t>(h) * src_s1);
    }
}

__global__ void ep_zero_dispatch_outputs_kernel(
    void* __restrict__ recv_x,
    int32_t recv_dtype,
    int64_t recv_s0,
    int64_t recv_s1,
    int32_t* __restrict__ recv_topk_idx,
    int64_t ridx_s0,
    int64_t ridx_s1,
    int32_t cur_rows,
    int32_t hidden,
    int32_t topk) {
    const int32_t r = blockIdx.x;
    if (r >= cur_rows) return;
    for (int32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        ep_write_elem(recv_x, recv_dtype, static_cast<int64_t>(r) * recv_s0 + static_cast<int64_t>(h) * recv_s1, 0.0f);
    }
    for (int32_t s = threadIdx.x; s < topk; s += blockDim.x) {
        recv_topk_idx[static_cast<int64_t>(r) * ridx_s0 + static_cast<int64_t>(s) * ridx_s1] = -1;
    }
}

__global__ void ep_p2p_dispatch_gather_kernel(
    float* const* __restrict__ peer_send_ptrs,
    const EpDispatchTask* __restrict__ tasks,
    int32_t num_tasks,
    int32_t hidden,
    void* __restrict__ recv_x,
    int32_t recv_dtype,
    int64_t recv_s0,
    int64_t recv_s1,
    int32_t* __restrict__ recv_topk_idx,
    int64_t ridx_s0) {
    const int32_t i = blockIdx.x;
    if (i >= num_tasks) return;
    const EpDispatchTask task = tasks[i];
    const float* __restrict__ src_row =
        peer_send_ptrs[task.src_rank] + static_cast<int64_t>(task.src_token) * hidden;
    const int64_t dst_base = static_cast<int64_t>(task.exp_row) * recv_s0;

    if (recv_dtype == HG_F32 && recv_s1 == 1) {
        float* __restrict__ drow = static_cast<float*>(recv_x) + dst_base;
        const int32_t h4 = hidden >> 2;
        const auto* s4 = reinterpret_cast<const float4*>(src_row);
        auto* d4 = reinterpret_cast<float4*>(drow);
        for (int32_t j = threadIdx.x; j < h4; j += blockDim.x) {
            d4[j] = s4[j];
        }
        for (int32_t h = (h4 << 2) + threadIdx.x; h < hidden; h += blockDim.x) {
            drow[h] = src_row[h];
        }
    } else {
        for (int32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
            ep_write_elem(recv_x, recv_dtype, dst_base + static_cast<int64_t>(h) * recv_s1, src_row[h]);
        }
    }
    if (threadIdx.x == 0) {
        recv_topk_idx[static_cast<int64_t>(task.exp_row) * ridx_s0] = task.global_expert;
    }
}

__global__ void ep_pack_combine_kernel(
    const void* __restrict__ expert_out,
    int32_t out_dtype,
    int64_t out_s0,
    int64_t out_s1,
    const int32_t* __restrict__ row_to_expanded_idx,
    int32_t count,
    int32_t hidden,
    float* __restrict__ dst_comb_x) {
    const int32_t i = blockIdx.x;
    if (i >= count) return;
    const int32_t exp_row = row_to_expanded_idx[i];
    float* drow = dst_comb_x + static_cast<int64_t>(i) * hidden;
    const int64_t sbase = static_cast<int64_t>(exp_row) * out_s0;
    for (int32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        drow[h] = ep_read_elem(expert_out, out_dtype, sbase + static_cast<int64_t>(h) * out_s1);
    }
}

__global__ void ep_p2p_combine_gather_kernel(
    float* const* __restrict__ peer_comb_ptrs,
    const EpCombSource* __restrict__ sources,
    const void* __restrict__ topk_weights,
    int32_t w_dtype,
    int64_t w_s0,
    int64_t w_s1,
    const void* __restrict__ bias,
    int32_t bias_dtype,
    int32_t bias_ndim,
    int64_t bias_s0,
    int64_t bias_s1,
    void* __restrict__ out_tokens,
    int32_t out_dtype,
    int64_t out_s0,
    int64_t out_s1,
    int32_t my_tokens,
    int32_t topk,
    int32_t hidden) {
    const int32_t t = blockIdx.x;
    if (t >= my_tokens) return;
    const EpCombSource* tok_src = sources + static_cast<int64_t>(t) * topk;

    for (int32_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        double acc = 0.0;
        for (int32_t s = 0; s < topk; ++s) {
            const EpCombSource src = tok_src[s];
            if (src.peer_rank >= 0 && src.peer_row >= 0) {
                const double w = static_cast<double>(
                    ep_read_elem(topk_weights, w_dtype, static_cast<int64_t>(t) * w_s0 + static_cast<int64_t>(s) * w_s1));
                const float v = peer_comb_ptrs[src.peer_rank][static_cast<int64_t>(src.peer_row) * hidden + h];
                acc += w * static_cast<double>(v);
            }
        }
        if (bias != nullptr) {
            const int64_t boff = (bias_ndim == 1)
                                     ? (static_cast<int64_t>(h) * bias_s0)
                                     : (static_cast<int64_t>(t) * bias_s0 + static_cast<int64_t>(h) * bias_s1);
            acc += static_cast<double>(ep_read_elem(bias, bias_dtype, boff));
        }
        ep_write_elem(out_tokens, out_dtype,
                      static_cast<int64_t>(t) * out_s0 + static_cast<int64_t>(h) * out_s1,
                      static_cast<float>(acc));
    }
}

__global__ void ep_p2p_selftest_kernel(float* const* __restrict__ peer_send_ptrs, int32_t num_ranks, float* out_sum) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float s = 0.0f;
        for (int32_t r = 0; r < num_ranks; ++r) {
            s += peer_send_ptrs[r][0];
        }
        *out_sum = s;
    }
}

int32_t ensure_device_buf(void** ptr, size_t* cap_bytes, size_t need_bytes) {
    if (*cap_bytes >= need_bytes) return HG_OK;
    if (*ptr != nullptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
        *cap_bytes = 0;
    }
    const size_t alloc_bytes = std::max<size_t>(need_bytes, 4096);
    cudaError_t err = cudaMalloc(ptr, alloc_bytes);
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "ep: cudaMalloc(%zu) failed: %s", alloc_bytes, cudaGetErrorString(err));
    }
    *cap_bytes = alloc_bytes;
    return HG_OK;
}

}  // namespace

int32_t b200_ep_create(const hg_ep_config_t* cfg, hg_ep_handle_t* out_handle) {
    if (!cfg || !out_handle) {
        return failf(HG_ERR_INVALID, "ep_create: null config or out_handle");
    }
    if (cfg->num_ranks <= 0 || cfg->rank < 0 || cfg->rank >= cfg->num_ranks ||
        cfg->num_experts <= 0 || (cfg->num_experts % cfg->num_ranks) != 0 ||
        cfg->num_topk <= 0 || cfg->hidden <= 0) {
        return failf(HG_ERR_SHAPE, "ep_create: invalid EP geometry");
    }
    if (!cfg->rendezvous_dir || !cfg->session_tag) {
        return failf(HG_ERR_INVALID, "ep_create: rendezvous_dir and session_tag required");
    }

    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    if (err != cudaSuccess || dev_count <= 0) {
        return failf(HG_ERR_BACKEND, "ep_create: no CUDA devices available");
    }
    const int32_t my_dev = (cfg->device_id >= 0 && cfg->device_id < dev_count)
                               ? cfg->device_id
                               : (cfg->rank % dev_count);
    err = cudaSetDevice(my_dev);
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "ep_create: cudaSetDevice(%d) failed: %s",
                     my_dev, cudaGetErrorString(err));
    }

    auto* ctx = new EpContext();
    ctx->tag = cfg->session_tag;
    ctx->session_dir = std::string(cfg->rendezvous_dir) + "/" + ctx->tag;
    if (!mkdir_p(ctx->session_dir)) {
        delete ctx;
        return failf(HG_ERR_BACKEND, "ep_create: failed to create rendezvous dir");
    }
    ctx->num_ranks = cfg->num_ranks;
    ctx->rank = cfg->rank;
    ctx->device_id = my_dev;
    ctx->num_experts = cfg->num_experts;
    ctx->num_topk = cfg->num_topk;
    ctx->hidden = cfg->hidden;
    ctx->max_tokens_per_rank = std::max<int32_t>(cfg->max_tokens_per_rank, 64);
    ctx->max_comb_rows = ctx->max_tokens_per_rank * ctx->num_topk * ctx->num_ranks;
    ctx->expert_alignment = cfg->expert_alignment > 0 ? cfg->expert_alignment : 128;
    ctx->timeout_ms = cfg->timeout_ms > 0 ? cfg->timeout_ms : 30000;

    const size_t send_bytes = static_cast<size_t>(align_up_i64(
        static_cast<int64_t>(ctx->max_tokens_per_rank) * ctx->hidden * static_cast<int64_t>(sizeof(float)), 4096));
    const size_t comb_bytes = static_cast<size_t>(align_up_i64(
        static_cast<int64_t>(ctx->max_comb_rows) * ctx->hidden * static_cast<int64_t>(sizeof(float)), 4096));
    ctx->comb_offset_bytes = send_bytes;
    ctx->ipc_total_bytes = send_bytes + comb_bytes;

    err = cudaMalloc(&ctx->d_ipc_base, ctx->ipc_total_bytes);
    if (err != cudaSuccess) {
        const size_t failed_bytes = ctx->ipc_total_bytes;
        delete ctx;
        return failf(HG_ERR_BACKEND, "ep_create: cudaMalloc IPC buffer (%zu B) failed: %s",
                     failed_bytes, cudaGetErrorString(err));
    }
    cudaMemset(ctx->d_ipc_base, 0, std::min<size_t>(ctx->ipc_total_bytes, 4096));

    ctx->peer_ipc_bases.assign(static_cast<size_t>(ctx->num_ranks), nullptr);
    ctx->peer_send_ptrs.assign(static_cast<size_t>(ctx->num_ranks), nullptr);
    ctx->peer_comb_ptrs.assign(static_cast<size_t>(ctx->num_ranks), nullptr);

    if (ctx->num_ranks == 1) {
        ctx->peer_ipc_bases[0] = ctx->d_ipc_base;
        ctx->peer_send_ptrs[0] = static_cast<float*>(ctx->d_ipc_base);
        ctx->peer_comb_ptrs[0] = reinterpret_cast<float*>(static_cast<uint8_t*>(ctx->d_ipc_base) + ctx->comb_offset_bytes);
    } else {
        EpIpcRecord my_rec{};
        my_rec.device_id = my_dev;
        my_rec.reserved = 0;
        my_rec.comb_offset_bytes = static_cast<uint64_t>(ctx->comb_offset_bytes);
        err = cudaIpcGetMemHandle(&my_rec.handle, ctx->d_ipc_base);
        if (err != cudaSuccess) {
            b200_ep_destroy(ctx);
            return failf(HG_ERR_BACKEND, "ep_create: cudaIpcGetMemHandle failed: %s", cudaGetErrorString(err));
        }

        std::string my_ipc_file = ctx->session_dir + "/ipc_r" + std::to_string(ctx->rank) + ".bin";
        if (!write_file_atomic(my_ipc_file, &my_rec, sizeof(my_rec))) {
            b200_ep_destroy(ctx);
            return failf(HG_ERR_BACKEND, "ep_create: failed to write IPC handle file");
        }
        ctx->created_files.push_back(my_ipc_file);

        for (int32_t r = 0; r < ctx->num_ranks; ++r) {
            if (r == ctx->rank) {
                ctx->peer_ipc_bases[static_cast<size_t>(r)] = ctx->d_ipc_base;
                ctx->peer_send_ptrs[static_cast<size_t>(r)] = static_cast<float*>(ctx->d_ipc_base);
                ctx->peer_comb_ptrs[static_cast<size_t>(r)] = reinterpret_cast<float*>(
                    static_cast<uint8_t*>(ctx->d_ipc_base) + ctx->comb_offset_bytes);
                continue;
            }
            std::string peer_file = ctx->session_dir + "/ipc_r" + std::to_string(r) + ".bin";
            std::vector<uint8_t> raw;
            if (!read_file_when_ready(peer_file, ctx->timeout_ms, &raw) || raw.size() != sizeof(EpIpcRecord)) {
                b200_ep_destroy(ctx);
                return failf(HG_ERR_BACKEND, "ep_create: timeout waiting for peer %d IPC handle", r);
            }
            EpIpcRecord peer_rec{};
            std::memcpy(&peer_rec, raw.data(), sizeof(peer_rec));

            if (peer_rec.device_id != my_dev) {
                int can_access = 0;
                cudaDeviceCanAccessPeer(&can_access, my_dev, peer_rec.device_id);
                if (can_access) {
                    cudaError_t perr = cudaDeviceEnablePeerAccess(peer_rec.device_id, 0);
                    if (perr != cudaSuccess && perr != cudaErrorPeerAccessAlreadyEnabled) {
                        cudaGetLastError();
                    } else if (perr == cudaErrorPeerAccessAlreadyEnabled) {
                        cudaGetLastError();
                    }
                }
            }

            void* peer_ptr = nullptr;
            err = cudaIpcOpenMemHandle(&peer_ptr, peer_rec.handle, cudaIpcMemLazyEnablePeerAccess);
            if (err != cudaSuccess) {
                b200_ep_destroy(ctx);
                return failf(HG_ERR_BACKEND, "ep_create: cudaIpcOpenMemHandle(rank=%d, dev=%d) failed: %s",
                             r, peer_rec.device_id, cudaGetErrorString(err));
            }
            ctx->peer_ipc_bases[static_cast<size_t>(r)] = peer_ptr;
            ctx->peer_send_ptrs[static_cast<size_t>(r)] = static_cast<float*>(peer_ptr);
            ctx->peer_comb_ptrs[static_cast<size_t>(r)] = reinterpret_cast<float*>(
                static_cast<uint8_t*>(peer_ptr) + peer_rec.comb_offset_bytes);
        }
    }

    const size_t ptr_arr_bytes = static_cast<size_t>(ctx->num_ranks) * sizeof(float*);
    err = cudaMalloc(&ctx->d_peer_send_ptrs, ptr_arr_bytes);
    if (err == cudaSuccess) {
        err = cudaMalloc(&ctx->d_peer_comb_ptrs, ptr_arr_bytes);
    }
    if (err != cudaSuccess) {
        b200_ep_destroy(ctx);
        return failf(HG_ERR_BACKEND, "ep_create: failed to allocate peer pointer tables");
    }
    cudaMemcpy(ctx->d_peer_send_ptrs, ctx->peer_send_ptrs.data(), ptr_arr_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_peer_comb_ptrs, ctx->peer_comb_ptrs.data(), ptr_arr_bytes, cudaMemcpyHostToDevice);

    *out_handle = ctx;
    return HG_OK;
}

int32_t b200_ep_destroy(hg_ep_handle_t handle) {
    auto* ctx = static_cast<EpContext*>(handle);
    if (!ctx) return HG_OK;
    cudaSetDevice(ctx->device_id);
    for (int32_t r = 0; r < static_cast<int32_t>(ctx->peer_ipc_bases.size()); ++r) {
        if (r != ctx->rank && ctx->peer_ipc_bases[static_cast<size_t>(r)] != nullptr) {
            cudaIpcCloseMemHandle(ctx->peer_ipc_bases[static_cast<size_t>(r)]);
        }
    }
    if (ctx->d_peer_send_ptrs) cudaFree(ctx->d_peer_send_ptrs);
    if (ctx->d_peer_comb_ptrs) cudaFree(ctx->d_peer_comb_ptrs);
    if (ctx->d_disp_tasks) cudaFree(ctx->d_disp_tasks);
    if (ctx->d_pack_rows) cudaFree(ctx->d_pack_rows);
    if (ctx->d_comb_sources) cudaFree(ctx->d_comb_sources);
    if (ctx->d_ipc_base) cudaFree(ctx->d_ipc_base);
    cleanup_session_dir_on_destroy(ctx->session_dir, ctx->rank, ctx->num_ranks, ctx->created_files);
    delete ctx;
    return HG_OK;
}

int32_t b200_ep_selftest(hg_ep_handle_t handle, int32_t round) {
    auto* ctx = static_cast<EpContext*>(handle);
    if (!ctx) return failf(HG_ERR_INVALID, "ep_selftest: null handle");
    cudaSetDevice(ctx->device_id);

    float* d_sum = nullptr;
    cudaError_t err = cudaMalloc(&d_sum, sizeof(float));
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "ep_selftest: cudaMalloc failed: %s", cudaGetErrorString(err));
    }
    ep_p2p_selftest_kernel<<<1, 1>>>(ctx->d_peer_send_ptrs, ctx->num_ranks, d_sum);
    err = cudaDeviceSynchronize();
    cudaFree(d_sum);
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "ep_selftest: P2P kernel check failed: %s", cudaGetErrorString(err));
    }

    uint32_t marker = static_cast<uint32_t>(round) ^ (static_cast<uint32_t>(ctx->rank) << 16);
    std::string mine = ctx->session_dir + "/selftest_" + std::to_string(round) + "_r" + std::to_string(ctx->rank) + ".bin";
    if (!write_file_atomic(mine, &marker, sizeof(marker))) {
        return failf(HG_ERR_BACKEND, "ep_selftest: write failed");
    }
    ctx->created_files.push_back(mine);
    for (int32_t r = 0; r < ctx->num_ranks; ++r) {
        std::string p = ctx->session_dir + "/selftest_" + std::to_string(round) + "_r" + std::to_string(r) + ".bin";
        std::vector<uint8_t> buf;
        if (!read_file_when_ready(p, ctx->timeout_ms, &buf) || buf.size() != sizeof(uint32_t)) {
            return failf(HG_ERR_BACKEND, "ep_selftest: timeout waiting for rank %d", r);
        }
    }
    return HG_OK;
}

int32_t b200_ep_dispatch_workspace(hg_ep_handle_t handle, const hg_tensor_t* x,
                                   const hg_tensor_t* topk_idx, size_t* out_bytes) {
    if (!handle || !x || !topk_idx || !out_bytes) {
        return failf(HG_ERR_INVALID, "ep_dispatch_workspace: null argument");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t b200_ep_dispatch(hg_ep_handle_t handle, const hg_tensor_t* x, const hg_tensor_t* topk_idx,
                         hg_tensor_t* out_recv_x, hg_tensor_t* out_recv_topk_idx,
                         hg_tensor_t* out_expert_counts, hg_tensor_t* out_expert_offsets,
                         void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    auto* ctx = static_cast<EpContext*>(handle);
    if (!ctx || !x || !topk_idx || !out_recv_x || !out_recv_topk_idx ||
        !out_expert_counts || !out_expert_offsets) {
        return failf(HG_ERR_INVALID, "ep_dispatch: null required argument");
    }
    cudaSetDevice(ctx->device_id);
    auto* cs = static_cast<cudaStream_t>(stream);

    const int32_t tokens = static_cast<int32_t>(x->shape[0]);
    const int32_t hidden = ctx->hidden;
    const int32_t topk = ctx->num_topk;
    const int32_t local_experts = ctx->num_experts / ctx->num_ranks;
    if (tokens > ctx->max_tokens_per_rank) {
        return failf(HG_ERR_SHAPE, "ep_dispatch: tokens=%d exceeds max_tokens_per_rank=%d",
                     tokens, ctx->max_tokens_per_rank);
    }

    /* 1. Stage local x into IPC send buffer and copy topk_idx D2H. */
    if (tokens > 0) {
        ep_stage_send_x_kernel<<<static_cast<unsigned int>(tokens), 256, 0, cs>>>(
            x->data, x->dtype, x->stride[0], x->stride[1],
            ctx->peer_send_ptrs[static_cast<size_t>(ctx->rank)], tokens, hidden);
    }

    std::vector<int32_t> host_idx(static_cast<size_t>(tokens) * static_cast<size_t>(topk), -1);
    if (tokens > 0) {
        if (topk_idx->stride[1] == 1 && topk_idx->stride[0] == topk) {
            cudaMemcpyAsync(host_idx.data(), topk_idx->data,
                            host_idx.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, cs);
        } else {
            const size_t total_elems = static_cast<size_t>(tokens) * static_cast<size_t>(topk_idx->stride[0]);
            std::vector<int32_t> tmp(total_elems);
            cudaMemcpyAsync(tmp.data(), topk_idx->data, total_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, cs);
            cudaStreamSynchronize(cs);
            for (int32_t t = 0; t < tokens; ++t) {
                for (int32_t s = 0; s < topk; ++s) {
                    host_idx[static_cast<size_t>(t) * topk + s] =
                        tmp[static_cast<size_t>(t) * topk_idx->stride[0] + static_cast<size_t>(s) * topk_idx->stride[1]];
                }
            }
        }
    }
    cudaError_t err = cudaStreamSynchronize(cs);
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "ep_dispatch: stage sync failed: %s", cudaGetErrorString(err));
    }

    /* 2. Publish compact routing metadata [tokens, topk_idx] (x stays in NVLink IPC buffer). */
    const int64_t epoch = ctx->dispatch_epoch++;
    std::vector<uint8_t> meta_blob(sizeof(int32_t) + host_idx.size() * sizeof(int32_t));
    std::memcpy(meta_blob.data(), &tokens, sizeof(int32_t));
    if (!host_idx.empty()) {
        std::memcpy(meta_blob.data() + sizeof(int32_t), host_idx.data(), host_idx.size() * sizeof(int32_t));
    }
    std::string my_file = ctx->session_dir + "/disp_" + std::to_string(epoch) + "_r" + std::to_string(ctx->rank) + ".bin";
    if (!write_file_atomic(my_file, meta_blob.data(), meta_blob.size())) {
        return failf(HG_ERR_BACKEND, "ep_dispatch: failed writing routing metadata");
    }
    ctx->created_files.push_back(my_file);

    /* 3. Gather all peers' routing metadata and build deterministic sorted plan. */
    std::vector<EpMetaEntry> items;
    for (int32_t r = 0; r < ctx->num_ranks; ++r) {
        std::string p = ctx->session_dir + "/disp_" + std::to_string(epoch) + "_r" + std::to_string(r) + ".bin";
        std::vector<uint8_t> raw;
        if (!read_file_when_ready(p, ctx->timeout_ms, &raw) || raw.size() < sizeof(int32_t)) {
            return failf(HG_ERR_BACKEND, "ep_dispatch: timeout waiting for rank %d", r);
        }
        int32_t rt = 0;
        std::memcpy(&rt, raw.data(), sizeof(int32_t));
        const auto* ridx = reinterpret_cast<const int32_t*>(raw.data() + sizeof(int32_t));
        for (int32_t t = 0; t < rt; ++t) {
            for (int32_t s = 0; s < topk; ++s) {
                int32_t ge = ridx[static_cast<size_t>(t) * topk + s];
                if (ge >= 0 && (ge / local_experts) == ctx->rank) {
                    items.push_back(EpMetaEntry{ge % local_experts, r, t, s});
                }
            }
        }
    }

    std::sort(items.begin(), items.end(), [](const EpMetaEntry& a, const EpMetaEntry& b) {
        if (a.local_expert != b.local_expert) return a.local_expert < b.local_expert;
        if (a.src_rank != b.src_rank) return a.src_rank < b.src_rank;
        if (a.src_token != b.src_token) return a.src_token < b.src_token;
        return a.slot < b.slot;
    });

    std::vector<int32_t> counts(static_cast<size_t>(local_experts), 0);
    for (const auto& it : items) {
        counts[static_cast<size_t>(it.local_expert)] += 1;
    }
    std::vector<int32_t> offsets(static_cast<size_t>(local_experts + 1), 0);
    int64_t cur_row = 0;
    for (int32_t le = 0; le < local_experts; ++le) {
        int32_t c = counts[static_cast<size_t>(le)];
        int64_t padded = (c > 0) ? align_up_i64(c, ctx->expert_alignment) : 0;
        cur_row += padded;
        offsets[static_cast<size_t>(le + 1)] = static_cast<int32_t>(cur_row);
    }
    if (cur_row > out_recv_x->shape[0]) {
        return failf(HG_ERR_SHAPE, "ep_dispatch: out_recv_x rows (%lld) < aligned rows (%lld)",
                     static_cast<long long>(out_recv_x->shape[0]), static_cast<long long>(cur_row));
    }

    ctx->expanded_meta = items;
    ctx->row_to_expanded_idx.clear();
    ctx->row_to_expanded_idx.reserve(items.size());
    std::vector<EpDispatchTask> tasks;
    tasks.reserve(items.size());
    std::vector<int32_t> placed(static_cast<size_t>(local_experts), 0);
    for (const auto& it : items) {
        int32_t exp_row = offsets[static_cast<size_t>(it.local_expert)] +
                          placed[static_cast<size_t>(it.local_expert)]++;
        ctx->row_to_expanded_idx.push_back(exp_row);
        tasks.push_back(EpDispatchTask{exp_row, it.src_rank, it.src_token,
                                       it.local_expert + ctx->rank * local_experts});
    }

    /* 4. Upload counts/offsets and execute NVLink P2P gather kernel on GPU. */
    cudaMemcpyAsync(out_expert_counts->data, counts.data(),
                    counts.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
    cudaMemcpyAsync(out_expert_offsets->data, offsets.data(),
                    offsets.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs);

    if (cur_row > 0) {
        ep_zero_dispatch_outputs_kernel<<<static_cast<unsigned int>(cur_row), 256, 0, cs>>>(
            out_recv_x->data, out_recv_x->dtype, out_recv_x->stride[0], out_recv_x->stride[1],
            static_cast<int32_t*>(out_recv_topk_idx->data),
            out_recv_topk_idx->stride[0], out_recv_topk_idx->stride[1],
            static_cast<int32_t>(cur_row), hidden, topk);
    }
    if (!tasks.empty()) {
        int32_t rc = ensure_device_buf(reinterpret_cast<void**>(&ctx->d_disp_tasks),
                                       &ctx->d_disp_tasks_cap,
                                       tasks.size() * sizeof(EpDispatchTask));
        if (rc != HG_OK) return rc;
        cudaMemcpyAsync(ctx->d_disp_tasks, tasks.data(),
                        tasks.size() * sizeof(EpDispatchTask), cudaMemcpyHostToDevice, cs);
        ep_p2p_dispatch_gather_kernel<<<static_cast<unsigned int>(tasks.size()), 256, 0, cs>>>(
            ctx->d_peer_send_ptrs, ctx->d_disp_tasks, static_cast<int32_t>(tasks.size()), hidden,
            out_recv_x->data, out_recv_x->dtype, out_recv_x->stride[0], out_recv_x->stride[1],
            static_cast<int32_t*>(out_recv_topk_idx->data), out_recv_topk_idx->stride[0]);
    }
    err = cudaStreamSynchronize(cs);
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "ep_dispatch: P2P gather failed: %s", cudaGetErrorString(err));
    }

    /* 5. Epoch completion barrier so peer send buffers are not overwritten early. */
    if (ctx->num_ranks > 1) {
        uint32_t done_val = 1u;
        std::string done_mine = ctx->session_dir + "/disp_done_" + std::to_string(epoch) +
                                "_r" + std::to_string(ctx->rank) + ".bin";
        write_file_atomic(done_mine, &done_val, sizeof(done_val));
        ctx->created_files.push_back(done_mine);
        for (int32_t r = 0; r < ctx->num_ranks; ++r) {
            std::string dp = ctx->session_dir + "/disp_done_" + std::to_string(epoch) +
                             "_r" + std::to_string(r) + ".bin";
            std::vector<uint8_t> raw;
            if (!read_file_when_ready(dp, ctx->timeout_ms, &raw)) {
                return failf(HG_ERR_BACKEND, "ep_dispatch: timeout on completion barrier rank %d", r);
            }
        }
    }
    return HG_OK;
}

int32_t b200_ep_combine_workspace(hg_ep_handle_t handle, const hg_tensor_t* expert_out,
                                  const hg_tensor_t* topk_idx, size_t* out_bytes) {
    if (!handle || !expert_out || !topk_idx || !out_bytes) {
        return failf(HG_ERR_INVALID, "ep_combine_workspace: null argument");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t b200_ep_combine(hg_ep_handle_t handle, const hg_tensor_t* expert_out,
                        const hg_tensor_t* topk_idx, const hg_tensor_t* topk_weights,
                        const hg_tensor_t* bias, hg_tensor_t* out_tokens,
                        void* workspace, size_t workspace_bytes, void* stream) {
    (void)topk_idx;
    (void)workspace;
    (void)workspace_bytes;
    auto* ctx = static_cast<EpContext*>(handle);
    if (!ctx || !expert_out || !topk_weights || !out_tokens) {
        return failf(HG_ERR_INVALID, "ep_combine: null required argument");
    }
    cudaSetDevice(ctx->device_id);
    auto* cs = static_cast<cudaStream_t>(stream);

    const int32_t hidden = ctx->hidden;
    const int32_t topk = ctx->num_topk;
    const int32_t my_tokens = static_cast<int32_t>(out_tokens->shape[0]);
    const int64_t count = static_cast<int64_t>(ctx->expanded_meta.size());

    /* 1. Pack local valid expert outputs into IPC combine buffer. */
    if (count > 0) {
        int32_t rc = ensure_device_buf(reinterpret_cast<void**>(&ctx->d_pack_rows),
                                       &ctx->d_pack_rows_cap,
                                       static_cast<size_t>(count) * sizeof(int32_t));
        if (rc != HG_OK) return rc;
        cudaMemcpyAsync(ctx->d_pack_rows, ctx->row_to_expanded_idx.data(),
                        static_cast<size_t>(count) * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
        ep_pack_combine_kernel<<<static_cast<unsigned int>(count), 256, 0, cs>>>(
            expert_out->data, expert_out->dtype, expert_out->stride[0], expert_out->stride[1],
            ctx->d_pack_rows, static_cast<int32_t>(count), hidden,
            ctx->peer_comb_ptrs[static_cast<size_t>(ctx->rank)]);
    }
    cudaError_t err = cudaStreamSynchronize(cs);
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "ep_combine: pack sync failed: %s", cudaGetErrorString(err));
    }

    /* 2. Publish compact combine metadata [count, CombRecord[count]] (vectors live in NVLink IPC). */
    const int64_t epoch = ctx->combine_epoch++;
    std::vector<uint8_t> meta_blob(sizeof(int64_t) + static_cast<size_t>(count) * sizeof(EpCombRecord));
    std::memcpy(meta_blob.data(), &count, sizeof(int64_t));
    for (int64_t i = 0; i < count; ++i) {
        const EpMetaEntry& m = ctx->expanded_meta[static_cast<size_t>(i)];
        EpCombRecord rec{m.src_rank, m.src_token, m.slot};
        std::memcpy(meta_blob.data() + sizeof(int64_t) + static_cast<size_t>(i) * sizeof(EpCombRecord),
                    &rec, sizeof(rec));
    }
    std::string my_file = ctx->session_dir + "/comb_" + std::to_string(epoch) +
                          "_r" + std::to_string(ctx->rank) + ".bin";
    if (!write_file_atomic(my_file, meta_blob.data(), meta_blob.size())) {
        return failf(HG_ERR_BACKEND, "ep_combine: failed writing metadata");
    }
    ctx->created_files.push_back(my_file);

    /* 3. Build per-token NVLink gather table across all peers. */
    std::vector<EpCombSource> sources(static_cast<size_t>(my_tokens) * static_cast<size_t>(topk),
                                      EpCombSource{-1, -1});
    for (int32_t r = 0; r < ctx->num_ranks; ++r) {
        std::string p = ctx->session_dir + "/comb_" + std::to_string(epoch) +
                        "_r" + std::to_string(r) + ".bin";
        std::vector<uint8_t> raw;
        if (!read_file_when_ready(p, ctx->timeout_ms, &raw) || raw.size() < sizeof(int64_t)) {
            return failf(HG_ERR_BACKEND, "ep_combine: timeout waiting for rank %d", r);
        }
        int64_t nrec = 0;
        std::memcpy(&nrec, raw.data(), sizeof(int64_t));
        const auto* recs = reinterpret_cast<const EpCombRecord*>(raw.data() + sizeof(int64_t));
        for (int64_t i = 0; i < nrec; ++i) {
            const EpCombRecord& rec = recs[i];
            if (rec.src_rank == ctx->rank &&
                rec.src_token >= 0 && rec.src_token < my_tokens &&
                rec.slot >= 0 && rec.slot < topk) {
                sources[static_cast<size_t>(rec.src_token) * topk + rec.slot] =
                    EpCombSource{r, static_cast<int32_t>(i)};
            }
        }
    }

    /* 4. Execute NVLink P2P weighted combine gather kernel on GPU. */
    if (my_tokens > 0) {
        int32_t rc = ensure_device_buf(reinterpret_cast<void**>(&ctx->d_comb_sources),
                                       &ctx->d_comb_sources_cap,
                                       sources.size() * sizeof(EpCombSource));
        if (rc != HG_OK) return rc;
        cudaMemcpyAsync(ctx->d_comb_sources, sources.data(),
                        sources.size() * sizeof(EpCombSource), cudaMemcpyHostToDevice, cs);
        ep_p2p_combine_gather_kernel<<<static_cast<unsigned int>(my_tokens), 256, 0, cs>>>(
            ctx->d_peer_comb_ptrs, ctx->d_comb_sources,
            topk_weights->data, topk_weights->dtype, topk_weights->stride[0], topk_weights->stride[1],
            bias ? bias->data : nullptr,
            bias ? bias->dtype : HG_F32,
            bias ? bias->ndim : 0,
            bias ? bias->stride[0] : 0,
            (bias && bias->ndim > 1) ? bias->stride[1] : 0,
            out_tokens->data, out_tokens->dtype, out_tokens->stride[0], out_tokens->stride[1],
            my_tokens, topk, hidden);
    }
    err = cudaStreamSynchronize(cs);
    if (err != cudaSuccess) {
        return failf(HG_ERR_BACKEND, "ep_combine: P2P gather failed: %s", cudaGetErrorString(err));
    }

    /* 5. Epoch completion barrier. */
    if (ctx->num_ranks > 1) {
        uint32_t done_val = 1u;
        std::string done_mine = ctx->session_dir + "/comb_done_" + std::to_string(epoch) +
                                "_r" + std::to_string(ctx->rank) + ".bin";
        write_file_atomic(done_mine, &done_val, sizeof(done_val));
        ctx->created_files.push_back(done_mine);
        for (int32_t r = 0; r < ctx->num_ranks; ++r) {
            std::string dp = ctx->session_dir + "/comb_done_" + std::to_string(epoch) +
                             "_r" + std::to_string(r) + ".bin";
            std::vector<uint8_t> raw;
            if (!read_file_when_ready(dp, ctx->timeout_ms, &raw)) {
                return failf(HG_ERR_BACKEND, "ep_combine: timeout on completion barrier rank %d", r);
            }
        }
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-C7b: Ulysses SP Equal-Split NVLink P2P All-to-All (Zero NCCL)
 * ========================================================================= */

__global__ void ulysses_p2p_gather_kernel(
    float* const* __restrict__ peer_bases,
    uint16_t* __restrict__ recv_dst,
    int32_t my_rank,
    int32_t num_ranks,
    int64_t chunk_elems_total,
    int64_t slice_offset_elems,
    int64_t slice_elems) {
    const int64_t peer = static_cast<int64_t>(blockIdx.y);
    if (peer >= num_ranks) return;

    const uint16_t* peer_base = reinterpret_cast<const uint16_t*>(peer_bases[peer]);
    const uint16_t* src = peer_base + static_cast<int64_t>(my_rank) * slice_elems;
    uint16_t* dst = recv_dst + peer * chunk_elems_total + slice_offset_elems;

    if (((slice_elems & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
        const int64_t vn = slice_elems >> 3;
        for (int64_t vi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             vi < vn;
             vi += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            reinterpret_cast<uint4*>(dst)[vi] = reinterpret_cast<const uint4*>(src)[vi];
        }
    } else {
        for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < slice_elems;
             i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
            dst[i] = src[i];
        }
    }
}

int32_t b200_ulysses_a2a_workspace(const hg_ulysses_a2a_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) {
        return failf(HG_ERR_INVALID, "ulysses_a2a_workspace: null pointer");
    }
    if (!args->send_buf || !args->recv_buf || args->world_size <= 0) {
        return failf(HG_ERR_INVALID, "ulysses_a2a_workspace: invalid buffer or world_size");
    }
    if (args->send_buf->ndim != 2 || args->recv_buf->ndim != 2 ||
        args->send_buf->shape[0] != args->world_size ||
        args->recv_buf->shape[0] != args->world_size ||
        args->send_buf->shape[1] != args->recv_buf->shape[1]) {
        return failf(HG_ERR_SHAPE, "ulysses_a2a_workspace: shape mismatch");
    }
    if (args->send_buf->dtype != HG_BF16 || args->recv_buf->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "ulysses_a2a_workspace: expects BF16");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t b200_ulysses_a2a(const hg_ulysses_a2a_args_t* args,
                         void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    size_t req = 0;
    int32_t st = b200_ulysses_a2a_workspace(args, &req);
    if (st != HG_OK) return st;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int64_t chunk_elems = args->send_buf->shape[1];
    if (args->world_size == 1) {
        const size_t bytes = static_cast<size_t>(chunk_elems) * sizeof(uint16_t);
        cudaError_t err = cudaMemcpyAsync(args->recv_buf->data, args->send_buf->data,
                                          bytes, cudaMemcpyDeviceToDevice, cs);
        if (err != cudaSuccess) {
            return failf(HG_ERR_BACKEND, "ulysses_a2a(w=1) memcpy failed: %s", cudaGetErrorString(err));
        }
        return HG_OK;
    }

    if (!args->ep_handle) {
        return failf(HG_ERR_INVALID, "ulysses_a2a: ep_handle is null for world_size > 1");
    }
    auto* ctx = reinterpret_cast<EpContext*>(args->ep_handle);
    if (ctx->num_ranks != args->world_size) {
        return failf(HG_ERR_SHAPE, "ulysses_a2a: ep_handle num_ranks=%d != world_size=%d",
                     ctx->num_ranks, args->world_size);
    }

    const int64_t max_slice_elems =
        static_cast<int64_t>(ctx->ipc_total_bytes / (static_cast<size_t>(ctx->num_ranks) * sizeof(uint16_t))) & ~7LL;
    if (max_slice_elems <= 0) {
        return failf(HG_ERR_BACKEND, "ulysses_a2a: IPC staging buffer too small");
    }

    const uint16_t* send_u16 = static_cast<const uint16_t*>(args->send_buf->data);
    uint16_t* recv_u16 = static_cast<uint16_t*>(args->recv_buf->data);
    uint16_t* my_stage = static_cast<uint16_t*>(ctx->d_ipc_base);

    for (int64_t off = 0; off < chunk_elems; off += max_slice_elems) {
        const int64_t slice = std::min(max_slice_elems, chunk_elems - off);
        const int64_t epoch = ctx->ulysses_epoch++;

        /* 1. Stage this rank's outgoing slices [w, slice] into d_ipc_base. */
        for (int32_t w = 0; w < ctx->num_ranks; ++w) {
            cudaError_t err = cudaMemcpyAsync(
                my_stage + static_cast<int64_t>(w) * slice,
                send_u16 + static_cast<int64_t>(w) * chunk_elems + off,
                static_cast<size_t>(slice) * sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, cs);
            if (err != cudaSuccess) {
                return failf(HG_ERR_BACKEND, "ulysses_a2a stage copy failed: %s", cudaGetErrorString(err));
            }
        }
        cudaError_t err = cudaStreamSynchronize(cs);
        if (err != cudaSuccess) {
            return failf(HG_ERR_BACKEND, "ulysses_a2a stage sync failed: %s", cudaGetErrorString(err));
        }

        /* 2. Ready barrier across all ranks. */
        uint32_t flag = 1u;
        std::string rdy_mine = ctx->session_dir + "/ul_rdy_" + std::to_string(epoch) +
                               "_r" + std::to_string(ctx->rank) + ".bin";
        if (!write_file_atomic(rdy_mine, &flag, sizeof(flag))) {
            return failf(HG_ERR_BACKEND, "ulysses_a2a: failed writing ready marker");
        }
        ctx->created_files.push_back(rdy_mine);
        for (int32_t r = 0; r < ctx->num_ranks; ++r) {
            std::string rp = ctx->session_dir + "/ul_rdy_" + std::to_string(epoch) +
                             "_r" + std::to_string(r) + ".bin";
            std::vector<uint8_t> raw;
            if (!read_file_when_ready(rp, ctx->timeout_ms, &raw)) {
                return failf(HG_ERR_BACKEND, "ulysses_a2a: timeout waiting ready rank %d", r);
            }
        }

        /* 3. NVLink P2P gather from all peers into recv_buf. */
        const int threads = 256;
        unsigned int bx = static_cast<unsigned int>(((slice + 7) / 8 + threads - 1) / threads);
        if (bx == 0) bx = 1;
        if (bx > 256u) bx = 256u;
        dim3 grid(bx, static_cast<unsigned int>(ctx->num_ranks), 1);
        ulysses_p2p_gather_kernel<<<grid, threads, 0, cs>>>(
            ctx->d_peer_send_ptrs, recv_u16, ctx->rank, ctx->num_ranks, chunk_elems, off, slice);
        err = cudaStreamSynchronize(cs);
        if (err != cudaSuccess) {
            return failf(HG_ERR_BACKEND, "ulysses_a2a P2P gather failed: %s", cudaGetErrorString(err));
        }

        /* 4. Done barrier before next slice overwrites d_ipc_base. */
        std::string done_mine = ctx->session_dir + "/ul_done_" + std::to_string(epoch) +
                                "_r" + std::to_string(ctx->rank) + ".bin";
        write_file_atomic(done_mine, &flag, sizeof(flag));
        ctx->created_files.push_back(done_mine);
        for (int32_t r = 0; r < ctx->num_ranks; ++r) {
            std::string dp = ctx->session_dir + "/ul_done_" + std::to_string(epoch) +
                             "_r" + std::to_string(r) + ".bin";
            std::vector<uint8_t> raw;
            if (!read_file_when_ready(dp, ctx->timeout_ms, &raw)) {
                return failf(HG_ERR_BACKEND, "ulysses_a2a: timeout waiting done rank %d", r);
            }
        }
    }
    return HG_OK;
}

}  // namespace hg_b200
