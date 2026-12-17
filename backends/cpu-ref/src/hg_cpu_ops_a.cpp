#include "hg_cpu_common.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace hg_cpu {

namespace {

inline int64_t align_up_i64(int64_t v, int64_t a) {
    return ((v + a - 1) / a) * a;
}

inline float read_scalar_as_f32(const hg_tensor_t* t, int64_t offset) {
    switch (t->dtype) {
        case HG_F32:
            return static_cast<const float*>(t->data)[offset];
        case HG_BF16:
            return bf16_to_f32(static_cast<const uint16_t*>(t->data)[offset]);
        case HG_FP8_E4M3:
            return e4m3_to_f32(static_cast<const uint8_t*>(t->data)[offset]);
        default:
            return 0.0f;
    }
}

inline float read_scale_as_f32(const hg_tensor_t* t, int64_t offset) {
    if (t->scale_dtype == HG_F32) {
        return static_cast<const float*>(t->scale_data)[offset];
    }
    if (t->scale_dtype == HG_UE8M0) {
        return ue8m0_to_f32(static_cast<const uint8_t*>(t->scale_data)[offset]);
    }
    return 1.0f;
}

inline void write_scalar_from_f32(hg_tensor_t* t, int64_t offset, float v) {
    if (t->dtype == HG_F32) {
        static_cast<float*>(t->data)[offset] = v;
    } else if (t->dtype == HG_BF16) {
        static_cast<uint16_t*>(t->data)[offset] = f32_to_bf16(v);
    } else if (t->dtype == HG_FP8_E4M3) {
        static_cast<uint8_t*>(t->data)[offset] = f32_to_fp8_e4m3(v);
    }
}

static bool mkdir_p(const std::string& path) {
    if (path.empty()) {
        return false;
    }
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' || i + 1 == path.size()) {
            if (cur == "/") {
                continue;
            }
            struct stat st {};
            if (::stat(cur.c_str(), &st) != 0) {
                if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                    return false;
                }
            }
        }
    }
    return true;
}

static bool write_file_atomic(const std::string& path, const void* data, size_t bytes) {
    std::string tmp = path + ".tmp." + std::to_string(::getpid());
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        return false;
    }
    const auto* p = static_cast<const uint8_t*>(data);
    size_t written = 0;
    while (written < bytes) {
        ssize_t n = ::write(fd, p + written, bytes - written);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            ::close(fd);
            ::unlink(tmp.c_str());
            return false;
        }
        written += static_cast<size_t>(n);
    }
    ::close(fd);
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

static bool read_file_when_ready(const std::string& path, int32_t timeout_ms, std::vector<uint8_t>* out) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 30000);
    while (std::chrono::steady_clock::now() <= deadline) {
        struct stat st {};
        if (::stat(path.c_str(), &st) == 0 && st.st_size >= 0) {
            std::ifstream f(path, std::ios::binary);
            if (f.is_open()) {
                out->resize(static_cast<size_t>(st.st_size));
                if (st.st_size == 0 || f.read(reinterpret_cast<char*>(out->data()), st.st_size)) {
                    return true;
                }
            }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(250));
    }
    return false;
}

static void cleanup_session_dir_on_destroy(const std::string& session_dir,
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

    /* Multi-rank "last rank out" cleanup:
     * Never unlink peer-visible rendezvous files until every rank has entered
     * ep_destroy(). Each rank publishes leave_r<rank>.bin and only the rank(s)
     * observing all num_ranks markers remove the session directory contents. */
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

struct EpMetaEntry {
    int32_t local_expert;
    int32_t src_rank;
    int32_t src_token;
    int32_t slot;
};

struct EpContext {
    std::string session_dir;
    std::string tag;
    int32_t num_ranks = 1;
    int32_t rank = 0;
    int32_t num_experts = 0;
    int32_t num_topk = 0;
    int32_t hidden = 0;
    int32_t max_tokens_per_rank = 0;
    int32_t expert_alignment = 128;
    int32_t timeout_ms = 30000;
    int64_t dispatch_epoch = 0;
    int64_t combine_epoch = 0;

    /* Per-dispatch expanded mapping kept for subsequent combine. */
    std::vector<int32_t> row_to_expanded_idx;
    std::vector<EpMetaEntry> expanded_meta;
    int32_t last_send_tokens = 0;
    int32_t last_padded_rows = 0;
    std::vector<std::string> created_files;
};

}  // namespace

/* ========================================================================= *
 * OP-A1: Dense Quantized GEMM (D[M, N] = A[M, K] @ B[N, K]^T)
 * ========================================================================= */

static int32_t validate_gemm_nt(const hg_tensor_t* a, const hg_tensor_t* b, const hg_tensor_t* d) {
    int32_t rc = check_tensor_basic(a, "gemm_nt.a", 2);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(b, "gemm_nt.b", 2);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(d, "gemm_nt.d", 2);
    if (rc != HG_OK) return rc;

    const bool a_bf16 = (a->dtype == HG_BF16);
    const bool b_bf16 = (b->dtype == HG_BF16);
    const bool a_fp8 = (a->dtype == HG_FP8_E4M3);
    const bool b_fp8 = (b->dtype == HG_FP8_E4M3);
    const bool b_fp4 = (b->dtype == HG_MXFP4);

    if (!((a_bf16 && b_bf16) || (a_fp8 && b_fp8) || (a_fp8 && b_fp4))) {
        return failf(HG_ERR_UNSUPPORTED, "gemm_nt: unsupported input dtype pair (%d, %d)", a->dtype, b->dtype);
    }
    if (d->dtype != HG_BF16 && d->dtype != HG_F32) {
        return failf(HG_ERR_UNSUPPORTED, "gemm_nt: unsupported output dtype %d", d->dtype);
    }

    const int64_t m = a->shape[0];
    const int64_t k = a->shape[1];
    const int64_t n = b->shape[0];
    const int64_t expected_b_cols = b_fp4 ? (k / 2) : k;
    if (b_fp4 && (k % 2 != 0)) {
        return failf(HG_ERR_SHAPE, "gemm_nt: K=%lld must be even for MXFP4", static_cast<long long>(k));
    }
    if (b->shape[1] != expected_b_cols) {
        return failf(HG_ERR_SHAPE, "gemm_nt: K dimension mismatch (A=%lld, B_cols=%lld)",
                     static_cast<long long>(k), static_cast<long long>(b->shape[1]));
    }
    if (d->shape[0] != m || d->shape[1] != n) {
        return failf(HG_ERR_SHAPE, "gemm_nt: D shape [%lld, %lld] != [%lld, %lld]",
                     static_cast<long long>(d->shape[0]), static_cast<long long>(d->shape[1]),
                     static_cast<long long>(m), static_cast<long long>(n));
    }

    if (a_fp8) {
        if (!a->scale_data || !b->scale_data) {
            return failf(HG_ERR_INVALID, "gemm_nt: FP8/MXFP4 requires scale_data on A and B");
        }
        if ((a->scale_dtype != HG_UE8M0 && a->scale_dtype != HG_F32) ||
            (b->scale_dtype != HG_UE8M0 && b->scale_dtype != HG_F32)) {
            return failf(HG_ERR_UNSUPPORTED, "gemm_nt: scale_dtype must be UE8M0 or F32");
        }
        if (k % 32 != 0) {
            return failf(HG_ERR_SHAPE, "gemm_nt: K=%lld must be divisible by 32 for block quantization",
                         static_cast<long long>(k));
        }
    }
    return HG_OK;
}

int32_t cpu_gemm_nt_workspace(const hg_tensor_t* a, const hg_tensor_t* b,
                              const hg_tensor_t* d, size_t* out_bytes) {
    if (!out_bytes) {
        return failf(HG_ERR_INVALID, "gemm_nt_workspace: out_bytes is null");
    }
    int32_t rc = validate_gemm_nt(a, b, d);
    if (rc != HG_OK) return rc;
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_gemm_nt(const hg_tensor_t* a, const hg_tensor_t* b, hg_tensor_t* d,
                    void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    int32_t rc = validate_gemm_nt(a, b, d);
    if (rc != HG_OK) return rc;

    const int64_t m = a->shape[0];
    const int64_t k = a->shape[1];
    const int64_t n = b->shape[0];

    if (a->dtype == HG_BF16) {
        const auto* ap = static_cast<const uint16_t*>(a->data);
        const auto* bp = static_cast<const uint16_t*>(b->data);
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                double acc = 0.0;
                const uint16_t* a_row = ap + i * a->stride[0];
                const uint16_t* b_row = bp + j * b->stride[0];
                for (int64_t kk = 0; kk < k; ++kk) {
                    acc += static_cast<double>(bf16_to_f32(a_row[kk * a->stride[1]])) *
                           static_cast<double>(bf16_to_f32(b_row[kk * b->stride[1]]));
                }
                write_scalar_from_f32(d, i * d->stride[0] + j * d->stride[1], static_cast<float>(acc));
            }
        }
        return HG_OK;
    }

    const int64_t kb = k / 32;
    const auto* ap = static_cast<const uint8_t*>(a->data);
    const auto* bp = static_cast<const uint8_t*>(b->data);
    const bool b_fp4 = (b->dtype == HG_MXFP4);
    const int64_t a_gran = (a->scale_shape[0] == m) ? 1 : 32;
    const int64_t b_gran = (b->scale_shape[0] == n) ? 1 : 32;

    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int64_t blk = 0; blk < kb; ++blk) {
                const float sa = read_scale_as_f32(
                    a, (i / a_gran) * a->scale_stride[0] + blk * a->scale_stride[1]);
                const float sb = read_scale_as_f32(
                    b, (j / b_gran) * b->scale_stride[0] + blk * b->scale_stride[1]);
                if (std::isnan(sa) || std::isnan(sb)) {
                    return failf(HG_ERR_INVALID, "gemm_nt: encountering reserved UE8M0 NaN scale");
                }
                double inner = 0.0;
                for (int64_t t = 0; t < 32; ++t) {
                    const int64_t kk = blk * 32 + t;
                    const float va = e4m3_to_f32(ap[i * a->stride[0] + kk * a->stride[1]]);
                    float vb = 0.0f;
                    if (b_fp4) {
                        const uint8_t byte = bp[j * b->stride[0] + (kk >> 1) * b->stride[1]];
                        const uint8_t nib = (kk & 1) ? static_cast<uint8_t>(byte >> 4) : (byte & 0x0fu);
                        vb = e2m1_to_f32(nib);
                    } else {
                        vb = e4m3_to_f32(bp[j * b->stride[0] + kk * b->stride[1]]);
                    }
                    inner += static_cast<double>(va) * static_cast<double>(vb);
                }
                acc += inner * static_cast<double>(sa) * static_cast<double>(sb);
            }
            write_scalar_from_f32(d, i * d->stride[0] + j * d->stride[1], static_cast<float>(acc));
        }
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-A2: MoE Grouped GEMM
 * ========================================================================= */

static int32_t validate_moe(const hg_tensor_t* x, const hg_tensor_t* w_gate_up,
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
    const bool w1_fp4 = (w_gate_up->dtype == HG_MXFP4);
    const bool w2_fp4 = (w_down->dtype == HG_MXFP4);
    const int64_t exp_w1_cols = w1_fp4 ? (hidden / 2) : hidden;
    const int64_t exp_w2_cols = w2_fp4 ? (inter / 2) : inter;
    if ((w1_fp4 && (hidden % 2 != 0)) || (w2_fp4 && (inter % 2 != 0))) {
        return failf(HG_ERR_SHAPE, "moe: hidden/inter must be even for MXFP4");
    }
    if (w_gate_up->shape[2] != exp_w1_cols ||
        w_down->shape[0] != num_experts || w_down->shape[1] != hidden || w_down->shape[2] != exp_w2_cols ||
        expert_offsets->shape[0] != num_experts + 1 ||
        out->shape[0] != total_tokens || out->shape[1] != hidden) {
        return failf(HG_ERR_SHAPE, "moe: dimension mismatch across operands");
    }
    const bool x_fp8 = (x->dtype == HG_FP8_E4M3);
    const bool w1_quant = (w_gate_up->dtype == HG_FP8_E4M3 || w1_fp4);
    const bool w2_quant = (w_down->dtype == HG_FP8_E4M3 || w2_fp4);
    if ((x_fp8 && !x->scale_data) || (w1_quant && !w_gate_up->scale_data) || (w2_quant && !w_down->scale_data)) {
        return failf(HG_ERR_INVALID, "moe: FP8/MXFP4 operands require scale_data");
    }
    if ((x_fp8 || w1_quant || w2_quant) && ((hidden % 32 != 0) || (inter % 32 != 0))) {
        return failf(HG_ERR_SHAPE, "moe: hidden and intermediate must be divisible by 32 for block quantization");
    }
    return HG_OK;
}

int32_t cpu_moe_grouped_gemm_workspace(const hg_tensor_t* x, const hg_tensor_t* w_gate_up,
                                       const hg_tensor_t* w_down, const hg_tensor_t* expert_offsets,
                                       const hg_tensor_t* out, size_t* out_bytes) {
    if (!out_bytes) return failf(HG_ERR_INVALID, "moe_grouped_gemm_workspace: out_bytes is null");
    int32_t rc = validate_moe(x, w_gate_up, w_down, expert_offsets, out);
    if (rc != HG_OK) return rc;
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_moe_grouped_gemm(const hg_tensor_t* x, const hg_tensor_t* w_gate_up,
                             const hg_tensor_t* w_down, const hg_tensor_t* expert_offsets,
                             hg_tensor_t* out, float swiglu_limit,
                             void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    int32_t rc = validate_moe(x, w_gate_up, w_down, expert_offsets, out);
    if (rc != HG_OK) return rc;

    const int64_t hidden = x->shape[1];
    const int64_t num_experts = w_gate_up->shape[0];
    const int64_t inter = w_gate_up->shape[1] / 2;
    const auto* offs = static_cast<const int32_t*>(expert_offsets->data);
    const bool interleaved = (w_gate_up->layout_tag == HG_LAYOUT_MOE_INTERLEAVED);
    const bool x_fp8 = (x->dtype == HG_FP8_E4M3);
    const bool w1_quant = (w_gate_up->dtype == HG_FP8_E4M3 || w_gate_up->dtype == HG_MXFP4);
    const bool w2_quant = (w_down->dtype == HG_FP8_E4M3 || w_down->dtype == HG_MXFP4);
    const int64_t w1_gran_r = (w1_quant && w_gate_up->scale_shape[1] == w_gate_up->shape[1]) ? 1 : 32;
    const int64_t w2_gran_r = (w2_quant && w_down->scale_shape[1] == w_down->shape[1]) ? 1 : 32;

    auto read_w = [](const hg_tensor_t* w, bool quant, int64_t gran_r, int64_t e, int64_t r, int64_t c) -> double {
        double v = 0.0;
        if (w->dtype == HG_MXFP4) {
            const auto* bp = static_cast<const uint8_t*>(w->data);
            const uint8_t byte = bp[e * w->stride[0] + r * w->stride[1] + (c >> 1) * w->stride[2]];
            const uint8_t nib = (c & 1) ? static_cast<uint8_t>(byte >> 4) : (byte & 0x0fu);
            v = static_cast<double>(e2m1_to_f32(nib));
        } else {
            v = static_cast<double>(read_scalar_as_f32(
                w, e * w->stride[0] + r * w->stride[1] + c * w->stride[2]));
        }
        if (quant && w->scale_data) {
            const int64_t sf_off = e * w->scale_stride[0] + (r / gran_r) * w->scale_stride[1] + (c / 32) * w->scale_stride[2];
            v *= static_cast<double>(read_scale_as_f32(w, sf_off));
        }
        return v;
    };

    std::vector<double> act(static_cast<size_t>(inter));
    for (int64_t e = 0; e < num_experts; ++e) {
        const int64_t start = offs[e * expert_offsets->stride[0]];
        const int64_t end = offs[(e + 1) * expert_offsets->stride[0]];
        if (start < 0 || end < start || end > x->shape[0]) {
            return failf(HG_ERR_SHAPE, "moe: invalid offsets [%lld, %lld) for expert %lld",
                         static_cast<long long>(start), static_cast<long long>(end), static_cast<long long>(e));
        }
        for (int64_t t = start; t < end; ++t) {
            for (int64_t i = 0; i < inter; ++i) {
                const int64_t gate_row = interleaved ? ((i / 8) * 16 + (i % 8)) : i;
                const int64_t up_row = interleaved ? (gate_row + 8) : (inter + i);
                double gv = 0.0;
                double uv = 0.0;
                for (int64_t k = 0; k < hidden; ++k) {
                    double xv = static_cast<double>(read_scalar_as_f32(x, t * x->stride[0] + k * x->stride[1]));
                    if (x_fp8 && x->scale_data) {
                        xv *= static_cast<double>(read_scale_as_f32(x, t * x->scale_stride[0] + (k / 32) * x->scale_stride[1]));
                    }
                    gv += xv * read_w(w_gate_up, w1_quant, w1_gran_r, e, gate_row, k);
                    uv += xv * read_w(w_gate_up, w1_quant, w1_gran_r, e, up_row, k);
                }
                if (swiglu_limit > 0.0f) {
                    gv = std::min(gv, static_cast<double>(swiglu_limit));
                    uv = std::min(uv, static_cast<double>(swiglu_limit));
                }
                act[static_cast<size_t>(i)] = (gv / (1.0 + std::exp(-gv))) * uv;
            }
            for (int64_t h = 0; h < hidden; ++h) {
                double acc = 0.0;
                for (int64_t i = 0; i < inter; ++i) {
                    acc += act[static_cast<size_t>(i)] * read_w(w_down, w2_quant, w2_gran_r, e, h, i);
                }
                write_scalar_from_f32(out, t * out->stride[0] + h * out->stride[1], static_cast<float>(acc));
            }
        }
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-A3: Sparse MLA Prefill & Decode
 * ========================================================================= */

static int32_t run_mla_impl(const hg_mla_args_t* args) {
    if (!args || !args->q || !args->kv || !args->indices || !args->token_positions ||
        !args->cos_sin_cache || !args->out) {
        return failf(HG_ERR_INVALID, "mla: null required argument");
    }
    const hg_tensor_t* q = args->q;
    const hg_tensor_t* kv = args->kv;
    const hg_tensor_t* indices = args->indices;
    hg_tensor_t* out = args->out;

    if (q->ndim != 3 || out->ndim != 3 || q->shape[0] != out->shape[0] ||
        q->shape[1] != out->shape[1] || q->shape[2] != out->shape[2]) {
        return failf(HG_ERR_SHAPE, "mla: q and out shapes must match 3-D [total_q, H_q, D]");
    }

    const int64_t total_q = q->shape[0];
    const int64_t h_q = q->shape[1];
    const int64_t head_dim = q->shape[2];
    const int64_t rope_dim = args->rope_dim > 0 ? args->rope_dim : 64;
    const int64_t topk = indices->shape[indices->ndim - 1];
    const int64_t kv_slots = kv->shape[0];
    const int64_t topk_stride = indices->stride[indices->ndim - 1];

    const auto* pos_ptr = static_cast<const int32_t*>(args->token_positions->data);
    const auto* cs_ptr = static_cast<const float*>(args->cos_sin_cache->data);
    const auto* idx_ptr = static_cast<const int32_t*>(indices->data);
    const auto* len_ptr = args->topk_length ? static_cast<const int32_t*>(args->topk_length->data) : nullptr;
    const auto* sink_ptr = args->attn_sink ? static_cast<const float*>(args->attn_sink->data) : nullptr;
    const double log2e = 1.4426950408889634;
    const double ln2 = 0.6931471805599453;

    auto read_kv_elem = [&](int64_t slot, int64_t d) -> float {
        if (kv->dtype == HG_BF16) {
            int64_t off = (kv->ndim == 3) ? (slot * kv->stride[0] + d * kv->stride[2])
                                          : (slot * kv->stride[0] + d * kv->stride[1]);
            return bf16_to_f32(static_cast<const uint16_t*>(kv->data)[off]);
        }
        return read_scalar_as_f32(kv, slot * kv->stride[0] + d);
    };

    std::vector<float> keys(static_cast<size_t>(topk * head_dim));
    std::vector<char> valid(static_cast<size_t>(topk));
    std::vector<double> dots(static_cast<size_t>(topk));
    std::vector<float> qvec(static_cast<size_t>(head_dim));
    std::vector<double> acc(static_cast<size_t>(head_dim));
    std::vector<float> ctx(static_cast<size_t>(head_dim));
    std::vector<float> cos_half(static_cast<size_t>(rope_dim / 2));
    std::vector<float> sin_half(static_cast<size_t>(rope_dim / 2));

    for (int64_t t = 0; t < total_q; ++t) {
        const int64_t pos = pos_ptr[t * args->token_positions->stride[0]];
        if (pos < 0 || pos >= args->cos_sin_cache->shape[0]) {
            return failf(HG_ERR_SHAPE, "mla: position %lld out of cos_sin_cache range", static_cast<long long>(pos));
        }
        const float* cs_row = cs_ptr + pos * args->cos_sin_cache->stride[0];
        for (int64_t j = 0; j < rope_dim / 2; ++j) {
            cos_half[static_cast<size_t>(j)] = cs_row[j * args->cos_sin_cache->stride[1]];
            sin_half[static_cast<size_t>(j)] = cs_row[(rope_dim / 2 + j) * args->cos_sin_cache->stride[1]];
        }

        const int64_t row_topk = len_ptr ? static_cast<int64_t>(len_ptr[t * args->topk_length->stride[0]]) : topk;
        for (int64_t j = 0; j < topk; ++j) {
            const int64_t slot = idx_ptr[t * indices->stride[0] + j * topk_stride];
            valid[static_cast<size_t>(j)] = (j < row_topk && slot >= 0 && slot < kv_slots) ? 1 : 0;
            if (valid[static_cast<size_t>(j)]) {
                for (int64_t d = 0; d < head_dim; ++d) {
                    keys[static_cast<size_t>(j * head_dim + d)] = read_kv_elem(slot, d);
                }
            }
        }

        for (int64_t h = 0; h < h_q; ++h) {
            double sqr_sum = 0.0;
            for (int64_t d = 0; d < head_dim; ++d) {
                float v = read_scalar_as_f32(q, t * q->stride[0] + h * q->stride[1] + d * q->stride[2]);
                qvec[static_cast<size_t>(d)] = v;
                sqr_sum += static_cast<double>(v) * static_cast<double>(v);
            }
            for (int64_t j = 0; j < rope_dim / 2; ++j) {
                const int64_t d0 = (head_dim - rope_dim) + 2 * j;
                const float x0 = qvec[static_cast<size_t>(d0)];
                const float x1 = qvec[static_cast<size_t>(d0 + 1)];
                const float c = cos_half[static_cast<size_t>(j)];
                const float s = sin_half[static_cast<size_t>(j)];
                qvec[static_cast<size_t>(d0)] = bf16_to_f32(f32_to_bf16(x0 * c - x1 * s));
                qvec[static_cast<size_t>(d0 + 1)] = bf16_to_f32(f32_to_bf16(x0 * s + x1 * c));
            }
            double mult = static_cast<double>(args->sm_scale) * log2e;
            if (args->enable_q_norm != 0) {
                double mean = sqr_sum / static_cast<double>(head_dim) + static_cast<double>(args->rms_norm_eps);
                mult /= std::sqrt(mean);
            }

            double mi = -std::numeric_limits<double>::infinity();
            for (int64_t j = 0; j < topk; ++j) {
                if (!valid[static_cast<size_t>(j)]) continue;
                const float* key = keys.data() + j * head_dim;
                double dot = 0.0;
                for (int64_t d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(qvec[static_cast<size_t>(d)]) * static_cast<double>(key[d]);
                }
                dots[static_cast<size_t>(j)] = dot;
                mi = std::max(mi, dot * mult);
            }

            double li = 0.0;
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int64_t j = 0; j < topk; ++j) {
                if (!valid[static_cast<size_t>(j)]) continue;
                double p = std::exp2(dots[static_cast<size_t>(j)] * mult - mi);
                double p_mma = static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(p))));
                li += p;
                const float* key = keys.data() + j * head_dim;
                for (int64_t d = 0; d < head_dim; ++d) {
                    acc[static_cast<size_t>(d)] += p_mma * static_cast<double>(key[d]);
                }
            }

            double out_scale = 0.0;
            if (li > 0.0) {
                double sink_term = sink_ptr ? std::exp2(static_cast<double>(sink_ptr[h]) * log2e - mi) : 0.0;
                out_scale = 1.0 / (li + sink_term);
            }

            if (args->softmax_lse != nullptr) {
                float lse_val = (li == 0.0) ? std::numeric_limits<float>::infinity()
                                            : static_cast<float>(mi * ln2 + std::log(li));
                static_cast<float*>(args->softmax_lse->data)[t * args->softmax_lse->stride[0] + h * args->softmax_lse->stride[1]] = lse_val;
            }

            for (int64_t d = 0; d < head_dim; ++d) {
                ctx[static_cast<size_t>(d)] = static_cast<float>(acc[static_cast<size_t>(d)]);
            }
            for (int64_t j = 0; j < rope_dim / 2; ++j) {
                const int64_t d0 = (head_dim - rope_dim) + 2 * j;
                const float x0 = ctx[static_cast<size_t>(d0)];
                const float x1 = ctx[static_cast<size_t>(d0 + 1)];
                const float c = cos_half[static_cast<size_t>(j)];
                const float s = -sin_half[static_cast<size_t>(j)];
                ctx[static_cast<size_t>(d0)] = x0 * c - x1 * s;
                ctx[static_cast<size_t>(d0 + 1)] = x0 * s + x1 * c;
            }

            for (int64_t d = 0; d < head_dim; ++d) {
                float v = static_cast<float>(static_cast<double>(ctx[static_cast<size_t>(d)]) * out_scale);
                write_scalar_from_f32(out, t * out->stride[0] + h * out->stride[1] + d * out->stride[2], v);
            }
        }
    }
    return HG_OK;
}

int32_t cpu_mla_prefill_workspace(const hg_mla_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "mla_prefill_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_mla_prefill(const hg_mla_args_t* args, void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    return run_mla_impl(args);
}

int32_t cpu_mla_decode_workspace(const hg_mla_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "mla_decode_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_mla_decode(const hg_mla_args_t* args, void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    return run_mla_impl(args);
}

/* ========================================================================= *
 * OP-A4: Sparse Indexer & Candidate Chain
 * ========================================================================= */

int32_t cpu_indexer_topk_workspace(const hg_indexer_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "indexer_topk_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_indexer_topk(const hg_indexer_args_t* args, void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    if (!args || !args->q || !args->k || !args->weights || !args->cu_seq_len_k_start ||
        !args->cu_seq_len_k_end || !args->topk_indices) {
        return failf(HG_ERR_INVALID, "indexer_topk: null required argument");
    }
    const int64_t sq = args->q->shape[0];
    const int64_t nh = args->q->shape[1];
    const int64_t skv = args->k->shape[0];
    const int64_t head_dim = (args->q->dtype == HG_MXFP4) ? (args->q->shape[2] * 2) : args->q->shape[2];
    const int32_t topk = args->top_k;
    if (topk <= 0) return failf(HG_ERR_SHAPE, "indexer_topk: top_k must be positive");

    const auto* starts = static_cast<const int32_t*>(args->cu_seq_len_k_start->data);
    const auto* ends = static_cast<const int32_t*>(args->cu_seq_len_k_end->data);
    const uint16_t kNegInfBf16 = 0xff80u;

    auto read_qk_elem = [&](const hg_tensor_t* t, int64_t r, int64_t h, int64_t d) -> float {
        if (t->dtype == HG_BF16) {
            int64_t off = (t->ndim == 3) ? (r * t->stride[0] + h * t->stride[1] + d * t->stride[2])
                                         : (r * t->stride[0] + d * t->stride[1]);
            return bf16_to_f32(static_cast<const uint16_t*>(t->data)[off]);
        }
        int64_t byte_off = (t->ndim == 3) ? (r * t->stride[0] + h * t->stride[1] + (d >> 1) * t->stride[2])
                                          : (r * t->stride[0] + (d >> 1) * t->stride[1]);
        uint8_t byte = static_cast<const uint8_t*>(t->data)[byte_off];
        float v = e2m1_to_f32((d & 1) ? static_cast<uint8_t>(byte >> 4) : (byte & 0x0fu));
        if (t->scale_data) {
            int64_t sf_off = (t->ndim == 3) ? (r * t->scale_stride[0] + h * t->scale_stride[1] + (d / 32) * t->scale_stride[2])
                                            : (r * t->scale_stride[0] + (d / 32) * t->scale_stride[1]);
            v *= read_scale_as_f32(t, sf_off);
        }
        return v;
    };

    for (int64_t row = 0; row < sq; ++row) {
        const int32_t start = std::max<int32_t>(0, starts[row * args->cu_seq_len_k_start->stride[0]]);
        const int32_t end = std::min<int32_t>(static_cast<int32_t>(skv), ends[row * args->cu_seq_len_k_end->stride[0]]);
        std::vector<float> sw(static_cast<size_t>(nh), 0.0f);
        for (int64_t h = 0; h < nh; ++h) {
            float raw = read_scalar_as_f32(args->weights, row * args->weights->stride[0] + h * args->weights->stride[1]);
            sw[static_cast<size_t>(h)] = bf16_to_f32(f32_to_bf16((raw * args->softmax_scale) * args->head_scale));
        }

        std::vector<std::pair<float, int32_t>> cand;
        if (end > start) cand.reserve(static_cast<size_t>(end - start));

        for (int64_t j = 0; j < skv; ++j) {
            float score_val = -std::numeric_limits<float>::infinity();
            uint16_t score_bf16 = kNegInfBf16;
            if (j >= start && j < end) {
                double tot = 0.0;
                for (int64_t h = 0; h < nh; ++h) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < head_dim; ++d) {
                        dot += static_cast<double>(read_qk_elem(args->q, row, h, d)) *
                               static_cast<double>(read_qk_elem(args->k, j, 0, d));
                    }
                    if (dot > 0.0) {
                        tot += dot * static_cast<double>(sw[static_cast<size_t>(h)]);
                    }
                }
                score_bf16 = f32_to_bf16(static_cast<float>(tot));
                score_val = bf16_to_f32(score_bf16);
                cand.emplace_back(score_val, static_cast<int32_t>(j));
            }
            if (args->scores != nullptr) {
                static_cast<uint16_t*>(args->scores->data)[row * args->scores->stride[0] + j * args->scores->stride[1]] = score_bf16;
            }
        }

        std::stable_sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        const int32_t keep = std::min<int32_t>(topk, static_cast<int32_t>(cand.size()));
        std::vector<int32_t> picked(static_cast<size_t>(keep));
        for (int32_t i = 0; i < keep; ++i) {
            picked[static_cast<size_t>(i)] = cand[static_cast<size_t>(i)].second;
        }
        std::sort(picked.begin(), picked.end());
        int32_t* dst = static_cast<int32_t*>(args->topk_indices->data) + row * args->topk_indices->stride[0];
        for (int32_t i = 0; i < topk; ++i) {
            dst[i * args->topk_indices->stride[1]] = (i < keep) ? picked[static_cast<size_t>(i)] : -1;
        }
    }
    return HG_OK;
}

int32_t cpu_candidate_chain_workspace(const hg_candidate_chain_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "candidate_chain_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_candidate_chain(const hg_candidate_chain_args_t* args, void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    if (!args || !args->scores || !args->valid_lens || !args->blocks ||
        !args->valid_blocks || !args->indices || !args->selected) {
        return failf(HG_ERR_INVALID, "candidate_chain: null required argument");
    }
    const int64_t rows = args->scores->shape[0];
    const int64_t max_cols = args->scores->shape[1];
    const int32_t bs = args->block_size;
    if (bs <= 0) return failf(HG_ERR_SHAPE, "candidate_chain: block_size must be positive");

    const auto* vlens = static_cast<const int32_t*>(args->valid_lens->data);
    for (int64_t r = 0; r < rows; ++r) {
        const int32_t vlen = std::max<int32_t>(0, std::min<int32_t>(static_cast<int32_t>(max_cols), vlens[r * args->valid_lens->stride[0]]));
        const int32_t n_blocks = (vlen + bs - 1) / bs;
        int32_t* blk_row = static_cast<int32_t*>(args->blocks->data) + r * args->blocks->stride[0];
        int32_t vb = 0;

        if (args->mode == 1) {
            vb = static_cast<const int32_t*>(args->valid_blocks->data)[r * args->valid_blocks->stride[0]];
        } else {
            vb = n_blocks;
            std::vector<std::pair<float, int32_t>> bscores(static_cast<size_t>(n_blocks));
            for (int32_t b = 0; b < n_blocks; ++b) {
                float mx = -std::numeric_limits<float>::infinity();
                if (b + 1 == n_blocks) {
                    mx = std::numeric_limits<float>::infinity();
                } else {
                    const int32_t t0 = b * bs;
                    const int32_t t1 = std::min(vlen, t0 + bs);
                    for (int32_t t = t0; t < t1; ++t) {
                        mx = std::max(mx, read_scalar_as_f32(args->scores, r * args->scores->stride[0] + t * args->scores->stride[1]));
                    }
                }
                bscores[static_cast<size_t>(b)] = {mx, b};
            }
            std::stable_sort(bscores.begin(), bscores.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            const int32_t keep_b = std::min(args->topk_blocks, n_blocks);
            std::vector<int32_t> picked_b(static_cast<size_t>(keep_b));
            for (int32_t i = 0; i < keep_b; ++i) picked_b[static_cast<size_t>(i)] = bscores[static_cast<size_t>(i)].second;
            std::sort(picked_b.begin(), picked_b.end());
            for (int32_t i = 0; i < args->topk_blocks; ++i) {
                blk_row[i * args->blocks->stride[1]] = (i < keep_b) ? picked_b[static_cast<size_t>(i)] : -1;
            }
            static_cast<int32_t*>(args->valid_blocks->data)[r * args->valid_blocks->stride[0]] = vb;
        }

        std::vector<std::pair<float, int32_t>> tok_cands;
        const int32_t inspect_b = std::min(args->topk_blocks, vb);
        for (int32_t bi = 0; bi < inspect_b; ++bi) {
            const int32_t b = blk_row[bi * args->blocks->stride[1]];
            if (b < 0) continue;
            const int32_t t0 = b * bs;
            const int32_t t1 = std::min(vlen, t0 + bs);
            for (int32_t t = t0; t < t1; ++t) {
                float sc = read_scalar_as_f32(args->scores, r * args->scores->stride[0] + t * args->scores->stride[1]);
                tok_cands.emplace_back(sc, t);
            }
        }
        std::stable_sort(tok_cands.begin(), tok_cands.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        const int32_t keep_t = std::min<int32_t>(args->top_k, static_cast<int32_t>(tok_cands.size()));
        std::vector<int32_t> picked_t(static_cast<size_t>(keep_t));
        for (int32_t i = 0; i < keep_t; ++i) picked_t[static_cast<size_t>(i)] = tok_cands[static_cast<size_t>(i)].second;
        std::sort(picked_t.begin(), picked_t.end());
        int32_t* dst = static_cast<int32_t*>(args->indices->data) + r * args->indices->stride[0];
        for (int32_t i = 0; i < args->top_k; ++i) {
            dst[i * args->indices->stride[1]] = (i < keep_t) ? picked_t[static_cast<size_t>(i)] : -1;
        }
        static_cast<int32_t*>(args->selected->data)[r * args->selected->stride[0]] = keep_t;
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-A5: EP Dispatch & Combine (Multi-Process Host Rendezvous)
 * ========================================================================= */

int32_t cpu_ep_create(const hg_ep_config_t* cfg, hg_ep_handle_t* out_handle) {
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
    auto* ctx = new EpContext();
    ctx->tag = cfg->session_tag;
    ctx->session_dir = std::string(cfg->rendezvous_dir) + "/" + ctx->tag;
    if (!mkdir_p(ctx->session_dir)) {
        delete ctx;
        return failf(HG_ERR_BACKEND, "ep_create: failed to create rendezvous dir");
    }
    ctx->num_ranks = cfg->num_ranks;
    ctx->rank = cfg->rank;
    ctx->num_experts = cfg->num_experts;
    ctx->num_topk = cfg->num_topk;
    ctx->hidden = cfg->hidden;
    ctx->max_tokens_per_rank = cfg->max_tokens_per_rank;
    ctx->expert_alignment = cfg->expert_alignment > 0 ? cfg->expert_alignment : 128;
    ctx->timeout_ms = cfg->timeout_ms > 0 ? cfg->timeout_ms : 30000;
    *out_handle = ctx;
    return HG_OK;
}

int32_t cpu_ep_destroy(hg_ep_handle_t handle) {
    auto* ctx = static_cast<EpContext*>(handle);
    if (!ctx) return HG_OK;
    cleanup_session_dir_on_destroy(ctx->session_dir, ctx->rank, ctx->num_ranks, ctx->created_files);
    delete ctx;
    return HG_OK;
}

int32_t cpu_ep_selftest(hg_ep_handle_t handle, int32_t round) {
    auto* ctx = static_cast<EpContext*>(handle);
    if (!ctx) return failf(HG_ERR_INVALID, "ep_selftest: null handle");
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

int32_t cpu_ep_dispatch_workspace(hg_ep_handle_t handle, const hg_tensor_t* x,
                                    const hg_tensor_t* topk_idx, size_t* out_bytes) {
    if (!handle || !x || !topk_idx || !out_bytes) {
        return failf(HG_ERR_INVALID, "ep_dispatch_workspace: null argument");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_ep_dispatch(hg_ep_handle_t handle, const hg_tensor_t* x, const hg_tensor_t* topk_idx,
                        hg_tensor_t* out_recv_x, hg_tensor_t* out_recv_topk_idx,
                        hg_tensor_t* out_expert_counts, hg_tensor_t* out_expert_offsets,
                        void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    auto* ctx = static_cast<EpContext*>(handle);
    if (!ctx || !x || !topk_idx || !out_recv_x || !out_recv_topk_idx ||
        !out_expert_counts || !out_expert_offsets) {
        return failf(HG_ERR_INVALID, "ep_dispatch: null required argument");
    }
    const int32_t tokens = static_cast<int32_t>(x->shape[0]);
    const int32_t hidden = ctx->hidden;
    const int32_t topk = ctx->num_topk;
    const int32_t local_experts = ctx->num_experts / ctx->num_ranks;
    ctx->last_send_tokens = tokens;

    /* Serialize local payload [int32 tokens, float x[tokens*hidden], int32 idx[tokens*topk]]. */
    std::vector<uint8_t> blob(sizeof(int32_t) + static_cast<size_t>(tokens) * hidden * sizeof(float) +
                              static_cast<size_t>(tokens) * topk * sizeof(int32_t));
    std::memcpy(blob.data(), &tokens, sizeof(int32_t));
    auto* fdst = reinterpret_cast<float*>(blob.data() + sizeof(int32_t));
    for (int32_t t = 0; t < tokens; ++t) {
        for (int32_t h = 0; h < hidden; ++h) {
            fdst[t * hidden + h] = read_scalar_as_f32(x, t * x->stride[0] + h * x->stride[1]);
        }
    }
    auto* idst = reinterpret_cast<int32_t*>(blob.data() + sizeof(int32_t) +
                                            static_cast<size_t>(tokens) * hidden * sizeof(float));
    const auto* src_idx = static_cast<const int32_t*>(topk_idx->data);
    for (int32_t t = 0; t < tokens; ++t) {
        for (int32_t s = 0; s < topk; ++s) {
            idst[t * topk + s] = src_idx[t * topk_idx->stride[0] + s * topk_idx->stride[1]];
        }
    }

    const int64_t epoch = ctx->dispatch_epoch++;
    std::string my_file = ctx->session_dir + "/disp_" + std::to_string(epoch) + "_r" + std::to_string(ctx->rank) + ".bin";
    if (!write_file_atomic(my_file, blob.data(), blob.size())) {
        return failf(HG_ERR_BACKEND, "ep_dispatch: failed writing payload");
    }
    ctx->created_files.push_back(my_file);

    struct RankPayload {
        int32_t tokens = 0;
        std::vector<float> x;
        std::vector<int32_t> idx;
    };
    std::vector<RankPayload> all(static_cast<size_t>(ctx->num_ranks));
    std::vector<EpMetaEntry> items;
    for (int32_t r = 0; r < ctx->num_ranks; ++r) {
        std::string p = ctx->session_dir + "/disp_" + std::to_string(epoch) + "_r" + std::to_string(r) + ".bin";
        std::vector<uint8_t> raw;
        if (!read_file_when_ready(p, ctx->timeout_ms, &raw) || raw.size() < sizeof(int32_t)) {
            return failf(HG_ERR_BACKEND, "ep_dispatch: timeout waiting for rank %d", r);
        }
        int32_t rt = 0;
        std::memcpy(&rt, raw.data(), sizeof(int32_t));
        all[r].tokens = rt;
        all[r].x.resize(static_cast<size_t>(rt) * hidden);
        all[r].idx.resize(static_cast<size_t>(rt) * topk);
        if (rt > 0) {
            std::memcpy(all[r].x.data(), raw.data() + sizeof(int32_t), static_cast<size_t>(rt) * hidden * sizeof(float));
            std::memcpy(all[r].idx.data(),
                        raw.data() + sizeof(int32_t) + static_cast<size_t>(rt) * hidden * sizeof(float),
                        static_cast<size_t>(rt) * topk * sizeof(int32_t));
        }
        for (int32_t t = 0; t < rt; ++t) {
            for (int32_t s = 0; s < topk; ++s) {
                int32_t ge = all[r].idx[static_cast<size_t>(t * topk + s)];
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

    auto* out_cnt = static_cast<int32_t*>(out_expert_counts->data);
    auto* out_off = static_cast<int32_t*>(out_expert_offsets->data);
    int64_t cur_row = 0;
    out_off[0] = 0;
    for (int32_t le = 0; le < local_experts; ++le) {
        int32_t c = counts[static_cast<size_t>(le)];
        out_cnt[le * out_expert_counts->stride[0]] = c;
        int64_t padded = (c > 0) ? align_up_i64(c, ctx->expert_alignment) : 0;
        cur_row += padded;
        out_off[(le + 1) * out_expert_offsets->stride[0]] = static_cast<int32_t>(cur_row);
    }
    if (cur_row > out_recv_x->shape[0]) {
        return failf(HG_ERR_SHAPE, "ep_dispatch: out_recv_x rows (%lld) < aligned rows (%lld)",
                     static_cast<long long>(out_recv_x->shape[0]), static_cast<long long>(cur_row));
    }

    ctx->last_padded_rows = static_cast<int32_t>(cur_row);
    ctx->expanded_meta.clear();
    ctx->expanded_meta.reserve(items.size());
    ctx->row_to_expanded_idx.clear();
    ctx->row_to_expanded_idx.reserve(items.size());

    /* Zero aligned output slots first. */
    for (int64_t r = 0; r < cur_row; ++r) {
        for (int32_t h = 0; h < hidden; ++h) {
            write_scalar_from_f32(out_recv_x, r * out_recv_x->stride[0] + h * out_recv_x->stride[1], 0.0f);
        }
        for (int32_t s = 0; s < topk; ++s) {
            static_cast<int32_t*>(out_recv_topk_idx->data)[r * out_recv_topk_idx->stride[0] + s * out_recv_topk_idx->stride[1]] = -1;
        }
    }

    std::vector<int32_t> placed(static_cast<size_t>(local_experts), 0);
    for (const auto& it : items) {
        int32_t exp_row = out_off[it.local_expert * out_expert_offsets->stride[0]] + placed[static_cast<size_t>(it.local_expert)]++;
        const float* xsrc = all[it.src_rank].x.data() + static_cast<size_t>(it.src_token) * hidden;
        for (int32_t h = 0; h < hidden; ++h) {
            write_scalar_from_f32(out_recv_x, exp_row * out_recv_x->stride[0] + h * out_recv_x->stride[1], xsrc[h]);
        }
        static_cast<int32_t*>(out_recv_topk_idx->data)[exp_row * out_recv_topk_idx->stride[0]] =
            it.local_expert + ctx->rank * local_experts;
        ctx->expanded_meta.push_back(it);
        ctx->row_to_expanded_idx.push_back(exp_row);
    }
    return HG_OK;
}

int32_t cpu_ep_combine_workspace(hg_ep_handle_t handle, const hg_tensor_t* expert_out,
                                   const hg_tensor_t* topk_idx, size_t* out_bytes) {
    if (!handle || !expert_out || !topk_idx || !out_bytes) {
        return failf(HG_ERR_INVALID, "ep_combine_workspace: null argument");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_ep_combine(hg_ep_handle_t handle, const hg_tensor_t* expert_out,
                       const hg_tensor_t* topk_idx, const hg_tensor_t* topk_weights,
                       const hg_tensor_t* bias, hg_tensor_t* out_tokens,
                       void* workspace, size_t workspace_bytes, void* stream) {
    (void)topk_idx;
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    auto* ctx = static_cast<EpContext*>(handle);
    if (!ctx || !expert_out || !topk_weights || !out_tokens) {
        return failf(HG_ERR_INVALID, "ep_combine: null required argument");
    }
    const int32_t hidden = ctx->hidden;
    const int32_t topk = ctx->num_topk;
    const int32_t my_tokens = static_cast<int32_t>(out_tokens->shape[0]);
    const int64_t count = static_cast<int64_t>(ctx->expanded_meta.size());

    struct CombRecord {
        int32_t src_rank;
        int32_t src_token;
        int32_t slot;
    };
    const size_t rec_stride = sizeof(CombRecord) + static_cast<size_t>(hidden) * sizeof(float);
    std::vector<uint8_t> blob(sizeof(int64_t) + static_cast<size_t>(count) * rec_stride);
    std::memcpy(blob.data(), &count, sizeof(int64_t));
    for (int64_t i = 0; i < count; ++i) {
        const EpMetaEntry& m = ctx->expanded_meta[static_cast<size_t>(i)];
        const int32_t exp_row = ctx->row_to_expanded_idx[static_cast<size_t>(i)];
        CombRecord rec{m.src_rank, m.src_token, m.slot};
        uint8_t* dst = blob.data() + sizeof(int64_t) + static_cast<size_t>(i) * rec_stride;
        std::memcpy(dst, &rec, sizeof(rec));
        auto* vdst = reinterpret_cast<float*>(dst + sizeof(rec));
        for (int32_t h = 0; h < hidden; ++h) {
            vdst[h] = read_scalar_as_f32(expert_out, exp_row * expert_out->stride[0] + h * expert_out->stride[1]);
        }
    }

    const int64_t epoch = ctx->combine_epoch++;
    std::string my_file = ctx->session_dir + "/comb_" + std::to_string(epoch) + "_r" + std::to_string(ctx->rank) + ".bin";
    if (!write_file_atomic(my_file, blob.data(), blob.size())) {
        return failf(HG_ERR_BACKEND, "ep_combine: failed writing payload");
    }
    ctx->created_files.push_back(my_file);

    std::vector<double> acc(static_cast<size_t>(my_tokens) * hidden, 0.0);
    for (int32_t r = 0; r < ctx->num_ranks; ++r) {
        std::string p = ctx->session_dir + "/comb_" + std::to_string(epoch) + "_r" + std::to_string(r) + ".bin";
        std::vector<uint8_t> raw;
        if (!read_file_when_ready(p, ctx->timeout_ms, &raw) || raw.size() < sizeof(int64_t)) {
            return failf(HG_ERR_BACKEND, "ep_combine: timeout waiting for rank %d", r);
        }
        int64_t nrec = 0;
        std::memcpy(&nrec, raw.data(), sizeof(int64_t));
        for (int64_t i = 0; i < nrec; ++i) {
            const uint8_t* src = raw.data() + sizeof(int64_t) + static_cast<size_t>(i) * rec_stride;
            CombRecord rec{};
            std::memcpy(&rec, src, sizeof(rec));
            if (rec.src_rank != ctx->rank || rec.src_token < 0 || rec.src_token >= my_tokens) {
                continue;
            }
            const double w = static_cast<double>(
                read_scalar_as_f32(topk_weights, rec.src_token * topk_weights->stride[0] + rec.slot * topk_weights->stride[1]));
            const auto* vec = reinterpret_cast<const float*>(src + sizeof(rec));
            (void)topk;
            for (int32_t h = 0; h < hidden; ++h) {
                acc[static_cast<size_t>(rec.src_token) * hidden + h] += w * static_cast<double>(vec[h]);
            }
        }
    }

    for (int32_t t = 0; t < my_tokens; ++t) {
        for (int32_t h = 0; h < hidden; ++h) {
            double v = acc[static_cast<size_t>(t) * hidden + h];
            if (bias != nullptr) {
                if (bias->ndim == 1) {
                    v += static_cast<double>(read_scalar_as_f32(bias, h * bias->stride[0]));
                } else {
                    v += static_cast<double>(read_scalar_as_f32(bias, t * bias->stride[0] + h * bias->stride[1]));
                }
            }
            write_scalar_from_f32(out_tokens, t * out_tokens->stride[0] + h * out_tokens->stride[1], static_cast<float>(v));
        }
    }
    return HG_OK;
}

}  // namespace hg_cpu
