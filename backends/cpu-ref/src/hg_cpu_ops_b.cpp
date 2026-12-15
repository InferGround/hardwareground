#include "hg_cpu_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace hg_cpu {

namespace {

inline float read_val(const hg_tensor_t* t, int64_t off) {
    if (t->dtype == HG_F32) return static_cast<const float*>(t->data)[off];
    if (t->dtype == HG_BF16) return bf16_to_f32(static_cast<const uint16_t*>(t->data)[off]);
    return 0.0f;
}

inline void write_val(hg_tensor_t* t, int64_t off, float v) {
    if (t->dtype == HG_F32) {
        static_cast<float*>(t->data)[off] = v;
    } else if (t->dtype == HG_BF16) {
        static_cast<uint16_t*>(t->data)[off] = f32_to_bf16(v);
    }
}

static inline float sinkhorn_row_sum4(const float m[4][4], int r) {
    return (m[r][0] + m[r][2]) + (m[r][1] + m[r][3]);
}

static inline float sinkhorn_col_sum4(const float m[4][4], int c) {
    return (m[0][c] + m[2][c]) + (m[1][c] + m[3][c]);
}

static void sinkhorn_row_iters(const float src[16], float dst[16], float eps, int32_t iters) {
    float m[4][4];
    for (int r = 0; r < 4; ++r) {
        float rmax = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < 4; ++c) {
            rmax = std::fmax(rmax, src[r * 4 + c]);
        }
        float e[4];
        for (int c = 0; c < 4; ++c) {
            e[c] = std::exp(src[r * 4 + c] - rmax);
        }
        const float rsum = (e[0] + e[2]) + (e[1] + e[3]);
        for (int c = 0; c < 4; ++c) {
            m[r][c] = e[c] / rsum + eps;
        }
    }
    for (int c = 0; c < 4; ++c) {
        const float csum = sinkhorn_col_sum4(m, c);
        for (int r = 0; r < 4; ++r) {
            m[r][c] = m[r][c] / (csum + eps);
        }
    }
    for (int32_t it = 1; it < iters; ++it) {
        for (int r = 0; r < 4; ++r) {
            const float rsum = sinkhorn_row_sum4(m, r);
            for (int c = 0; c < 4; ++c) {
                m[r][c] = m[r][c] / (rsum + eps);
            }
        }
        for (int c = 0; c < 4; ++c) {
            const float csum = sinkhorn_col_sum4(m, c);
            for (int r = 0; r < 4; ++r) {
                m[r][c] = m[r][c] / (csum + eps);
            }
        }
    }
    for (int k = 0; k < 16; ++k) {
        dst[k] = m[k / 4][k % 4];
    }
}

}  // namespace

/* ========================================================================= *
 * OP-B1: RMSNorm + Dynamic Block Quantization
 * ========================================================================= */

static int32_t validate_rmsnorm_quant(const hg_rmsnorm_quant_args_t* args) {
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
            return failf(HG_ERR_UNSUPPORTED, "rmsnorm_quant: group_size=%d must be 32 or 128 for FP8",
                         args->group_size);
        }
        if ((d % args->group_size) != 0) {
            return failf(HG_ERR_SHAPE, "rmsnorm_quant: D=%lld must be divisible by group_size=%d",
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

int32_t cpu_rmsnorm_quant_workspace(const hg_rmsnorm_quant_args_t* args, size_t* out_bytes) {
    if (!out_bytes) return failf(HG_ERR_INVALID, "rmsnorm_quant_workspace: out_bytes is null");
    int32_t rc = validate_rmsnorm_quant(args);
    if (rc != HG_OK) return rc;
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_rmsnorm_quant(const hg_rmsnorm_quant_args_t* args, void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    int32_t rc = validate_rmsnorm_quant(args);
    if (rc != HG_OK) return rc;

    const int64_t m = args->x->shape[0];
    const int64_t d = args->x->shape[1];
    const bool has_res = (args->residual != nullptr);
    const bool x_bf16 = (args->x->dtype == HG_BF16);
    const bool do_quant = (args->y->dtype == HG_FP8_E4M3);
    const int64_t gs = args->group_size > 0 ? args->group_size : 32;
    const int64_t groups = d / gs;

    std::vector<float> x_row(static_cast<size_t>(d));
    std::vector<float> y_row(static_cast<size_t>(d));

    for (int64_t r = 0; r < m; ++r) {
        float sq = 0.0f;
        for (int64_t c = 0; c < d; ++c) {
            float v = read_val(args->x, r * args->x->stride[0] + c * args->x->stride[1]);
            if (has_res) {
                float rv = read_val(args->residual, r * args->residual->stride[0] + c * args->residual->stride[1]);
                float sum = v + rv;
                if (x_bf16) {
                    uint16_t b = f32_to_bf16(sum);
                    v = bf16_to_f32(b);
                    if (args->residual_out->dtype == HG_BF16) {
                        static_cast<uint16_t*>(args->residual_out->data)[r * args->residual_out->stride[0] + c * args->residual_out->stride[1]] = b;
                    } else {
                        write_val(args->residual_out, r * args->residual_out->stride[0] + c * args->residual_out->stride[1], v);
                    }
                } else {
                    v = sum;
                    write_val(args->residual_out, r * args->residual_out->stride[0] + c * args->residual_out->stride[1], v);
                }
            }
            x_row[static_cast<size_t>(c)] = v;
            sq += v * v;
        }

        const float rstd = 1.0f / std::sqrt(sq / static_cast<float>(d) + args->eps);
        for (int64_t c = 0; c < d; ++c) {
            float wv = read_val(args->w, c * args->w->stride[0]);
            float yn = x_row[static_cast<size_t>(c)] * rstd * (wv * args->out_scale);
            float yr = x_bf16 ? bf16_to_f32(f32_to_bf16(yn)) : yn;
            y_row[static_cast<size_t>(c)] = yr;
            if (args->y_origin != nullptr) {
                write_val(args->y_origin, r * args->y_origin->stride[0] + c * args->y_origin->stride[1], yr);
            }
            if (!do_quant) {
                write_val(args->y, r * args->y->stride[0] + c * args->y->stride[1], yr);
            }
        }

        if (do_quant) {
            auto* y_fp8 = static_cast<uint8_t*>(args->y->data);
            for (int64_t g = 0; g < groups; ++g) {
                float amax = 0.0f;
                for (int64_t c = 0; c < gs; ++c) {
                    amax = std::fmax(amax, std::fabs(y_row[static_cast<size_t>(g * gs + c)]));
                }
                if (!(amax > 1e-4f)) {
                    amax = 1e-4f;
                }
                const float raw_scale = amax / 448.0f;
                float qscale = 1.0f / raw_scale;
                float store_f32 = raw_scale;
                uint8_t store_u8 = 127;
                if (args->round_sf_ue8m0 != 0 || args->y->scale_dtype == HG_UE8M0) {
                    const int32_t e = ue8m0_exp_scale(raw_scale);
                    qscale = exp_to_f32(e);
                    store_u8 = exp_to_ue8m0_byte(e);
                    store_f32 = ue8m0_to_f32(store_u8);
                }
                const int64_t sf_off = r * args->y->scale_stride[0] + g * args->y->scale_stride[1];
                if (args->y->scale_dtype == HG_UE8M0) {
                    static_cast<uint8_t*>(args->y->scale_data)[sf_off] = store_u8;
                } else {
                    static_cast<float*>(args->y->scale_data)[sf_off] = store_f32;
                }
                for (int64_t c = 0; c < gs; ++c) {
                    const int64_t idx = g * gs + c;
                    y_fp8[r * args->y->stride[0] + idx * args->y->stride[1]] =
                        f32_to_fp8_e4m3(y_row[static_cast<size_t>(idx)] * qscale);
                }
            }
        }
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-B2: KV Norm + YaRN RoPE + Paged KV Write
 * ========================================================================= */

int32_t cpu_kv_norm_rope_write_workspace(const hg_kv_norm_rope_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "kv_norm_rope_write_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_kv_norm_rope_write(const hg_kv_norm_rope_args_t* args, void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    if (!args || !args->kv || !args->weight || !args->positions || !args->cos_sin_cache) {
        return failf(HG_ERR_INVALID, "kv_norm_rope_write: null required argument");
    }
    const int64_t n = args->kv->shape[0];
    const int64_t d = args->kv->shape[args->kv->ndim - 1];
    const int32_t rope_dim = args->rope_dim;
    const int32_t rope_off = args->rope_offset;
    const int32_t gs = args->group_size > 0 ? args->group_size : 32;

    if (rope_dim < 0 || rope_off < 0 || rope_off + rope_dim > d || (rope_dim % 2) != 0) {
        return failf(HG_ERR_SHAPE, "kv_norm_rope_write: invalid rope_offset/rope_dim");
    }

    const auto* pos_ptr = static_cast<const int32_t*>(args->positions->data);
    const auto* cs_ptr = static_cast<const float*>(args->cos_sin_cache->data);
    const int32_t* slot_ptr = args->slot_mapping ? static_cast<const int32_t*>(args->slot_mapping->data) : nullptr;
    const int64_t block_size = (args->kv_cache && args->kv_cache->ndim >= 2) ? args->kv_cache->shape[1] : 1;

    std::vector<float> buf(static_cast<size_t>(d));
    for (int64_t t = 0; t < n; ++t) {
        float sq = 0.0f;
        for (int64_t c = 0; c < d; ++c) {
            const int64_t off = (args->kv->ndim == 3)
                                    ? (t * args->kv->stride[0] + c * args->kv->stride[2])
                                    : (t * args->kv->stride[0] + c * args->kv->stride[1]);
            float v = read_val(args->kv, off);
            buf[static_cast<size_t>(c)] = v;
            sq += v * v;
        }
        const float rstd = 1.0f / std::sqrt(sq / static_cast<float>(d) + args->norm_eps);
        for (int64_t c = 0; c < d; ++c) {
            float wv = read_val(args->weight, c * args->weight->stride[0]);
            buf[static_cast<size_t>(c)] = bf16_to_f32(f32_to_bf16(buf[static_cast<size_t>(c)] * rstd * wv));
        }

        const int64_t pos = pos_ptr[t * args->positions->stride[0]];
        if (pos < 0 || pos >= args->cos_sin_cache->shape[0]) {
            return failf(HG_ERR_SHAPE, "kv_norm_rope_write: position out of range");
        }
        const float* cs_row = cs_ptr + pos * args->cos_sin_cache->stride[0];
        for (int32_t j = 0; j < rope_dim / 2; ++j) {
            const int64_t d0 = rope_off + 2 * j;
            const float c = cs_row[j * args->cos_sin_cache->stride[1]];
            const float s = cs_row[(rope_dim / 2 + j) * args->cos_sin_cache->stride[1]];
            const float x0 = buf[static_cast<size_t>(d0)];
            const float x1 = buf[static_cast<size_t>(d0 + 1)];
            buf[static_cast<size_t>(d0)] = bf16_to_f32(f32_to_bf16(x0 * c - x1 * s));
            buf[static_cast<size_t>(d0 + 1)] = bf16_to_f32(f32_to_bf16(x0 * s + x1 * c));
        }

        std::vector<uint8_t> fp8_row(static_cast<size_t>(d));
        std::vector<uint8_t> sf_row(static_cast<size_t>(d / gs));
        if (args->cast_back != 0 || args->kv_cache != nullptr) {
            const int64_t groups = d / gs;
            for (int64_t g = 0; g < groups; ++g) {
                float amax = 0.0f;
                for (int64_t c = 0; c < gs; ++c) {
                    amax = std::fmax(amax, std::fabs(buf[static_cast<size_t>(g * gs + c)]));
                }
                if (!(amax > 1e-4f)) amax = 1e-4f;
                const int32_t e = ue8m0_exp_scale(amax / 448.0f);
                const float qscale = exp_to_f32(e);
                const uint8_t sf_byte = exp_to_ue8m0_byte(e);
                sf_row[static_cast<size_t>(g)] = sf_byte;
                const float inv_s = ue8m0_to_f32(sf_byte);
                for (int64_t c = 0; c < gs; ++c) {
                    uint8_t code = f32_to_fp8_e4m3(buf[static_cast<size_t>(g * gs + c)] * qscale);
                    fp8_row[static_cast<size_t>(g * gs + c)] = code;
                    if (args->cast_back != 0) {
                        buf[static_cast<size_t>(g * gs + c)] =
                            bf16_to_f32(f32_to_bf16(e4m3_to_f32(code) * inv_s));
                    }
                }
            }
        }

        if (args->kv_cache != nullptr && slot_ptr != nullptr) {
            const int64_t slot = slot_ptr[t * args->slot_mapping->stride[0]];
            if (slot >= 0) {
                const int64_t b = slot / block_size;
                const int64_t bo = slot % block_size;
                auto* dst = static_cast<uint8_t*>(args->kv_cache->data) +
                            b * args->kv_cache->stride[0] + bo * args->kv_cache->stride[1];
                std::memcpy(dst, fp8_row.data(), static_cast<size_t>(d));
                std::memcpy(dst + d, sf_row.data(), static_cast<size_t>(d / gs));
            }
        }

        if (args->out != nullptr) {
            for (int64_t c = 0; c < d; ++c) {
                const int64_t off = (args->out->ndim == 3)
                                        ? (t * args->out->stride[0] + c * args->out->stride[2])
                                        : (t * args->out->stride[0] + c * args->out->stride[1]);
                write_val(args->out, off, buf[static_cast<size_t>(c)]);
            }
        }
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-B3: MoE Router Gate + Token Permute
 * ========================================================================= */

int32_t cpu_moe_router_gate_workspace(const hg_moe_gate_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "moe_router_gate_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_moe_router_gate(const hg_moe_gate_args_t* args, void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    if (!args || !args->x || !args->weight || !args->topk_idx || !args->topk_weights) {
        return failf(HG_ERR_INVALID, "moe_router_gate: null required argument");
    }
    const int64_t tokens = args->x->shape[0];
    const int64_t hidden = args->x->shape[1];
    const int64_t experts = args->weight->shape[0];
    const int32_t topk = args->num_topk;
    if (args->weight->shape[1] != hidden || topk <= 0 || topk > experts) {
        return failf(HG_ERR_SHAPE, "moe_router_gate: invalid shape or topk");
    }

    const uint8_t* mask_ptr = args->mask ? static_cast<const uint8_t*>(args->mask->data) : nullptr;
    int32_t* cnt_ptr = args->expert_counts ? static_cast<int32_t*>(args->expert_counts->data) : nullptr;
    if (cnt_ptr) {
        for (int64_t e = 0; e < experts; ++e) cnt_ptr[e * args->expert_counts->stride[0]] = 0;
    }

    std::vector<double> scores(static_cast<size_t>(experts));
    std::vector<int32_t> order(static_cast<size_t>(experts));
    for (int64_t t = 0; t < tokens; ++t) {
        const bool active = !mask_ptr || (mask_ptr[t * args->mask->stride[0]] != 0);
        if (!active) {
            for (int32_t j = 0; j < topk; ++j) {
                static_cast<int32_t*>(args->topk_idx->data)[t * args->topk_idx->stride[0] + j * args->topk_idx->stride[1]] = -1;
                static_cast<float*>(args->topk_weights->data)[t * args->topk_weights->stride[0] + j * args->topk_weights->stride[1]] = 0.0f;
            }
            continue;
        }
        for (int64_t e = 0; e < experts; ++e) {
            double dot = 0.0;
            for (int64_t h = 0; h < hidden; ++h) {
                dot += static_cast<double>(read_val(args->x, t * args->x->stride[0] + h * args->x->stride[1])) *
                       static_cast<double>(read_val(args->weight, e * args->weight->stride[0] + h * args->weight->stride[1]));
            }
            const double sp = (dot > 20.0) ? dot : std::log(1.0 + std::exp(dot));
            scores[static_cast<size_t>(e)] = std::sqrt(sp);
            order[static_cast<size_t>(e)] = static_cast<int32_t>(e);
        }
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            double ra = scores[static_cast<size_t>(a)] + (args->bias ? static_cast<double>(read_val(args->bias, a * args->bias->stride[0])) : 0.0);
            double rb = scores[static_cast<size_t>(b)] + (args->bias ? static_cast<double>(read_val(args->bias, b * args->bias->stride[0])) : 0.0);
            if (ra != rb) return ra > rb;
            return a < b;
        });
        double denom = 0.0;
        for (int32_t j = 0; j < topk; ++j) {
            denom += scores[static_cast<size_t>(order[static_cast<size_t>(j)])];
        }
        for (int32_t j = 0; j < topk; ++j) {
            const int32_t e = order[static_cast<size_t>(j)];
            static_cast<int32_t*>(args->topk_idx->data)[t * args->topk_idx->stride[0] + j * args->topk_idx->stride[1]] = e;
            static_cast<float*>(args->topk_weights->data)[t * args->topk_weights->stride[0] + j * args->topk_weights->stride[1]] =
                static_cast<float>((scores[static_cast<size_t>(e)] / denom) * static_cast<double>(args->routed_scaling_factor));
            if (cnt_ptr) cnt_ptr[e * args->expert_counts->stride[0]] += 1;
        }
    }

    if (args->permute_indices != nullptr) {
        auto* perm = static_cast<int32_t*>(args->permute_indices->data);
        for (int64_t i = 0; i < tokens * topk; ++i) {
            perm[i * args->permute_indices->stride[0]] = static_cast<int32_t>(i);
        }
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-B4: mHC Mixing & Sinkhorn-20
 * ========================================================================= */

int32_t cpu_mhc_pre_mix_workspace(const hg_mhc_pre_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "mhc_pre_mix_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_mhc_pre_mix(const hg_mhc_pre_args_t* args, void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    if (!args || !args->x_trunk || !args->input_mixes || !args->mhc_scale || !args->mhc_base ||
        !args->pre_mix || !args->post_mix || !args->comb_sinkhorn || !args->out_mixed) {
        return failf(HG_ERR_INVALID, "mhc_pre_mix: null required argument");
    }
    const int64_t n = args->x_trunk->shape[0];
    const int64_t mult = args->x_trunk->shape[1];
    const int64_t hidden = args->x_trunk->shape[2];
    if (mult != 4) return failf(HG_ERR_SHAPE, "mhc_pre_mix: hc_mult must be 4");

    const float s0 = read_val(args->mhc_scale, 0);
    const float s1 = read_val(args->mhc_scale, args->mhc_scale->stride[0]);
    const float s2 = read_val(args->mhc_scale, 2 * args->mhc_scale->stride[0]);

    for (int64_t t = 0; t < n; ++t) {
        float pre_local[4];
        float raw_comb[16];
        float norm_comb[16];
        for (int64_t m = 0; m < 4; ++m) {
            float b_pre = read_val(args->mhc_base, m * args->mhc_base->stride[0]);
            float in_pre = read_val(args->input_mixes, t * args->input_mixes->stride[0] + m * args->input_mixes->stride[1]);
            float pz = std::fma(in_pre, s0, b_pre);
            pre_local[m] = 1.0f / (1.0f + std::exp(-pz)) + args->sinkhorn_eps;
            static_cast<float*>(args->pre_mix->data)[t * args->pre_mix->stride[0] + m * args->pre_mix->stride[1]] = pre_local[m];

            float b_post = read_val(args->mhc_base, (4 + m) * args->mhc_base->stride[0]);
            float in_post = read_val(args->input_mixes, t * args->input_mixes->stride[0] + (4 + m) * args->input_mixes->stride[1]);
            float qz = std::fma(in_post, s1, b_post);
            static_cast<float*>(args->post_mix->data)[t * args->post_mix->stride[0] + m * args->post_mix->stride[1]] =
                (1.0f / (1.0f + std::exp(-qz))) * 2.0f;
        }
        for (int64_t k = 0; k < 16; ++k) {
            float bc = read_val(args->mhc_base, (8 + k) * args->mhc_base->stride[0]);
            float ic = read_val(args->input_mixes, t * args->input_mixes->stride[0] + (8 + k) * args->input_mixes->stride[1]);
            raw_comb[k] = std::fma(ic, s2, bc);
        }
        sinkhorn_row_iters(raw_comb, norm_comb, args->sinkhorn_eps, args->sinkhorn_iters);
        for (int64_t r = 0; r < 4; ++r) {
            for (int64_t c = 0; c < 4; ++c) {
                static_cast<float*>(args->comb_sinkhorn->data)[
                    t * args->comb_sinkhorn->stride[0] + r * args->comb_sinkhorn->stride[1] + c * args->comb_sinkhorn->stride[2]] =
                    norm_comb[r * 4 + c];
            }
        }
        for (int64_t h = 0; h < hidden; ++h) {
            float acc = 0.0f;
            for (int64_t m = 0; m < 4; ++m) {
                float xv = read_val(args->x_trunk, t * args->x_trunk->stride[0] + m * args->x_trunk->stride[1] + h * args->x_trunk->stride[2]);
                acc += pre_local[m] * xv;
            }
            write_val(args->out_mixed, t * args->out_mixed->stride[0] + h * args->out_mixed->stride[1], acc);
        }
    }
    return HG_OK;
}

int32_t cpu_mhc_post_mix_workspace(const hg_mhc_post_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "mhc_post_mix_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_mhc_post_mix(const hg_mhc_post_args_t* args, void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    if (!args || !args->comb_sinkhorn || !args->residual || !args->post_mix ||
        !args->layer_out || !args->out_trunk) {
        return failf(HG_ERR_INVALID, "mhc_post_mix: null required argument");
    }
    const int64_t n = args->layer_out->shape[0];
    const int64_t hidden = args->layer_out->shape[1];
    for (int64_t t = 0; t < n; ++t) {
        for (int64_t m = 0; m < 4; ++m) {
            const float pm = static_cast<const float*>(args->post_mix->data)[t * args->post_mix->stride[0] + m * args->post_mix->stride[1]];
            for (int64_t h = 0; h < hidden; ++h) {
                float acc = pm * read_val(args->layer_out, t * args->layer_out->stride[0] + h * args->layer_out->stride[1]);
                for (int64_t j = 0; j < 4; ++j) {
                    const float cm = static_cast<const float*>(args->comb_sinkhorn->data)[
                        t * args->comb_sinkhorn->stride[0] + j * args->comb_sinkhorn->stride[1] + m * args->comb_sinkhorn->stride[2]];
                    const float rv = read_val(args->residual, t * args->residual->stride[0] + j * args->residual->stride[1] + h * args->residual->stride[2]);
                    acc = std::fma(cm, rv, acc);
                }
                write_val(args->out_trunk, t * args->out_trunk->stride[0] + m * args->out_trunk->stride[1] + h * args->out_trunk->stride[2], acc);
            }
        }
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-B5: Device Sampling & Greedy Top-2
 * ========================================================================= */

int32_t cpu_sampling_top2_workspace(const hg_sampling_top2_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "sampling_top2_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_sampling_top2(const hg_sampling_top2_args_t* args, void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    if (!args || !args->logits || !args->top1_index || !args->top2_index ||
        !args->top1_value || !args->top2_value || !args->nonfinite) {
        return failf(HG_ERR_INVALID, "sampling_top2: null required argument");
    }
    const int64_t batch = args->logits->shape[0];
    const int64_t vocab = args->logits->shape[1];
    for (int64_t b = 0; b < batch; ++b) {
        int32_t b1i = 0;
        float b1v = -std::numeric_limits<float>::infinity();
        int32_t nf = 0;
        for (int64_t i = 0; i < vocab; ++i) {
            const float v = read_val(args->logits, b * args->logits->stride[0] + i * args->logits->stride[1]);
            if (!std::isfinite(v)) ++nf;
            if (v > b1v) {
                b1v = v;
                b1i = static_cast<int32_t>(i);
            }
        }
        int32_t b2i = -1;
        float b2v = -std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < vocab; ++i) {
            if (static_cast<int32_t>(i) == b1i) continue;
            const float v = read_val(args->logits, b * args->logits->stride[0] + i * args->logits->stride[1]);
            if (v > b2v) {
                b2v = v;
                b2i = static_cast<int32_t>(i);
            }
        }
        static_cast<int32_t*>(args->top1_index->data)[b * args->top1_index->stride[0]] = b1i;
        static_cast<int32_t*>(args->top2_index->data)[b * args->top2_index->stride[0]] = b2i;
        static_cast<float*>(args->top1_value->data)[b * args->top1_value->stride[0]] = b1v;
        static_cast<float*>(args->top2_value->data)[b * args->top2_value->stride[0]] = b2v;
        static_cast<int32_t*>(args->nonfinite->data)[b * args->nonfinite->stride[0]] = nf;
    }
    return HG_OK;
}

int32_t cpu_sampling_sample_workspace(const hg_sampling_sample_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) return failf(HG_ERR_INVALID, "sampling_sample_workspace: null pointer");
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_sampling_sample(const hg_sampling_sample_args_t* args, void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    if (!args || !args->logits || !args->temperatures || !args->out_token_ids) {
        return failf(HG_ERR_INVALID, "sampling_sample: null required argument");
    }
    const int64_t batch = args->logits->shape[0];
    const int64_t vocab = args->logits->shape[1];
    std::vector<std::pair<float, int32_t>> row;
    row.reserve(static_cast<size_t>(vocab));

    for (int64_t b = 0; b < batch; ++b) {
        const float temp = static_cast<const float*>(args->temperatures->data)[b * args->temperatures->stride[0]];
        const uint32_t* mask_row = args->bitmask
                                       ? (static_cast<const uint32_t*>(args->bitmask->data) + b * args->bitmask->stride[0])
                                       : nullptr;
        row.clear();
        int32_t greedy_idx = 0;
        float greedy_val = -std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < vocab; ++i) {
            if (mask_row && (((mask_row[i >> 5] >> (i & 31)) & 1u) == 0u)) continue;
            float v = read_val(args->logits, b * args->logits->stride[0] + i * args->logits->stride[1]);
            if (!std::isfinite(v) && v > 0.0f) continue;
            if (v > greedy_val) {
                greedy_val = v;
                greedy_idx = static_cast<int32_t>(i);
            }
            if (std::isfinite(v)) {
                row.emplace_back(v, static_cast<int32_t>(i));
            }
        }
        if (temp <= 0.0f || row.empty()) {
            static_cast<int32_t*>(args->out_token_ids->data)[b * args->out_token_ids->stride[0]] = greedy_idx;
            continue;
        }
        std::sort(row.begin(), row.end(), [](const auto& a, const auto& c) {
            if (a.first != c.first) return a.first > c.first;
            return a.second < c.second;
        });

        int32_t tk = args->top_k ? static_cast<const int32_t*>(args->top_k->data)[b * args->top_k->stride[0]] : static_cast<int32_t>(row.size());
        if (tk > 0 && static_cast<size_t>(tk) < row.size()) {
            row.resize(static_cast<size_t>(tk));
        }
        const float mx = row[0].first / temp;
        std::vector<double> probs(row.size());
        double psum = 0.0;
        for (size_t i = 0; i < row.size(); ++i) {
            probs[i] = std::exp(static_cast<double>(row[i].first / temp - mx));
            psum += probs[i];
        }
        for (size_t i = 0; i < row.size(); ++i) {
            probs[i] /= (psum > 0.0 ? psum : 1.0);
        }

        size_t keep = row.size();
        if (args->min_p) {
            const double mp = static_cast<double>(static_cast<const float*>(args->min_p->data)[b * args->min_p->stride[0]]);
            const double thresh = mp * probs[0];
            while (keep > 1 && probs[keep - 1] < thresh) --keep;
        }
        if (args->top_p) {
            const double tp = static_cast<double>(static_cast<const float*>(args->top_p->data)[b * args->top_p->stride[0]]);
            if (tp > 0.0 && tp < 1.0) {
                double cum = 0.0;
                size_t new_keep = 0;
                for (size_t i = 0; i < keep; ++i) {
                    cum += probs[i];
                    ++new_keep;
                    if (cum >= tp) break;
                }
                keep = std::max<size_t>(1, new_keep);
            }
        }
        double sub_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) sub_sum += probs[i];

        double draw = 0.5;
        if (args->uniform_draws) {
            draw = static_cast<double>(static_cast<const float*>(args->uniform_draws->data)[b * args->uniform_draws->stride[0]]);
        } else {
            uint64_t seed = args->rng_seeds ? static_cast<const uint64_t*>(args->rng_seeds->data)[b * args->rng_seeds->stride[0]]
                                            : static_cast<uint64_t>(b + 1);
            seed ^= seed >> 30;
            seed *= 0xbf58476d1ce4e5b9ULL;
            seed ^= seed >> 27;
            draw = static_cast<double>(seed >> 11) * (1.0 / 9007199254740992.0);
        }
        draw = std::max(0.0, std::min(0.999999999, draw));
        const double target = draw * sub_sum;
        double cum = 0.0;
        int32_t chosen = row[0].second;
        for (size_t i = 0; i < keep; ++i) {
            cum += probs[i];
            if (cum >= target) {
                chosen = row[i].second;
                break;
            }
        }
        static_cast<int32_t*>(args->out_token_ids->data)[b * args->out_token_ids->stride[0]] = chosen;
    }
    return HG_OK;
}

static const hg_vtable_t kCpuRefVtable = {
    .abi_version = HG_ABI_VERSION,
    .struct_size = sizeof(hg_vtable_t),

    .query_caps = cpu_query_caps,
    .backend_init = cpu_backend_init,
    .backend_shutdown = cpu_backend_shutdown,
    .last_error = cpu_last_error,

    .rt_malloc = cpu_rt_malloc,
    .rt_free = cpu_rt_free,
    .rt_malloc_host_pinned = cpu_rt_malloc_host_pinned,
    .rt_free_host_pinned = cpu_rt_free_host_pinned,
    .rt_mem_info = cpu_rt_mem_info,

    .rt_stream_create = cpu_rt_stream_create,
    .rt_stream_destroy = cpu_rt_stream_destroy,
    .rt_stream_sync = cpu_rt_stream_sync,
    .rt_event_create = cpu_rt_event_create,
    .rt_event_destroy = cpu_rt_event_destroy,
    .rt_event_record = cpu_rt_event_record,
    .rt_event_elapsed_ms = cpu_rt_event_elapsed_ms,
    .rt_stream_wait_event = cpu_rt_stream_wait_event,
    .rt_memcpy_async = cpu_rt_memcpy_async,

    .rt_graph_capture_begin = nullptr,
    .rt_graph_capture_end = nullptr,
    .rt_graph_instantiate = nullptr,
    .rt_graph_launch = nullptr,
    .rt_graph_destroy = nullptr,
    .rt_graph_node_count = nullptr,

    .rt_probe_hbm_read_bw = cpu_rt_probe_hbm_read_bw,
    .rt_probe_p2p_bw = cpu_rt_probe_p2p_bw,

    .weight_repack_query = cpu_weight_repack_query,
    .weight_repack = cpu_weight_repack,

    .gemm_nt_workspace = cpu_gemm_nt_workspace,
    .gemm_nt = cpu_gemm_nt,

    .moe_grouped_gemm_workspace = cpu_moe_grouped_gemm_workspace,
    .moe_grouped_gemm = cpu_moe_grouped_gemm,

    .mla_prefill_workspace = cpu_mla_prefill_workspace,
    .mla_prefill = cpu_mla_prefill,
    .mla_decode_workspace = cpu_mla_decode_workspace,
    .mla_decode = cpu_mla_decode,

    .indexer_topk_workspace = cpu_indexer_topk_workspace,
    .indexer_topk = cpu_indexer_topk,
    .candidate_chain_workspace = cpu_candidate_chain_workspace,
    .candidate_chain = cpu_candidate_chain,

    .ep_create = cpu_ep_create,
    .ep_destroy = cpu_ep_destroy,
    .ep_selftest = cpu_ep_selftest,
    .ep_dispatch_workspace = cpu_ep_dispatch_workspace,
    .ep_dispatch = cpu_ep_dispatch,
    .ep_combine_workspace = cpu_ep_combine_workspace,
    .ep_combine = cpu_ep_combine,

    .rmsnorm_quant_workspace = cpu_rmsnorm_quant_workspace,
    .rmsnorm_quant = cpu_rmsnorm_quant,

    .kv_norm_rope_write_workspace = cpu_kv_norm_rope_write_workspace,
    .kv_norm_rope_write = cpu_kv_norm_rope_write,

    .moe_router_gate_workspace = cpu_moe_router_gate_workspace,
    .moe_router_gate = cpu_moe_router_gate,

    .mhc_pre_mix_workspace = cpu_mhc_pre_mix_workspace,
    .mhc_pre_mix = cpu_mhc_pre_mix,
    .mhc_post_mix_workspace = cpu_mhc_post_mix_workspace,
    .mhc_post_mix = cpu_mhc_post_mix,

    .sampling_top2_workspace = cpu_sampling_top2_workspace,
    .sampling_top2 = cpu_sampling_top2,
    .sampling_sample_workspace = cpu_sampling_sample_workspace,
    .sampling_sample = cpu_sampling_sample,

    .engram_gate_workspace = cpu_engram_gate_workspace,
    .engram_gate = cpu_engram_gate,
    .draft_confidence_workspace = cpu_draft_confidence_workspace,
    .draft_confidence = cpu_draft_confidence,
    .vision_rope_2d_workspace = cpu_vision_rope_2d_workspace,
    .vision_rope_2d = cpu_vision_rope_2d,
    .vision_attn_varlen_workspace = cpu_vision_attn_varlen_workspace,
    .vision_attn_varlen = cpu_vision_attn_varlen,

    .adaln_modulate_workspace = cpu_adaln_modulate_workspace,
    .adaln_modulate = cpu_adaln_modulate,
    .adaln_gate_residual_workspace = cpu_adaln_gate_residual_workspace,
    .adaln_gate_residual = cpu_adaln_gate_residual,
    .qknorm_rope_3d_workspace = cpu_qknorm_rope_3d_workspace,
    .qknorm_rope_3d = cpu_qknorm_rope_3d,
    .dit_attn_varlen_workspace = cpu_dit_attn_varlen_workspace,
    .dit_attn_varlen = cpu_dit_attn_varlen,
    .ulysses_pack_qkv_workspace = cpu_ulysses_pack_qkv_workspace,
    .ulysses_pack_qkv = cpu_ulysses_pack_qkv,
    .ulysses_a2a_workspace = cpu_ulysses_a2a_workspace,
    .ulysses_a2a = cpu_ulysses_a2a,
    .ulysses_merge_heads_workspace = cpu_ulysses_merge_heads_workspace,
    .ulysses_merge_heads = cpu_ulysses_merge_heads,
    .swiglu_quant_workspace = cpu_swiglu_quant_workspace,
    .swiglu_quant = cpu_swiglu_quant,
    .temporal_groupnorm_silu_workspace = cpu_temporal_groupnorm_silu_workspace,
    .temporal_groupnorm_silu = cpu_temporal_groupnorm_silu,
};

}  // namespace hg_cpu

extern "C" const hg_vtable_t* hg_get_vtable(uint32_t abi_version) {
    if (abi_version != HG_ABI_VERSION) {
        return nullptr;
    }
    return &hg_cpu::kCpuRefVtable;
}
