#include "hg_cpu_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hg_cpu {

namespace {

inline float round_bf16_f32(float v) {
    return bf16_to_f32(f32_to_bf16(v));
}

inline int64_t mxfp8_swizzle_offset(int64_t r, int64_t b, int64_t kb_tiles) {
    const int64_t tile_r = r / 128;
    const int64_t in_r = r % 128;
    const int64_t row_group = in_r % 32;
    const int64_t quad = in_r / 32;
    const int64_t tile_c = b / 4;
    const int64_t in_c = b % 4;
    return ((tile_r * kb_tiles + tile_c) * 32 + row_group) * 16 + quad * 4 + in_c;
}

inline float read_val(const hg_tensor_t* t, int64_t idx) {
    if (t->dtype == HG_BF16) {
        return bf16_to_f32(static_cast<const uint16_t*>(t->data)[idx]);
    }
    return static_cast<const float*>(t->data)[idx];
}

inline void write_val(hg_tensor_t* t, int64_t idx, float v) {
    if (t->dtype == HG_BF16) {
        static_cast<uint16_t*>(t->data)[idx] = f32_to_bf16(v);
    } else {
        static_cast<float*>(t->data)[idx] = v;
    }
}

inline float read_dit_elem(const hg_tensor_t* t, int64_t idx, float descale) {
    if (t->dtype == HG_FP8_E4M3) {
        const uint8_t b = static_cast<const uint8_t*>(t->data)[idx];
        return e4m3_to_f32(b) * descale;
    }
    return read_val(t, idx);
}

}  // namespace

/* ========================================================================= *
 * OP-C4: Multimodal AdaLN-Zero (RMSNorm + Indexed Scale/Shift & Gate-Residual)
 * ========================================================================= */

int32_t cpu_adaln_modulate_workspace(const hg_adaln_modulate_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) {
        return failf(HG_ERR_INVALID, "adaln_modulate_workspace: null pointer");
    }
    if (!args->x || !args->mod_table || !args->indices || !args->out) {
        return failf(HG_ERR_INVALID, "adaln_modulate_workspace: null required tensor");
    }
    if (args->x->ndim != 2 || args->out->ndim != 2 || args->mod_table->ndim != 2 || args->indices->ndim != 1) {
        return failf(HG_ERR_SHAPE, "adaln_modulate_workspace: invalid tensor rank");
    }
    const int64_t rows = args->x->shape[0];
    const int64_t hidden = args->x->shape[1];
    if (args->out->shape[0] != rows || args->out->shape[1] != hidden || args->indices->shape[0] != rows) {
        return failf(HG_ERR_SHAPE, "adaln_modulate_workspace: shape mismatch");
    }
    if (args->shift_col_offset < 0 || args->scale_col_offset < 0 ||
        args->shift_col_offset + hidden > args->mod_table->shape[1] ||
        args->scale_col_offset + hidden > args->mod_table->shape[1]) {
        return failf(HG_ERR_SHAPE, "adaln_modulate_workspace: mod_table column offset out of bounds");
    }
    if (args->x->dtype != HG_BF16 || args->out->dtype != HG_BF16 ||
        args->mod_table->dtype != HG_BF16 || args->indices->dtype != HG_I32) {
        return failf(HG_ERR_UNSUPPORTED, "adaln_modulate_workspace: expects BF16 tensors and I32 indices");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_adaln_modulate(const hg_adaln_modulate_args_t* args,
                           void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    size_t req = 0;
    int32_t st = cpu_adaln_modulate_workspace(args, &req);
    if (st != HG_OK) return st;

    const int64_t rows = args->x->shape[0];
    const int64_t hidden = args->x->shape[1];
    const int64_t num_mod = args->mod_table->shape[0];
    const int32_t* idx_ptr = static_cast<const int32_t*>(args->indices->data);

    for (int64_t r = 0; r < rows; ++r) {
        int32_t mi = idx_ptr[r * args->indices->stride[0]];
        if (mi < 0) mi = 0;
        if (mi >= num_mod) mi = static_cast<int32_t>(num_mod - 1);

        double sum_sq = 0.0;
        if (args->do_rmsnorm != 0) {
            for (int64_t j = 0; j < hidden; ++j) {
                const double xv = static_cast<double>(
                    read_val(args->x, r * args->x->stride[0] + j * args->x->stride[1]));
                sum_sq += xv * xv;
            }
        }
        const float rstd = (args->do_rmsnorm != 0)
                               ? static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(hidden) +
                                                                    static_cast<double>(args->eps)))
                               : 1.0f;

        const int64_t mod_row_off = static_cast<int64_t>(mi) * args->mod_table->stride[0];
        for (int64_t j = 0; j < hidden; ++j) {
            float xv = read_val(args->x, r * args->x->stride[0] + j * args->x->stride[1]);
            float xn = xv;
            if (args->do_rmsnorm != 0) {
                const float w = args->weight ? read_val(args->weight, j * args->weight->stride[0]) : 1.0f;
                xn = round_bf16_f32(xv * rstd * w);
            }
            const float sh = read_val(args->mod_table,
                                      mod_row_off + (args->shift_col_offset + j) * args->mod_table->stride[1]);
            const float sc = read_val(args->mod_table,
                                      mod_row_off + (args->scale_col_offset + j) * args->mod_table->stride[1]);
            const float y = xn * (1.0f + sc) + sh;
            write_val(args->out, r * args->out->stride[0] + j * args->out->stride[1], y);
        }
    }
    return HG_OK;
}

int32_t cpu_adaln_gate_residual_workspace(const hg_adaln_gate_residual_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) {
        return failf(HG_ERR_INVALID, "adaln_gate_residual_workspace: null pointer");
    }
    if (!args->residual || !args->other || !args->mod_table || !args->indices || !args->out) {
        return failf(HG_ERR_INVALID, "adaln_gate_residual_workspace: null required tensor");
    }
    if (args->residual->ndim != 2 || args->other->ndim != 2 ||
        args->mod_table->ndim != 2 || args->indices->ndim != 1 || args->out->ndim != 2) {
        return failf(HG_ERR_SHAPE, "adaln_gate_residual_workspace: invalid tensor rank");
    }
    const int64_t rows = args->residual->shape[0];
    const int64_t hidden = args->residual->shape[1];
    if (args->other->shape[0] != rows || args->other->shape[1] != hidden ||
        args->out->shape[0] != rows || args->out->shape[1] != hidden ||
        args->indices->shape[0] != rows) {
        return failf(HG_ERR_SHAPE, "adaln_gate_residual_workspace: shape mismatch");
    }
    if (args->gate_col_offset < 0 || args->gate_col_offset + hidden > args->mod_table->shape[1]) {
        return failf(HG_ERR_SHAPE, "adaln_gate_residual_workspace: gate_col_offset out of bounds");
    }
    if (args->residual->dtype != HG_BF16 || args->other->dtype != HG_BF16 ||
        args->mod_table->dtype != HG_BF16 || args->out->dtype != HG_BF16 ||
        args->indices->dtype != HG_I32) {
        return failf(HG_ERR_UNSUPPORTED, "adaln_gate_residual_workspace: expects BF16 tensors and I32 indices");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_adaln_gate_residual(const hg_adaln_gate_residual_args_t* args,
                                void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    size_t req = 0;
    int32_t st = cpu_adaln_gate_residual_workspace(args, &req);
    if (st != HG_OK) return st;

    const int64_t rows = args->residual->shape[0];
    const int64_t hidden = args->residual->shape[1];
    const int64_t num_mod = args->mod_table->shape[0];
    const int32_t* idx_ptr = static_cast<const int32_t*>(args->indices->data);

    for (int64_t r = 0; r < rows; ++r) {
        int32_t mi = idx_ptr[r * args->indices->stride[0]];
        if (mi < 0) mi = 0;
        if (mi >= num_mod) mi = static_cast<int32_t>(num_mod - 1);
        const int64_t mod_row_off = static_cast<int64_t>(mi) * args->mod_table->stride[0];

        for (int64_t j = 0; j < hidden; ++j) {
            const float res = read_val(args->residual, r * args->residual->stride[0] + j * args->residual->stride[1]);
            const float oth = read_val(args->other, r * args->other->stride[0] + j * args->other->stride[1]);
            const float g = read_val(args->mod_table,
                                     mod_row_off + (args->gate_col_offset + j) * args->mod_table->stride[1]);
            const float scaled = round_bf16_f32(g * oth);
            write_val(args->out, r * args->out->stride[0] + j * args->out->stride[1], res + scaled);
        }
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-C5: Fused Per-Head QK-RMSNorm + Partial 3D Axial NeoX RoPE
 * ========================================================================= */

int32_t cpu_qknorm_rope_3d_workspace(const hg_qknorm_rope_3d_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) {
        return failf(HG_ERR_INVALID, "qknorm_rope_3d_workspace: null pointer");
    }
    if (!args->q || !args->k || !args->cos_sin_cache || !args->positions || !args->q_out || !args->k_out) {
        return failf(HG_ERR_INVALID, "qknorm_rope_3d_workspace: null required tensor");
    }
    if (args->q->ndim != 3 || args->k->ndim != 3 || args->q_out->ndim != 3 || args->k_out->ndim != 3 ||
        args->cos_sin_cache->ndim != 2 || args->positions->ndim != 1) {
        return failf(HG_ERR_SHAPE, "qknorm_rope_3d_workspace: invalid tensor rank");
    }
    const int64_t tokens = args->q->shape[0];
    const int64_t hq = args->q->shape[1];
    const int64_t hk = args->k->shape[1];
    const int64_t hd = args->q->shape[2];
    if (args->k->shape[0] != tokens || args->k->shape[2] != hd ||
        args->q_out->shape[0] != tokens || args->q_out->shape[1] != hq || args->q_out->shape[2] != hd ||
        args->k_out->shape[0] != tokens || args->k_out->shape[1] != hk || args->k_out->shape[2] != hd ||
        args->positions->shape[0] != tokens) {
        return failf(HG_ERR_SHAPE, "qknorm_rope_3d_workspace: shape mismatch");
    }
    if (args->rot_dim < 0 || (args->rot_dim & 1) != 0 || args->rot_dim > hd ||
        args->cos_sin_cache->shape[1] != args->rot_dim) {
        return failf(HG_ERR_SHAPE, "qknorm_rope_3d_workspace: invalid rot_dim");
    }
    if (args->q->dtype != HG_BF16 || args->k->dtype != HG_BF16 ||
        args->q_out->dtype != HG_BF16 || args->k_out->dtype != HG_BF16 ||
        args->cos_sin_cache->dtype != HG_BF16 || args->positions->dtype != HG_I32) {
        return failf(HG_ERR_UNSUPPORTED, "qknorm_rope_3d_workspace: expects BF16 tensors and I32 positions");
    }
    *out_bytes = 0;
    return HG_OK;
}

static void apply_qknorm_partial_rope_cpu(const hg_tensor_t* in,
                                          hg_tensor_t* out,
                                          const hg_tensor_t* weight,
                                          const hg_tensor_t* cos_sin,
                                          const hg_tensor_t* positions,
                                          int32_t rot_dim,
                                          float eps) {
    const int64_t tokens = in->shape[0];
    const int64_t heads = in->shape[1];
    const int64_t hd = in->shape[2];
    const int64_t half = rot_dim / 2;
    const int64_t max_pos = cos_sin->shape[0];
    const int32_t* pos_ptr = static_cast<const int32_t*>(positions->data);
    std::vector<float> normed(static_cast<size_t>(hd));

    for (int64_t t = 0; t < tokens; ++t) {
        int32_t p = pos_ptr[t * positions->stride[0]];
        if (p < 0) p = 0;
        if (p >= max_pos) p = static_cast<int32_t>(max_pos - 1);

        for (int64_t h = 0; h < heads; ++h) {
            const int64_t in_base = t * in->stride[0] + h * in->stride[1];
            const int64_t out_base = t * out->stride[0] + h * out->stride[1];
            double sum_sq = 0.0;
            for (int64_t d = 0; d < hd; ++d) {
                const float v = read_val(in, in_base + d * in->stride[2]);
                normed[static_cast<size_t>(d)] = v;
                sum_sq += static_cast<double>(v) * static_cast<double>(v);
            }
            const float rstd = static_cast<float>(
                1.0 / std::sqrt(sum_sq / static_cast<double>(hd) + static_cast<double>(eps)));
            for (int64_t d = 0; d < hd; ++d) {
                const float w = weight ? read_val(weight, d * weight->stride[0]) : 1.0f;
                normed[static_cast<size_t>(d)] = normed[static_cast<size_t>(d)] * rstd * w;
            }
            const int64_t cs_base = static_cast<int64_t>(p) * cos_sin->stride[0];
            for (int64_t i = 0; i < half; ++i) {
                const float c = read_val(cos_sin, cs_base + i * cos_sin->stride[1]);
                const float s = read_val(cos_sin, cs_base + (half + i) * cos_sin->stride[1]);
                const float x0 = normed[static_cast<size_t>(i)];
                const float x1 = normed[static_cast<size_t>(i + half)];
                write_val(out, out_base + i * out->stride[2], x0 * c - x1 * s);
                write_val(out, out_base + (i + half) * out->stride[2], x1 * c + x0 * s);
            }
            for (int64_t d = rot_dim; d < hd; ++d) {
                write_val(out, out_base + d * out->stride[2], normed[static_cast<size_t>(d)]);
            }
        }
    }
}

int32_t cpu_qknorm_rope_3d(const hg_qknorm_rope_3d_args_t* args,
                           void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    size_t req = 0;
    int32_t st = cpu_qknorm_rope_3d_workspace(args, &req);
    if (st != HG_OK) return st;

    apply_qknorm_partial_rope_cpu(args->q, args->q_out, args->q_weight,
                                  args->cos_sin_cache, args->positions, args->rot_dim, args->eps);
    apply_qknorm_partial_rope_cpu(args->k, args->k_out, args->k_weight,
                                  args->cos_sin_cache, args->positions, args->rot_dim, args->eps);
    return HG_OK;
}

/* ========================================================================= *
 * OP-C6: Bidirectional / Causal Packed Varlen Attention (D=128/64, BF16/FP8, GQA)
 * ========================================================================= */

int32_t cpu_dit_attn_varlen_workspace(const hg_dit_attn_varlen_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) {
        return failf(HG_ERR_INVALID, "dit_attn_varlen_workspace: null pointer");
    }
    if (!args->q || !args->k || !args->v || !args->cu_seqlens || !args->out) {
        return failf(HG_ERR_INVALID, "dit_attn_varlen_workspace: null required tensor");
    }
    if (args->q->ndim != 3 || args->k->ndim != 3 || args->v->ndim != 3 ||
        args->out->ndim != 3 || args->cu_seqlens->ndim != 1) {
        return failf(HG_ERR_SHAPE, "dit_attn_varlen_workspace: invalid tensor rank");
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
        return failf(HG_ERR_UNSUPPORTED, "dit_attn_varlen_workspace: expects BF16 or FP8 QKV, BF16 out, I32 cu_seqlens");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_dit_attn_varlen(const hg_dit_attn_varlen_args_t* args,
                            void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    size_t req = 0;
    int32_t st = cpu_dit_attn_varlen_workspace(args, &req);
    if (st != HG_OK) return st;

    const int64_t hq = args->q->shape[1];
    const int64_t hkv = args->k->shape[1];
    const int64_t gqa = hq / hkv;
    const int64_t hd = args->q->shape[2];
    const int64_t num_segs = args->cu_seqlens->shape[0] - 1;
    const int32_t* cu = static_cast<const int32_t*>(args->cu_seqlens->data);
    const float dq = (args->q->dtype == HG_FP8_E4M3) ? args->descale_q : 1.0f;
    const float dk = (args->k->dtype == HG_FP8_E4M3) ? args->descale_k : 1.0f;
    const float dv = (args->v->dtype == HG_FP8_E4M3) ? args->descale_v : 1.0f;

    std::vector<double> scores;
    std::vector<double> acc(static_cast<size_t>(hd));

    for (int64_t seg = 0; seg < num_segs; ++seg) {
        const int64_t start = cu[seg * args->cu_seqlens->stride[0]];
        const int64_t end = cu[(seg + 1) * args->cu_seqlens->stride[0]];
        const int64_t slen = end - start;
        if (slen <= 0) continue;
        scores.resize(static_cast<size_t>(slen));

        for (int64_t h = 0; h < hq; ++h) {
            const int64_t hk = h / gqa;
            for (int64_t qi = 0; qi < slen; ++qi) {
                const int64_t q_tok = start + qi;
                const int64_t q_base = q_tok * args->q->stride[0] + h * args->q->stride[1];
                const int64_t k_limit = (args->is_causal != 0) ? (qi + 1) : slen;

                double max_s = -1e30;
                for (int64_t ki = 0; ki < k_limit; ++ki) {
                    const int64_t k_tok = start + ki;
                    const int64_t k_base = k_tok * args->k->stride[0] + hk * args->k->stride[1];
                    double dot = 0.0;
                    for (int64_t d = 0; d < hd; ++d) {
                        const double qv = static_cast<double>(read_dit_elem(args->q, q_base + d * args->q->stride[2], dq));
                        const double kv = static_cast<double>(read_dit_elem(args->k, k_base + d * args->k->stride[2], dk));
                        dot += qv * kv;
                    }
                    const double sc = dot * static_cast<double>(args->softmax_scale);
                    scores[static_cast<size_t>(ki)] = sc;
                    if (sc > max_s) max_s = sc;
                }

                double sum_e = 0.0;
                std::fill(acc.begin(), acc.end(), 0.0);
                for (int64_t ki = 0; ki < k_limit; ++ki) {
                    const double w = std::exp(scores[static_cast<size_t>(ki)] - max_s);
                    sum_e += w;
                    const int64_t v_tok = start + ki;
                    const int64_t v_base = v_tok * args->v->stride[0] + hk * args->v->stride[1];
                    for (int64_t d = 0; d < hd; ++d) {
                        const double vv = static_cast<double>(read_dit_elem(args->v, v_base + d * args->v->stride[2], dv));
                        acc[static_cast<size_t>(d)] += w * vv;
                    }
                }
                const double inv_sum = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
                const int64_t o_base = q_tok * args->out->stride[0] + h * args->out->stride[1];
                for (int64_t d = 0; d < hd; ++d) {
                    write_val(args->out, o_base + d * args->out->stride[2],
                              static_cast<float>(acc[static_cast<size_t>(d)] * inv_sum));
                }
            }
        }
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-C7: Ulysses Sequence-Parallel Pack, All-to-All & Head Merge
 * ========================================================================= */

int32_t cpu_ulysses_pack_qkv_workspace(const hg_ulysses_pack_qkv_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) {
        return failf(HG_ERR_INVALID, "ulysses_pack_qkv_workspace: null pointer");
    }
    if (!args->q || !args->k || !args->v || !args->packed_out) {
        return failf(HG_ERR_INVALID, "ulysses_pack_qkv_workspace: null required tensor");
    }
    if (args->q->ndim != 3 || args->k->ndim != 3 || args->v->ndim != 3 || args->world_size <= 0) {
        return failf(HG_ERR_SHAPE, "ulysses_pack_qkv_workspace: invalid rank or world_size");
    }
    const int64_t rows = args->q->shape[0];
    const int64_t nh = args->q->shape[1];
    const int64_t hd = args->q->shape[2];
    if (args->k->shape[0] != rows || args->k->shape[1] != nh || args->k->shape[2] != hd ||
        args->v->shape[0] != rows || args->v->shape[1] != nh || args->v->shape[2] != hd ||
        (nh % args->world_size) != 0) {
        return failf(HG_ERR_SHAPE, "ulysses_pack_qkv_workspace: QKV shape mismatch");
    }
    if (args->q->dtype != HG_BF16 || args->k->dtype != HG_BF16 ||
        args->v->dtype != HG_BF16 || args->packed_out->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "ulysses_pack_qkv_workspace: expects BF16");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_ulysses_pack_qkv(const hg_ulysses_pack_qkv_args_t* args,
                             void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    size_t req = 0;
    int32_t st = cpu_ulysses_pack_qkv_workspace(args, &req);
    if (st != HG_OK) return st;

    const int64_t rows = args->q->shape[0];
    const int64_t nh = args->q->shape[1];
    const int64_t hd = args->q->shape[2];
    const int64_t ws = args->world_size;
    const int64_t h_local = nh / ws;
    uint16_t* dst = static_cast<uint16_t*>(args->packed_out->data);
    const hg_tensor_t* parts[3] = {args->q, args->k, args->v};

    for (int64_t w = 0; w < ws; ++w) {
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t lh = 0; lh < h_local; ++lh) {
                const int64_t h = w * h_local + lh;
                for (int64_t p = 0; p < 3; ++p) {
                    const hg_tensor_t* src = parts[p];
                    const uint16_t* sptr = static_cast<const uint16_t*>(src->data);
                    const int64_t sbase = r * src->stride[0] + h * src->stride[1];
                    const int64_t dbase = (((w * rows + r) * h_local + lh) * 3 + p) * hd;
                    for (int64_t d = 0; d < hd; ++d) {
                        dst[dbase + d] = sptr[sbase + d * src->stride[2]];
                    }
                }
            }
        }
    }
    return HG_OK;
}

int32_t cpu_ulysses_a2a_workspace(const hg_ulysses_a2a_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) {
        return failf(HG_ERR_INVALID, "ulysses_a2a_workspace: null pointer");
    }
    if (!args->send_buf || !args->recv_buf) {
        return failf(HG_ERR_INVALID, "ulysses_a2a_workspace: null buffer");
    }
    if (args->send_buf->ndim != 2 || args->recv_buf->ndim != 2 ||
        args->send_buf->shape[0] != args->world_size ||
        args->recv_buf->shape[0] != args->world_size ||
        args->send_buf->shape[1] != args->recv_buf->shape[1]) {
        return failf(HG_ERR_SHAPE, "ulysses_a2a_workspace: buffer shape mismatch");
    }
    if (args->send_buf->dtype != HG_BF16 || args->recv_buf->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "ulysses_a2a_workspace: expects BF16");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_ulysses_a2a(const hg_ulysses_a2a_args_t* args,
                        void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    size_t req = 0;
    int32_t st = cpu_ulysses_a2a_workspace(args, &req);
    if (st != HG_OK) return st;

    if (args->world_size != 1) {
        return failf(HG_ERR_UNSUPPORTED, "cpu_ulysses_a2a: single-rank reference only supports world_size=1");
    }
    const size_t bytes = static_cast<size_t>(args->send_buf->shape[0] * args->send_buf->shape[1]) * sizeof(uint16_t);
    std::memcpy(args->recv_buf->data, args->send_buf->data, bytes);
    return HG_OK;
}

int32_t cpu_ulysses_merge_heads_workspace(const hg_ulysses_merge_heads_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) {
        return failf(HG_ERR_INVALID, "ulysses_merge_heads_workspace: null pointer");
    }
    if (!args->recv_buf || !args->out || args->world_size <= 0) {
        return failf(HG_ERR_INVALID, "ulysses_merge_heads_workspace: invalid argument");
    }
    if (args->recv_buf->ndim != 4 || args->out->ndim != 3) {
        return failf(HG_ERR_SHAPE, "ulysses_merge_heads_workspace: expects 4D recv and 3D out");
    }
    const int64_t ws = args->recv_buf->shape[0];
    const int64_t rows = args->recv_buf->shape[1];
    const int64_t hl = args->recv_buf->shape[2];
    const int64_t hd = args->recv_buf->shape[3];
    if (ws != args->world_size || args->out->shape[0] != rows ||
        args->out->shape[1] != ws * hl || args->out->shape[2] != hd) {
        return failf(HG_ERR_SHAPE, "ulysses_merge_heads_workspace: shape mismatch");
    }
    if (args->recv_buf->dtype != HG_BF16 || args->out->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "ulysses_merge_heads_workspace: expects BF16");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_ulysses_merge_heads(const hg_ulysses_merge_heads_args_t* args,
                                void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    size_t req = 0;
    int32_t st = cpu_ulysses_merge_heads_workspace(args, &req);
    if (st != HG_OK) return st;

    const int64_t ws = args->recv_buf->shape[0];
    const int64_t rows = args->recv_buf->shape[1];
    const int64_t hl = args->recv_buf->shape[2];
    const int64_t hd = args->recv_buf->shape[3];
    const uint16_t* src = static_cast<const uint16_t*>(args->recv_buf->data);
    uint16_t* dst = static_cast<uint16_t*>(args->out->data);

    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t w = 0; w < ws; ++w) {
            for (int64_t lh = 0; lh < hl; ++lh) {
                const int64_t h = w * hl + lh;
                const int64_t sbase = ((w * rows + r) * hl + lh) * hd;
                const int64_t dbase = r * args->out->stride[0] + h * args->out->stride[1];
                for (int64_t d = 0; d < hd; ++d) {
                    dst[dbase + d * args->out->stride[2]] = src[sbase + d];
                }
            }
        }
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-C8: Dense Fused SwiGLU + Optional MXFP8 Block-32 Quantization
 * ========================================================================= */

int32_t cpu_swiglu_quant_workspace(const hg_swiglu_quant_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) {
        return failf(HG_ERR_INVALID, "swiglu_quant_workspace: null pointer");
    }
    if (!args->gate_up || !args->out) {
        return failf(HG_ERR_INVALID, "swiglu_quant_workspace: null required tensor");
    }
    if (args->gate_up->ndim != 2 || args->out->ndim != 2) {
        return failf(HG_ERR_SHAPE, "swiglu_quant_workspace: expects 2D tensors");
    }
    const int64_t rows = args->gate_up->shape[0];
    const int64_t two_ffn = args->gate_up->shape[1];
    const int64_t ffn = args->out->shape[1];
    if (args->out->shape[0] != rows || two_ffn != 2 * ffn || ffn <= 0) {
        return failf(HG_ERR_SHAPE, "swiglu_quant_workspace: shape mismatch");
    }
    if (args->gate_up->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "swiglu_quant_workspace: gate_up must be BF16");
    }
    if (args->out->dtype == HG_FP8_E4M3) {
        if (!args->out_scale || args->out_scale->dtype != HG_UE8M0 || args->group_size != 32 || (ffn % 32) != 0) {
            return failf(HG_ERR_SHAPE, "swiglu_quant_workspace: FP8 output requires UE8M0 scale and group_size=32");
        }
    } else if (args->out->dtype != HG_BF16) {
        return failf(HG_ERR_UNSUPPORTED, "swiglu_quant_workspace: out must be BF16 or FP8_E4M3");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_swiglu_quant(const hg_swiglu_quant_args_t* args,
                         void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    size_t req = 0;
    int32_t st = cpu_swiglu_quant_workspace(args, &req);
    if (st != HG_OK) return st;

    const int64_t rows = args->gate_up->shape[0];
    const int64_t ffn = args->out->shape[1];
    const bool is_fp8 = (args->out->dtype == HG_FP8_E4M3);
    const int64_t kb = ffn / 32;
    const int64_t kb_tiles = (kb + 3) / 4;

    if (is_fp8 && args->swizzle_32_4_4 != 0) {
        const int64_t r_pad = ((rows + 127) / 128) * 128;
        const size_t total_sf = static_cast<size_t>(r_pad * kb_tiles * 4);
        std::memset(args->out_scale->data, 0, total_sf);
    }

    for (int64_t r = 0; r < rows; ++r) {
        const int64_t g_base = r * args->gate_up->stride[0];
        if (!is_fp8) {
            for (int64_t j = 0; j < ffn; ++j) {
                const float g = read_val(args->gate_up, g_base + j * args->gate_up->stride[1]);
                const float u = read_val(args->gate_up, g_base + (ffn + j) * args->gate_up->stride[1]);
                const float s = round_bf16_f32(g / (1.0f + std::exp(-g)));
                write_val(args->out, r * args->out->stride[0] + j * args->out->stride[1], s * u);
            }
        } else {
            uint8_t* qdst = static_cast<uint8_t*>(args->out->data);
            uint8_t* sdst = static_cast<uint8_t*>(args->out_scale->data);
            float blk[32];
            for (int64_t b = 0; b < kb; ++b) {
                float amax = 0.0f;
                for (int64_t k = 0; k < 32; ++k) {
                    const int64_t j = b * 32 + k;
                    const float g = read_val(args->gate_up, g_base + j * args->gate_up->stride[1]);
                    const float u = read_val(args->gate_up, g_base + (ffn + j) * args->gate_up->stride[1]);
                    const float y = round_bf16_f32(round_bf16_f32(g / (1.0f + std::exp(-g))) * u);
                    blk[k] = y;
                    const float ay = std::fabs(y);
                    if (ay > amax) amax = ay;
                }
                const float safe_amax = std::max(amax, 1e-4f);
                const int32_t neg_exp = ue8m0_exp_scale(safe_amax / 448.0f);
                const float inv_scale = exp_to_f32(neg_exp);
                const uint8_t sf_byte = exp_to_ue8m0_byte(neg_exp);
                for (int64_t k = 0; k < 32; ++k) {
                    const int64_t j = b * 32 + k;
                    qdst[r * args->out->stride[0] + j * args->out->stride[1]] = f32_to_fp8_e4m3(blk[k] * inv_scale);
                }
                if (args->swizzle_32_4_4 != 0) {
                    sdst[mxfp8_swizzle_offset(r, b, kb_tiles)] = sf_byte;
                } else {
                    sdst[r * args->out_scale->stride[0] + b * args->out_scale->stride[1]] = sf_byte;
                }
            }
        }
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-C9: Video VAE Temporal-Isolated GroupNorm + Optional SiLU
 * ========================================================================= */

int32_t cpu_temporal_groupnorm_silu_workspace(const hg_temporal_groupnorm_silu_args_t* args, size_t* out_bytes) {
    if (!args || !out_bytes) {
        return failf(HG_ERR_INVALID, "temporal_groupnorm_silu_workspace: null pointer");
    }
    if (!args->x || !args->out) {
        return failf(HG_ERR_INVALID, "temporal_groupnorm_silu_workspace: null required tensor");
    }
    if (args->x->ndim != 3 || args->out->ndim != 3 || args->num_groups <= 0) {
        return failf(HG_ERR_SHAPE, "temporal_groupnorm_silu_workspace: expects 3D [T, C, spatial] and num_groups > 0");
    }
    const int64_t t_dim = args->x->shape[0];
    const int64_t c_dim = args->x->shape[1];
    const int64_t s_dim = args->x->shape[2];
    if (args->out->shape[0] != t_dim || args->out->shape[1] != c_dim || args->out->shape[2] != s_dim ||
        (c_dim % args->num_groups) != 0) {
        return failf(HG_ERR_SHAPE, "temporal_groupnorm_silu_workspace: shape or group count mismatch");
    }
    if ((args->x->dtype != HG_F32 && args->x->dtype != HG_BF16) || args->out->dtype != args->x->dtype) {
        return failf(HG_ERR_UNSUPPORTED, "temporal_groupnorm_silu_workspace: expects matching F32 or BF16");
    }
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_temporal_groupnorm_silu(const hg_temporal_groupnorm_silu_args_t* args,
                                    void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    size_t req = 0;
    int32_t st = cpu_temporal_groupnorm_silu_workspace(args, &req);
    if (st != HG_OK) return st;

    const int64_t t_dim = args->x->shape[0];
    const int64_t c_dim = args->x->shape[1];
    const int64_t s_dim = args->x->shape[2];
    const int64_t ng = args->num_groups;
    const int64_t cpg = c_dim / ng;
    const double group_elems = static_cast<double>(cpg * s_dim);

    for (int64_t t = 0; t < t_dim; ++t) {
        for (int64_t g = 0; g < ng; ++g) {
            const int64_t c0 = g * cpg;
            double sum = 0.0;
            for (int64_t ci = 0; ci < cpg; ++ci) {
                const int64_t base = t * args->x->stride[0] + (c0 + ci) * args->x->stride[1];
                for (int64_t s = 0; s < s_dim; ++s) {
                    sum += static_cast<double>(read_val(args->x, base + s * args->x->stride[2]));
                }
            }
            const double mean = sum / group_elems;
            double var_sum = 0.0;
            for (int64_t ci = 0; ci < cpg; ++ci) {
                const int64_t base = t * args->x->stride[0] + (c0 + ci) * args->x->stride[1];
                for (int64_t s = 0; s < s_dim; ++s) {
                    const double d = static_cast<double>(read_val(args->x, base + s * args->x->stride[2])) - mean;
                    var_sum += d * d;
                }
            }
            const double inv_std = 1.0 / std::sqrt(var_sum / group_elems + static_cast<double>(args->eps));
            for (int64_t ci = 0; ci < cpg; ++ci) {
                const int64_t c = c0 + ci;
                const double w = args->weight ? static_cast<double>(read_val(args->weight, c * args->weight->stride[0])) : 1.0;
                const double b = args->bias ? static_cast<double>(read_val(args->bias, c * args->bias->stride[0])) : 0.0;
                const int64_t in_base = t * args->x->stride[0] + c * args->x->stride[1];
                const int64_t out_base = t * args->out->stride[0] + c * args->out->stride[1];
                for (int64_t s = 0; s < s_dim; ++s) {
                    const double xv = static_cast<double>(read_val(args->x, in_base + s * args->x->stride[2]));
                    double y = (xv - mean) * inv_std * w + b;
                    if (args->do_silu != 0) {
                        y = y / (1.0 + std::exp(-y));
                    }
                    write_val(args->out, out_base + s * args->out->stride[2], static_cast<float>(y));
                }
            }
        }
    }
    return HG_OK;
}

}  // namespace hg_cpu
