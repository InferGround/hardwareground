#include "hg_cpu_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace hg_cpu {

/* ========================================================================= *
 * OP-C1: Engram Gate
 *   rstd_x = rsqrt(mean(x^2) + eps)
 *   rstd_k = rsqrt(mean(k^2) + eps)
 *   dot    = (sum_d x_d * w_d * k_d) * rstd_x * rstd_k * hidden^-0.5
 *   signed = sqrt(max(|dot|, clamp_value)) * sign(dot)
 *   out    = bf16(x + sigmoid(signed) * v)   (passthrough if image_mask[t]!=0)
 * ========================================================================= */

static int32_t validate_engram_gate(const hg_engram_gate_args_t* args) {
    if (!args) return failf(HG_ERR_INVALID, "engram_gate: args is null");
    int32_t rc = check_tensor_basic(args->hidden, "engram_gate.hidden", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->kv, "engram_gate.kv", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->weight_fused, "engram_gate.weight_fused", 2);
    if (rc != HG_OK) return rc;

    if (args->hidden->dtype != HG_BF16 || args->kv->dtype != HG_BF16 ||
        args->weight_fused->dtype != HG_F32) {
        return failf(HG_ERR_UNSUPPORTED, "engram_gate: hidden/kv must be BF16 and weight_fused F32");
    }
    const int64_t tokens = args->hidden->shape[0];
    const int64_t hc = args->hidden->shape[1];
    const int64_t hidden = args->hidden->shape[2];
    if (args->kv->shape[0] != tokens || args->kv->shape[1] != hc + 1 || args->kv->shape[2] != hidden ||
        args->weight_fused->shape[0] != hc || args->weight_fused->shape[1] != hidden) {
        return failf(HG_ERR_SHAPE, "engram_gate: shape mismatch");
    }
    if (args->image_mask != nullptr) {
        rc = check_tensor_basic(args->image_mask, "engram_gate.image_mask", 1);
        if (rc != HG_OK) return rc;
        if (args->image_mask->dtype != HG_U8 || args->image_mask->shape[0] != tokens) {
            return failf(HG_ERR_SHAPE, "engram_gate: image_mask must be [T] U8");
        }
    }
    if (args->out != nullptr) {
        rc = check_tensor_basic(args->out, "engram_gate.out", 3);
        if (rc != HG_OK) return rc;
        if (args->out->dtype != HG_BF16 ||
            args->out->shape[0] != tokens || args->out->shape[1] != hc || args->out->shape[2] != hidden) {
            return failf(HG_ERR_SHAPE, "engram_gate: out shape/dtype mismatch");
        }
    }
    return HG_OK;
}

int32_t cpu_engram_gate_workspace(const hg_engram_gate_args_t* args, size_t* out_bytes) {
    if (!out_bytes) return failf(HG_ERR_INVALID, "engram_gate_workspace: out_bytes is null");
    int32_t rc = validate_engram_gate(args);
    if (rc != HG_OK) return rc;
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_engram_gate(const hg_engram_gate_args_t* args,
                        void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    int32_t rc = validate_engram_gate(args);
    if (rc != HG_OK) return rc;

    const int64_t tokens = args->hidden->shape[0];
    const int64_t hc = args->hidden->shape[1];
    const int64_t h = args->hidden->shape[2];
    const double inv_h = 1.0 / static_cast<double>(h);
    const double scalar = 1.0 / std::sqrt(static_cast<double>(h));
    const double eps = static_cast<double>(args->eps);
    const double clamp_v = static_cast<double>(args->clamp_value);

    const auto* x_p = static_cast<const uint16_t*>(args->hidden->data);
    const auto* kv_p = static_cast<const uint16_t*>(args->kv->data);
    const auto* wf_p = static_cast<const float*>(args->weight_fused->data);
    const auto* mask_p = args->image_mask ? static_cast<const uint8_t*>(args->image_mask->data) : nullptr;
    auto* out_p = static_cast<uint16_t*>(args->out ? args->out->data : args->hidden->data);
    const int64_t out_s0 = args->out ? args->out->stride[0] : args->hidden->stride[0];
    const int64_t out_s1 = args->out ? args->out->stride[1] : args->hidden->stride[1];
    const int64_t out_s2 = args->out ? args->out->stride[2] : args->hidden->stride[2];

    for (int64_t t = 0; t < tokens; ++t) {
        const bool is_img = (mask_p != nullptr) && (mask_p[t * args->image_mask->stride[0]] != 0);
        const int64_t v_base = t * args->kv->stride[0] + hc * args->kv->stride[1];

        for (int64_t s = 0; s < hc; ++s) {
            const int64_t x_base = t * args->hidden->stride[0] + s * args->hidden->stride[1];
            const int64_t k_base = t * args->kv->stride[0] + s * args->kv->stride[1];
            const int64_t w_base = s * args->weight_fused->stride[0];
            const int64_t o_base = t * out_s0 + s * out_s1;

            if (is_img) {
                for (int64_t d = 0; d < h; ++d) {
                    out_p[o_base + d * out_s2] = x_p[x_base + d * args->hidden->stride[2]];
                }
                continue;
            }

            double sq_x = 0.0;
            double sq_k = 0.0;
            double raw = 0.0;
            for (int64_t d = 0; d < h; ++d) {
                const double xv = static_cast<double>(bf16_to_f32(x_p[x_base + d * args->hidden->stride[2]]));
                const double kv = static_cast<double>(bf16_to_f32(kv_p[k_base + d * args->kv->stride[2]]));
                const double wv = static_cast<double>(wf_p[w_base + d * args->weight_fused->stride[1]]);
                sq_x += xv * xv;
                sq_k += kv * kv;
                raw += (xv * wv) * kv;
            }
            const double rstd_x = 1.0 / std::sqrt(sq_x * inv_h + eps);
            const double rstd_k = 1.0 / std::sqrt(sq_k * inv_h + eps);
            const double dot = raw * rstd_x * rstd_k * scalar;
            const double mag = std::sqrt(std::max(std::fabs(dot), clamp_v));
            const double sgn = (dot > 0.0) ? 1.0 : ((dot < 0.0) ? -1.0 : 0.0);
            const double g = 1.0 / (1.0 + std::exp(-(mag * sgn)));

            for (int64_t d = 0; d < h; ++d) {
                const double xv = static_cast<double>(bf16_to_f32(x_p[x_base + d * args->hidden->stride[2]]));
                const double vv = static_cast<double>(bf16_to_f32(kv_p[v_base + d * args->kv->stride[2]]));
                out_p[o_base + d * out_s2] = f32_to_bf16(static_cast<float>(xv + g * vv));
            }
        }
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-C2: 3-Layer Draft / DFlash Confidence Head
 *   acc    = sum(x0[r,k]*w[k]) + (has_markov ? sum(x1[r,j]*w[n_embed+j]) : 0)
 *   scaled = clamp(acc / temperature, -60, 60)
 *   out[r] = 1 / (1 + exp(-scaled))
 * ========================================================================= */

static int32_t validate_draft_confidence(const hg_draft_confidence_args_t* args) {
    if (!args) return failf(HG_ERR_INVALID, "draft_confidence: args is null");
    int32_t rc = check_tensor_basic(args->x0, "draft_confidence.x0", 2);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->weight, "draft_confidence.weight", 1);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->out, "draft_confidence.out", 1);
    if (rc != HG_OK) return rc;

    if (args->x0->dtype != HG_BF16 || args->weight->dtype != HG_BF16 || args->out->dtype != HG_F32) {
        return failf(HG_ERR_UNSUPPORTED, "draft_confidence: x0/weight must be BF16 and out F32");
    }
    if (!(args->temperature > 0.0f) || !std::isfinite(args->temperature)) {
        return failf(HG_ERR_INVALID, "draft_confidence: temperature must be finite and positive");
    }
    const int64_t n = args->x0->shape[0];
    const int64_t n_embed = args->x0->shape[1];
    if (args->out->shape[0] != n) {
        return failf(HG_ERR_SHAPE, "draft_confidence: out rows mismatch");
    }
    int64_t markov_rank = 0;
    if (args->has_markov_emb != 0) {
        rc = check_tensor_basic(args->x1, "draft_confidence.x1", 2);
        if (rc != HG_OK) return rc;
        if (args->x1->dtype != HG_BF16 || args->x1->shape[0] != n) {
            return failf(HG_ERR_SHAPE, "draft_confidence: x1 shape/dtype mismatch");
        }
        markov_rank = args->x1->shape[1];
    }
    if (args->weight->shape[0] < n_embed + markov_rank) {
        return failf(HG_ERR_SHAPE, "draft_confidence: weight length too small");
    }
    return HG_OK;
}

int32_t cpu_draft_confidence_workspace(const hg_draft_confidence_args_t* args, size_t* out_bytes) {
    if (!out_bytes) return failf(HG_ERR_INVALID, "draft_confidence_workspace: out_bytes is null");
    int32_t rc = validate_draft_confidence(args);
    if (rc != HG_OK) return rc;
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_draft_confidence(const hg_draft_confidence_args_t* args,
                             void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    int32_t rc = validate_draft_confidence(args);
    if (rc != HG_OK) return rc;

    const int64_t n = args->x0->shape[0];
    const int64_t n_embed = args->x0->shape[1];
    const int64_t markov_rank = (args->has_markov_emb != 0 && args->x1) ? args->x1->shape[1] : 0;
    const auto* x0_p = static_cast<const uint16_t*>(args->x0->data);
    const auto* x1_p = (args->has_markov_emb != 0 && args->x1)
                           ? static_cast<const uint16_t*>(args->x1->data)
                           : nullptr;
    const auto* w_p = static_cast<const uint16_t*>(args->weight->data);
    auto* out_p = static_cast<float*>(args->out->data);

    for (int64_t r = 0; r < n; ++r) {
        double acc = 0.0;
        const int64_t x0_base = r * args->x0->stride[0];
        for (int64_t k = 0; k < n_embed; ++k) {
            acc += static_cast<double>(bf16_to_f32(x0_p[x0_base + k * args->x0->stride[1]])) *
                   static_cast<double>(bf16_to_f32(w_p[k * args->weight->stride[0]]));
        }
        if (x1_p != nullptr) {
            const int64_t x1_base = r * args->x1->stride[0];
            for (int64_t j = 0; j < markov_rank; ++j) {
                acc += static_cast<double>(bf16_to_f32(x1_p[x1_base + j * args->x1->stride[1]])) *
                       static_cast<double>(bf16_to_f32(w_p[(n_embed + j) * args->weight->stride[0]]));
            }
        }
        double scaled = acc / static_cast<double>(args->temperature);
        scaled = std::max(-60.0, std::min(60.0, scaled));
        out_p[r * args->out->stride[0]] = static_cast<float>(1.0 / (1.0 + std::exp(-scaled)));
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-C3a: Vision Tower 2D Rotary (NeoX non-interleaved half-split)
 * ========================================================================= */

static int32_t validate_vision_rope_2d(const hg_vision_rope_2d_args_t* args) {
    if (!args) return failf(HG_ERR_INVALID, "vision_rope_2d: args is null");
    int32_t rc = check_tensor_basic(args->x, "vision_rope_2d.x", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->cos_sin_cache, "vision_rope_2d.cos_sin_cache", 2);
    if (rc != HG_OK) return rc;
    if (args->x->dtype != HG_BF16 || args->cos_sin_cache->dtype != HG_F32) {
        return failf(HG_ERR_UNSUPPORTED, "vision_rope_2d: x must be BF16 and cos_sin_cache F32");
    }
    if (args->interleaved != 0) {
        return failf(HG_ERR_UNSUPPORTED, "vision_rope_2d: only interleaved=0 (NeoX half-split) is supported");
    }
    const int64_t rdim = args->x->shape[2];
    if ((rdim & 1) != 0 || args->cos_sin_cache->shape[1] != rdim) {
        return failf(HG_ERR_SHAPE, "vision_rope_2d: rotary_dim must be even and match cos_sin_cache");
    }
    return HG_OK;
}

int32_t cpu_vision_rope_2d_workspace(const hg_vision_rope_2d_args_t* args, size_t* out_bytes) {
    if (!out_bytes) return failf(HG_ERR_INVALID, "vision_rope_2d_workspace: out_bytes is null");
    int32_t rc = validate_vision_rope_2d(args);
    if (rc != HG_OK) return rc;
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_vision_rope_2d(const hg_vision_rope_2d_args_t* args,
                           void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    int32_t rc = validate_vision_rope_2d(args);
    if (rc != HG_OK) return rc;

    const int64_t seqlen = args->x->shape[0];
    const int64_t nh = args->x->shape[1];
    const int64_t rdim = args->x->shape[2];
    const int64_t half = rdim / 2;
    const int64_t seqlen_ro = args->cos_sin_cache->shape[0];

    auto* xp = static_cast<uint16_t*>(args->x->data);
    const auto* csp = static_cast<const float*>(args->cos_sin_cache->data);

    for (int64_t t = 0; t < seqlen; ++t) {
        const int64_t pos = static_cast<int64_t>(args->seqlen_offset) + t;
        const bool in_bounds = (pos >= 0 && pos < seqlen_ro);
        for (int64_t h = 0; h < nh; ++h) {
            const int64_t base = t * args->x->stride[0] + h * args->x->stride[1];
            for (int64_t c = 0; c < half; ++c) {
                const float cv = in_bounds ? csp[pos * args->cos_sin_cache->stride[0] + c * args->cos_sin_cache->stride[1]] : 0.0f;
                const float sv = in_bounds ? csp[pos * args->cos_sin_cache->stride[0] + (half + c) * args->cos_sin_cache->stride[1]] : 0.0f;
                const float x0 = bf16_to_f32(xp[base + c * args->x->stride[2]]);
                const float x1 = bf16_to_f32(xp[base + (c + half) * args->x->stride[2]]);
                const float y0 = std::fmaf(x0, cv, -(x1 * sv));
                const float y1 = std::fmaf(x0, sv, x1 * cv);
                xp[base + c * args->x->stride[2]] = f32_to_bf16(y0);
                xp[base + (c + half) * args->x->stride[2]] = f32_to_bf16(y1);
            }
        }
    }
    return HG_OK;
}

/* ========================================================================= *
 * OP-C3b: Vision Tower Varlen Non-Causal Attention (16 heads x 64 dim)
 * ========================================================================= */

static int32_t validate_vision_attn(const hg_vision_attn_args_t* args) {
    if (!args) return failf(HG_ERR_INVALID, "vision_attn_varlen: args is null");
    int32_t rc = check_tensor_basic(args->q, "vision_attn.q", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->k, "vision_attn.k", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->v, "vision_attn.v", 3);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->cu_seqlens, "vision_attn.cu_seqlens", 1);
    if (rc != HG_OK) return rc;
    rc = check_tensor_basic(args->out, "vision_attn.out", 3);
    if (rc != HG_OK) return rc;

    if (args->q->dtype != HG_BF16 || args->k->dtype != HG_BF16 ||
        args->v->dtype != HG_BF16 || args->out->dtype != HG_BF16 ||
        args->cu_seqlens->dtype != HG_I32) {
        return failf(HG_ERR_UNSUPPORTED, "vision_attn_varlen: q/k/v/out must be BF16 and cu_seqlens I32");
    }
    if (args->is_causal != 0) {
        return failf(HG_ERR_UNSUPPORTED, "vision_attn_varlen: only is_causal=0 is supported");
    }
    if (!(args->softmax_scale > 0.0f) || !std::isfinite(args->softmax_scale)) {
        return failf(HG_ERR_INVALID, "vision_attn_varlen: softmax_scale must be finite and positive");
    }
    const int64_t total = args->q->shape[0];
    const int64_t nh = args->q->shape[1];
    const int64_t hd = args->q->shape[2];
    if (args->k->shape[0] != total || args->k->shape[1] != nh || args->k->shape[2] != hd ||
        args->v->shape[0] != total || args->v->shape[1] != nh || args->v->shape[2] != hd ||
        args->out->shape[0] != total || args->out->shape[1] != nh || args->out->shape[2] != hd ||
        args->cu_seqlens->shape[0] < 2) {
        return failf(HG_ERR_SHAPE, "vision_attn_varlen: shape mismatch");
    }
    return HG_OK;
}

int32_t cpu_vision_attn_varlen_workspace(const hg_vision_attn_args_t* args, size_t* out_bytes) {
    if (!out_bytes) return failf(HG_ERR_INVALID, "vision_attn_varlen_workspace: out_bytes is null");
    int32_t rc = validate_vision_attn(args);
    if (rc != HG_OK) return rc;
    *out_bytes = 0;
    return HG_OK;
}

int32_t cpu_vision_attn_varlen(const hg_vision_attn_args_t* args,
                               void* workspace, size_t workspace_bytes, void* stream) {
    (void)workspace;
    (void)workspace_bytes;
    (void)stream;
    int32_t rc = validate_vision_attn(args);
    if (rc != HG_OK) return rc;

    const int64_t total = args->q->shape[0];
    const int64_t nh = args->q->shape[1];
    const int64_t hd = args->q->shape[2];
    const int64_t batch = args->cu_seqlens->shape[0] - 1;
    const double scale = static_cast<double>(args->softmax_scale);

    const auto* qp = static_cast<const uint16_t*>(args->q->data);
    const auto* kp = static_cast<const uint16_t*>(args->k->data);
    const auto* vp = static_cast<const uint16_t*>(args->v->data);
    const auto* cup = static_cast<const int32_t*>(args->cu_seqlens->data);
    auto* op = static_cast<uint16_t*>(args->out->data);

    std::vector<double> scores;
    std::vector<double> acc(static_cast<size_t>(hd));

    for (int64_t b = 0; b < batch; ++b) {
        const int64_t s0 = cup[b * args->cu_seqlens->stride[0]];
        const int64_t s1 = cup[(b + 1) * args->cu_seqlens->stride[0]];
        if (s0 < 0 || s1 < s0 || s1 > total) {
            return failf(HG_ERR_SHAPE, "vision_attn_varlen: invalid cu_seqlens [%lld, %lld)",
                         static_cast<long long>(s0), static_cast<long long>(s1));
        }
        const int64_t len = s1 - s0;
        scores.resize(static_cast<size_t>(len));

        for (int64_t h = 0; h < nh; ++h) {
            for (int64_t qi = 0; qi < len; ++qi) {
                const int64_t q_row = s0 + qi;
                const int64_t q_base = q_row * args->q->stride[0] + h * args->q->stride[1];
                double mx = -std::numeric_limits<double>::infinity();
                for (int64_t ki = 0; ki < len; ++ki) {
                    const int64_t k_row = s0 + ki;
                    const int64_t k_base = k_row * args->k->stride[0] + h * args->k->stride[1];
                    double dot = 0.0;
                    for (int64_t d = 0; d < hd; ++d) {
                        dot += static_cast<double>(bf16_to_f32(qp[q_base + d * args->q->stride[2]])) *
                               static_cast<double>(bf16_to_f32(kp[k_base + d * args->k->stride[2]]));
                    }
                    const double sc = dot * scale;
                    scores[static_cast<size_t>(ki)] = sc;
                    if (sc > mx) mx = sc;
                }
                double denom = 0.0;
                for (int64_t ki = 0; ki < len; ++ki) {
                    const double p = std::exp(scores[static_cast<size_t>(ki)] - mx);
                    scores[static_cast<size_t>(ki)] = p;
                    denom += p;
                }
                std::fill(acc.begin(), acc.end(), 0.0);
                for (int64_t ki = 0; ki < len; ++ki) {
                    const double p = scores[static_cast<size_t>(ki)] / (denom > 0.0 ? denom : 1.0);
                    const int64_t v_row = s0 + ki;
                    const int64_t v_base = v_row * args->v->stride[0] + h * args->v->stride[1];
                    for (int64_t d = 0; d < hd; ++d) {
                        acc[static_cast<size_t>(d)] +=
                            p * static_cast<double>(bf16_to_f32(vp[v_base + d * args->v->stride[2]]));
                    }
                }
                const int64_t o_base = q_row * args->out->stride[0] + h * args->out->stride[1];
                for (int64_t d = 0; d < hd; ++d) {
                    op[o_base + d * args->out->stride[2]] = f32_to_bf16(static_cast<float>(acc[static_cast<size_t>(d)]));
                }
            }
        }
    }
    return HG_OK;
}

}  // namespace hg_cpu
