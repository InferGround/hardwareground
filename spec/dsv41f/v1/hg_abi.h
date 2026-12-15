/* hg_abi.h - HardwareGround frozen pure C99 ABI contract for dsv41f/v1.
 *
 * Hard ABI invariants:
 *   1. Pure C99 POD types only (no C++, CUDA, PyTorch, or Python headers).
 *   2. Caller owns all tensor buffers and workspaces; hot-path calls must not
 *      allocate device memory implicitly and must not retain caller pointers.
 *   3. Every asynchronous kernel call takes an explicit opaque `void* stream`.
 *   4. Every entry returns an `int32_t` hg_status_t; detailed error messages are
 *      retrieved via `vtable->last_error()` (thread-local C string).
 *   5. A backend shared library exports one mandatory entrypoint symbol:
 *        const hg_vtable_t* hg_get_vtable(uint32_t abi_version);
 *
 * Packed sub-byte rule (HG_MXFP4, HG_INT4):
 *   Along the packed innermost axis, shape and stride are measured in packed
 *   bytes (K / 2 bytes for K logical elements), two 4-bit nibbles per byte:
 *   even logical index in low nibble [3:0], odd index in high nibble [7:4].
 */
#ifndef HG_DSV41F_V1_ABI_H
#define HG_DSV41F_V1_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HG_ABI_VERSION_MAJOR 1u
#define HG_ABI_VERSION_MINOR 0u
#define HG_ABI_VERSION ((HG_ABI_VERSION_MAJOR << 16) | HG_ABI_VERSION_MINOR)

typedef enum hg_status_t {
    HG_OK              = 0,
    HG_ERR_INVALID     = 1, /* Null pointer, invalid enum, alignment/range error */
    HG_ERR_SHAPE       = 2, /* Dimension or stride mismatch */
    HG_ERR_UNSUPPORTED = 3, /* Unsupported dtype, layout, or capability */
    HG_ERR_WORKSPACE   = 4, /* Provided workspace smaller than required */
    HG_ERR_BACKEND     = 5, /* Underlying driver, runtime, or kernel failure */
} hg_status_t;

typedef enum hg_dtype_t {
    HG_F32      = 0,
    HG_BF16     = 1,
    HG_FP16     = 2,
    HG_FP8_E4M3 = 3,
    HG_FP8_E5M2 = 4,
    HG_MXFP4    = 5,
    HG_INT8     = 6,
    HG_INT4     = 7,
    HG_I32      = 8,
    HG_I64      = 9,
    HG_UE8M0    = 10,
    HG_U8       = 11,
    HG_U32      = 12,
    HG_U64      = 13,
} hg_dtype_t;

typedef enum hg_layout_tag_t {
    HG_LAYOUT_ROW_MAJOR       = 0,
    HG_LAYOUT_SF_TMA_PACKED   = 1, /* SM100 TMA-aligned MN-major packed UE8M0 (i32) */
    HG_LAYOUT_Q_PERMUTED      = 2, /* FlashMLA q_b_proj permuted layout */
    HG_LAYOUT_MOE_INTERLEAVED = 3, /* Mega-MoE L1 gate/up interleaved-8 layout */
    HG_LAYOUT_VENDOR_PRIVATE  = 100,
} hg_layout_tag_t;

typedef enum hg_quant_combo_t {
    HG_QUANT_NONE            = 0,
    HG_QUANT_BF16            = 1u << 0,
    HG_QUANT_FP8_UE8M0_32X32 = 1u << 1,
    HG_QUANT_MXFP4_FP8       = 1u << 2,
    HG_QUANT_W8A8_INT8       = 1u << 3,
    HG_QUANT_W4A8            = 1u << 4,
} hg_quant_combo_t;

typedef enum hg_memcpy_kind_t {
    HG_MEMCPY_H2D = 0,
    HG_MEMCPY_D2H = 1,
    HG_MEMCPY_D2D = 2,
} hg_memcpy_kind_t;

typedef enum hg_op_kind_t {
    HG_OP_GEMM_NT           = 1,
    HG_OP_MOE_GROUPED_GEMM  = 2,
    HG_OP_MLA_Q_PROJ        = 3,
} hg_op_kind_t;

/* Tensor descriptor. Strides are measured in elements (bytes for packed 4-bit). */
typedef struct hg_tensor_t {
    void*    data;
    int64_t  shape[4];
    int64_t  stride[4];
    int32_t  ndim;
    int32_t  dtype;
    void*    scale_data;
    int64_t  scale_shape[4];
    int64_t  scale_stride[4];
    int32_t  scale_ndim;
    int32_t  scale_dtype;
    int32_t  scale_layout_tag;
    int32_t  layout_tag;
} hg_tensor_t;

typedef struct hg_caps_t {
    uint32_t abi_version;
    char     backend_name[64];
    char     device_name[128];
    char     arch_name[32];
    int32_t  num_devices;
    uint32_t supported_quants;
    uint32_t preferred_quant;
    int32_t  supports_graph;
    int32_t  supports_p2p;
    int32_t  supports_deterministic;
    int32_t  is_reference_cpu;
    int32_t  reserved;
    double   spec_hbm_bw_gbs;
    double   spec_fp8_tflops;
    double   spec_fp4_tflops;
    double   spec_bf16_tflops;
} hg_caps_t;

typedef struct hg_backend_config_t {
    int32_t     device_id;
    int32_t     deterministic; /* 1 = bit-reproducible mode; 0 = fast path */
    const char* cache_dir;     /* Optional JIT cache path (NULL -> default) */
    const char* extra_json;    /* Optional backend config (NULL -> none) */
} hg_backend_config_t;

typedef struct hg_p2p_probe_result_t {
    double  p2p_unidir_gbs;
    double  p2p_bidir_gbs;
    double  small_msg_us;
    int32_t p2p_accessible;
    int32_t reserved;
} hg_p2p_probe_result_t;

typedef struct hg_ep_config_t {
    const char* rendezvous_dir;
    const char* session_tag;
    int32_t     num_ranks;
    int32_t     rank;
    int32_t     device_id;
    int32_t     num_experts;
    int32_t     num_topk;
    int32_t     hidden;
    int32_t     max_tokens_per_rank;
    int32_t     expert_alignment;
    int32_t     timeout_ms;
    int32_t     reserved;
} hg_ep_config_t;

typedef void* hg_ep_handle_t;

/* OP-A3: Sparse MLA Prefill & Decode */
typedef struct hg_mla_args_t {
    const hg_tensor_t* q;               /* [total_q, H_q, 512] BF16 */
    const hg_tensor_t* kv;              /* Prefill: [S_kv, 1, 512] BF16; Decode: paged cache */
    const hg_tensor_t* indices;         /* [total_q, 1, topk] or [total_q, topk] I32 */
    const hg_tensor_t* topk_length;     /* Optional [total_q] I32 */
    const hg_tensor_t* page_table;      /* Optional [B, max_blocks] I32 */
    const hg_tensor_t* seq_lens;        /* Optional [B] I32 */
    const hg_tensor_t* cu_seqlens_q;    /* Optional [B + 1] I32 */
    const hg_tensor_t* token_positions; /* [total_q] I32 */
    const hg_tensor_t* cos_sin_cache;   /* [max_pos, 64] F32 (cos then sin) */
    const hg_tensor_t* attn_sink;       /* Optional [H_q] F32 */
    hg_tensor_t*       out;             /* [total_q, H_q, 512] BF16 or FP8_E4M3 */
    hg_tensor_t*       softmax_lse;     /* Optional [total_q, H_q] F32 */
    float              sm_scale;
    float              rms_norm_eps;
    int32_t            enable_q_norm;
    int32_t            sliding_window;
    int32_t            rope_dim;
    int32_t            is_causal;
    int32_t            is_decode;
    int32_t            reserved;
} hg_mla_args_t;

/* OP-A4: Sparse Indexer & Candidate Chain */
typedef struct hg_indexer_args_t {
    const hg_tensor_t* q;                  /* [S_q, 32, 128] or MXFP4 [S_q, 32, 64] */
    const hg_tensor_t* k;                  /* [S_kv, 128] or MXFP4 [S_kv, 64] */
    const hg_tensor_t* weights;            /* [S_q, 32] BF16 */
    const hg_tensor_t* cu_seq_len_k_start; /* [S_q] I32 */
    const hg_tensor_t* cu_seq_len_k_end;   /* [S_q] I32 */
    hg_tensor_t*       scores;             /* Optional [S_q, S_kv] BF16 */
    hg_tensor_t*       topk_indices;       /* [S_q, top_k] I32 */
    int32_t            top_k;
    int32_t            reserved;
    float              softmax_scale;
    float              head_scale;
} hg_indexer_args_t;

typedef struct hg_candidate_chain_args_t {
    const hg_tensor_t* scores;       /* [rows, valid] BF16 */
    const hg_tensor_t* valid_lens;   /* [rows] I32 */
    hg_tensor_t*       blocks;       /* [rows, topk_blocks] I32 */
    hg_tensor_t*       valid_blocks; /* [rows] I32 */
    hg_tensor_t*       indices;      /* [rows, top_k] I32 */
    hg_tensor_t*       selected;     /* [rows] I32 */
    int32_t            mode;         /* 0: compute blocks+tokens; 1: reuse blocks */
    int32_t            block_size;
    int32_t            topk_blocks;
    int32_t            top_k;
} hg_candidate_chain_args_t;

/* OP-B1: RMSNorm + Dynamic Block Quantization */
typedef struct hg_rmsnorm_quant_args_t {
    const hg_tensor_t* x;            /* [M, D] BF16 or F32 */
    const hg_tensor_t* w;            /* [D] same dtype as x */
    const hg_tensor_t* residual;     /* Optional [M, D] */
    hg_tensor_t*       y;            /* [M, D] BF16/F32 or FP8_E4M3 with scale_data */
    hg_tensor_t*       residual_out; /* Optional [M, D], required iff residual != NULL */
    hg_tensor_t*       y_origin;     /* Optional [M, D], pre-quant normed output */
    float              eps;
    float              out_scale;
    int32_t            group_size;   /* 32 or 128 when quantized; 0 otherwise */
    int32_t            round_sf_ue8m0;
} hg_rmsnorm_quant_args_t;

/* OP-B2: KV Norm + YaRN RoPE + Paged KV Write */
typedef struct hg_kv_norm_rope_args_t {
    const hg_tensor_t* kv;            /* [N, 1, 512] BF16 */
    const hg_tensor_t* weight;        /* [512] BF16 */
    const hg_tensor_t* positions;     /* [N] I32 */
    const hg_tensor_t* cos_sin_cache; /* [max_pos, 64] F32 */
    hg_tensor_t*       out;           /* Optional [N, 1, 512] BF16 */
    hg_tensor_t*       kv_cache;      /* Optional [blocks, block_size, 528] U8 */
    const hg_tensor_t* slot_mapping;  /* Optional [N] I32 */
    float              norm_eps;
    int32_t            rope_dim;
    int32_t            rope_offset;
    int32_t            cast_back;
    int32_t            group_size;
    int32_t            reserved;
} hg_kv_norm_rope_args_t;

/* OP-B3: MoE Router Gate + Token Permute */
typedef struct hg_moe_gate_args_t {
    const hg_tensor_t* x;               /* [T, H] BF16 */
    const hg_tensor_t* weight;          /* [E, H] BF16 */
    const hg_tensor_t* bias;            /* Optional [E] F32 */
    const hg_tensor_t* mask;            /* Optional [T] U8 */
    hg_tensor_t*       topk_idx;        /* [T, num_topk] I32 */
    hg_tensor_t*       topk_weights;    /* [T, num_topk] F32 */
    hg_tensor_t*       expert_counts;   /* Optional [E] I32 */
    hg_tensor_t*       permute_indices; /* Optional [T * num_topk] I32 */
    int32_t            num_topk;
    float              routed_scaling_factor;
} hg_moe_gate_args_t;

/* OP-B4: mHC Mixing & Sinkhorn-20 */
typedef struct hg_mhc_pre_args_t {
    const hg_tensor_t* x_trunk;       /* [N, 4, 5120] BF16 */
    const hg_tensor_t* input_mixes;   /* [N, 24] F32 */
    const hg_tensor_t* mhc_scale;     /* [3] F32 */
    const hg_tensor_t* mhc_base;      /* [24] F32 */
    hg_tensor_t*       pre_mix;       /* [N, 4] F32 */
    hg_tensor_t*       post_mix;      /* [N, 4] F32 */
    hg_tensor_t*       comb_sinkhorn; /* [N, 4, 4] F32 */
    hg_tensor_t*       out_mixed;     /* [N, 5120] BF16 */
    float              sinkhorn_eps;
    int32_t            sinkhorn_iters;
} hg_mhc_pre_args_t;

typedef struct hg_mhc_post_args_t {
    const hg_tensor_t* comb_sinkhorn; /* [N, 4, 4] F32 */
    const hg_tensor_t* residual;      /* [N, 4, 5120] BF16 */
    const hg_tensor_t* post_mix;      /* [N, 4] F32 */
    const hg_tensor_t* layer_out;     /* [N, 5120] BF16 */
    hg_tensor_t*       out_trunk;     /* [N, 4, 5120] BF16 */
} hg_mhc_post_args_t;

/* OP-B5: Device Sampling & Greedy Top-2 */
typedef struct hg_sampling_top2_args_t {
    const hg_tensor_t* logits;     /* [B, V] BF16 or F32 */
    hg_tensor_t*       top1_index; /* [B] I32 */
    hg_tensor_t*       top2_index; /* [B] I32 */
    hg_tensor_t*       top1_value; /* [B] F32 */
    hg_tensor_t*       top2_value; /* [B] F32 */
    hg_tensor_t*       nonfinite;  /* [B] I32 */
} hg_sampling_top2_args_t;

typedef struct hg_sampling_sample_args_t {
    const hg_tensor_t* logits;        /* [B, V] BF16 or F32 */
    const hg_tensor_t* temperatures;  /* [B] F32 */
    const hg_tensor_t* top_k;         /* Optional [B] I32 */
    const hg_tensor_t* top_p;         /* Optional [B] F32 */
    const hg_tensor_t* min_p;         /* Optional [B] F32 */
    const hg_tensor_t* bitmask;       /* Optional [B, ceil(V/32)] U32 */
    const hg_tensor_t* rng_seeds;     /* Optional [B] U64 */
    const hg_tensor_t* uniform_draws; /* Optional [B] F32 in [0, 1) for parity */
    hg_tensor_t*       out_token_ids; /* [B] I32 */
} hg_sampling_sample_args_t;

/* ------------------------------------------------------------------------- *
 * Phase 2 Extension Operator Argument Structs (OP-C1..C3, optional vtable slots)
 * ------------------------------------------------------------------------- */

/* OP-C1: Engram Gate (residual-stream gating for table-fetched KV projections) */
typedef struct hg_engram_gate_args_t {
    const hg_tensor_t* hidden;       /* [T, hc, H] BF16 */
    const hg_tensor_t* kv;           /* [T, hc + 1, H] BF16 (first hc = K, last = V) */
    const hg_tensor_t* weight_fused; /* [hc, H] F32 = float(wh) * float(we) */
    const hg_tensor_t* image_mask;   /* Optional [T] U8 (1 = passthrough, 0 = gate) */
    hg_tensor_t*       out;          /* Optional [T, hc, H] BF16 (NULL = in-place on hidden) */
    float              eps;          /* Inside rsqrt (1e-20 upstream) */
    float              clamp_value;  /* Floor on |dot| before sqrt (1e-6 upstream) */
} hg_engram_gate_args_t;

/* OP-C2: 3-Layer Draft / DFlash Speculative Confidence Head */
typedef struct hg_draft_confidence_args_t {
    const hg_tensor_t* x0;             /* [N, n_embed] BF16 */
    const hg_tensor_t* x1;             /* Optional [N, markov_rank] BF16 iff has_markov_emb!=0 */
    const hg_tensor_t* weight;         /* [n_embed + markov_rank] BF16 */
    hg_tensor_t*       out;            /* [N] F32 (arbitrary stride[0] >= 1) */
    float              temperature;    /* Positive logit divisor (> 0) */
    int32_t            has_markov_emb; /* 0 or 1 */
} hg_draft_confidence_args_t;

/* OP-C3a: Vision Tower 2D Rotary (NeoX non-interleaved, 4-segment row/col cache) */
typedef struct hg_vision_rope_2d_args_t {
    hg_tensor_t*       x;              /* [seqlen, n_heads, rotary_dim] BF16 in-place */
    const hg_tensor_t* cos_sin_cache;  /* [seqlen_ro, rotary_dim] F32 (cos[0..half], sin[half..]) */
    int32_t            seqlen_offset;  /* Starting row offset into cos_sin_cache */
    int32_t            interleaved;    /* 0 = NeoX half-split (dsv41f ViT); 1 = unsupported */
} hg_vision_rope_2d_args_t;

/* OP-C3b: Vision Tower Varlen Non-Causal Attention (16 heads x 64 dim) */
typedef struct hg_vision_attn_args_t {
    const hg_tensor_t* q;             /* [total_patches, n_heads, head_dim] BF16 */
    const hg_tensor_t* k;             /* [total_patches, n_heads, head_dim] BF16 */
    const hg_tensor_t* v;             /* [total_patches, n_heads, head_dim] BF16 */
    const hg_tensor_t* cu_seqlens;    /* [batch + 1] I32 (monotone, 0..total_patches) */
    hg_tensor_t*       out;           /* [total_patches, n_heads, head_dim] BF16 */
    float              softmax_scale; /* 0.125f = 64^-0.5 for dsv41f ViT */
    int32_t            is_causal;     /* 0 = non-causal (dsv41f ViT) */
} hg_vision_attn_args_t;

/* OP-C4a: Multimodal AdaLN-Zero Fused RMSNorm + Indexed Scale/Shift (mxh3 DiT) */
typedef struct hg_adaln_modulate_args_t {
    const hg_tensor_t* x;                /* [rows, H] BF16 */
    const hg_tensor_t* weight;           /* Optional [H] BF16 (NULL = unit ones) */
    const hg_tensor_t* mod_table;        /* [num_mod_rows, mod_stride] BF16 (e.g. 6*H or 2*H) */
    const hg_tensor_t* indices;          /* [rows] I32 in [0, num_mod_rows) */
    hg_tensor_t*       out;              /* [rows, H] BF16 */
    int64_t            shift_col_offset; /* Column offset of shift slice in mod_table */
    int64_t            scale_col_offset; /* Column offset of scale slice in mod_table */
    float              eps;              /* RMSNorm epsilon (1e-5 for mxh3 DiT) */
    int32_t            do_rmsnorm;       /* 1 = RMSNorm + modulate, 0 = modulate only */
} hg_adaln_modulate_args_t;

/* OP-C4b: Multimodal AdaLN-Zero Indexed Gate-Residual (mxh3 DiT) */
typedef struct hg_adaln_gate_residual_args_t {
    const hg_tensor_t* residual;        /* [rows, H] BF16 */
    const hg_tensor_t* other;           /* [rows, H] BF16 (sublayer output) */
    const hg_tensor_t* mod_table;       /* [num_mod_rows, mod_stride] BF16 */
    const hg_tensor_t* indices;         /* [rows] I32 in [0, num_mod_rows) */
    hg_tensor_t*       out;             /* [rows, H] BF16 (may alias residual) */
    int64_t            gate_col_offset; /* Column offset of gate slice in mod_table */
} hg_adaln_gate_residual_args_t;

/* OP-C5: Fused Per-Head QK-RMSNorm + Partial 3D Axial NeoX RoPE (mxh3 DiT / ViT3D VAE) */
typedef struct hg_qknorm_rope_3d_args_t {
    const hg_tensor_t* q;             /* [tokens, n_heads_q, head_dim] BF16 (arbitrary row/head stride) */
    const hg_tensor_t* k;             /* [tokens, n_heads_kv, head_dim] BF16 (arbitrary row/head stride) */
    const hg_tensor_t* q_weight;      /* Optional [head_dim] BF16 (NULL = unit ones) */
    const hg_tensor_t* k_weight;      /* Optional [head_dim] BF16 (NULL = unit ones) */
    const hg_tensor_t* cos_sin_cache; /* [max_pos, rot_dim] BF16 ([cos(0..half) | sin(0..half)]) */
    const hg_tensor_t* positions;     /* [tokens] I32 row index into cos_sin_cache */
    hg_tensor_t*       q_out;         /* [tokens, n_heads_q, head_dim] BF16 (may alias q) */
    hg_tensor_t*       k_out;         /* [tokens, n_heads_kv, head_dim] BF16 (may alias k) */
    int32_t            rot_dim;       /* Rotated prefix dim (96 for DiT D=128, 48 for VAE D=64) */
    float              eps;           /* Per-head RMSNorm epsilon (1e-5 for mxh3) */
} hg_qknorm_rope_3d_args_t;

/* OP-C6: Bidirectional / Causal Packed Varlen Attention (D=128/64, BF16 & FP8-E4M3, GQA) */
typedef struct hg_dit_attn_varlen_args_t {
    const hg_tensor_t* q;             /* [total_tokens, n_heads_q, head_dim] BF16 or FP8_E4M3 */
    const hg_tensor_t* k;             /* [total_tokens, n_heads_kv, head_dim] BF16 or FP8_E4M3 */
    const hg_tensor_t* v;             /* [total_tokens, n_heads_kv, head_dim] BF16 or FP8_E4M3 */
    const hg_tensor_t* cu_seqlens;    /* [num_segs + 1] I32 (monotone, 0..total_tokens) */
    hg_tensor_t*       out;           /* [total_tokens, n_heads_q, head_dim] BF16 */
    float              softmax_scale; /* head_dim^-0.5 */
    float              descale_q;     /* Per-tensor Q descale when dtype == HG_FP8_E4M3 (else 1.0) */
    float              descale_k;     /* Per-tensor K descale when dtype == HG_FP8_E4M3 (else 1.0) */
    float              descale_v;     /* Per-tensor V descale when dtype == HG_FP8_E4M3 (else 1.0) */
    int32_t            is_causal;     /* 0 = bidirectional (DiT/VAE), 1 = causal (Qwen3-VL text) */
} hg_dit_attn_varlen_args_t;

/* OP-C7a: Ulysses SP Destination-Major QKV Pack */
typedef struct hg_ulysses_pack_qkv_args_t {
    const hg_tensor_t* q;          /* [local_rows, n_heads, head_dim] BF16 (strided OK) */
    const hg_tensor_t* k;          /* [local_rows, n_heads, head_dim] BF16 (strided OK) */
    const hg_tensor_t* v;          /* [local_rows, n_heads, head_dim] BF16 (strided OK) */
    hg_tensor_t*       packed_out; /* [world_size, local_rows, n_heads/world_size, 3, head_dim] BF16 (or flat 2D) */
    int32_t            world_size; /* Sequence-parallel degree (e.g. 8) */
} hg_ulysses_pack_qkv_args_t;

/* OP-C7b: Ulysses SP Equal-Split NVLink All-to-All */
typedef struct hg_ulysses_a2a_args_t {
    hg_ep_handle_t     ep_handle;  /* Multi-rank NVLink IPC handle from ep_create */
    const hg_tensor_t* send_buf;   /* [world_size, chunk_elems] BF16 */
    hg_tensor_t*       recv_buf;   /* [world_size, chunk_elems] BF16 */
    int32_t            world_size; /* Number of participating ranks */
} hg_ulysses_a2a_args_t;

/* OP-C7c: Ulysses SP Head-Merge Relayout */
typedef struct hg_ulysses_merge_heads_args_t {
    const hg_tensor_t* recv_buf;   /* [world_size, local_rows, h_local, head_dim] BF16 */
    hg_tensor_t*       out;        /* [local_rows, world_size * h_local, head_dim] BF16 */
    int32_t            world_size; /* Sequence-parallel degree */
} hg_ulysses_merge_heads_args_t;

/* OP-C8: Dense Fused SwiGLU + Optional MXFP8 Block-32 Quantization (SWIZZLE_32_4_4) */
typedef struct hg_swiglu_quant_args_t {
    const hg_tensor_t* gate_up;        /* [rows, 2 * ffn_dim] BF16 ([gate | up]) */
    hg_tensor_t*       out;            /* [rows, ffn_dim] BF16 or FP8_E4M3 */
    hg_tensor_t*       out_scale;      /* Optional UE8M0 when out is FP8_E4M3 */
    int32_t            group_size;     /* 32 for MXFP8 */
    int32_t            swizzle_32_4_4; /* 0 = row-major [rows, ffn/32], 1 = cuBLASLt SWIZZLE_32_4_4 */
} hg_swiglu_quant_args_t;

/* OP-C9: Video VAE Temporal-Isolated GroupNorm + Optional SiLU */
typedef struct hg_temporal_groupnorm_silu_args_t {
    const hg_tensor_t* x;          /* [T, C, spatial] F32 or BF16 */
    const hg_tensor_t* weight;     /* Optional [C] F32 */
    const hg_tensor_t* bias;       /* Optional [C] F32 */
    hg_tensor_t*       out;        /* [T, C, spatial] same dtype as x */
    int32_t            num_groups; /* 32 for mxh3 Video VAE Encoder */
    float              eps;        /* 1e-6 for mxh3 Video VAE Encoder */
    int32_t            do_silu;    /* 1 = fused GroupNorm+SiLU, 0 = GroupNorm only */
} hg_temporal_groupnorm_silu_args_t;

/* Unified plugin virtual table. Unimplemented optional entries must be NULL. */
typedef struct hg_vtable_t {
    uint32_t abi_version;
    uint32_t struct_size;

    /* Lifecycle & Capability Discovery */
    int32_t (*query_caps)(hg_caps_t* out_caps);
    int32_t (*backend_init)(const hg_backend_config_t* cfg);
    int32_t (*backend_shutdown)(void);
    const char* (*last_error)(void);

    /* RT-01: Memory & Workspace */
    int32_t (*rt_malloc)(int32_t device_id, size_t bytes, void** out_ptr);
    int32_t (*rt_free)(int32_t device_id, void* ptr);
    int32_t (*rt_malloc_host_pinned)(size_t bytes, void** out_ptr);
    int32_t (*rt_free_host_pinned)(void* ptr);
    int32_t (*rt_mem_info)(int32_t device_id, size_t* out_free_bytes, size_t* out_total_bytes);

    /* RT-02: Async Stream, Event & Memcpy */
    int32_t (*rt_stream_create)(int32_t device_id, void** out_stream);
    int32_t (*rt_stream_destroy)(void* stream);
    int32_t (*rt_stream_sync)(void* stream);
    int32_t (*rt_event_create)(int32_t device_id, void** out_event);
    int32_t (*rt_event_destroy)(void* event);
    int32_t (*rt_event_record)(void* event, void* stream);
    int32_t (*rt_event_elapsed_ms)(void* start_event, void* end_event, float* out_ms);
    int32_t (*rt_stream_wait_event)(void* stream, void* event);
    int32_t (*rt_memcpy_async)(void* dst, const void* src, size_t bytes, int32_t kind, void* stream);

    /* RT-03: Static Graph Capture & Replay */
    int32_t (*rt_graph_capture_begin)(void* stream);
    int32_t (*rt_graph_capture_end)(void* stream, void** out_graph);
    int32_t (*rt_graph_instantiate)(void* graph, void** out_graph_exec);
    int32_t (*rt_graph_launch)(void* graph_exec, void* stream);
    int32_t (*rt_graph_destroy)(void* graph, void* graph_exec);
    int32_t (*rt_graph_node_count)(void* graph, size_t* out_nodes);

    /* RT-04: Streaming HBM Read Bandwidth Probe (beta_peak) */
    int32_t (*rt_probe_hbm_read_bw)(int32_t device_id, size_t bytes, int32_t iters, double* out_gbs);

    /* RT-05: Multi-GPU Interconnect P2P Probe */
    int32_t (*rt_probe_p2p_bw)(int32_t src_device, int32_t dst_device, size_t bytes,
                               int32_t iters, hg_p2p_probe_result_t* out_result);

    /* Load-time Weight Repack Hook */
    int32_t (*weight_repack_query)(const hg_tensor_t* src_w, int32_t op_kind,
                                   size_t* out_data_bytes, size_t* out_scale_bytes,
                                   int32_t* out_layout_tag, int32_t* out_scale_layout_tag,
                                   hg_tensor_t* out_dst_template);
    int32_t (*weight_repack)(const hg_tensor_t* src_w, hg_tensor_t* dst_w,
                             int32_t op_kind, void* stream);

    /* OP-A1: Dense Quantized GEMM */
    int32_t (*gemm_nt_workspace)(const hg_tensor_t* a, const hg_tensor_t* b,
                                 const hg_tensor_t* d, size_t* out_bytes);
    int32_t (*gemm_nt)(const hg_tensor_t* a, const hg_tensor_t* b, hg_tensor_t* d,
                       void* workspace, size_t workspace_bytes, void* stream);

    /* OP-A2: MoE Grouped GEMM */
    int32_t (*moe_grouped_gemm_workspace)(const hg_tensor_t* x, const hg_tensor_t* w_gate_up,
                                          const hg_tensor_t* w_down, const hg_tensor_t* expert_offsets,
                                          const hg_tensor_t* out, size_t* out_bytes);
    int32_t (*moe_grouped_gemm)(const hg_tensor_t* x, const hg_tensor_t* w_gate_up,
                                const hg_tensor_t* w_down, const hg_tensor_t* expert_offsets,
                                hg_tensor_t* out, float swiglu_limit,
                                void* workspace, size_t workspace_bytes, void* stream);

    /* OP-A3: Sparse MLA Prefill & Decode */
    int32_t (*mla_prefill_workspace)(const hg_mla_args_t* args, size_t* out_bytes);
    int32_t (*mla_prefill)(const hg_mla_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
    int32_t (*mla_decode_workspace)(const hg_mla_args_t* args, size_t* out_bytes);
    int32_t (*mla_decode)(const hg_mla_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* OP-A4: Sparse Indexer & Candidate Chain */
    int32_t (*indexer_topk_workspace)(const hg_indexer_args_t* args, size_t* out_bytes);
    int32_t (*indexer_topk)(const hg_indexer_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
    int32_t (*candidate_chain_workspace)(const hg_candidate_chain_args_t* args, size_t* out_bytes);
    int32_t (*candidate_chain)(const hg_candidate_chain_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* OP-A5: EP Dispatch & Combine */
    int32_t (*ep_create)(const hg_ep_config_t* cfg, hg_ep_handle_t* out_handle);
    int32_t (*ep_destroy)(hg_ep_handle_t handle);
    int32_t (*ep_selftest)(hg_ep_handle_t handle, int32_t round);
    int32_t (*ep_dispatch_workspace)(hg_ep_handle_t handle, const hg_tensor_t* x,
                                     const hg_tensor_t* topk_idx, size_t* out_bytes);
    int32_t (*ep_dispatch)(hg_ep_handle_t handle, const hg_tensor_t* x, const hg_tensor_t* topk_idx,
                           hg_tensor_t* out_recv_x, hg_tensor_t* out_recv_topk_idx,
                           hg_tensor_t* out_expert_counts, hg_tensor_t* out_expert_offsets,
                           void* workspace, size_t workspace_bytes, void* stream);
    int32_t (*ep_combine_workspace)(hg_ep_handle_t handle, const hg_tensor_t* expert_out,
                                    const hg_tensor_t* topk_idx, size_t* out_bytes);
    int32_t (*ep_combine)(hg_ep_handle_t handle, const hg_tensor_t* expert_out,
                          const hg_tensor_t* topk_idx, const hg_tensor_t* topk_weights,
                          const hg_tensor_t* bias, hg_tensor_t* out_tokens,
                          void* workspace, size_t workspace_bytes, void* stream);

    /* OP-B1: RMSNorm + Dynamic Block Quantization */
    int32_t (*rmsnorm_quant_workspace)(const hg_rmsnorm_quant_args_t* args, size_t* out_bytes);
    int32_t (*rmsnorm_quant)(const hg_rmsnorm_quant_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* OP-B2: KV Norm + YaRN RoPE + Paged KV Write */
    int32_t (*kv_norm_rope_write_workspace)(const hg_kv_norm_rope_args_t* args, size_t* out_bytes);
    int32_t (*kv_norm_rope_write)(const hg_kv_norm_rope_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* OP-B3: MoE Router Gate */
    int32_t (*moe_router_gate_workspace)(const hg_moe_gate_args_t* args, size_t* out_bytes);
    int32_t (*moe_router_gate)(const hg_moe_gate_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* OP-B4: mHC Mixing & Sinkhorn-20 */
    int32_t (*mhc_pre_mix_workspace)(const hg_mhc_pre_args_t* args, size_t* out_bytes);
    int32_t (*mhc_pre_mix)(const hg_mhc_pre_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
    int32_t (*mhc_post_mix_workspace)(const hg_mhc_post_args_t* args, size_t* out_bytes);
    int32_t (*mhc_post_mix)(const hg_mhc_post_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* OP-B5: Device Sampling & Greedy Top-2 */
    int32_t (*sampling_top2_workspace)(const hg_sampling_top2_args_t* args, size_t* out_bytes);
    int32_t (*sampling_top2)(const hg_sampling_top2_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
    int32_t (*sampling_sample_workspace)(const hg_sampling_sample_args_t* args, size_t* out_bytes);
    int32_t (*sampling_sample)(const hg_sampling_sample_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* Phase 2 Optional Extension Slots (OP-C1..C3; may be NULL for Phase 1 backends) */
    /* OP-C1: Engram Gate */
    int32_t (*engram_gate_workspace)(const hg_engram_gate_args_t* args, size_t* out_bytes);
    int32_t (*engram_gate)(const hg_engram_gate_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* OP-C2: Draft Confidence Head */
    int32_t (*draft_confidence_workspace)(const hg_draft_confidence_args_t* args, size_t* out_bytes);
    int32_t (*draft_confidence)(const hg_draft_confidence_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* OP-C3: Vision Tower (2D RoPE + Non-Causal Varlen Attention) */
    int32_t (*vision_rope_2d_workspace)(const hg_vision_rope_2d_args_t* args, size_t* out_bytes);
    int32_t (*vision_rope_2d)(const hg_vision_rope_2d_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
    int32_t (*vision_attn_varlen_workspace)(const hg_vision_attn_args_t* args, size_t* out_bytes);
    int32_t (*vision_attn_varlen)(const hg_vision_attn_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* Phase 2 Video Model Extension Slots (OP-C4..C9; may be NULL for LLM-only backends) */
    /* OP-C4: Multimodal AdaLN-Zero Modulate & Gate-Residual */
    int32_t (*adaln_modulate_workspace)(const hg_adaln_modulate_args_t* args, size_t* out_bytes);
    int32_t (*adaln_modulate)(const hg_adaln_modulate_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
    int32_t (*adaln_gate_residual_workspace)(const hg_adaln_gate_residual_args_t* args, size_t* out_bytes);
    int32_t (*adaln_gate_residual)(const hg_adaln_gate_residual_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* OP-C5: Fused Per-Head QK-RMSNorm + Partial 3D Axial RoPE */
    int32_t (*qknorm_rope_3d_workspace)(const hg_qknorm_rope_3d_args_t* args, size_t* out_bytes);
    int32_t (*qknorm_rope_3d)(const hg_qknorm_rope_3d_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* OP-C6: Bidirectional / Causal Packed Varlen Attention (D=128/64, BF16/FP8, GQA) */
    int32_t (*dit_attn_varlen_workspace)(const hg_dit_attn_varlen_args_t* args, size_t* out_bytes);
    int32_t (*dit_attn_varlen)(const hg_dit_attn_varlen_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* OP-C7: Ulysses Sequence-Parallel Pack, All-to-All & Head Merge */
    int32_t (*ulysses_pack_qkv_workspace)(const hg_ulysses_pack_qkv_args_t* args, size_t* out_bytes);
    int32_t (*ulysses_pack_qkv)(const hg_ulysses_pack_qkv_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
    int32_t (*ulysses_a2a_workspace)(const hg_ulysses_a2a_args_t* args, size_t* out_bytes);
    int32_t (*ulysses_a2a)(const hg_ulysses_a2a_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
    int32_t (*ulysses_merge_heads_workspace)(const hg_ulysses_merge_heads_args_t* args, size_t* out_bytes);
    int32_t (*ulysses_merge_heads)(const hg_ulysses_merge_heads_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* OP-C8: Dense Fused SwiGLU + Optional MXFP8 Quantization */
    int32_t (*swiglu_quant_workspace)(const hg_swiglu_quant_args_t* args, size_t* out_bytes);
    int32_t (*swiglu_quant)(const hg_swiglu_quant_args_t* args, void* workspace, size_t workspace_bytes, void* stream);

    /* OP-C9: Video VAE Temporal-Isolated GroupNorm + SiLU */
    int32_t (*temporal_groupnorm_silu_workspace)(const hg_temporal_groupnorm_silu_args_t* args, size_t* out_bytes);
    int32_t (*temporal_groupnorm_silu)(const hg_temporal_groupnorm_silu_args_t* args, void* workspace, size_t workspace_bytes, void* stream);
} hg_vtable_t;

/* Single mandatory exported entrypoint for any HardwareGround backend DSO. */
const hg_vtable_t* hg_get_vtable(uint32_t abi_version);

#ifdef __cplusplus
}
#endif

#endif /* HG_DSV41F_V1_ABI_H */
