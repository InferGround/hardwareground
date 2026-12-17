//! End-to-end single-layer `dsv41f` forward + 4-step autoregressive decode
//! anti-drift verifier chaining all 10 Phase 1 operators (`OP-A1..A5`, `OP-B1..B5`)
//! through the C99 ABI (`hg_abi.h`) and comparing target vs `cpu-ref`.

use anyhow::{bail, Context, Result};
use hg_abi_sys::*;
use serde::Serialize;
use std::ffi::CString;
use std::path::Path;
use std::ptr;

use crate::math::{
    bf16_bytes_to_f32, bytes_to_i32_vec, compare_f32_slices, f32_bytes_to_f32, f32_slice_to_bytes,
    f32_to_fp8_e4m3, i32_slice_to_bytes, Rng,
};

fn quantize_fp8_block32(src: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let rb = (rows + 31) / 32;
    let cb = cols / 32;
    let mut data = vec![0u8; rows * cols];
    let mut sf = vec![127u8; rb * cb];
    for bi in 0..rb {
        for bj in 0..cb {
            let mut amax = 0.0f32;
            for r in (bi * 32)..((bi * 32 + 32).min(rows)) {
                for c in (bj * 32)..(bj * 32 + 32) {
                    amax = amax.max(src[r * cols + c].abs());
                }
            }
            let raw = (amax.max(1e-4)) / 448.0;
            let bits = raw.to_bits();
            let e = ((((bits.wrapping_sub(1)) >> 23) + 1) as i32) - 127;
            let u8_sf = (e + 127).clamp(0, 254) as u8;
            let qscale = f32::from_bits(((127 - e).clamp(0, 254) as u32) << 23);
            sf[bi * cb + bj] = u8_sf;
            for r in (bi * 32)..((bi * 32 + 32).min(rows)) {
                for c in (bj * 32)..(bj * 32 + 32) {
                    data[r * cols + c] = f32_to_fp8_e4m3(src[r * cols + c] * qscale);
                }
            }
        }
    }
    (data, sf)
}
use crate::ops_data::{maybe_repack_weight, vec_to_bf16_bytes};
use crate::{collect_provenance, ReportProvenance};

#[derive(Debug, Clone, Serialize)]
pub struct AntiDriftStage {
    pub stage: String,
    pub status: String,
    pub cosine: f64,
    pub rel_l2: f64,
    pub exact_match: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AntiDriftReport {
    pub provenance: ReportProvenance,
    pub target_backend: String,
    pub ref_backend: String,
    pub broker_job_id: Option<String>,
    pub overall_pass: bool,
    pub stages: Vec<AntiDriftStage>,
}

struct PipelineOutputs {
    attn_trunk_f32: Vec<f32>,
    router_idx: Vec<i32>,
    indexer_idx: Vec<i32>,
    moe_trunk_f32: Vec<f32>,
    decode_logits_f32: Vec<Vec<f32>>,
    decode_top1: Vec<i32>,
    decode_sampled: Vec<i32>,
}

struct LayerWeights {
    /* Shared dimensions */
    h: i64,
    hq: i64,
    hd: i64,
    rd: i64,
    inh: i64,
    ihd: i64,
    skv_init: i64,
    topk_mla: i64,
    ne: i64,
    inter: i64,
    topk_moe: i32,
    vocab: i64,
    sq: i64,
    decode_steps: usize,

    /* Inputs & weights */
    trunk_init_bf16: Vec<u8>,
    input_mixes_1: Vec<f32>,
    input_mixes_2: Vec<f32>,
    input_mixes_dec: Vec<Vec<f32>>,
    mhc_scale: Vec<f32>,
    mhc_base: Vec<f32>,
    rms_w_1_bf16: Vec<u8>,
    rms_w_2_bf16: Vec<u8>,
    kv_w_bf16: Vec<u8>,
    kv_proj_fp8: Vec<u8>,
    kv_proj_sf: Vec<u8>,
    q_prefill_bf16: Vec<u8>,
    kv_history_bf16: Vec<u8>,
    idx_q_bf16: Vec<u8>,
    idx_k_bf16: Vec<u8>,
    idx_w_bf16: Vec<u8>,
    oproj_w_bf16: Vec<u8>,
    router_w_bf16: Vec<u8>,
    router_bias: Vec<f32>,
    moe_w1_bf16: Vec<u8>,
    moe_w2_bf16: Vec<u8>,
    lmhead_w_bf16: Vec<u8>,
    cos_sin_cache: Vec<f32>,
    q_decode_bf16: Vec<Vec<u8>>,
    uniform_draws: Vec<f32>,
}

impl LayerWeights {
    fn generate(seed: u64) -> Self {
        let h = 5120i64;
        let hq = 64i64;
        let hd = 512i64;
        let rd = 64i64;
        let inh = 32i64;
        let ihd = 128i64;
        let skv_init = 128i64;
        let topk_mla = 128i64;
        let ne = 8i64;
        let inter = 256i64;
        let topk_moe = 2i32;
        let vocab = 1024i64;
        let sq = 4i64;
        let decode_steps = 4usize;

        let mut rng = Rng::new(seed);
        let gen_bf16 = |r: &mut Rng, n: usize, lo: f32, hi: f32| -> Vec<u8> {
            let v: Vec<f32> = (0..n).map(|_| r.next_f32(lo, hi)).collect();
            vec_to_bf16_bytes(&v)
        };

        let trunk_init_bf16 = gen_bf16(&mut rng, (sq * 4 * h) as usize, -0.4, 0.4);
        let input_mixes_1: Vec<f32> = (0..(sq * 24) as usize).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let input_mixes_2: Vec<f32> = (0..(sq * 24) as usize).map(|_| rng.next_f32(-0.2, 0.2)).collect();
        let input_mixes_dec: Vec<Vec<f32>> = (0..decode_steps)
            .map(|_| (0..24).map(|_| rng.next_f32(-0.2, 0.2)).collect())
            .collect();
        let mhc_scale = vec![0.1f32, 0.1f32, 0.1f32];
        let mhc_base: Vec<f32> = (0..24).map(|_| rng.next_f32(-0.1, 0.1)).collect();

        let rms_w_1_bf16 = gen_bf16(&mut rng, h as usize, 0.7, 1.3);
        let rms_w_2_bf16 = gen_bf16(&mut rng, h as usize, 0.7, 1.3);
        let kv_w_bf16 = gen_bf16(&mut rng, hd as usize, 0.7, 1.3);

        let kv_proj_f32: Vec<f32> = (0..(hd * h) as usize).map(|_| rng.next_f32(-0.08, 0.08)).collect();
        let (kv_proj_fp8, kv_proj_sf) = quantize_fp8_block32(&kv_proj_f32, hd as usize, h as usize);

        let q_prefill_bf16 = gen_bf16(&mut rng, (sq * hq * hd) as usize, -0.3, 0.3);
        let kv_history_bf16 = gen_bf16(&mut rng, (skv_init * hd) as usize, -0.3, 0.3);
        let idx_q_bf16 = gen_bf16(&mut rng, (sq * inh * ihd) as usize, -0.4, 0.4);
        let idx_k_bf16 = gen_bf16(&mut rng, (skv_init * ihd) as usize, -0.4, 0.4);
        let idx_w_bf16 = gen_bf16(&mut rng, (sq * inh) as usize, 0.2, 0.9);

        let oproj_w_bf16 = gen_bf16(&mut rng, (h * hd) as usize, -0.15, 0.15);
        let router_w_bf16 = gen_bf16(&mut rng, (ne * h) as usize, -0.06, 0.06);
        let router_bias: Vec<f32> = (0..ne as usize).map(|i| (i as f32) * 0.03 - 0.1).collect();

        let moe_w1_bf16 = gen_bf16(&mut rng, (ne * 2 * inter * h) as usize, -0.04, 0.04);
        let moe_w2_bf16 = gen_bf16(&mut rng, (ne * h * inter) as usize, -0.04, 0.04);
        /* Give LM-head weights a realistic Zipf-like norm envelope so top-k logits
         * have realistic trained-model margins rather than 1024 tied i.i.d. Gaussians. */
        let mut lmhead_f32 = vec![0.0f32; (vocab * h) as usize];
        for v in 0..(vocab as usize) {
            let env = 0.30 * (1.0 + 0.85 * (-(v as f32) / 24.0).exp());
            for c in 0..(h as usize) {
                lmhead_f32[v * (h as usize) + c] = rng.next_f32(-env, env);
            }
        }
        let lmhead_w_bf16 = vec_to_bf16_bytes(&lmhead_f32);

        let max_pos = (skv_init as usize) + decode_steps + 16;
        let mut cos_sin_cache = vec![0.0f32; max_pos * (rd as usize)];
        for p in 0..max_pos {
            for j in 0..(rd as usize / 2) {
                let ang = (p as f32) * (1.0f32 / (10000.0f32.powf((2 * j) as f32 / (rd as f32))));
                cos_sin_cache[p * (rd as usize) + j] = ang.cos();
                cos_sin_cache[p * (rd as usize) + (rd as usize / 2) + j] = ang.sin();
            }
        }

        let q_decode_bf16: Vec<Vec<u8>> = (0..decode_steps)
            .map(|_| gen_bf16(&mut rng, (hq * hd) as usize, -0.3, 0.3))
            .collect();
        let uniform_draws = vec![0.17f32, 0.43f32, 0.61f32, 0.29f32];

        Self {
            h,
            hq,
            hd,
            rd,
            inh,
            ihd,
            skv_init,
            topk_mla,
            ne,
            inter,
            topk_moe,
            vocab,
            sq,
            decode_steps,
            trunk_init_bf16,
            input_mixes_1,
            input_mixes_2,
            input_mixes_dec,
            mhc_scale,
            mhc_base,
            rms_w_1_bf16,
            rms_w_2_bf16,
            kv_w_bf16,
            kv_proj_fp8,
            kv_proj_sf,
            q_prefill_bf16,
            kv_history_bf16,
            idx_q_bf16,
            idx_k_bf16,
            idx_w_bf16,
            oproj_w_bf16,
            router_w_bf16,
            router_bias,
            moe_w1_bf16,
            moe_w2_bf16,
            lmhead_w_bf16,
            cos_sin_cache,
            q_decode_bf16,
            uniform_draws,
        }
    }
}

fn run_chained_layer(backend: &LoadedBackend, w: &LayerWeights, eps: f32, hc_eps: f32) -> Result<PipelineOutputs> {
    let vt = backend.vt();
    let stream = backend.stream_create()?;
    let sq = w.sq;
    let h = w.h;
    let hq = w.hq;
    let hd = w.hd;
    let rd = w.rd;
    let max_pos = (w.cos_sin_cache.len() / (rd as usize)) as i64;

    /* Common tables */
    let sc_buf = backend.malloc(w.mhc_scale.len() * 4)?;
    let bs_buf = backend.malloc(w.mhc_base.len() * 4)?;
    let cs_buf = backend.malloc(w.cos_sin_cache.len() * 4)?;
    backend.memcpy_h2d_sync(&sc_buf, &f32_slice_to_bytes(&w.mhc_scale), &stream)?;
    backend.memcpy_h2d_sync(&bs_buf, &f32_slice_to_bytes(&w.mhc_base), &stream)?;
    backend.memcpy_h2d_sync(&cs_buf, &f32_slice_to_bytes(&w.cos_sin_cache), &stream)?;
    let tsc = HgTensor::row_major_1d(sc_buf.ptr, 3, HG_F32);
    let tbs = HgTensor::row_major_1d(bs_buf.ptr, 24, HG_F32);
    let tcs = HgTensor::row_major_2d(cs_buf.ptr, max_pos, rd, HG_F32);

    /* ---------------------------------------------------------------------- *
     * Stage 1: OP-B4 mhc_pre_mix (Attention sublayer)
     * ---------------------------------------------------------------------- */
    let trunk_buf = backend.malloc(w.trunk_init_bf16.len())?;
    let im1_buf = backend.malloc(w.input_mixes_1.len() * 4)?;
    let pre1_buf = backend.malloc((sq * 4 * 4) as usize)?;
    let post1_buf = backend.malloc((sq * 4 * 4) as usize)?;
    let comb1_buf = backend.malloc((sq * 16 * 4) as usize)?;
    let mixed1_buf = backend.malloc((sq * h * 2) as usize)?;
    backend.memcpy_h2d_sync(&trunk_buf, &w.trunk_init_bf16, &stream)?;
    backend.memcpy_h2d_sync(&im1_buf, &f32_slice_to_bytes(&w.input_mixes_1), &stream)?;

    let t_trunk = HgTensor::row_major_3d(trunk_buf.ptr, sq, 4, h, HG_BF16);
    let t_im1 = HgTensor::row_major_2d(im1_buf.ptr, sq, 24, HG_F32);
    let mut t_pre1 = HgTensor::row_major_2d(pre1_buf.ptr, sq, 4, HG_F32);
    let mut t_post1 = HgTensor::row_major_2d(post1_buf.ptr, sq, 4, HG_F32);
    let mut t_comb1 = HgTensor::row_major_3d(comb1_buf.ptr, sq, 4, 4, HG_F32);
    let mut t_mixed1 = HgTensor::row_major_2d(mixed1_buf.ptr, sq, h, HG_BF16);

    let mhc_pre1 = HgMhcPreArgs {
        x_trunk: &t_trunk,
        input_mixes: &t_im1,
        mhc_scale: &tsc,
        mhc_base: &tbs,
        pre_mix: &mut t_pre1,
        post_mix: &mut t_post1,
        comb_sinkhorn: &mut t_comb1,
        out_mixed: &mut t_mixed1,
        sinkhorn_eps: hc_eps,
        sinkhorn_iters: 20,
    };
    let mut ws_b = 0usize;
    backend.check(unsafe { vt.mhc_pre_mix_workspace.context("mhc_pre_mix_workspace")?(&mhc_pre1, &mut ws_b) }, "mhc_pre_mix_workspace")?;
    let ws = backend.malloc(ws_b)?;
    backend.check(unsafe { vt.mhc_pre_mix.context("mhc_pre_mix")?(&mhc_pre1, ws.ptr, ws.bytes, stream.ptr) }, "mhc_pre_mix")?;

    /* ---------------------------------------------------------------------- *
     * Stage 2: OP-B1 rmsnorm_quant (BF16 -> FP8 E4M3 + UE8M0 group-32)
     * ---------------------------------------------------------------------- */
    let rms1_w_buf = backend.malloc(w.rms_w_1_bf16.len())?;
    backend.memcpy_h2d_sync(&rms1_w_buf, &w.rms_w_1_bf16, &stream)?;
    let x1_fp8_buf = backend.malloc((sq * h) as usize)?;
    let x1_sf_buf = backend.malloc((sq * (h / 32)) as usize)?;
    let t_rms1_w = HgTensor::row_major_1d(rms1_w_buf.ptr, h, HG_BF16);
    let mut t_x1_fp8 = HgTensor::row_major_2d(x1_fp8_buf.ptr, sq, h, HG_FP8_E4M3);
    t_x1_fp8.scale_data = x1_sf_buf.ptr;
    t_x1_fp8.scale_ndim = 2;
    t_x1_fp8.scale_dtype = HG_UE8M0;
    t_x1_fp8.scale_shape[0] = sq;
    t_x1_fp8.scale_shape[1] = h / 32;
    t_x1_fp8.scale_stride[0] = h / 32;
    t_x1_fp8.scale_stride[1] = 1;

    let rms1_args = HgRmsnormQuantArgs {
        x: &t_mixed1,
        w: &t_rms1_w,
        residual: ptr::null(),
        y: &mut t_x1_fp8,
        residual_out: ptr::null_mut(),
        y_origin: ptr::null_mut(),
        eps,
        out_scale: 1.0,
        group_size: 32,
        round_sf_ue8m0: 1,
    };
    backend.check(unsafe { vt.rmsnorm_quant.context("rmsnorm_quant")?(&rms1_args, ptr::null_mut(), 0, stream.ptr) }, "rmsnorm_quant")?;

    /* ---------------------------------------------------------------------- *
     * Stage 3: OP-A1 gemm_nt (FP8 KV projection) + OP-B2 kv_norm_rope_write
     * ---------------------------------------------------------------------- */
    let kvp_buf = backend.malloc(w.kv_proj_fp8.len())?;
    let kvp_sf_buf = backend.malloc(w.kv_proj_sf.len())?;
    backend.memcpy_h2d_sync(&kvp_buf, &w.kv_proj_fp8, &stream)?;
    backend.memcpy_h2d_sync(&kvp_sf_buf, &w.kv_proj_sf, &stream)?;
    let mut t_kvp = HgTensor::row_major_2d(kvp_buf.ptr, hd, h, HG_FP8_E4M3);
    t_kvp.scale_data = kvp_sf_buf.ptr;
    t_kvp.scale_ndim = 2;
    t_kvp.scale_dtype = HG_UE8M0;
    t_kvp.scale_shape[0] = (hd + 31) / 32;
    t_kvp.scale_shape[1] = h / 32;
    t_kvp.scale_stride[0] = h / 32;
    t_kvp.scale_stride[1] = 1;
    let repacked_kvp = maybe_repack_weight(backend, &t_kvp, HG_OP_GEMM_NT, &stream)?;
    let kvp_arg = repacked_kvp.as_ref().map_or(&t_kvp, |r| &r.tensor);

    let kv_raw_buf = backend.malloc((sq * hd * 2) as usize)?;
    let mut t_kv_raw = HgTensor::row_major_2d(kv_raw_buf.ptr, sq, hd, HG_BF16);
    let mut gws_b = 0usize;
    backend.check(unsafe { vt.gemm_nt_workspace.context("gemm_nt_workspace")?(&t_x1_fp8, kvp_arg, &t_kv_raw, &mut gws_b) }, "gemm_nt_workspace")?;
    let gws = backend.malloc(gws_b)?;
    backend.check(unsafe { vt.gemm_nt.context("gemm_nt")?(&t_x1_fp8, kvp_arg, &mut t_kv_raw, gws.ptr, gws.bytes, stream.ptr) }, "gemm_nt(kv_proj)")?;

    /* OP-B2 kv_norm_rope_write */
    let kv_w_buf = backend.malloc(w.kv_w_bf16.len())?;
    backend.memcpy_h2d_sync(&kv_w_buf, &w.kv_w_bf16, &stream)?;
    let pos_sq: Vec<i32> = (0..sq as i32).collect();
    let pos_sq_buf = backend.malloc(pos_sq.len() * 4)?;
    backend.memcpy_h2d_sync(&pos_sq_buf, &i32_slice_to_bytes(&pos_sq), &stream)?;
    let kv_norm_buf = backend.malloc((sq * hd * 2) as usize)?;
    let paged_cache_buf = backend.malloc((4 * 64 * 528) as usize)?;
    backend.zero_device_buf(&paged_cache_buf, &stream)?;

    let t_kv_raw_3d = HgTensor::row_major_3d(kv_raw_buf.ptr, sq, 1, hd, HG_BF16);
    let t_kv_w = HgTensor::row_major_1d(kv_w_buf.ptr, hd, HG_BF16);
    let t_pos_sq = HgTensor::row_major_1d(pos_sq_buf.ptr, sq, HG_I32);
    let mut t_kv_norm = HgTensor::row_major_3d(kv_norm_buf.ptr, sq, 1, hd, HG_BF16);
    let mut t_paged = HgTensor::row_major_3d(paged_cache_buf.ptr, 4, 64, 528, HG_U8);
    let kv_args = HgKvNormRopeArgs {
        kv: &t_kv_raw_3d,
        weight: &t_kv_w,
        positions: &t_pos_sq,
        cos_sin_cache: &tcs,
        out: &mut t_kv_norm,
        kv_cache: &mut t_paged,
        slot_mapping: &t_pos_sq,
        norm_eps: eps,
        rope_dim: rd as i32,
        rope_offset: (hd - rd) as i32,
        cast_back: 1,
        group_size: 32,
        reserved: 0,
    };
    backend.check(unsafe { vt.kv_norm_rope_write.context("kv_norm_rope_write")?(&kv_args, ptr::null_mut(), 0, stream.ptr) }, "kv_norm_rope_write")?;

    /* Copy newly computed KV into history buffer (slot 0..sq) */
    let mut kv_hist_full = w.kv_history_bf16.clone();
    let mut kv_norm_host = vec![0u8; (sq * hd * 2) as usize];
    backend.memcpy_d2h_sync(&mut kv_norm_host, &kv_norm_buf, &stream)?;
    kv_hist_full[..kv_norm_host.len()].copy_from_slice(&kv_norm_host);
    /* Reserve space for decode_steps appended KV slots */
    kv_hist_full.resize(((w.skv_init as usize) + w.decode_steps) * (hd as usize) * 2, 0u8);

    /* ---------------------------------------------------------------------- *
     * Stage 4: OP-A4 indexer_topk (selecting top-128 KV tokens)
     * ---------------------------------------------------------------------- */
    let iq_buf = backend.malloc(w.idx_q_bf16.len())?;
    let ik_buf = backend.malloc(w.idx_k_bf16.len())?;
    let iw_buf = backend.malloc(w.idx_w_bf16.len())?;
    let st_buf = backend.malloc((sq * 4) as usize)?;
    let en_buf = backend.malloc((sq * 4) as usize)?;
    let sc_idx_buf = backend.malloc((sq * w.skv_init * 2) as usize)?;
    let topk_idx_buf = backend.malloc((sq * w.topk_mla * 4) as usize)?;
    backend.memcpy_h2d_sync(&iq_buf, &w.idx_q_bf16, &stream)?;
    backend.memcpy_h2d_sync(&ik_buf, &w.idx_k_bf16, &stream)?;
    backend.memcpy_h2d_sync(&iw_buf, &w.idx_w_bf16, &stream)?;
    backend.memcpy_h2d_sync(&st_buf, &i32_slice_to_bytes(&vec![0i32; sq as usize]), &stream)?;
    backend.memcpy_h2d_sync(&en_buf, &i32_slice_to_bytes(&vec![w.skv_init as i32; sq as usize]), &stream)?;

    let t_iq = HgTensor::row_major_3d(iq_buf.ptr, sq, w.inh, w.ihd, HG_BF16);
    let t_ik = HgTensor::row_major_2d(ik_buf.ptr, w.skv_init, w.ihd, HG_BF16);
    let t_iw = HgTensor::row_major_2d(iw_buf.ptr, sq, w.inh, HG_BF16);
    let t_st = HgTensor::row_major_1d(st_buf.ptr, sq, HG_I32);
    let t_en = HgTensor::row_major_1d(en_buf.ptr, sq, HG_I32);
    let mut t_sc = HgTensor::row_major_2d(sc_idx_buf.ptr, sq, w.skv_init, HG_BF16);
    let mut t_topk = HgTensor::row_major_2d(topk_idx_buf.ptr, sq, w.topk_mla, HG_I32);

    let idx_args = HgIndexerArgs {
        q: &t_iq,
        k: &t_ik,
        weights: &t_iw,
        cu_seq_len_k_start: &t_st,
        cu_seq_len_k_end: &t_en,
        scores: &mut t_sc,
        topk_indices: &mut t_topk,
        top_k: w.topk_mla as i32,
        reserved: 0,
        softmax_scale: (w.ihd as f32).powf(-0.5),
        head_scale: 1.0 / (w.inh as f32),
    };
    let mut iws_b = 0usize;
    backend.check(unsafe { vt.indexer_topk_workspace.context("indexer_topk_workspace")?(&idx_args, &mut iws_b) }, "indexer_topk_workspace")?;
    let iws = backend.malloc(iws_b)?;
    backend.check(unsafe { vt.indexer_topk.context("indexer_topk")?(&idx_args, iws.ptr, iws.bytes, stream.ptr) }, "indexer_topk")?;
    let mut idx_host_bytes = vec![0u8; (sq * w.topk_mla * 4) as usize];
    backend.memcpy_d2h_sync(&mut idx_host_bytes, &topk_idx_buf, &stream)?;
    let indexer_idx = bytes_to_i32_vec(&idx_host_bytes);

    /* ---------------------------------------------------------------------- *
     * Stage 5: OP-A3 mla_prefill -> OP-A1 O-proj -> OP-B4 mhc_post_mix
     * ---------------------------------------------------------------------- */
    let q_pre_buf = backend.malloc(w.q_prefill_bf16.len())?;
    let kv_hist_buf = backend.malloc(kv_hist_full.len())?;
    let mla_out_buf = backend.malloc(w.q_prefill_bf16.len())?;
    let mla_lse_buf = backend.malloc((sq * hq * 4) as usize)?;
    backend.memcpy_h2d_sync(&q_pre_buf, &w.q_prefill_bf16, &stream)?;
    backend.memcpy_h2d_sync(&kv_hist_buf, &kv_hist_full, &stream)?;

    let t_q_pre = HgTensor::row_major_3d(q_pre_buf.ptr, sq, hq, hd, HG_BF16);
    let t_kv_hist = HgTensor::row_major_3d(kv_hist_buf.ptr, w.skv_init, 1, hd, HG_BF16);
    let t_mla_idx = HgTensor::row_major_3d(topk_idx_buf.ptr, sq, 1, w.topk_mla, HG_I32);
    let mut t_mla_out = HgTensor::row_major_3d(mla_out_buf.ptr, sq, hq, hd, HG_BF16);
    let mut t_mla_lse = HgTensor::row_major_2d(mla_lse_buf.ptr, sq, hq, HG_F32);

    let mla_args = HgMlaArgs {
        q: &t_q_pre,
        kv: &t_kv_hist,
        indices: &t_mla_idx,
        topk_length: ptr::null(),
        page_table: ptr::null(),
        seq_lens: ptr::null(),
        cu_seqlens_q: ptr::null(),
        token_positions: &t_pos_sq,
        cos_sin_cache: &tcs,
        attn_sink: ptr::null(),
        out: &mut t_mla_out,
        softmax_lse: &mut t_mla_lse,
        sm_scale: (hd as f32).powf(-0.5),
        rms_norm_eps: eps,
        enable_q_norm: 1,
        sliding_window: 128,
        rope_dim: rd as i32,
        is_causal: 1,
        is_decode: 0,
        reserved: 0,
    };
    let mut mws_b = 0usize;
    backend.check(unsafe { vt.mla_prefill_workspace.context("mla_prefill_workspace")?(&mla_args, &mut mws_b) }, "mla_prefill_workspace")?;
    let mws = backend.malloc(mws_b)?;
    backend.check(unsafe { vt.mla_prefill.context("mla_prefill")?(&mla_args, mws.ptr, mws.bytes, stream.ptr) }, "mla_prefill")?;

    /* Take head-0 slice [sq, 512] -> O-proj [sq, 5120] via OP-A1 BF16 GEMM */
    let mut mla_head0_bytes = vec![0u8; (sq * hd * 2) as usize];
    let mut mla_full_bytes = vec![0u8; w.q_prefill_bf16.len()];
    backend.memcpy_d2h_sync(&mut mla_full_bytes, &mla_out_buf, &stream)?;
    for t in 0..(sq as usize) {
        let src_off = t * ((hq * hd * 2) as usize);
        let dst_off = t * ((hd * 2) as usize);
        mla_head0_bytes[dst_off..dst_off + (hd as usize) * 2]
            .copy_from_slice(&mla_full_bytes[src_off..src_off + (hd as usize) * 2]);
    }
    let head0_buf = backend.malloc(mla_head0_bytes.len())?;
    let oproj_w_buf = backend.malloc(w.oproj_w_bf16.len())?;
    let attn_layer_buf = backend.malloc((sq * h * 2) as usize)?;
    backend.memcpy_h2d_sync(&head0_buf, &mla_head0_bytes, &stream)?;
    backend.memcpy_h2d_sync(&oproj_w_buf, &w.oproj_w_bf16, &stream)?;

    let t_head0 = HgTensor::row_major_2d(head0_buf.ptr, sq, hd, HG_BF16);
    let t_oproj_w = HgTensor::row_major_2d(oproj_w_buf.ptr, h, hd, HG_BF16);
    let mut t_attn_layer = HgTensor::row_major_2d(attn_layer_buf.ptr, sq, h, HG_BF16);
    backend.check(unsafe { vt.gemm_nt.context("gemm_nt")?(&t_head0, &t_oproj_w, &mut t_attn_layer, ptr::null_mut(), 0, stream.ptr) }, "gemm_nt(o_proj)")?;

    let trunk2_buf = backend.malloc(w.trunk_init_bf16.len())?;
    let mut t_trunk2 = HgTensor::row_major_3d(trunk2_buf.ptr, sq, 4, h, HG_BF16);
    let mhc_post1 = HgMhcPostArgs {
        comb_sinkhorn: &t_comb1,
        residual: &t_trunk,
        post_mix: &t_post1,
        layer_out: &t_attn_layer,
        out_trunk: &mut t_trunk2,
    };
    backend.check(unsafe { vt.mhc_post_mix.context("mhc_post_mix")?(&mhc_post1, ptr::null_mut(), 0, stream.ptr) }, "mhc_post_mix(attn)")?;
    let mut attn_trunk_bytes = vec![0u8; w.trunk_init_bf16.len()];
    backend.memcpy_d2h_sync(&mut attn_trunk_bytes, &trunk2_buf, &stream)?;
    let attn_trunk_f32 = bf16_bytes_to_f32(&attn_trunk_bytes);

    /* ---------------------------------------------------------------------- *
     * Stage 6: MoE Sublayer — OP-B4 pre -> OP-B1 norm -> OP-B3 router ->
     *          OP-A5 ep_dispatch -> OP-A2 moe_grouped_gemm -> OP-A5 ep_combine ->
     *          OP-B4 post
     * ---------------------------------------------------------------------- */
    let im2_buf = backend.malloc(w.input_mixes_2.len() * 4)?;
    let pre2_buf = backend.malloc((sq * 4 * 4) as usize)?;
    let post2_buf = backend.malloc((sq * 4 * 4) as usize)?;
    let comb2_buf = backend.malloc((sq * 16 * 4) as usize)?;
    let mixed2_buf = backend.malloc((sq * h * 2) as usize)?;
    backend.memcpy_h2d_sync(&im2_buf, &f32_slice_to_bytes(&w.input_mixes_2), &stream)?;

    let t_im2 = HgTensor::row_major_2d(im2_buf.ptr, sq, 24, HG_F32);
    let mut t_pre2 = HgTensor::row_major_2d(pre2_buf.ptr, sq, 4, HG_F32);
    let mut t_post2 = HgTensor::row_major_2d(post2_buf.ptr, sq, 4, HG_F32);
    let mut t_comb2 = HgTensor::row_major_3d(comb2_buf.ptr, sq, 4, 4, HG_F32);
    let mut t_mixed2 = HgTensor::row_major_2d(mixed2_buf.ptr, sq, h, HG_BF16);
    let mhc_pre2 = HgMhcPreArgs {
        x_trunk: &t_trunk2,
        input_mixes: &t_im2,
        mhc_scale: &tsc,
        mhc_base: &tbs,
        pre_mix: &mut t_pre2,
        post_mix: &mut t_post2,
        comb_sinkhorn: &mut t_comb2,
        out_mixed: &mut t_mixed2,
        sinkhorn_eps: hc_eps,
        sinkhorn_iters: 20,
    };
    backend.check(unsafe { vt.mhc_pre_mix.context("mhc_pre_mix")?(&mhc_pre2, ptr::null_mut(), 0, stream.ptr) }, "mhc_pre_mix(moe)")?;

    let rms2_w_buf = backend.malloc(w.rms_w_2_bf16.len())?;
    let x2_norm_buf = backend.malloc((sq * h * 2) as usize)?;
    backend.memcpy_h2d_sync(&rms2_w_buf, &w.rms_w_2_bf16, &stream)?;
    let t_rms2_w = HgTensor::row_major_1d(rms2_w_buf.ptr, h, HG_BF16);
    let mut t_x2_norm = HgTensor::row_major_2d(x2_norm_buf.ptr, sq, h, HG_BF16);
    let rms2_args = HgRmsnormQuantArgs {
        x: &t_mixed2,
        w: &t_rms2_w,
        residual: ptr::null(),
        y: &mut t_x2_norm,
        residual_out: ptr::null_mut(),
        y_origin: ptr::null_mut(),
        eps,
        out_scale: 1.0,
        group_size: 0,
        round_sf_ue8m0: 0,
    };
    backend.check(unsafe { vt.rmsnorm_quant.context("rmsnorm_quant")?(&rms2_args, ptr::null_mut(), 0, stream.ptr) }, "rmsnorm_quant(moe)")?;

    /* OP-B3 moe_router_gate */
    let rw_buf = backend.malloc(w.router_w_bf16.len())?;
    let rb_buf = backend.malloc(w.router_bias.len() * 4)?;
    let ridx_buf = backend.malloc((sq * (w.topk_moe as i64) * 4) as usize)?;
    let rwt_buf = backend.malloc((sq * (w.topk_moe as i64) * 4) as usize)?;
    backend.memcpy_h2d_sync(&rw_buf, &w.router_w_bf16, &stream)?;
    backend.memcpy_h2d_sync(&rb_buf, &f32_slice_to_bytes(&w.router_bias), &stream)?;
    let t_rw = HgTensor::row_major_2d(rw_buf.ptr, w.ne, h, HG_BF16);
    let t_rb = HgTensor::row_major_1d(rb_buf.ptr, w.ne, HG_F32);
    let mut t_ridx = HgTensor::row_major_2d(ridx_buf.ptr, sq, w.topk_moe as i64, HG_I32);
    let mut t_rwt = HgTensor::row_major_2d(rwt_buf.ptr, sq, w.topk_moe as i64, HG_F32);
    let router_args = HgMoeGateArgs {
        x: &t_x2_norm,
        weight: &t_rw,
        bias: &t_rb,
        mask: ptr::null(),
        topk_idx: &mut t_ridx,
        topk_weights: &mut t_rwt,
        expert_counts: ptr::null_mut(),
        permute_indices: ptr::null_mut(),
        num_topk: w.topk_moe,
        routed_scaling_factor: 2.5,
    };
    let mut rws_b = 0usize;
    backend.check(unsafe { vt.moe_router_gate_workspace.context("moe_router_gate_workspace")?(&router_args, &mut rws_b) }, "moe_router_gate_workspace")?;
    let rws = backend.malloc(rws_b)?;
    backend.check(unsafe { vt.moe_router_gate.context("moe_router_gate")?(&router_args, rws.ptr, rws.bytes, stream.ptr) }, "moe_router_gate")?;
    let mut ridx_bytes = vec![0u8; (sq * (w.topk_moe as i64) * 4) as usize];
    backend.memcpy_d2h_sync(&mut ridx_bytes, &ridx_buf, &stream)?;
    let router_idx = bytes_to_i32_vec(&ridx_bytes);

    /* OP-A5 ep_dispatch -> OP-A2 moe_grouped_gemm -> OP-A5 ep_combine */
    let ep_dir = std::env::temp_dir().join(format!("hg_antidrift_ep_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ep_dir);
    std::fs::create_dir_all(&ep_dir)?;
    let c_dir = CString::new(ep_dir.to_string_lossy().as_ref())?;
    let c_tag = CString::new("ad_single")?;
    let ep_cfg = HgEpConfig {
        rendezvous_dir: c_dir.as_ptr(),
        session_tag: c_tag.as_ptr(),
        num_ranks: 1,
        rank: 0,
        device_id: backend.device_id,
        num_experts: w.ne as i32,
        num_topk: w.topk_moe,
        hidden: h as i32,
        max_tokens_per_rank: sq as i32,
        expert_alignment: 128,
        timeout_ms: 15000,
        reserved: 0,
    };
    let mut ep_handle: HgEpHandle = ptr::null_mut();
    backend.check(unsafe { vt.ep_create.context("ep_create")?(&ep_cfg, &mut ep_handle) }, "ep_create")?;

    let ep_res = (|| -> Result<Vec<f32>> {
        let max_recv_rows = (sq as usize) * (w.topk_moe as usize) + (w.ne as usize) * 128;
        let recv_x_buf = backend.malloc(max_recv_rows * (h as usize) * 2)?;
        let recv_idx_buf = backend.malloc(max_recv_rows * (w.topk_moe as usize) * 4)?;
        let ecnt_buf = backend.malloc((w.ne as usize) * 4)?;
        let eoff_buf = backend.malloc(((w.ne + 1) as usize) * 4)?;
        let expert_out_buf = backend.malloc(max_recv_rows * (h as usize) * 2)?;
        let comb_out_buf = backend.malloc((sq * h * 2) as usize)?;
        backend.zero_device_buf(&expert_out_buf, &stream)?;

        let mut t_recv_x = HgTensor::row_major_2d(recv_x_buf.ptr, max_recv_rows as i64, h, HG_BF16);
        let mut t_recv_idx = HgTensor::row_major_2d(recv_idx_buf.ptr, max_recv_rows as i64, w.topk_moe as i64, HG_I32);
        let mut t_ecnt = HgTensor::row_major_1d(ecnt_buf.ptr, w.ne, HG_I32);
        let mut t_eoff = HgTensor::row_major_1d(eoff_buf.ptr, w.ne + 1, HG_I32);
        let mut t_exp_out = HgTensor::row_major_2d(expert_out_buf.ptr, max_recv_rows as i64, h, HG_BF16);
        let mut t_comb_out = HgTensor::row_major_2d(comb_out_buf.ptr, sq, h, HG_BF16);

        backend.check(
            unsafe {
                vt.ep_dispatch.context("ep_dispatch")?(
                    ep_handle,
                    &t_x2_norm,
                    &t_ridx,
                    &mut t_recv_x,
                    &mut t_recv_idx,
                    &mut t_ecnt,
                    &mut t_eoff,
                    ptr::null_mut(),
                    0,
                    stream.ptr,
                )
            },
            "ep_dispatch",
        )?;

        /* Run OP-A2 MoE Grouped GEMM on dispatched rows */
        let w1_buf = backend.malloc(w.moe_w1_bf16.len())?;
        let w2_buf = backend.malloc(w.moe_w2_bf16.len())?;
        backend.memcpy_h2d_sync(&w1_buf, &w.moe_w1_bf16, &stream)?;
        backend.memcpy_h2d_sync(&w2_buf, &w.moe_w2_bf16, &stream)?;
        let t_w1 = HgTensor::row_major_3d(w1_buf.ptr, w.ne, 2 * w.inter, h, HG_BF16);
        let t_w2 = HgTensor::row_major_3d(w2_buf.ptr, w.ne, h, w.inter, HG_BF16);

        let mut moews_b = 0usize;
        backend.check(
            unsafe {
                vt.moe_grouped_gemm_workspace.context("moe_grouped_gemm_workspace")?(
                    &t_recv_x,
                    &t_w1,
                    &t_w2,
                    &t_eoff,
                    &t_exp_out,
                    &mut moews_b,
                )
            },
            "moe_grouped_gemm_workspace",
        )?;
        let moews = backend.malloc(moews_b)?;
        backend.check(
            unsafe {
                vt.moe_grouped_gemm.context("moe_grouped_gemm")?(
                    &t_recv_x,
                    &t_w1,
                    &t_w2,
                    &t_eoff,
                    &mut t_exp_out,
                    0.0,
                    moews.ptr,
                    moews.bytes,
                    stream.ptr,
                )
            },
            "moe_grouped_gemm",
        )?;

        backend.check(
            unsafe {
                vt.ep_combine.context("ep_combine")?(
                    ep_handle,
                    &t_exp_out,
                    &t_ridx,
                    &t_rwt,
                    ptr::null(),
                    &mut t_comb_out,
                    ptr::null_mut(),
                    0,
                    stream.ptr,
                )
            },
            "ep_combine",
        )?;

        let trunk3_buf = backend.malloc(w.trunk_init_bf16.len())?;
        let mut t_trunk3 = HgTensor::row_major_3d(trunk3_buf.ptr, sq, 4, h, HG_BF16);
        let mhc_post2 = HgMhcPostArgs {
            comb_sinkhorn: &t_comb2,
            residual: &t_trunk2,
            post_mix: &t_post2,
            layer_out: &t_comb_out,
            out_trunk: &mut t_trunk3,
        };
        backend.check(unsafe { vt.mhc_post_mix.context("mhc_post_mix")?(&mhc_post2, ptr::null_mut(), 0, stream.ptr) }, "mhc_post_mix(moe)")?;

        let mut moe_trunk_bytes = vec![0u8; w.trunk_init_bf16.len()];
        backend.memcpy_d2h_sync(&mut moe_trunk_bytes, &trunk3_buf, &stream)?;
        Ok(bf16_bytes_to_f32(&moe_trunk_bytes))
    })();

    let _ = unsafe { vt.ep_destroy.unwrap()(ep_handle) };
    let _ = std::fs::remove_dir_all(&ep_dir);
    let moe_trunk_f32 = ep_res?;

    /* ---------------------------------------------------------------------- *
     * Stage 7: 4-Step Autoregressive Decode Loop (OP-B4 -> OP-B1 -> OP-A1 ->
     *          OP-B2 -> OP-A3 mla_decode -> OP-A1 LM head -> OP-B5 top2+sample)
     * ---------------------------------------------------------------------- */
    let lm_w_buf = backend.malloc(w.lmhead_w_bf16.len())?;
    backend.memcpy_h2d_sync(&lm_w_buf, &w.lmhead_w_bf16, &stream)?;
    let t_lm_w = HgTensor::row_major_2d(lm_w_buf.ptr, w.vocab, h, HG_BF16);

    /* Start decode trunk from the last token of moe_trunk_f32 */
    let last_tok_start = ((sq - 1) * 4 * h) as usize;
    let mut cur_dec_trunk_bf16 = vec_to_bf16_bytes(&moe_trunk_f32[last_tok_start..]);

    let mut decode_logits_f32 = Vec::with_capacity(w.decode_steps);
    let mut decode_top1 = Vec::with_capacity(w.decode_steps);
    let mut decode_sampled = Vec::with_capacity(w.decode_steps);

    for step in 0..w.decode_steps {
        let cur_pos = (w.skv_init as i32) + (step as i32);
        let d_trunk_buf = backend.malloc(cur_dec_trunk_bf16.len())?;
        let d_im_buf = backend.malloc(24 * 4)?;
        let d_pre_buf = backend.malloc(16)?;
        let d_post_buf = backend.malloc(16)?;
        let d_comb_buf = backend.malloc(64)?;
        let d_mix_buf = backend.malloc((h * 2) as usize)?;
        backend.memcpy_h2d_sync(&d_trunk_buf, &cur_dec_trunk_bf16, &stream)?;
        backend.memcpy_h2d_sync(&d_im_buf, &f32_slice_to_bytes(&w.input_mixes_dec[step]), &stream)?;

        let td_tr = HgTensor::row_major_3d(d_trunk_buf.ptr, 1, 4, h, HG_BF16);
        let td_im = HgTensor::row_major_2d(d_im_buf.ptr, 1, 24, HG_F32);
        let mut td_pre = HgTensor::row_major_2d(d_pre_buf.ptr, 1, 4, HG_F32);
        let mut td_post = HgTensor::row_major_2d(d_post_buf.ptr, 1, 4, HG_F32);
        let mut td_comb = HgTensor::row_major_3d(d_comb_buf.ptr, 1, 4, 4, HG_F32);
        let mut td_mix = HgTensor::row_major_2d(d_mix_buf.ptr, 1, h, HG_BF16);

        let d_pre_args = HgMhcPreArgs {
            x_trunk: &td_tr,
            input_mixes: &td_im,
            mhc_scale: &tsc,
            mhc_base: &tbs,
            pre_mix: &mut td_pre,
            post_mix: &mut td_post,
            comb_sinkhorn: &mut td_comb,
            out_mixed: &mut td_mix,
            sinkhorn_eps: hc_eps,
            sinkhorn_iters: 20,
        };
        backend.check(unsafe { vt.mhc_pre_mix.context("mhc_pre_mix")?(&d_pre_args, ptr::null_mut(), 0, stream.ptr) }, "mhc_pre_mix(dec)")?;

        /* OP-B1 RMSNorm -> FP8 */
        let d_fp8_buf = backend.malloc(h as usize)?;
        let d_sf_buf = backend.malloc((h / 32) as usize)?;
        let mut td_fp8 = HgTensor::row_major_2d(d_fp8_buf.ptr, 1, h, HG_FP8_E4M3);
        td_fp8.scale_data = d_sf_buf.ptr;
        td_fp8.scale_ndim = 2;
        td_fp8.scale_dtype = HG_UE8M0;
        td_fp8.scale_shape[0] = 1;
        td_fp8.scale_shape[1] = h / 32;
        td_fp8.scale_stride[0] = h / 32;
        td_fp8.scale_stride[1] = 1;
        let d_rms_args = HgRmsnormQuantArgs {
            x: &td_mix,
            w: &t_rms1_w,
            residual: ptr::null(),
            y: &mut td_fp8,
            residual_out: ptr::null_mut(),
            y_origin: ptr::null_mut(),
            eps,
            out_scale: 1.0,
            group_size: 32,
            round_sf_ue8m0: 1,
        };
        backend.check(unsafe { vt.rmsnorm_quant.context("rmsnorm_quant")?(&d_rms_args, ptr::null_mut(), 0, stream.ptr) }, "rmsnorm_quant(dec)")?;

        /* OP-A1 KV proj -> OP-B2 KV norm+RoPE -> append to kv_hist_full */
        let d_kvraw_buf = backend.malloc((hd * 2) as usize)?;
        let mut td_kvraw = HgTensor::row_major_2d(d_kvraw_buf.ptr, 1, hd, HG_BF16);
        let mut d_gws_b = 0usize;
        backend.check(unsafe { vt.gemm_nt_workspace.context("gemm_nt_workspace")?(&td_fp8, kvp_arg, &td_kvraw, &mut d_gws_b) }, "gemm_nt_workspace(dec_kv)")?;
        let d_gws = backend.malloc(d_gws_b)?;
        backend.check(unsafe { vt.gemm_nt.context("gemm_nt")?(&td_fp8, kvp_arg, &mut td_kvraw, d_gws.ptr, d_gws.bytes, stream.ptr) }, "gemm_nt(dec_kv)")?;

        let d_pos_buf = backend.malloc(4)?;
        backend.memcpy_h2d_sync(&d_pos_buf, &i32_slice_to_bytes(&[cur_pos]), &stream)?;
        let d_kvnorm_buf = backend.malloc((hd * 2) as usize)?;
        let td_kvraw_3d = HgTensor::row_major_3d(d_kvraw_buf.ptr, 1, 1, hd, HG_BF16);
        let td_pos = HgTensor::row_major_1d(d_pos_buf.ptr, 1, HG_I32);
        let mut td_kvnorm = HgTensor::row_major_3d(d_kvnorm_buf.ptr, 1, 1, hd, HG_BF16);
        let d_kv_args = HgKvNormRopeArgs {
            kv: &td_kvraw_3d,
            weight: &t_kv_w,
            positions: &td_pos,
            cos_sin_cache: &tcs,
            out: &mut td_kvnorm,
            kv_cache: &mut t_paged,
            slot_mapping: &td_pos,
            norm_eps: eps,
            rope_dim: rd as i32,
            rope_offset: (hd - rd) as i32,
            cast_back: 1,
            group_size: 32,
            reserved: 0,
        };
        backend.check(unsafe { vt.kv_norm_rope_write.context("kv_norm_rope_write")?(&d_kv_args, ptr::null_mut(), 0, stream.ptr) }, "kv_norm_rope_write(dec)")?;

        let mut d_kvn_host = vec![0u8; (hd * 2) as usize];
        backend.memcpy_d2h_sync(&mut d_kvn_host, &d_kvnorm_buf, &stream)?;
        let slot_byte_off = (cur_pos as usize) * (hd as usize) * 2;
        kv_hist_full[slot_byte_off..slot_byte_off + d_kvn_host.len()].copy_from_slice(&d_kvn_host);
        backend.memcpy_h2d_sync(&kv_hist_buf, &kv_hist_full, &stream)?;

        /* OP-A3 mla_decode over the most recent 128 KV tokens */
        let dec_indices: Vec<i32> = ((cur_pos + 1 - (w.topk_mla as i32))..=(cur_pos)).collect();
        let d_idx_buf = backend.malloc(dec_indices.len() * 4)?;
        let d_q_buf = backend.malloc(w.q_decode_bf16[step].len())?;
        let d_mla_out_buf = backend.malloc(w.q_decode_bf16[step].len())?;
        let d_lse_buf = backend.malloc((hq * 4) as usize)?;
        backend.memcpy_h2d_sync(&d_idx_buf, &i32_slice_to_bytes(&dec_indices), &stream)?;
        backend.memcpy_h2d_sync(&d_q_buf, &w.q_decode_bf16[step], &stream)?;

        let td_q = HgTensor::row_major_3d(d_q_buf.ptr, 1, hq, hd, HG_BF16);
        let td_kv = HgTensor::row_major_3d(kv_hist_buf.ptr, (cur_pos + 1) as i64, 1, hd, HG_BF16);
        let td_idx = HgTensor::row_major_3d(d_idx_buf.ptr, 1, 1, w.topk_mla, HG_I32);
        let mut td_mla_out = HgTensor::row_major_3d(d_mla_out_buf.ptr, 1, hq, hd, HG_BF16);
        let mut td_lse = HgTensor::row_major_2d(d_lse_buf.ptr, 1, hq, HG_F32);
        let d_mla_args = HgMlaArgs {
            q: &td_q,
            kv: &td_kv,
            indices: &td_idx,
            topk_length: ptr::null(),
            page_table: ptr::null(),
            seq_lens: ptr::null(),
            cu_seqlens_q: ptr::null(),
            token_positions: &td_pos,
            cos_sin_cache: &tcs,
            attn_sink: ptr::null(),
            out: &mut td_mla_out,
            softmax_lse: &mut td_lse,
            sm_scale: (hd as f32).powf(-0.5),
            rms_norm_eps: eps,
            enable_q_norm: 1,
            sliding_window: 128,
            rope_dim: rd as i32,
            is_causal: 1,
            is_decode: 1,
            reserved: 0,
        };
        let mut d_mws_b = 0usize;
        backend.check(unsafe { vt.mla_decode_workspace.context("mla_decode_workspace")?(&d_mla_args, &mut d_mws_b) }, "mla_decode_workspace")?;
        let d_mws = backend.malloc(d_mws_b)?;
        backend.check(unsafe { vt.mla_decode.context("mla_decode")?(&d_mla_args, d_mws.ptr, d_mws.bytes, stream.ptr) }, "mla_decode")?;

        /* O-proj -> mhc_post_mix -> LM head -> OP-B5 top2 + sample */
        let mut d_mla_host = vec![0u8; w.q_decode_bf16[step].len()];
        backend.memcpy_d2h_sync(&mut d_mla_host, &d_mla_out_buf, &stream)?;
        let d_h0_buf = backend.malloc((hd * 2) as usize)?;
        backend.memcpy_h2d_sync(&d_h0_buf, &d_mla_host[..(hd as usize) * 2], &stream)?;
        let d_lout_buf = backend.malloc((h * 2) as usize)?;
        let td_h0 = HgTensor::row_major_2d(d_h0_buf.ptr, 1, hd, HG_BF16);
        let mut td_lout = HgTensor::row_major_2d(d_lout_buf.ptr, 1, h, HG_BF16);
        backend.check(unsafe { vt.gemm_nt.context("gemm_nt")?(&td_h0, &t_oproj_w, &mut td_lout, ptr::null_mut(), 0, stream.ptr) }, "gemm_nt(dec_o)")?;

        let d_tr_next_buf = backend.malloc(cur_dec_trunk_bf16.len())?;
        let mut td_tr_next = HgTensor::row_major_3d(d_tr_next_buf.ptr, 1, 4, h, HG_BF16);
        let d_post_args = HgMhcPostArgs {
            comb_sinkhorn: &td_comb,
            residual: &td_tr,
            post_mix: &td_post,
            layer_out: &td_lout,
            out_trunk: &mut td_tr_next,
        };
        backend.check(unsafe { vt.mhc_post_mix.context("mhc_post_mix")?(&d_post_args, ptr::null_mut(), 0, stream.ptr) }, "mhc_post_mix(dec)")?;
        backend.memcpy_d2h_sync(&mut cur_dec_trunk_bf16, &d_tr_next_buf, &stream)?;

        /* LM head [1, vocab] F32 from td_lout [1, h] BF16 */
        let logits_buf = backend.malloc((w.vocab * 4) as usize)?;
        let mut t_logits = HgTensor::row_major_2d(logits_buf.ptr, 1, w.vocab, HG_F32);
        backend.check(unsafe { vt.gemm_nt.context("gemm_nt")?(&td_lout, &t_lm_w, &mut t_logits, ptr::null_mut(), 0, stream.ptr) }, "gemm_nt(lmhead)")?;
        let mut logits_bytes = vec![0u8; (w.vocab * 4) as usize];
        backend.memcpy_d2h_sync(&mut logits_bytes, &logits_buf, &stream)?;
        decode_logits_f32.push(f32_bytes_to_f32(&logits_bytes));

        /* OP-B5 top2 */
        let i1_buf = backend.malloc(4)?;
        let i2_buf = backend.malloc(4)?;
        let v1_buf = backend.malloc(4)?;
        let v2_buf = backend.malloc(4)?;
        let nf_buf = backend.malloc(4)?;
        let mut ti1 = HgTensor::row_major_1d(i1_buf.ptr, 1, HG_I32);
        let mut ti2 = HgTensor::row_major_1d(i2_buf.ptr, 1, HG_I32);
        let mut tv1 = HgTensor::row_major_1d(v1_buf.ptr, 1, HG_F32);
        let mut tv2 = HgTensor::row_major_1d(v2_buf.ptr, 1, HG_F32);
        let mut tnf = HgTensor::row_major_1d(nf_buf.ptr, 1, HG_I32);
        let top2_args = HgSamplingTop2Args {
            logits: &t_logits,
            top1_index: &mut ti1,
            top2_index: &mut ti2,
            top1_value: &mut tv1,
            top2_value: &mut tv2,
            nonfinite: &mut tnf,
        };
        let mut tws_b = 0usize;
        backend.check(unsafe { vt.sampling_top2_workspace.context("sampling_top2_workspace")?(&top2_args, &mut tws_b) }, "sampling_top2_workspace")?;
        let tws = backend.malloc(tws_b)?;
        backend.check(unsafe { vt.sampling_top2.context("sampling_top2")?(&top2_args, tws.ptr, tws.bytes, stream.ptr) }, "sampling_top2")?;
        let mut top1_b = vec![0u8; 4];
        backend.memcpy_d2h_sync(&mut top1_b, &i1_buf, &stream)?;
        decode_top1.push(bytes_to_i32_vec(&top1_b)[0]);

        /* OP-B5 sample (deterministic uniform_draw) */
        let temp_buf = backend.malloc(4)?;
        let tk_buf = backend.malloc(4)?;
        let tp_buf = backend.malloc(4)?;
        let ud_buf = backend.malloc(4)?;
        let tok_buf = backend.malloc(4)?;
        backend.memcpy_h2d_sync(&temp_buf, &f32_slice_to_bytes(&[0.35f32]), &stream)?;
        backend.memcpy_h2d_sync(&tk_buf, &i32_slice_to_bytes(&[32i32]), &stream)?;
        backend.memcpy_h2d_sync(&tp_buf, &f32_slice_to_bytes(&[0.9f32]), &stream)?;
        backend.memcpy_h2d_sync(&ud_buf, &f32_slice_to_bytes(&[w.uniform_draws[step]]), &stream)?;

        let t_temp = HgTensor::row_major_1d(temp_buf.ptr, 1, HG_F32);
        let t_tk = HgTensor::row_major_1d(tk_buf.ptr, 1, HG_I32);
        let t_tp = HgTensor::row_major_1d(tp_buf.ptr, 1, HG_F32);
        let t_ud = HgTensor::row_major_1d(ud_buf.ptr, 1, HG_F32);
        let mut t_tok = HgTensor::row_major_1d(tok_buf.ptr, 1, HG_I32);
        let samp_args = HgSamplingSampleArgs {
            logits: &t_logits,
            temperatures: &t_temp,
            top_k: &t_tk,
            top_p: &t_tp,
            min_p: ptr::null(),
            bitmask: ptr::null(),
            rng_seeds: ptr::null(),
            uniform_draws: &t_ud,
            out_token_ids: &mut t_tok,
        };
        let mut sws_b = 0usize;
        backend.check(unsafe { vt.sampling_sample_workspace.context("sampling_sample_workspace")?(&samp_args, &mut sws_b) }, "sampling_sample_workspace")?;
        let sws = backend.malloc(sws_b)?;
        backend.check(unsafe { vt.sampling_sample.context("sampling_sample")?(&samp_args, sws.ptr, sws.bytes, stream.ptr) }, "sampling_sample")?;
        let mut tok_b = vec![0u8; 4];
        backend.memcpy_d2h_sync(&mut tok_b, &tok_buf, &stream)?;
        decode_sampled.push(bytes_to_i32_vec(&tok_b)[0]);
    }

    Ok(PipelineOutputs {
        attn_trunk_f32,
        router_idx,
        indexer_idx,
        moe_trunk_f32,
        decode_logits_f32,
        decode_top1,
        decode_sampled,
    })
}

pub fn run_anti_drift(
    backend_path: &Path,
    ref_backend_path: &Path,
    spec_path: &Path,
    device_id: i32,
    eps: f32,
    hc_eps: f32,
) -> Result<AntiDriftReport> {
    let provenance = collect_provenance(backend_path, Some(ref_backend_path), spec_path)?;
    let target = LoadedBackend::load(backend_path, device_id, true, None)
        .with_context(|| format!("failed to load target backend {}", backend_path.display()))?;
    let reference = LoadedBackend::load(ref_backend_path, 0, true, None)
        .with_context(|| format!("failed to load reference backend {}", ref_backend_path.display()))?;

    let weights = LayerWeights::generate(0xD541_F202_6001);
    eprintln!("[hg-verify] running chained dsv41f anti-drift layer + 4-step decode on target...");
    let got = run_chained_layer(&target, &weights, eps, hc_eps)?;
    eprintln!("[hg-verify] running chained dsv41f anti-drift layer + 4-step decode on cpu-ref...");
    let exp = run_chained_layer(&reference, &weights, eps, hc_eps)?;

    let mut stages = Vec::new();

    let attn_m = compare_f32_slices(&got.attn_trunk_f32, &exp.attn_trunk_f32);
    let (attn_cos, attn_l2) = (attn_m.cosine_similarity, attn_m.rel_l2_err);
    let idx_exact = got.indexer_idx == exp.indexer_idx;
    let attn_ok = attn_cos >= 0.999 && attn_l2 <= 3e-2 && idx_exact;
    stages.push(AntiDriftStage {
        stage: "prefill_attn_sublayer".into(),
        status: if attn_ok { "PASS" } else { "FAIL" }.into(),
        cosine: attn_cos,
        rel_l2: attn_l2,
        exact_match: idx_exact,
        detail: format!("OP-B4+B1+A1(FP8)+B2+A4+A3+A1+B4 indexer_exact={}", idx_exact),
    });

    let moe_m = compare_f32_slices(&got.moe_trunk_f32, &exp.moe_trunk_f32);
    let (moe_cos, moe_l2) = (moe_m.cosine_similarity, moe_m.rel_l2_err);
    let rtr_exact = got.router_idx == exp.router_idx;
    let moe_ok = moe_cos >= 0.999 && moe_l2 <= 3e-2 && rtr_exact;
    stages.push(AntiDriftStage {
        stage: "prefill_moe_sublayer".into(),
        status: if moe_ok { "PASS" } else { "FAIL" }.into(),
        cosine: moe_cos,
        rel_l2: moe_l2,
        exact_match: rtr_exact,
        detail: format!("OP-B4+B1+B3+A5+A2+A5+B4 router_exact={}", rtr_exact),
    });

    for step in 0..weights.decode_steps {
        let lm = compare_f32_slices(&got.decode_logits_f32[step], &exp.decode_logits_f32[step]);
        let (lcos, ll2) = (lm.cosine_similarity, lm.rel_l2_err);
        let tok_exact =
            got.decode_top1[step] == exp.decode_top1[step]
                && got.decode_sampled[step] == exp.decode_sampled[step];
        let step_ok = lcos >= 0.999 && ll2 <= 3e-2 && tok_exact;
        stages.push(AntiDriftStage {
            stage: format!("decode_step_{}", step),
            status: if step_ok { "PASS" } else { "FAIL" }.into(),
            cosine: lcos,
            rel_l2: ll2,
            exact_match: tok_exact,
            detail: format!(
                "top1={} (ref={}) sampled={} (ref={})",
                got.decode_top1[step],
                exp.decode_top1[step],
                got.decode_sampled[step],
                exp.decode_sampled[step]
            ),
        });
    }

    let overall_pass = stages.iter().all(|s| s.status == "PASS");
    if target.caps.abi_version != HG_ABI_VERSION {
        bail!("unexpected ABI version");
    }
    let broker_job_id = std::env::var("DS_B200_JOB_ID").ok().filter(|s| !s.is_empty());
    Ok(AntiDriftReport {
        provenance,
        target_backend: target.caps.backend_name_str(),
        ref_backend: reference.caps.backend_name_str(),
        broker_job_id,
        overall_pass,
        stages,
    })
}

pub fn format_anti_drift_markdown(r: &AntiDriftReport) -> String {
    let mut s = String::new();
    s.push_str("# HardwareGround Anti-Drift Single-Layer & Decode Report (`dsv41f/v1`)\n\n");
    s.push_str(&format!("- **Target Backend**: `{}`\n", r.target_backend));
    s.push_str(&format!("- **Reference Backend**: `{}`\n", r.ref_backend));
    if let Some(ref jid) = r.broker_job_id {
        s.push_str(&format!("- **Broker Job ID**: `{}`\n", jid));
    }
    s.push_str(&format!(
        "- **Overall Verdict**: **{}**\n",
        if r.overall_pass { "PASS" } else { "FAIL" }
    ));
    s.push_str(&format!(
        "- **Provenance**: `backend_sha256={}` ({} B) | `spec_sha256={}` | `utc={}`\n\n",
        &r.provenance.backend_sha256[..16.min(r.provenance.backend_sha256.len())],
        r.provenance.backend_size_bytes,
        &r.provenance.spec_sha256[..16.min(r.provenance.spec_sha256.len())],
        r.provenance.timestamp_utc
    ));
    s.push_str("| Stage | Status | Cosine | Rel L2 | Exact Match | Detail |\n");
    s.push_str("| -- | -- | -- | -- | -- | -- |\n");
    for st in &r.stages {
        s.push_str(&format!(
            "| `{}` | **{}** | {:.6} | {:.3e} | {} | {} |\n",
            st.stage, st.status, st.cosine, st.rel_l2, st.exact_match, st.detail
        ));
    }
    s.push('\n');
    s
}
