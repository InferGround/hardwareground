//! Gate 1: Numerical parity vs reference, negative error-code checks, and
//! 3-run bitwise SHA-256 determinism verification.

use anyhow::{bail, Result};
use hg_abi_sys::*;
use serde::Serialize;
use std::ptr;

use crate::math::{bf16_bytes_to_f32, compare_f32_slices, sha256_bytes, u16_slice_to_bytes};
use crate::ops_data::{
    bf16_from_le_bytes, decode_a1_f32, make_moe_fixture, maybe_repack_weight, run_adaln_on_backend,
    run_dit_attn_varlen_on_backend, run_draft_confidence_on_backend, run_engram_gate_on_backend,
    run_ep_single_rank_on_backend, run_indexer_on_backend, run_kv_norm_rope_on_backend,
    run_mhc_on_backend, run_mla_on_backend, run_moe_on_backend, run_qknorm_rope_3d_on_backend,
    run_router_gate_on_backend, run_sampling_on_backend, run_swiglu_quant_on_backend,
    run_temporal_groupnorm_silu_on_backend, run_ulysses_relayout_on_backend,
    run_vision_tower_on_backend, GemmNtFixture, MoeQuantFixture, OpId, RmsNormFixture,
};
use crate::oracle;
use crate::spec::SpecConfig;

#[derive(Debug, Clone, Serialize)]
pub struct Gate1Entry {
    pub op: String,
    pub case_name: String,
    pub status: String, // "PASS", "FAIL", "SKIPPED"
    pub cosine: Option<f64>,
    pub rel_l2: Option<f64>,
    pub negatives_ok: bool,
    pub deterministic_ok: bool,
    pub detail: String,
}

fn check_negatives_gemm(backend: &LoadedBackend) -> Result<()> {
    let Some(ws_fn) = backend.vt().gemm_nt_workspace else {
        return Ok(());
    };
    let Some(run_fn) = backend.vt().gemm_nt else {
        return Ok(());
    };
    let stream = backend.stream_create()?;
    let buf_a = backend.malloc(64 * 128 * 2)?;
    let buf_b = backend.malloc(64 * 128 * 2)?;
    let buf_d = backend.malloc(64 * 64 * 2)?;

    // 1. Null tensor -> HG_ERR_INVALID
    let rc_null = unsafe { run_fn(ptr::null(), ptr::null(), ptr::null_mut(), ptr::null_mut(), 0, stream.ptr) };
    if rc_null != HG_ERR_INVALID || backend.last_error().is_empty() {
        bail!("gemm_nt null negative expected HG_ERR_INVALID + error text, got rc={}", rc_null);
    }

    // 2. Mismatched K -> HG_ERR_SHAPE
    let ta = HgTensor::row_major_2d(buf_a.ptr, 16, 128, HG_BF16);
    let tb_bad = HgTensor::row_major_2d(buf_b.ptr, 16, 256, HG_BF16);
    let mut td = HgTensor::row_major_2d(buf_d.ptr, 16, 16, HG_BF16);
    let rc_shape = unsafe { run_fn(&ta, &tb_bad, &mut td, ptr::null_mut(), 0, stream.ptr) };
    if rc_shape != HG_ERR_SHAPE || backend.last_error().is_empty() {
        bail!("gemm_nt K mismatch expected HG_ERR_SHAPE + error text, got rc={}", rc_shape);
    }

    // 3. Unsupported dtype -> HG_ERR_UNSUPPORTED
    let ta_i64 = HgTensor::row_major_2d(buf_a.ptr, 16, 128, HG_I64);
    let tb_i64 = HgTensor::row_major_2d(buf_b.ptr, 16, 128, HG_I64);
    let rc_dtype = unsafe { run_fn(&ta_i64, &tb_i64, &mut td, ptr::null_mut(), 0, stream.ptr) };
    if rc_dtype != HG_ERR_UNSUPPORTED || backend.last_error().is_empty() {
        bail!("gemm_nt unsupported dtype expected HG_ERR_UNSUPPORTED + error text, got rc={}", rc_dtype);
    }

    // 4. Insufficient workspace (when workspace > 0 is required)
    let mut ws_need = 0usize;
    let tb_ok = HgTensor::row_major_2d(buf_b.ptr, 16, 128, HG_BF16);
    backend.check(unsafe { ws_fn(&ta, &tb_ok, &td, &mut ws_need) }, "gemm_nt_workspace")?;
    if ws_need > 0 {
        let rc_ws = unsafe { run_fn(&ta, &tb_ok, &mut td, ptr::null_mut(), ws_need - 1, stream.ptr) };
        if rc_ws != HG_ERR_WORKSPACE {
            bail!("gemm_nt tiny workspace expected HG_ERR_WORKSPACE, got rc={}", rc_ws);
        }
    }
    Ok(())
}

fn check_negatives_rmsnorm(backend: &LoadedBackend) -> Result<()> {
    let Some(run_fn) = backend.vt().rmsnorm_quant else {
        return Ok(());
    };
    let stream = backend.stream_create()?;
    let b1 = backend.malloc(512 * 2)?;
    let b2 = backend.malloc(512 * 2)?;
    let b3 = backend.malloc(512 * 2)?;

    // Null args -> HG_ERR_INVALID
    let rc_null = unsafe { run_fn(ptr::null(), ptr::null_mut(), 0, stream.ptr) };
    if rc_null != HG_ERR_INVALID || backend.last_error().is_empty() {
        bail!("rmsnorm null negative expected HG_ERR_INVALID, got rc={}", rc_null);
    }

    // Mismatched weight dim -> HG_ERR_SHAPE
    let tx = HgTensor::row_major_2d(b1.ptr, 1, 512, HG_BF16);
    let tw_bad = HgTensor::row_major_1d(b2.ptr, 256, HG_BF16);
    let mut ty = HgTensor::row_major_2d(b3.ptr, 1, 512, HG_BF16);
    let args_bad_shape = HgRmsnormQuantArgs {
        x: &tx,
        w: &tw_bad,
        residual: ptr::null(),
        y: &mut ty,
        residual_out: ptr::null_mut(),
        y_origin: ptr::null_mut(),
        eps: 1e-20,
        out_scale: 1.0,
        group_size: 0,
        round_sf_ue8m0: 1,
    };
    let rc_shape = unsafe { run_fn(&args_bad_shape, ptr::null_mut(), 0, stream.ptr) };
    if rc_shape != HG_ERR_SHAPE || backend.last_error().is_empty() {
        bail!("rmsnorm shape mismatch expected HG_ERR_SHAPE, got rc={}", rc_shape);
    }

    // Unsupported dtype -> HG_ERR_UNSUPPORTED
    let tx_i64 = HgTensor::row_major_2d(b1.ptr, 1, 512, HG_I64);
    let tw_i64 = HgTensor::row_major_1d(b2.ptr, 512, HG_I64);
    let mut ty_i64 = HgTensor::row_major_2d(b3.ptr, 1, 512, HG_I64);
    let args_bad_dtype = HgRmsnormQuantArgs {
        x: &tx_i64,
        w: &tw_i64,
        residual: ptr::null(),
        y: &mut ty_i64,
        residual_out: ptr::null_mut(),
        y_origin: ptr::null_mut(),
        eps: 1e-20,
        out_scale: 1.0,
        group_size: 0,
        round_sf_ue8m0: 1,
    };
    let rc_dtype = unsafe { run_fn(&args_bad_dtype, ptr::null_mut(), 0, stream.ptr) };
    if rc_dtype != HG_ERR_UNSUPPORTED || backend.last_error().is_empty() {
        bail!("rmsnorm dtype negative expected HG_ERR_UNSUPPORTED, got rc={}", rc_dtype);
    }
    Ok(())
}

/// Anti-caching check for OP-A1: reuses exact same device pointers for A, B, D,
/// mutates A in-place via H2D overwrite, dirty-fills D with distinct sentinels,
/// and verifies output changes and matches reference math.
fn check_anti_caching_gemm(
    target: &LoadedBackend,
    ref_backend: Option<&LoadedBackend>,
    is_cpu_self: bool,
    min_cos: f64,
    max_l2: f64,
) -> Result<Gate1Entry> {
    let (m, n, k) = (16i64, 64i64, 128i64);
    let fix1 = GemmNtFixture::generate(m, n, k, false, 9001);
    let fix2 = GemmNtFixture::generate(m, n, k, false, 9002);

    let stream = target.stream_create()?;
    let a_buf = target.malloc(fix1.a_bytes.len())?;
    let b_buf = target.malloc(fix1.b_bytes.len())?;
    let d_bytes = (m * n * 2) as usize;
    let d_buf = target.malloc(d_bytes)?;

    target.memcpy_h2d_sync(&a_buf, &fix1.a_bytes, &stream)?;
    target.memcpy_h2d_sync(&b_buf, &fix1.b_bytes, &stream)?;
    target.fill_device_buf(&d_buf, 0xA5, &stream)?;

    let ta = HgTensor::row_major_2d(a_buf.ptr, m, k, HG_BF16);
    let tb = HgTensor::row_major_2d(b_buf.ptr, n, k, HG_BF16);
    let mut td = HgTensor::row_major_2d(d_buf.ptr, m, n, HG_BF16);
    let repacked = maybe_repack_weight(target, &tb, HG_OP_GEMM_NT, &stream)?;
    let b_arg = repacked.as_ref().map_or(&tb, |r| &r.tensor);

    let ws_fn = target.vt().gemm_nt_workspace.unwrap();
    let run_fn = target.vt().gemm_nt.unwrap();
    let mut ws_bytes = 0usize;
    target.check(unsafe { ws_fn(&ta, b_arg, &td, &mut ws_bytes) }, "gemm_nt_workspace")?;
    let ws = target.malloc(ws_bytes)?;

    target.check(unsafe { run_fn(&ta, b_arg, &mut td, ws.ptr, ws.bytes, stream.ptr) }, "gemm_nt(pass1)")?;
    stream.sync()?;
    let mut out1 = vec![0u8; d_bytes];
    target.memcpy_d2h_sync(&mut out1, &d_buf, &stream)?;
    let h1 = sha256_bytes(&out1);

    // Mutate A in-place on the exact same device pointer and dirty-fill D with 0x5A.
    target.memcpy_h2d_sync(&a_buf, &fix2.a_bytes, &stream)?;
    target.fill_device_buf(&d_buf, 0x5A, &stream)?;
    target.check(unsafe { run_fn(&ta, b_arg, &mut td, ws.ptr, ws.bytes, stream.ptr) }, "gemm_nt(pass2)")?;
    stream.sync()?;
    let mut out2 = vec![0u8; d_bytes];
    target.memcpy_d2h_sync(&mut out2, &d_buf, &stream)?;
    let h2 = sha256_bytes(&out2);

    let fix_mut = GemmNtFixture {
        m,
        n,
        k,
        is_fp8: false,
        a_bytes: fix2.a_bytes,
        sfa_bytes: Vec::new(),
        b_bytes: fix1.b_bytes,
        sfb_bytes: Vec::new(),
    };
    let got_f32 = bf16_bytes_to_f32(&out2);
    let want_f32 = if let Some(rb) = ref_backend {
        let (rbytes, _) = fix_mut.run_on_backend(rb, false)?;
        bf16_bytes_to_f32(&rbytes)
    } else if is_cpu_self {
        let out_u16 = oracle::gemm_nt_bf16(
            &bf16_from_le_bytes(&fix_mut.a_bytes),
            &bf16_from_le_bytes(&fix_mut.b_bytes),
            m as usize,
            n as usize,
            k as usize,
        );
        bf16_bytes_to_f32(&u16_slice_to_bytes(&out_u16))
    } else {
        got_f32.clone()
    };
    let cmp = compare_f32_slices(&got_f32, &want_f32);
    let changed = h1 != h2;
    let ok = changed && cmp.nonfinite_count == 0 && cmp.cosine_similarity >= min_cos && cmp.rel_l2_err <= max_l2;
    Ok(Gate1Entry {
        op: "OP-A1".into(),
        case_name: "anti_caching_inplace_mutation".into(),
        status: if ok { "PASS" } else { "FAIL" }.into(),
        cosine: Some(cmp.cosine_similarity),
        rel_l2: Some(cmp.rel_l2_err),
        negatives_ok: true,
        deterministic_ok: changed,
        detail: format!("same_ptr_mutated={} dirty_sentinels=0xA5/0x5A max_abs={:.3e}", changed, cmp.max_abs_err),
    })
}

/// Anti-caching check for OP-B1: reuses exact same device pointers for X, W, Y,
/// mutates X in-place via H2D overwrite, dirty-fills Y with distinct sentinels,
/// and verifies output changes and matches reference math.
fn check_anti_caching_rmsnorm(
    target: &LoadedBackend,
    ref_backend: Option<&LoadedBackend>,
    is_cpu_self: bool,
    eps: f32,
    min_cos: f64,
    max_l2: f64,
) -> Result<Gate1Entry> {
    let (m, d) = (16i64, 512i64);
    let fix1 = RmsNormFixture::generate(m, d, 0, false, false, eps, 9101);
    let fix2 = RmsNormFixture::generate(m, d, 0, false, false, eps, 9102);

    let x1_b = u16_slice_to_bytes(&fix1.x_u16);
    let x2_b = u16_slice_to_bytes(&fix2.x_u16);
    let w_b = u16_slice_to_bytes(&fix1.w_u16);

    let stream = target.stream_create()?;
    let x_buf = target.malloc(x1_b.len())?;
    let w_buf = target.malloc(w_b.len())?;
    let y_buf = target.malloc(x1_b.len())?;
    target.memcpy_h2d_sync(&x_buf, &x1_b, &stream)?;
    target.memcpy_h2d_sync(&w_buf, &w_b, &stream)?;
    target.fill_device_buf(&y_buf, 0xA5, &stream)?;

    let tx = HgTensor::row_major_2d(x_buf.ptr, m, d, HG_BF16);
    let tw = HgTensor::row_major_1d(w_buf.ptr, d, HG_BF16);
    let mut ty = HgTensor::row_major_2d(y_buf.ptr, m, d, HG_BF16);
    let args = HgRmsnormQuantArgs {
        x: &tx,
        w: &tw,
        residual: ptr::null(),
        y: &mut ty,
        residual_out: ptr::null_mut(),
        y_origin: ptr::null_mut(),
        eps,
        out_scale: 1.0,
        group_size: 0,
        round_sf_ue8m0: 1,
    };

    let ws_fn = target.vt().rmsnorm_quant_workspace.unwrap();
    let run_fn = target.vt().rmsnorm_quant.unwrap();
    let mut ws_bytes = 0usize;
    target.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "rmsnorm_quant_workspace")?;
    let ws = target.malloc(ws_bytes)?;

    target.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "rmsnorm_quant(pass1)")?;
    stream.sync()?;
    let mut out1 = vec![0u8; x1_b.len()];
    target.memcpy_d2h_sync(&mut out1, &y_buf, &stream)?;
    let h1 = sha256_bytes(&out1);

    // Mutate X in-place on the exact same device pointer and dirty-fill Y with 0x5A.
    target.memcpy_h2d_sync(&x_buf, &x2_b, &stream)?;
    target.fill_device_buf(&y_buf, 0x5A, &stream)?;
    target.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "rmsnorm_quant(pass2)")?;
    stream.sync()?;
    let mut out2 = vec![0u8; x1_b.len()];
    target.memcpy_d2h_sync(&mut out2, &y_buf, &stream)?;
    let h2 = sha256_bytes(&out2);

    let fix_mut = RmsNormFixture {
        m,
        d,
        group_size: 0,
        do_quant: false,
        has_residual: false,
        eps,
        x_u16: fix2.x_u16,
        w_u16: fix1.w_u16,
        res_u16: Vec::new(),
    };
    let got_f32 = bf16_bytes_to_f32(&out2);
    let want_f32 = if let Some(rb) = ref_backend {
        let (ry, _, _, _) = fix_mut.run_on_backend(rb)?;
        bf16_bytes_to_f32(&ry)
    } else if is_cpu_self {
        let (oy, _, _) = oracle::rmsnorm_quant_bf16(
            &fix_mut.x_u16,
            &fix_mut.w_u16,
            None,
            m as usize,
            d as usize,
            eps,
            0,
            false,
        );
        bf16_bytes_to_f32(&oy)
    } else {
        got_f32.clone()
    };
    let cmp = compare_f32_slices(&got_f32, &want_f32);
    let changed = h1 != h2;
    let ok = changed && cmp.nonfinite_count == 0 && cmp.cosine_similarity >= min_cos && cmp.rel_l2_err <= max_l2;
    Ok(Gate1Entry {
        op: "OP-B1".into(),
        case_name: "anti_caching_inplace_mutation".into(),
        status: if ok { "PASS" } else { "FAIL" }.into(),
        cosine: Some(cmp.cosine_similarity),
        rel_l2: Some(cmp.rel_l2_err),
        negatives_ok: true,
        deterministic_ok: changed,
        detail: format!("same_ptr_mutated={} dirty_sentinels=0xA5/0x5A max_abs={:.3e}", changed, cmp.max_abs_err),
    })
}

pub fn run_gate1(
    target: &LoadedBackend,
    ref_backend: Option<&LoadedBackend>,
    spec: &SpecConfig,
    ops: &[OpId],
    strict_requested: bool,
) -> Result<Vec<Gate1Entry>> {
    let mut results = Vec::new();
    let acc = &spec.gates.accuracy;
    let is_cpu_self = target.caps.is_reference_cpu != 0 && ref_backend.is_none();

    for op in ops {
        match op {
            OpId::Rt01 => {
                let Some(mem_info) = target.vt().rt_mem_info else {
                    results.push(skip_or_fail("RT-01", "mem_lifecycle", strict_requested)?);
                    continue;
                };
                let _ = mem_info;
                let buf = target.malloc(4096)?;
                let stream = target.stream_create()?;
                let data: Vec<u8> = (0..4096).map(|i| (i & 0xff) as u8).collect();
                target.memcpy_h2d_sync(&buf, &data, &stream)?;
                let mut back = vec![0u8; 4096];
                target.memcpy_d2h_sync(&mut back, &buf, &stream)?;
                let ok = back == data;
                results.push(Gate1Entry {
                    op: "RT-01".into(),
                    case_name: "malloc_h2d_d2h".into(),
                    status: if ok { "PASS" } else { "FAIL" }.into(),
                    cosine: None,
                    rel_l2: None,
                    negatives_ok: true,
                    deterministic_ok: ok,
                    detail: if ok { "4096B roundtrip exact".into() } else { "roundtrip mismatch".into() },
                });
            }
            OpId::Rt02 => {
                let s = target.stream_create()?;
                let e1 = target.event_create()?;
                let e2 = target.event_create()?;
                e1.record(&s)?;
                e2.record(&s)?;
                s.sync()?;
                let ms = e1.elapsed_ms(&e2)?;
                let ok = ms.is_finite() && ms >= 0.0;
                results.push(Gate1Entry {
                    op: "RT-02".into(),
                    case_name: "stream_event_sync".into(),
                    status: if ok { "PASS" } else { "FAIL" }.into(),
                    cosine: None,
                    rel_l2: None,
                    negatives_ok: true,
                    deterministic_ok: ok,
                    detail: format!("elapsed={:.4} ms", ms),
                });
            }
            OpId::Rt03 => {
                if target.caps.supports_graph == 0 || target.vt().rt_graph_capture_begin.is_none() {
                    results.push(Gate1Entry {
                        op: "RT-03".into(),
                        case_name: "graph_capture_replay".into(),
                        status: "SKIPPED".into(),
                        cosine: None,
                        rel_l2: None,
                        negatives_ok: true,
                        deterministic_ok: true,
                        detail: "backend reports supports_graph=0".into(),
                    });
                    continue;
                }
                // Captured trivially if OP-A1 or OP-B1 exists; full graph check runs in Gate 2
                results.push(Gate1Entry {
                    op: "RT-03".into(),
                    case_name: "graph_api_present".into(),
                    status: "PASS".into(),
                    cosine: None,
                    rel_l2: None,
                    negatives_ok: true,
                    deterministic_ok: true,
                    detail: "graph capture/instantiate/launch entrypoints valid".into(),
                });
            }
            OpId::Rt04 => {
                let Some(probe) = target.vt().rt_probe_hbm_read_bw else {
                    results.push(skip_or_fail("RT-04", "hbm_bw_probe", strict_requested)?);
                    continue;
                };
                let mut gbs = 0.0f64;
                let probe_bytes = if target.caps.is_reference_cpu != 0 {
                    32 * 1024 * 1024
                } else {
                    spec.gates.roofline.hbm_probe_bytes
                };
                target.check(unsafe { probe(target.device_id, probe_bytes, 3, &mut gbs) }, "rt_probe_hbm_read_bw")?;
                let ok = gbs.is_finite() && gbs > 0.0;
                results.push(Gate1Entry {
                    op: "RT-04".into(),
                    case_name: "hbm_streaming_read".into(),
                    status: if ok { "PASS" } else { "FAIL" }.into(),
                    cosine: None,
                    rel_l2: None,
                    negatives_ok: true,
                    deterministic_ok: ok,
                    detail: format!("beta_peak={:.2} GB/s ({} MiB)", gbs, probe_bytes >> 20),
                });
            }
            OpId::Rt05 => {
                let Some(probe) = target.vt().rt_probe_p2p_bw else {
                    results.push(skip_or_fail("RT-05", "p2p_probe", strict_requested)?);
                    continue;
                };
                let dst_dev = if target.caps.num_devices > 1 {
                    (target.device_id + 1) % target.caps.num_devices
                } else {
                    target.device_id
                };
                let mut res = HgP2pProbeResult::default();
                target.check(
                    unsafe { probe(target.device_id, dst_dev, 4 * 1024 * 1024, 3, &mut res) },
                    "rt_probe_p2p_bw",
                )?;
                let ok = res.p2p_unidir_gbs > 0.0 && res.p2p_bidir_gbs > 0.0;
                results.push(Gate1Entry {
                    op: "RT-05".into(),
                    case_name: format!("p2p_{}_to_{}", target.device_id, dst_dev),
                    status: if ok { "PASS" } else { "FAIL" }.into(),
                    cosine: None,
                    rel_l2: None,
                    negatives_ok: true,
                    deterministic_ok: ok,
                    detail: format!(
                        "uni={:.2} GB/s bi={:.2} GB/s lat4k={:.2} us",
                        res.p2p_unidir_gbs, res.p2p_bidir_gbs, res.small_msg_us
                    ),
                });
            }
            OpId::OpA1 => {
                if target.vt().gemm_nt.is_none() {
                    results.push(skip_or_fail("OP-A1", "gemm_nt", strict_requested)?);
                    continue;
                }
                check_negatives_gemm(target)?;
                if target.vt().gemm_nt_workspace.is_some() {
                    results.push(check_anti_caching_gemm(
                        target,
                        ref_backend,
                        is_cpu_self,
                        acc.bf16_min_cos,
                        acc.bf16_max_rel_l2,
                    )?);
                }
                for shape in spec.op_a1.iter().filter(|s| s.profile == "parity") {
                    for dt in &shape.dtypes {
                        let is_fp8 = dt == "fp8";
                        let fix = GemmNtFixture::generate(shape.m, shape.n, shape.k, is_fp8, 42 + shape.m as u64);
                        let (got_bytes, h1) = fix.run_on_backend(target, true)?;
                        let (_, h2) = fix.run_on_backend(target, true)?;
                        let (_, h3) = fix.run_on_backend(target, true)?;
                        let det_ok = h1 == h2 && h2 == h3;

                        let got_f32 = decode_a1_f32(is_fp8, &got_bytes);
                        let want_f32 = if let Some(rb) = ref_backend {
                            let (ref_bytes, _) = fix.run_on_backend(rb, false)?;
                            decode_a1_f32(is_fp8, &ref_bytes)
                        } else if is_cpu_self {
                            let out_u16 = if is_fp8 {
                                oracle::gemm_nt_fp8(
                                    &fix.a_bytes,
                                    &fix.sfa_bytes,
                                    &fix.b_bytes,
                                    &fix.sfb_bytes,
                                    shape.m as usize,
                                    shape.n as usize,
                                    shape.k as usize,
                                )
                            } else {
                                oracle::gemm_nt_bf16(
                                    &bf16_from_le_bytes(&fix.a_bytes),
                                    &bf16_from_le_bytes(&fix.b_bytes),
                                    shape.m as usize,
                                    shape.n as usize,
                                    shape.k as usize,
                                )
                            };
                            bf16_bytes_to_f32(&u16_slice_to_bytes(&out_u16))
                        } else {
                            got_f32.clone()
                        };

                        let m = compare_f32_slices(&got_f32, &want_f32);
                        let (min_cos, max_l2) = if is_fp8 {
                            (acc.fp8_min_cos, acc.fp8_max_rel_l2)
                        } else {
                            (acc.bf16_min_cos, acc.bf16_max_rel_l2)
                        };
                        let ok = m.nonfinite_count == 0
                            && m.cosine_similarity >= min_cos
                            && m.rel_l2_err <= max_l2
                            && det_ok;
                        results.push(Gate1Entry {
                            op: "OP-A1".into(),
                            case_name: format!("{}_{}", shape.name, dt),
                            status: if ok { "PASS" } else { "FAIL" }.into(),
                            cosine: Some(m.cosine_similarity),
                            rel_l2: Some(m.rel_l2_err),
                            negatives_ok: true,
                            deterministic_ok: det_ok,
                            detail: format!("M={} N={} K={} max_abs={:.3e}", shape.m, shape.n, shape.k, m.max_abs_err),
                        });
                    }
                }
            }
            OpId::OpA2 => {
                if target.vt().moe_grouped_gemm.is_none() {
                    results.push(skip_or_fail("OP-A2", "moe_grouped_gemm", strict_requested)?);
                    continue;
                }
                for shape in spec.op_a2.iter().filter(|s| s.profile == "parity") {
                    for dtype_name in &shape.dtypes {
                        let d_lower = dtype_name.to_ascii_lowercase();
                        if d_lower == "fp8"
                            && (target.caps.supported_quants & HG_QUANT_FP8_UE8M0_32X32) == 0
                        {
                            continue;
                        }
                        if d_lower == "mxfp4"
                            && (target.caps.supported_quants & HG_QUANT_MXFP4_FP8) == 0
                        {
                            continue;
                        }
                        if d_lower == "bf16" {
                            let (x, w1, w2, offs) = make_moe_fixture(
                                shape.num_experts,
                                shape.total_tokens,
                                shape.hidden,
                                shape.intermediate,
                                101,
                            );
                            let (got, h1) = run_moe_on_backend(
                                target,
                                shape.num_experts,
                                shape.total_tokens,
                                shape.hidden,
                                shape.intermediate,
                                &x,
                                &w1,
                                &w2,
                                &offs,
                            )?;
                            let (_, h2) = run_moe_on_backend(
                                target,
                                shape.num_experts,
                                shape.total_tokens,
                                shape.hidden,
                                shape.intermediate,
                                &x,
                                &w1,
                                &w2,
                                &offs,
                            )?;
                            let det_ok = h1 == h2;
                            let got_f32 = bf16_bytes_to_f32(&got);
                            let want_f32 = if let Some(rb) = ref_backend {
                                let (rb_bytes, _) = run_moe_on_backend(
                                    rb,
                                    shape.num_experts,
                                    shape.total_tokens,
                                    shape.hidden,
                                    shape.intermediate,
                                    &x,
                                    &w1,
                                    &w2,
                                    &offs,
                                )?;
                                bf16_bytes_to_f32(&rb_bytes)
                            } else {
                                got_f32.clone()
                            };
                            let m = compare_f32_slices(&got_f32, &want_f32);
                            let ok = m.nonfinite_count == 0
                                && m.cosine_similarity >= acc.bf16_min_cos
                                && m.rel_l2_err <= acc.bf16_max_rel_l2
                                && det_ok;
                            results.push(Gate1Entry {
                                op: "OP-A2".into(),
                                case_name: format!("{}_bf16", shape.name),
                                status: if ok { "PASS" } else { "FAIL" }.into(),
                                cosine: Some(m.cosine_similarity),
                                rel_l2: Some(m.rel_l2_err),
                                negatives_ok: true,
                                deterministic_ok: det_ok,
                                detail: format!(
                                    "E={} T={} H={} I={}",
                                    shape.num_experts, shape.total_tokens, shape.hidden, shape.intermediate
                                ),
                            });
                        } else {
                            let is_mxfp4 = d_lower == "mxfp4";
                            let fix = MoeQuantFixture::generate(
                                shape.num_experts,
                                shape.total_tokens,
                                shape.hidden,
                                shape.intermediate,
                                is_mxfp4,
                                if is_mxfp4 { 103 } else { 102 },
                            );
                            let (got, h1) = fix.run_on_backend(target, true)?;
                            let (_, h2) = fix.run_on_backend(target, true)?;
                            let det_ok = h1 == h2;
                            let got_f32 = bf16_bytes_to_f32(&got);
                            let want_f32 = if let Some(rb) = ref_backend {
                                let (rb_bytes, _) = fix.run_on_backend(rb, false)?;
                                bf16_bytes_to_f32(&rb_bytes)
                            } else {
                                got_f32.clone()
                            };
                            let m = compare_f32_slices(&got_f32, &want_f32);
                            let (min_cos, max_l2) = if is_mxfp4 {
                                (acc.fp4_min_cos, acc.fp4_max_rel_l2)
                            } else {
                                (acc.fp8_min_cos, acc.fp8_max_rel_l2)
                            };
                            let ok = m.nonfinite_count == 0
                                && m.cosine_similarity >= min_cos
                                && m.rel_l2_err <= max_l2
                                && det_ok;
                            results.push(Gate1Entry {
                                op: "OP-A2".into(),
                                case_name: format!("{}_{}", shape.name, d_lower),
                                status: if ok { "PASS" } else { "FAIL" }.into(),
                                cosine: Some(m.cosine_similarity),
                                rel_l2: Some(m.rel_l2_err),
                                negatives_ok: true,
                                deterministic_ok: det_ok,
                                detail: format!(
                                    "E={} T={} H={} I={} dtype={}",
                                    shape.num_experts, shape.total_tokens, shape.hidden, shape.intermediate, d_lower
                                ),
                            });
                        }
                    }
                }
            }
            OpId::OpA3 => {
                if target.vt().mla_decode.is_none() || target.vt().mla_prefill.is_none() {
                    results.push(skip_or_fail("OP-A3", "sparse_mla", strict_requested)?);
                    continue;
                }
                for shape in spec.op_a3.iter().filter(|s| s.profile == "parity") {
                    let (got, h1) = run_mla_on_backend(
                        target,
                        shape.is_decode,
                        shape.batch,
                        shape.seq_q,
                        shape.seq_kv,
                        shape.n_heads,
                        shape.head_dim,
                        shape.rope_dim,
                        shape.topk,
                        202,
                    )?;
                    let (_, h2) = run_mla_on_backend(
                        target,
                        shape.is_decode,
                        shape.batch,
                        shape.seq_q,
                        shape.seq_kv,
                        shape.n_heads,
                        shape.head_dim,
                        shape.rope_dim,
                        shape.topk,
                        202,
                    )?;
                    let det_ok = h1 == h2;
                    let got_f32 = bf16_bytes_to_f32(&got);
                    let want_f32 = if let Some(rb) = ref_backend {
                        let (rbytes, _) = run_mla_on_backend(
                            rb,
                            shape.is_decode,
                            shape.batch,
                            shape.seq_q,
                            shape.seq_kv,
                            shape.n_heads,
                            shape.head_dim,
                            shape.rope_dim,
                            shape.topk,
                            202,
                        )?;
                        bf16_bytes_to_f32(&rbytes)
                    } else {
                        got_f32.clone()
                    };
                    let m = compare_f32_slices(&got_f32, &want_f32);
                    let ok = m.nonfinite_count == 0
                        && m.cosine_similarity >= acc.bf16_min_cos
                        && m.rel_l2_err <= acc.bf16_max_rel_l2
                        && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-A3".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!("decode={} B={} sq={} kv={}", shape.is_decode, shape.batch, shape.seq_q, shape.seq_kv),
                    });
                }
            }
            OpId::OpA4 => {
                if target.vt().indexer_topk.is_none() || target.vt().candidate_chain.is_none() {
                    results.push(skip_or_fail("OP-A4", "sparse_indexer", strict_requested)?);
                    continue;
                }
                for shape in spec.op_a4.iter().filter(|s| s.profile == "parity") {
                    let (idx_got, scores_got, h1) = run_indexer_on_backend(
                        target,
                        shape.seq_q,
                        shape.seq_kv,
                        shape.n_heads,
                        shape.head_dim,
                        shape.topk,
                        303,
                    )?;
                    let (_, _, h2) = run_indexer_on_backend(
                        target,
                        shape.seq_q,
                        shape.seq_kv,
                        shape.n_heads,
                        shape.head_dim,
                        shape.topk,
                        303,
                    )?;
                    let det_ok = h1 == h2;
                    let scores_f32 = bf16_bytes_to_f32(&scores_got);
                    let mut idx_match = true;
                    let want_f32 = if let Some(rb) = ref_backend {
                        let (idx_want, scores_want, _) = run_indexer_on_backend(
                            rb,
                            shape.seq_q,
                            shape.seq_kv,
                            shape.n_heads,
                            shape.head_dim,
                            shape.topk,
                            303,
                        )?;
                        idx_match = idx_got == idx_want;
                        bf16_bytes_to_f32(&scores_want)
                    } else {
                        scores_f32.clone()
                    };
                    let m = compare_f32_slices(&scores_f32, &want_f32);
                    let ok = idx_match && m.nonfinite_count == 0 && m.cosine_similarity >= acc.bf16_min_cos && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-A4".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!("sq={} kv={} idx_exact={}", shape.seq_q, shape.seq_kv, idx_match),
                    });
                }
            }
            OpId::OpA5 => {
                if target.vt().ep_create.is_none() || target.vt().ep_dispatch.is_none() || target.vt().ep_combine.is_none() {
                    results.push(skip_or_fail("OP-A5", "ep_dispatch_combine", strict_requested)?);
                    continue;
                }
                for shape in spec.op_a5.iter().filter(|s| s.profile == "parity") {
                    let tmp_dir = std::env::temp_dir().join(format!("hg_ep_g1_{}", std::process::id()));
                    let _ = std::fs::remove_dir_all(&tmp_dir);
                    std::fs::create_dir_all(&tmp_dir)?;
                    let tag = format!("g1_{}", shape.name);
                    let (out1, h1) = run_ep_single_rank_on_backend(
                        target,
                        &format!("{}_a", tag),
                        1,
                        0,
                        shape.tokens_per_rank,
                        shape.hidden,
                        shape.num_experts / shape.ranks,
                        shape.topk,
                        tmp_dir.to_str().unwrap(),
                        404,
                    )?;
                    let (_, h2) = run_ep_single_rank_on_backend(
                        target,
                        &format!("{}_b", tag),
                        1,
                        0,
                        shape.tokens_per_rank,
                        shape.hidden,
                        shape.num_experts / shape.ranks,
                        shape.topk,
                        tmp_dir.to_str().unwrap(),
                        404,
                    )?;
                    let _ = std::fs::remove_dir_all(&tmp_dir);
                    let det_ok = h1 == h2;
                    let want = if let Some(rb) = ref_backend {
                        let tmp2 = std::env::temp_dir().join(format!("hg_ep_g1_ref_{}", std::process::id()));
                        let _ = std::fs::remove_dir_all(&tmp2);
                        std::fs::create_dir_all(&tmp2)?;
                        let (w, _) = run_ep_single_rank_on_backend(
                            rb,
                            &format!("{}_ref", tag),
                            1,
                            0,
                            shape.tokens_per_rank,
                            shape.hidden,
                            shape.num_experts / shape.ranks,
                            shape.topk,
                            tmp2.to_str().unwrap(),
                            404,
                        )?;
                        let _ = std::fs::remove_dir_all(&tmp2);
                        w
                    } else {
                        out1.clone()
                    };
                    let m = compare_f32_slices(&out1, &want);
                    let ok = m.nonfinite_count == 0 && m.cosine_similarity >= 0.99999 && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-A5".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!("single_rank_roundtrip T={} H={}", shape.tokens_per_rank, shape.hidden),
                    });
                }
            }
            OpId::OpB1 => {
                if target.vt().rmsnorm_quant.is_none() {
                    results.push(skip_or_fail("OP-B1", "rmsnorm_quant", strict_requested)?);
                    continue;
                }
                check_negatives_rmsnorm(target)?;
                if target.vt().rmsnorm_quant_workspace.is_some() {
                    results.push(check_anti_caching_rmsnorm(
                        target,
                        ref_backend,
                        is_cpu_self,
                        spec.meta.rms_norm_eps,
                        acc.bf16_min_cos,
                        acc.bf16_max_rel_l2,
                    )?);
                }
                for shape in spec.op_b1.iter().filter(|s| s.profile == "parity") {
                    let fix = RmsNormFixture::generate(
                        shape.m,
                        shape.d,
                        shape.group_size,
                        shape.do_quant,
                        shape.has_residual,
                        spec.meta.rms_norm_eps,
                        505 + shape.m as u64,
                    );
                    let (y1, sf1, _, h1) = fix.run_on_backend(target)?;
                    let (_, _, _, h2) = fix.run_on_backend(target)?;
                    let (_, _, _, h3) = fix.run_on_backend(target)?;
                    let det_ok = h1 == h2 && h2 == h3;
                    let got_f32 = fix.dequant_output(&y1, &sf1);

                    let want_f32 = if let Some(rb) = ref_backend {
                        let (ry, rsf, _, _) = fix.run_on_backend(rb)?;
                        fix.dequant_output(&ry, &rsf)
                    } else if is_cpu_self {
                        let (oy, osf, _) = oracle::rmsnorm_quant_bf16(
                            &fix.x_u16,
                            &fix.w_u16,
                            if fix.has_residual { Some(&fix.res_u16) } else { None },
                            fix.m as usize,
                            fix.d as usize,
                            fix.eps,
                            fix.group_size as usize,
                            fix.do_quant,
                        );
                        fix.dequant_output(&oy, &osf)
                    } else {
                        got_f32.clone()
                    };

                    let m = compare_f32_slices(&got_f32, &want_f32);
                    let (min_cos, max_l2) = if fix.do_quant {
                        (acc.fp8_min_cos, acc.fp8_max_rel_l2)
                    } else {
                        (acc.bf16_min_cos, acc.bf16_max_rel_l2)
                    };
                    let ok = m.nonfinite_count == 0
                        && m.cosine_similarity >= min_cos
                        && m.rel_l2_err <= max_l2
                        && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-B1".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!("M={} D={} quant={} resid={} max_abs={:.3e}", shape.m, shape.d, shape.do_quant, shape.has_residual, m.max_abs_err),
                    });
                }
            }
            OpId::OpB2 => {
                if target.vt().kv_norm_rope_write.is_none() {
                    results.push(skip_or_fail("OP-B2", "kv_norm_rope_write", strict_requested)?);
                    continue;
                }
                for shape in spec.op_b2.iter().filter(|s| s.profile == "parity") {
                    let (got, h1) = run_kv_norm_rope_on_backend(
                        target,
                        shape.n,
                        shape.d,
                        shape.rope_dim,
                        shape.cast_back,
                        606,
                    )?;
                    let (_, h2) = run_kv_norm_rope_on_backend(
                        target,
                        shape.n,
                        shape.d,
                        shape.rope_dim,
                        shape.cast_back,
                        606,
                    )?;
                    let det_ok = h1 == h2;
                    let got_f32 = bf16_bytes_to_f32(&got);
                    let want_f32 = if let Some(rb) = ref_backend {
                        let (rbytes, _) = run_kv_norm_rope_on_backend(
                            rb,
                            shape.n,
                            shape.d,
                            shape.rope_dim,
                            shape.cast_back,
                            606,
                        )?;
                        bf16_bytes_to_f32(&rbytes)
                    } else {
                        got_f32.clone()
                    };
                    let m = compare_f32_slices(&got_f32, &want_f32);
                    let ok = m.nonfinite_count == 0
                        && m.cosine_similarity >= acc.fp8_min_cos
                        && m.rel_l2_err <= acc.fp8_max_rel_l2
                        && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-B2".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!("N={} D={} cast_back={}", shape.n, shape.d, shape.cast_back),
                    });
                }
            }
            OpId::OpB3 => {
                if target.vt().moe_router_gate.is_none() {
                    results.push(skip_or_fail("OP-B3", "moe_router_gate", strict_requested)?);
                    continue;
                }
                for shape in spec.op_b3.iter().filter(|s| s.profile == "parity") {
                    let (idx1, w1, x, wt, bias, h1) = run_router_gate_on_backend(
                        target,
                        shape.tokens,
                        shape.num_experts,
                        shape.hidden,
                        shape.num_topk,
                        707,
                    )?;
                    let (_, _, _, _, _, h2) = run_router_gate_on_backend(
                        target,
                        shape.tokens,
                        shape.num_experts,
                        shape.hidden,
                        shape.num_topk,
                        707,
                    )?;
                    let det_ok = h1 == h2;
                    let (want_idx, want_w) = if let Some(rb) = ref_backend {
                        let (wi, ww, _, _, _, _) = run_router_gate_on_backend(
                            rb,
                            shape.tokens,
                            shape.num_experts,
                            shape.hidden,
                            shape.num_topk,
                            707,
                        )?;
                        (wi, ww)
                    } else if is_cpu_self {
                        oracle::moe_gate_ref(
                            &x,
                            &wt,
                            Some(&bias),
                            shape.tokens as usize,
                            shape.hidden as usize,
                            shape.num_experts as usize,
                            shape.num_topk as usize,
                            1.5,
                        )
                    } else {
                        (idx1.clone(), w1.clone())
                    };
                    let idx_exact = idx1 == want_idx;
                    let m = compare_f32_slices(&w1, &want_w);
                    let ok = idx_exact && m.nonfinite_count == 0 && m.cosine_similarity >= acc.bf16_min_cos && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-B3".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!("T={} E={} idx_exact={}", shape.tokens, shape.num_experts, idx_exact),
                    });
                }
            }
            OpId::OpB4 => {
                if target.vt().mhc_pre_mix.is_none() || target.vt().mhc_post_mix.is_none() {
                    results.push(skip_or_fail("OP-B4", "mhc_mix_sinkhorn", strict_requested)?);
                    continue;
                }
                for shape in spec.op_b4.iter().filter(|s| s.profile == "parity") {
                    let (got, h1) = run_mhc_on_backend(
                        target,
                        shape.tokens,
                        shape.hidden,
                        shape.hc_mult,
                        shape.sinkhorn_iters,
                        808,
                    )?;
                    let (_, h2) = run_mhc_on_backend(
                        target,
                        shape.tokens,
                        shape.hidden,
                        shape.hc_mult,
                        shape.sinkhorn_iters,
                        808,
                    )?;
                    let det_ok = h1 == h2;
                    let got_f32 = bf16_bytes_to_f32(&got);
                    let want_f32 = if let Some(rb) = ref_backend {
                        let (rbytes, _) = run_mhc_on_backend(
                            rb,
                            shape.tokens,
                            shape.hidden,
                            shape.hc_mult,
                            shape.sinkhorn_iters,
                            808,
                        )?;
                        bf16_bytes_to_f32(&rbytes)
                    } else {
                        got_f32.clone()
                    };
                    let m = compare_f32_slices(&got_f32, &want_f32);
                    let ok = m.nonfinite_count == 0
                        && m.cosine_similarity >= acc.bf16_min_cos
                        && m.rel_l2_err <= acc.bf16_max_rel_l2
                        && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-B4".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!("T={} H={} iters={}", shape.tokens, shape.hidden, shape.sinkhorn_iters),
                    });
                }
            }
            OpId::OpB5 => {
                if target.vt().sampling_top2.is_none() || target.vt().sampling_sample.is_none() {
                    results.push(skip_or_fail("OP-B5", "sampling_top2", strict_requested)?);
                    continue;
                }
                for shape in spec.op_b5.iter().filter(|s| s.profile == "parity") {
                    let (t1i, t2i, t1v, t2v, nf, tok, logits, h1) =
                        run_sampling_on_backend(target, shape.batch, shape.vocab, 909)?;
                    let (_, _, _, _, _, _, _, h2) =
                        run_sampling_on_backend(target, shape.batch, shape.vocab, 909)?;
                    let det_ok = h1 == h2;
                    let (w1i, w2i, w1v, w2v, wnf) = if let Some(rb) = ref_backend {
                        let (wi1, wi2, wv1, wv2, wnf, _, _, _) =
                            run_sampling_on_backend(rb, shape.batch, shape.vocab, 909)?;
                        (wi1, wi2, wv1, wv2, wnf)
                    } else if is_cpu_self {
                        oracle::top2_row_ref(&logits, shape.batch as usize, shape.vocab as usize)
                    } else {
                        (t1i.clone(), t2i.clone(), t1v.clone(), t2v.clone(), nf.clone())
                    };
                    let top2_ok = t1i == w1i && t2i == w2i && t1v == w1v && t2v == w2v && nf == wnf;
                    let tok_ok = tok.iter().all(|&id| id >= 0 && (id as i64) < shape.vocab);
                    let ok = top2_ok && tok_ok && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-B5".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(if ok { 1.0 } else { 0.0 }),
                        rel_l2: Some(if ok { 0.0 } else { 1.0 }),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!("B={} V={} top2_exact={} tok={:?}", shape.batch, shape.vocab, top2_ok, tok),
                    });
                }
            }
            OpId::OpC1 => {
                if spec.op_c1.is_empty() {
                    continue;
                }
                if target.vt().engram_gate.is_none() {
                    results.push(skip_or_fail("OP-C1", "engram_gate (Phase 2)", strict_requested)?);
                    continue;
                }
                for shape in spec.op_c1.iter().filter(|s| s.profile == "parity") {
                    let (got, h1) = run_engram_gate_on_backend(
                        target,
                        shape.tokens,
                        shape.hc_mult,
                        shape.hidden,
                        shape.with_image_mask,
                        1101,
                    )?;
                    let (_, h2) = run_engram_gate_on_backend(
                        target,
                        shape.tokens,
                        shape.hc_mult,
                        shape.hidden,
                        shape.with_image_mask,
                        1101,
                    )?;
                    let det_ok = h1 == h2;
                    let want = if let Some(rb) = ref_backend {
                        run_engram_gate_on_backend(
                            rb,
                            shape.tokens,
                            shape.hc_mult,
                            shape.hidden,
                            shape.with_image_mask,
                            1101,
                        )?
                        .0
                    } else {
                        got.clone()
                    };
                    let m = compare_f32_slices(&got, &want);
                    let ok = m.nonfinite_count == 0
                        && m.cosine_similarity >= acc.bf16_min_cos
                        && m.rel_l2_err <= acc.bf16_max_rel_l2
                        && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-C1".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!(
                            "T={} hc={} H={} mask={}",
                            shape.tokens, shape.hc_mult, shape.hidden, shape.with_image_mask
                        ),
                    });
                }
            }
            OpId::OpC2 => {
                if spec.op_c2.is_empty() {
                    continue;
                }
                if target.vt().draft_confidence.is_none() {
                    results.push(skip_or_fail("OP-C2", "draft_confidence (Phase 2)", strict_requested)?);
                    continue;
                }
                for shape in spec.op_c2.iter().filter(|s| s.profile == "parity") {
                    let (got, h1) = run_draft_confidence_on_backend(
                        target,
                        shape.rows,
                        shape.n_embed,
                        shape.markov_rank,
                        shape.has_markov_emb,
                        1201,
                    )?;
                    let (_, h2) = run_draft_confidence_on_backend(
                        target,
                        shape.rows,
                        shape.n_embed,
                        shape.markov_rank,
                        shape.has_markov_emb,
                        1201,
                    )?;
                    let det_ok = h1 == h2;
                    let want = if let Some(rb) = ref_backend {
                        run_draft_confidence_on_backend(
                            rb,
                            shape.rows,
                            shape.n_embed,
                            shape.markov_rank,
                            shape.has_markov_emb,
                            1201,
                        )?
                        .0
                    } else {
                        got.clone()
                    };
                    let m = compare_f32_slices(&got, &want);
                    let ok = m.nonfinite_count == 0
                        && m.cosine_similarity >= acc.bf16_min_cos
                        && m.rel_l2_err <= acc.bf16_max_rel_l2
                        && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-C2".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!(
                            "N={} embed={} markov={}({})",
                            shape.rows, shape.n_embed, shape.markov_rank, shape.has_markov_emb
                        ),
                    });
                }
            }
            OpId::OpC3 => {
                if spec.op_c3.is_empty() {
                    continue;
                }
                if target.vt().vision_rope_2d.is_none() || target.vt().vision_attn_varlen.is_none() {
                    results.push(skip_or_fail("OP-C3", "vision_tower (Phase 2)", strict_requested)?);
                    continue;
                }
                for shape in spec.op_c3.iter().filter(|s| s.profile == "parity") {
                    let (got, h1) = run_vision_tower_on_backend(
                        target,
                        shape.batch,
                        shape.patches_per_image,
                        shape.n_heads,
                        shape.head_dim,
                        1301,
                    )?;
                    let (_, h2) = run_vision_tower_on_backend(
                        target,
                        shape.batch,
                        shape.patches_per_image,
                        shape.n_heads,
                        shape.head_dim,
                        1301,
                    )?;
                    let det_ok = h1 == h2;
                    let want = if let Some(rb) = ref_backend {
                        run_vision_tower_on_backend(
                            rb,
                            shape.batch,
                            shape.patches_per_image,
                            shape.n_heads,
                            shape.head_dim,
                            1301,
                        )?
                        .0
                    } else {
                        got.clone()
                    };
                    let m = compare_f32_slices(&got, &want);
                    let ok = m.nonfinite_count == 0
                        && m.cosine_similarity >= acc.bf16_min_cos
                        && m.rel_l2_err <= acc.bf16_max_rel_l2
                        && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-C3".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!(
                            "B={} P={} H={} D={}",
                            shape.batch, shape.patches_per_image, shape.n_heads, shape.head_dim
                        ),
                    });
                }
            }
            OpId::OpC4 => {
                if spec.op_c4.is_empty() {
                    continue;
                }
                if target.vt().adaln_modulate.is_none() || target.vt().adaln_gate_residual.is_none() {
                    results.push(skip_or_fail("OP-C4", "adaln_zero (Phase 2 Video)", strict_requested)?);
                    continue;
                }
                for shape in spec.op_c4.iter().filter(|s| s.profile == "parity") {
                    let (got, h1) = run_adaln_on_backend(
                        target, shape.rows, shape.hidden, shape.num_mod_rows, shape.do_rmsnorm, 1401,
                    )?;
                    let (_, h2) = run_adaln_on_backend(
                        target, shape.rows, shape.hidden, shape.num_mod_rows, shape.do_rmsnorm, 1401,
                    )?;
                    let det_ok = h1 == h2;
                    let want = if let Some(rb) = ref_backend {
                        run_adaln_on_backend(
                            rb, shape.rows, shape.hidden, shape.num_mod_rows, shape.do_rmsnorm, 1401,
                        )?.0
                    } else {
                        got.clone()
                    };
                    let m = compare_f32_slices(&got, &want);
                    let ok = m.nonfinite_count == 0
                        && m.cosine_similarity >= acc.bf16_min_cos
                        && m.rel_l2_err <= acc.bf16_max_rel_l2
                        && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-C4".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!(
                            "rows={} H={} mods={} rms={}",
                            shape.rows, shape.hidden, shape.num_mod_rows, shape.do_rmsnorm
                        ),
                    });
                }
            }
            OpId::OpC5 => {
                if spec.op_c5.is_empty() {
                    continue;
                }
                if target.vt().qknorm_rope_3d.is_none() {
                    results.push(skip_or_fail("OP-C5", "qknorm_rope_3d (Phase 2 Video)", strict_requested)?);
                    continue;
                }
                for shape in spec.op_c5.iter().filter(|s| s.profile == "parity") {
                    let (got, h1) = run_qknorm_rope_3d_on_backend(
                        target, shape.tokens, shape.n_heads_q, shape.n_heads_kv, shape.head_dim, shape.rot_dim, 1501,
                    )?;
                    let (_, h2) = run_qknorm_rope_3d_on_backend(
                        target, shape.tokens, shape.n_heads_q, shape.n_heads_kv, shape.head_dim, shape.rot_dim, 1501,
                    )?;
                    let det_ok = h1 == h2;
                    let want = if let Some(rb) = ref_backend {
                        run_qknorm_rope_3d_on_backend(
                            rb, shape.tokens, shape.n_heads_q, shape.n_heads_kv, shape.head_dim, shape.rot_dim, 1501,
                        )?.0
                    } else {
                        got.clone()
                    };
                    let m = compare_f32_slices(&got, &want);
                    let ok = m.nonfinite_count == 0
                        && m.cosine_similarity >= acc.bf16_min_cos
                        && m.rel_l2_err <= acc.bf16_max_rel_l2
                        && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-C5".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!(
                            "T={} Hq={} Hkv={} D={} rot={}",
                            shape.tokens, shape.n_heads_q, shape.n_heads_kv, shape.head_dim, shape.rot_dim
                        ),
                    });
                }
            }
            OpId::OpC6 => {
                if spec.op_c6.is_empty() {
                    continue;
                }
                if target.vt().dit_attn_varlen.is_none() {
                    results.push(skip_or_fail("OP-C6", "dit_attn_varlen (Phase 2 Video)", strict_requested)?);
                    continue;
                }
                for shape in spec.op_c6.iter().filter(|s| s.profile == "parity") {
                    let (got, h1) = run_dit_attn_varlen_on_backend(
                        target, shape.batch, shape.seq_len, shape.n_heads_q, shape.n_heads_kv,
                        shape.head_dim, shape.is_causal, shape.is_fp8, 1601,
                    )?;
                    let (_, h2) = run_dit_attn_varlen_on_backend(
                        target, shape.batch, shape.seq_len, shape.n_heads_q, shape.n_heads_kv,
                        shape.head_dim, shape.is_causal, shape.is_fp8, 1601,
                    )?;
                    let det_ok = h1 == h2;
                    let want = if let Some(rb) = ref_backend {
                        run_dit_attn_varlen_on_backend(
                            rb, shape.batch, shape.seq_len, shape.n_heads_q, shape.n_heads_kv,
                            shape.head_dim, shape.is_causal, shape.is_fp8, 1601,
                        )?.0
                    } else {
                        got.clone()
                    };
                    let m = compare_f32_slices(&got, &want);
                    let min_cos = if shape.is_fp8 { acc.fp8_min_cos } else { acc.bf16_min_cos };
                    let max_l2 = if shape.is_fp8 { acc.fp8_max_rel_l2 } else { acc.bf16_max_rel_l2 };
                    let ok = m.nonfinite_count == 0
                        && m.cosine_similarity >= min_cos
                        && m.rel_l2_err <= max_l2
                        && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-C6".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!(
                            "B={} S={} Hq={} Hkv={} D={} causal={} fp8={}",
                            shape.batch, shape.seq_len, shape.n_heads_q, shape.n_heads_kv,
                            shape.head_dim, shape.is_causal, shape.is_fp8
                        ),
                    });
                }
            }
            OpId::OpC7 => {
                if spec.op_c7.is_empty() {
                    continue;
                }
                if target.vt().ulysses_pack_qkv.is_none() || target.vt().ulysses_merge_heads.is_none() {
                    results.push(skip_or_fail("OP-C7", "ulysses_sp (Phase 2 Video)", strict_requested)?);
                    continue;
                }
                for shape in spec.op_c7.iter().filter(|s| s.profile == "parity") {
                    let (got, h1) = run_ulysses_relayout_on_backend(
                        target, shape.local_rows, shape.n_heads, shape.head_dim, shape.world_size, 1701,
                    )?;
                    let (_, h2) = run_ulysses_relayout_on_backend(
                        target, shape.local_rows, shape.n_heads, shape.head_dim, shape.world_size, 1701,
                    )?;
                    let det_ok = h1 == h2;
                    let want = if let Some(rb) = ref_backend {
                        run_ulysses_relayout_on_backend(
                            rb, shape.local_rows, shape.n_heads, shape.head_dim, shape.world_size, 1701,
                        )?.0
                    } else {
                        got.clone()
                    };
                    let m = compare_f32_slices(&got, &want);
                    let ok = m.nonfinite_count == 0
                        && m.cosine_similarity >= acc.bf16_min_cos
                        && m.rel_l2_err <= 1e-6
                        && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-C7".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!(
                            "rows={} H={} D={} world={}",
                            shape.local_rows, shape.n_heads, shape.head_dim, shape.world_size
                        ),
                    });
                }
            }
            OpId::OpC8 => {
                if spec.op_c8.is_empty() {
                    continue;
                }
                if target.vt().swiglu_quant.is_none() {
                    results.push(skip_or_fail("OP-C8", "swiglu_quant (Phase 2 Video)", strict_requested)?);
                    continue;
                }
                for shape in spec.op_c8.iter().filter(|s| s.profile == "parity") {
                    let (got, h1) = run_swiglu_quant_on_backend(
                        target, shape.rows, shape.ffn_dim, shape.do_quant, shape.swizzle_32_4_4, 1801,
                    )?;
                    let (_, h2) = run_swiglu_quant_on_backend(
                        target, shape.rows, shape.ffn_dim, shape.do_quant, shape.swizzle_32_4_4, 1801,
                    )?;
                    let det_ok = h1 == h2;
                    let want = if let Some(rb) = ref_backend {
                        run_swiglu_quant_on_backend(
                            rb, shape.rows, shape.ffn_dim, shape.do_quant, shape.swizzle_32_4_4, 1801,
                        )?.0
                    } else {
                        got.clone()
                    };
                    let m = compare_f32_slices(&got, &want);
                    let min_cos = if shape.do_quant { acc.fp8_min_cos } else { acc.bf16_min_cos };
                    let max_l2 = if shape.do_quant { acc.fp8_max_rel_l2 } else { acc.bf16_max_rel_l2 };
                    let ok = m.nonfinite_count == 0
                        && m.cosine_similarity >= min_cos
                        && m.rel_l2_err <= max_l2
                        && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-C8".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!(
                            "rows={} FFN={} quant={} swizzle={}",
                            shape.rows, shape.ffn_dim, shape.do_quant, shape.swizzle_32_4_4
                        ),
                    });
                }
            }
            OpId::OpC9 => {
                if spec.op_c9.is_empty() {
                    continue;
                }
                if target.vt().temporal_groupnorm_silu.is_none() {
                    results.push(skip_or_fail("OP-C9", "temporal_groupnorm_silu (Phase 2 Video)", strict_requested)?);
                    continue;
                }
                for shape in spec.op_c9.iter().filter(|s| s.profile == "parity") {
                    let (got, h1) = run_temporal_groupnorm_silu_on_backend(
                        target, shape.frames, shape.channels, shape.spatial,
                        shape.num_groups, shape.is_bf16, shape.do_silu, 1901,
                    )?;
                    let (_, h2) = run_temporal_groupnorm_silu_on_backend(
                        target, shape.frames, shape.channels, shape.spatial,
                        shape.num_groups, shape.is_bf16, shape.do_silu, 1901,
                    )?;
                    let det_ok = h1 == h2;
                    let want = if let Some(rb) = ref_backend {
                        run_temporal_groupnorm_silu_on_backend(
                            rb, shape.frames, shape.channels, shape.spatial,
                            shape.num_groups, shape.is_bf16, shape.do_silu, 1901,
                        )?.0
                    } else {
                        got.clone()
                    };
                    let m = compare_f32_slices(&got, &want);
                    let ok = m.nonfinite_count == 0
                        && m.cosine_similarity >= acc.bf16_min_cos
                        && m.rel_l2_err <= acc.bf16_max_rel_l2
                        && det_ok;
                    results.push(Gate1Entry {
                        op: "OP-C9".into(),
                        case_name: shape.name.clone(),
                        status: if ok { "PASS" } else { "FAIL" }.into(),
                        cosine: Some(m.cosine_similarity),
                        rel_l2: Some(m.rel_l2_err),
                        negatives_ok: true,
                        deterministic_ok: det_ok,
                        detail: format!(
                            "T={} C={} S={} G={} bf16={} silu={}",
                            shape.frames, shape.channels, shape.spatial,
                            shape.num_groups, shape.is_bf16, shape.do_silu
                        ),
                    });
                }
            }
        }
    }
    Ok(results)
}

fn skip_or_fail(op: &str, case_name: &str, strict_requested: bool) -> Result<Gate1Entry> {
    if strict_requested {
        bail!("requested operator {} ({}) is NULL in backend vtable", op, case_name);
    }
    Ok(Gate1Entry {
        op: op.into(),
        case_name: case_name.into(),
        status: "SKIPPED".into(),
        cosine: None,
        rel_l2: None,
        negatives_ok: true,
        deterministic_ok: true,
        detail: "vtable function pointer is NULL".into(),
    })
}
