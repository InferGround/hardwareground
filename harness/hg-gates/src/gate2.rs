//! Gate 2: System compliance checks (zero hot-path malloc, async launch < 20us,
//! Graph Capture & 100x Replay, 8-process EP8 concurrency, and ldd dependency gate)
//! across all Phase 1 operator groups (`OP-A1..A5`, `OP-B1..B5`).

use anyhow::{bail, Context, Result};
use hg_abi_sys::*;
use serde::Serialize;
use std::path::Path;
use std::process::Command;
use std::ptr;
use std::time::Instant;

use crate::math::{
    f32_slice_to_bytes, i32_slice_to_bytes, sha256_bytes, u16_slice_to_bytes, Rng,
};
use crate::ops_data::{
    make_moe_fixture, maybe_repack_weight, vec_to_bf16_bytes, GemmNtFixture, MoeQuantFixture, OpId,
    RmsNormFixture,
};
use crate::spec::SpecConfig;

#[derive(Debug, Clone, Serialize)]
pub struct Gate2Entry {
    pub check: String,
    pub status: String, // "PASS", "FAIL", "SKIPPED"
    pub mem_delta_bytes: Option<i64>,
    pub host_launch_us: Option<f64>,
    pub graph_match: Option<bool>,
    pub detail: String,
}

fn skipped_entry(label: &str, reason: &str) -> Gate2Entry {
    Gate2Entry {
        check: label.into(),
        status: "SKIPPED".into(),
        mem_delta_bytes: None,
        host_launch_us: None,
        graph_match: None,
        detail: reason.into(),
    }
}

fn run_sys_compliance_harness<F>(
    backend: &LoadedBackend,
    spec: &SpecConfig,
    label: &str,
    stream: &Stream<'_>,
    out_buf: &DeviceBuffer<'_>,
    out_bytes_len: usize,
    mut launch: F,
) -> Result<Gate2Entry>
where
    F: FnMut() -> Result<()>,
{
    // Warmup before memory-delta & async latency measurement.
    launch()?;
    stream.sync()?;

    let mut eager_bytes = vec![0u8; out_bytes_len];
    backend.memcpy_d2h_sync(&mut eager_bytes, out_buf, stream)?;
    let eager_hash = sha256_bytes(&eager_bytes);

    let (free_before, _) = backend.mem_info()?;
    let n_async = if backend.caps.is_reference_cpu != 0 { 5 } else { 100 };
    let t0 = Instant::now();
    for _ in 0..n_async {
        launch()?;
    }
    let host_elapsed_us = (t0.elapsed().as_secs_f64() * 1e6) / (n_async as f64);
    stream.sync()?;
    let (free_after, _) = backend.mem_info()?;
    let mem_delta = (free_before as i64) - (free_after as i64);

    let mut graph_match = None;
    if backend.caps.supports_graph != 0 {
        let gexec = GraphExec::capture_one(stream, || launch())?;
        backend.zero_device_buf(out_buf, stream)?;
        for _ in 0..spec.gates.system.graph_replays {
            gexec.launch(stream)?;
        }
        stream.sync()?;
        let mut graph_bytes = vec![0u8; out_bytes_len];
        backend.memcpy_d2h_sync(&mut graph_bytes, out_buf, stream)?;
        graph_match = Some(sha256_bytes(&graph_bytes) == eager_hash);
    }

    let async_ok = backend.caps.is_reference_cpu != 0
        || host_elapsed_us < spec.gates.system.max_host_launch_us;
    let mem_ok = mem_delta == 0;
    let g_ok = graph_match.unwrap_or(true);
    let ok = async_ok && mem_ok && g_ok;

    Ok(Gate2Entry {
        check: label.into(),
        status: if ok { "PASS" } else { "FAIL" }.into(),
        mem_delta_bytes: Some(mem_delta),
        host_launch_us: Some(host_elapsed_us),
        graph_match,
        detail: format!(
            "mem_delta={}B host_launch={:.2}us graph_match={:?}",
            mem_delta, host_elapsed_us, graph_match
        ),
    })
}

pub fn check_ldd(backend_path: &Path, strict_b200: bool) -> Result<Gate2Entry> {
    let output = Command::new("ldd")
        .arg(backend_path)
        .output()
        .with_context(|| format!("failed to run ldd on {}", backend_path.display()))?;
    if !output.status.success() {
        bail!("ldd failed on {}", backend_path.display());
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let lower = text.to_ascii_lowercase();
    if lower.contains("libpython") || lower.contains("libtorch") || lower.contains("libc10") {
        return Ok(Gate2Entry {
            check: "ldd_dependencies".into(),
            status: "FAIL".into(),
            mem_delta_bytes: None,
            host_launch_us: None,
            graph_match: None,
            detail: "forbidden libpython/libtorch/libc10 dependency detected".into(),
        });
    }
    if strict_b200 {
        if lower.contains("libcublas") || lower.contains("libnccl") || lower.contains("libnvshmem") {
            return Ok(Gate2Entry {
                check: "ldd_b200_pure_source".into(),
                status: "FAIL".into(),
                mem_delta_bytes: None,
                host_launch_us: None,
                graph_match: None,
                detail: "forbidden libcublas/libnccl/libnvshmem dependency detected under strict-b200".into(),
            });
        }
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let lib = trimmed.split_whitespace().next().unwrap_or("");
            let allowed = lib.starts_with("linux-vdso.so")
                || lib.starts_with("/lib64/ld-linux-x86-64.so")
                || lib.starts_with("ld-linux-x86-64.so")
                || lib.starts_with("libcudart.so")
                || lib.starts_with("libcuda.so")
                || lib.starts_with("libnvrtc.so")
                || lib.starts_with("libstdc++.so")
                || lib.starts_with("libgcc_s.so")
                || lib.starts_with("libc.so")
                || lib.starts_with("libm.so")
                || lib.starts_with("libpthread.so")
                || lib.starts_with("libdl.so")
                || lib.starts_with("librt.so");
            if !allowed {
                return Ok(Gate2Entry {
                    check: "ldd_b200_pure_source".into(),
                    status: "FAIL".into(),
                    mem_delta_bytes: None,
                    host_launch_us: None,
                    graph_match: None,
                    detail: format!("non-whitelisted dependency: {}", lib),
                });
            }
        }
    }
    Ok(Gate2Entry {
        check: if strict_b200 {
            "ldd_b200_pure_source"
        } else {
            "ldd_dependencies"
        }
        .into(),
        status: "PASS".into(),
        mem_delta_bytes: None,
        host_launch_us: None,
        graph_match: None,
        detail: "zero libpython/libtorch dependencies".into(),
    })
}

fn check_gemm_system_compliance(
    backend: &LoadedBackend,
    spec: &SpecConfig,
    is_fp8: bool,
) -> Result<Gate2Entry> {
    let label = if is_fp8 { "OP-A1_fp8_sys" } else { "OP-A1_bf16_sys" };
    let Some(ws_fn) = backend.vt().gemm_nt_workspace else {
        return Ok(skipped_entry(label, "gemm_nt_workspace is NULL"));
    };
    let Some(run_fn) = backend.vt().gemm_nt else {
        return Ok(skipped_entry(label, "gemm_nt is NULL"));
    };

    let (m, n, k) = (32i64, 1280i64, 5120i64);
    let fix = GemmNtFixture::generate(m, n, k, is_fp8, 1234);
    let stream = backend.stream_create()?;
    let a_buf = backend.malloc(fix.a_bytes.len())?;
    let b_buf = backend.malloc(fix.b_bytes.len())?;
    let d_buf = backend.malloc((m * n * 2) as usize)?;
    backend.memcpy_h2d_sync(&a_buf, &fix.a_bytes, &stream)?;
    backend.memcpy_h2d_sync(&b_buf, &fix.b_bytes, &stream)?;
    backend.zero_device_buf(&d_buf, &stream)?;

    let sfa_buf = if is_fp8 {
        let b = backend.malloc(fix.sfa_bytes.len())?;
        backend.memcpy_h2d_sync(&b, &fix.sfa_bytes, &stream)?;
        Some(b)
    } else {
        None
    };
    let sfb_buf = if is_fp8 {
        let b = backend.malloc(fix.sfb_bytes.len())?;
        backend.memcpy_h2d_sync(&b, &fix.sfb_bytes, &stream)?;
        Some(b)
    } else {
        None
    };

    let dtype = if is_fp8 { HG_FP8_E4M3 } else { HG_BF16 };
    let mut ta = HgTensor::row_major_2d(a_buf.ptr, m, k, dtype);
    let mut tb = HgTensor::row_major_2d(b_buf.ptr, n, k, dtype);
    if is_fp8 {
        ta.scale_data = sfa_buf.as_ref().unwrap().ptr;
        ta.scale_ndim = 2;
        ta.scale_dtype = HG_UE8M0;
        ta.scale_shape[0] = m;
        ta.scale_shape[1] = k / 32;
        ta.scale_stride[0] = k / 32;
        ta.scale_stride[1] = 1;

        tb.scale_data = sfb_buf.as_ref().unwrap().ptr;
        tb.scale_ndim = 2;
        tb.scale_dtype = HG_UE8M0;
        tb.scale_shape[0] = (n + 31) / 32;
        tb.scale_shape[1] = k / 32;
        tb.scale_stride[0] = k / 32;
        tb.scale_stride[1] = 1;
    }
    let mut td = HgTensor::row_major_2d(d_buf.ptr, m, n, HG_BF16);
    let repacked = maybe_repack_weight(backend, &tb, HG_OP_GEMM_NT, &stream)?;
    let b_arg = repacked.as_ref().map_or(&tb, |r| &r.tensor);

    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&ta, b_arg, &td, &mut ws_bytes) }, "gemm_nt_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    run_sys_compliance_harness(backend, spec, label, &stream, &d_buf, (m * n * 2) as usize, || {
        backend.check(
            unsafe { run_fn(&ta, b_arg, &mut td, ws.ptr, ws.bytes, stream.ptr) },
            "gemm_nt",
        )
    })
}

fn check_moe_system_compliance(
    backend: &LoadedBackend,
    spec: &SpecConfig,
    quant_mode: Option<bool>,
) -> Result<Gate2Entry> {
    let label = match quant_mode {
        None => "OP-A2_bf16_sys",
        Some(false) => "OP-A2_fp8_sys",
        Some(true) => "OP-A2_mxfp4_sys",
    };
    let Some(ws_fn) = backend.vt().moe_grouped_gemm_workspace else {
        return Ok(skipped_entry(label, "moe_grouped_gemm_workspace is NULL"));
    };
    let Some(run_fn) = backend.vt().moe_grouped_gemm else {
        return Ok(skipped_entry(label, "moe_grouped_gemm is NULL"));
    };

    let (ne, tok, h, inter) = if backend.caps.is_reference_cpu != 0 {
        (4i64, 8i64, 128i64, 128i64)
    } else {
        (48i64, 48i64, 5120i64, 2304i64)
    };
    let stream = backend.stream_create()?;

    if let Some(is_mxfp4) = quant_mode {
        let fix = MoeQuantFixture::generate(ne, tok, h, inter, is_mxfp4, if is_mxfp4 { 2028 } else { 2027 });
        let ob = i32_slice_to_bytes(&fix.offsets);
        let x_buf = backend.malloc(fix.x_bytes.len())?;
        let sfx_buf = backend.malloc(fix.sfx_bytes.len())?;
        let w1_buf = backend.malloc(fix.w1_bytes.len())?;
        let sfw1_buf = backend.malloc(fix.sfw1_bytes.len())?;
        let w2_buf = backend.malloc(fix.w2_bytes.len())?;
        let sfw2_buf = backend.malloc(fix.sfw2_bytes.len())?;
        let off_buf = backend.malloc(ob.len())?;
        let out_bytes_len = (tok * h * 2) as usize;
        let out_buf = backend.malloc(out_bytes_len)?;
        backend.memcpy_h2d_sync(&x_buf, &fix.x_bytes, &stream)?;
        backend.memcpy_h2d_sync(&sfx_buf, &fix.sfx_bytes, &stream)?;
        backend.memcpy_h2d_sync(&w1_buf, &fix.w1_bytes, &stream)?;
        backend.memcpy_h2d_sync(&sfw1_buf, &fix.sfw1_bytes, &stream)?;
        backend.memcpy_h2d_sync(&w2_buf, &fix.w2_bytes, &stream)?;
        backend.memcpy_h2d_sync(&sfw2_buf, &fix.sfw2_bytes, &stream)?;
        backend.memcpy_h2d_sync(&off_buf, &ob, &stream)?;
        backend.zero_device_buf(&out_buf, &stream)?;

        let kb_h = h / 32;
        let kb_i = inter / 32;
        let w_dtype = if is_mxfp4 { HG_MXFP4 } else { HG_FP8_E4M3 };
        let w1_cols = if is_mxfp4 { h / 2 } else { h };
        let w2_cols = if is_mxfp4 { inter / 2 } else { inter };

        let mut tx = HgTensor::row_major_2d(x_buf.ptr, tok, h, HG_FP8_E4M3);
        tx.scale_data = sfx_buf.ptr;
        tx.scale_ndim = 2;
        tx.scale_dtype = HG_UE8M0;
        tx.scale_shape[0] = tok;
        tx.scale_shape[1] = kb_h;
        tx.scale_stride[0] = kb_h;
        tx.scale_stride[1] = 1;

        let mut tw1 = HgTensor::row_major_3d(w1_buf.ptr, ne, 2 * inter, w1_cols, w_dtype);
        tw1.scale_data = sfw1_buf.ptr;
        tw1.scale_ndim = 3;
        tw1.scale_dtype = HG_UE8M0;
        tw1.scale_shape[0] = ne;
        tw1.scale_shape[1] = 2 * inter;
        tw1.scale_shape[2] = kb_h;
        tw1.scale_stride[0] = 2 * inter * kb_h;
        tw1.scale_stride[1] = kb_h;
        tw1.scale_stride[2] = 1;

        let mut tw2 = HgTensor::row_major_3d(w2_buf.ptr, ne, h, w2_cols, w_dtype);
        tw2.scale_data = sfw2_buf.ptr;
        tw2.scale_ndim = 3;
        tw2.scale_dtype = HG_UE8M0;
        tw2.scale_shape[0] = ne;
        tw2.scale_shape[1] = h;
        tw2.scale_shape[2] = kb_i;
        tw2.scale_stride[0] = h * kb_i;
        tw2.scale_stride[1] = kb_i;
        tw2.scale_stride[2] = 1;

        let repacked1 = maybe_repack_weight(backend, &tw1, HG_OP_MOE_GROUPED_GEMM, &stream)?;
        let repacked2 = maybe_repack_weight(backend, &tw2, HG_OP_MOE_GROUPED_GEMM, &stream)?;
        let w1_arg = repacked1.as_ref().map_or(&tw1, |r| &r.tensor);
        let w2_arg = repacked2.as_ref().map_or(&tw2, |r| &r.tensor);

        let toff = HgTensor::row_major_1d(off_buf.ptr, ne + 1, HG_I32);
        let mut tout = HgTensor::row_major_2d(out_buf.ptr, tok, h, HG_BF16);

        let mut ws_bytes = 0usize;
        backend.check(
            unsafe { ws_fn(&tx, w1_arg, w2_arg, &toff, &tout, &mut ws_bytes) },
            "moe_grouped_gemm_workspace",
        )?;
        let ws = backend.malloc(ws_bytes)?;

        return run_sys_compliance_harness(backend, spec, label, &stream, &out_buf, out_bytes_len, || {
            backend.check(
                unsafe { run_fn(&tx, w1_arg, w2_arg, &toff, &mut tout, 10.0, ws.ptr, ws.bytes, stream.ptr) },
                "moe_grouped_gemm",
            )
        });
    }

    let (x_u16, w1_u16, w2_u16, offs_i32) = make_moe_fixture(ne, tok, h, inter, 2026);
    let xb = u16_slice_to_bytes(&x_u16);
    let w1b = u16_slice_to_bytes(&w1_u16);
    let w2b = u16_slice_to_bytes(&w2_u16);
    let offb = i32_slice_to_bytes(&offs_i32);
    let x_buf = backend.malloc(xb.len())?;
    let w1_buf = backend.malloc(w1b.len())?;
    let w2_buf = backend.malloc(w2b.len())?;
    let off_buf = backend.malloc(offb.len())?;
    let out_buf = backend.malloc(xb.len())?;
    backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
    backend.memcpy_h2d_sync(&w1_buf, &w1b, &stream)?;
    backend.memcpy_h2d_sync(&w2_buf, &w2b, &stream)?;
    backend.memcpy_h2d_sync(&off_buf, &offb, &stream)?;
    backend.zero_device_buf(&out_buf, &stream)?;

    let tx = HgTensor::row_major_2d(x_buf.ptr, tok, h, HG_BF16);
    let tw1 = HgTensor::row_major_3d(w1_buf.ptr, ne, 2 * inter, h, HG_BF16);
    let tw2 = HgTensor::row_major_3d(w2_buf.ptr, ne, h, inter, HG_BF16);
    let toff = HgTensor::row_major_1d(off_buf.ptr, ne + 1, HG_I32);
    let mut tout = HgTensor::row_major_2d(out_buf.ptr, tok, h, HG_BF16);

    let mut ws_bytes = 0usize;
    backend.check(
        unsafe { ws_fn(&tx, &tw1, &tw2, &toff, &tout, &mut ws_bytes) },
        "moe_grouped_gemm_workspace",
    )?;
    let ws = backend.malloc(ws_bytes)?;

    run_sys_compliance_harness(backend, spec, label, &stream, &out_buf, xb.len(), || {
        backend.check(
            unsafe { run_fn(&tx, &tw1, &tw2, &toff, &mut tout, 10.0, ws.ptr, ws.bytes, stream.ptr) },
            "moe_grouped_gemm",
        )
    })
}

fn check_mla_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-A3_sys";
    let Some(ws_fn) = backend.vt().mla_prefill_workspace else {
        return Ok(skipped_entry(label, "mla_prefill_workspace is NULL"));
    };
    let Some(run_fn) = backend.vt().mla_prefill else {
        return Ok(skipped_entry(label, "mla_prefill is NULL"));
    };

    let (sq, skv, hq, hd, rd, topk) = if backend.caps.is_reference_cpu != 0 {
        (2i64, 64i64, 4i64, 512i64, 64i64, 32i64)
    } else {
        (16i64, 512i64, 64i64, 512i64, 64i64, 128i64)
    };
    let mut rng = Rng::new(3031);
    let qb = vec_to_bf16_bytes(&(0..(sq * hq * hd) as usize).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<_>>());
    let kvb = vec_to_bf16_bytes(&(0..(skv * hd) as usize).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<_>>());
    let mut idx = vec![0i32; (sq * topk) as usize];
    for t in 0..(sq as usize) {
        for j in 0..(topk as usize) {
            idx[t * (topk as usize) + j] = ((t * 7 + j) % (skv as usize)) as i32;
        }
    }
    let idxb = i32_slice_to_bytes(&idx);
    let pos: Vec<i32> = (0..sq as i32).collect();
    let posb = i32_slice_to_bytes(&pos);
    let max_pos = (sq + 8) as usize;
    let mut cs = vec![0.0f32; max_pos * (rd as usize)];
    for p in 0..max_pos {
        for j in 0..(rd as usize / 2) {
            let ang = (p as f32) * (1.0f32 / (10000.0f32.powf((2 * j) as f32 / (rd as f32))));
            cs[p * (rd as usize) + j] = ang.cos();
            cs[p * (rd as usize) + (rd as usize / 2) + j] = ang.sin();
        }
    }
    let csb = f32_slice_to_bytes(&cs);

    let stream = backend.stream_create()?;
    let q_buf = backend.malloc(qb.len())?;
    let kv_buf = backend.malloc(kvb.len())?;
    let idx_buf = backend.malloc(idxb.len())?;
    let pos_buf = backend.malloc(posb.len())?;
    let cs_buf = backend.malloc(csb.len())?;
    let out_buf = backend.malloc(qb.len())?;
    let lse_buf = backend.malloc((sq * hq * 4) as usize)?;
    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&kv_buf, &kvb, &stream)?;
    backend.memcpy_h2d_sync(&idx_buf, &idxb, &stream)?;
    backend.memcpy_h2d_sync(&pos_buf, &posb, &stream)?;
    backend.memcpy_h2d_sync(&cs_buf, &csb, &stream)?;
    backend.zero_device_buf(&out_buf, &stream)?;

    let tq = HgTensor::row_major_3d(q_buf.ptr, sq, hq, hd, HG_BF16);
    let tkv = HgTensor::row_major_3d(kv_buf.ptr, skv, 1, hd, HG_BF16);
    let tidx = HgTensor::row_major_3d(idx_buf.ptr, sq, 1, topk, HG_I32);
    let tpos = HgTensor::row_major_1d(pos_buf.ptr, sq, HG_I32);
    let tcs = HgTensor::row_major_2d(cs_buf.ptr, max_pos as i64, rd, HG_F32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, sq, hq, hd, HG_BF16);
    let mut tlse = HgTensor::row_major_2d(lse_buf.ptr, sq, hq, HG_F32);

    let args = HgMlaArgs {
        q: &tq,
        kv: &tkv,
        indices: &tidx,
        topk_length: ptr::null(),
        page_table: ptr::null(),
        seq_lens: ptr::null(),
        cu_seqlens_q: ptr::null(),
        token_positions: &tpos,
        cos_sin_cache: &tcs,
        attn_sink: ptr::null(),
        out: &mut tout,
        softmax_lse: &mut tlse,
        sm_scale: (hd as f32).powf(-0.5),
        rms_norm_eps: spec.meta.rms_norm_eps,
        enable_q_norm: 1,
        sliding_window: 128,
        rope_dim: rd as i32,
        is_causal: 1,
        is_decode: 0,
        reserved: 0,
    };

    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "mla_prefill_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    run_sys_compliance_harness(backend, spec, label, &stream, &out_buf, qb.len(), || {
        backend.check(
            unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
            "mla_prefill",
        )
    })
}

fn check_indexer_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-A4_sys";
    let Some(ws_fn) = backend.vt().indexer_topk_workspace else {
        return Ok(skipped_entry(label, "indexer_topk_workspace is NULL"));
    };
    let Some(run_fn) = backend.vt().indexer_topk else {
        return Ok(skipped_entry(label, "indexer_topk is NULL"));
    };

    let (sq, skv, nh, hd, topk) = if backend.caps.is_reference_cpu != 0 {
        (2i64, 64i64, 8i64, 128i64, 16i32)
    } else {
        (8i64, 1024i64, 32i64, 128i64, 512i32)
    };
    let mut rng = Rng::new(4041);
    let qb = vec_to_bf16_bytes(&(0..(sq * nh * hd) as usize).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<_>>());
    let kb = vec_to_bf16_bytes(&(0..(skv * hd) as usize).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<_>>());
    let wb = vec_to_bf16_bytes(&(0..(sq * nh) as usize).map(|_| rng.next_f32(0.1, 1.0)).collect::<Vec<_>>());
    let starts = vec![0i32; sq as usize];
    let ends = vec![skv as i32; sq as usize];

    let stream = backend.stream_create()?;
    let q_buf = backend.malloc(qb.len())?;
    let k_buf = backend.malloc(kb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let st_buf = backend.malloc(starts.len() * 4)?;
    let en_buf = backend.malloc(ends.len() * 4)?;
    let sc_buf = backend.malloc((sq * skv * 2) as usize)?;
    let out_buf = backend.malloc((sq * (topk as i64) * 4) as usize)?;
    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&k_buf, &kb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.memcpy_h2d_sync(&st_buf, &i32_slice_to_bytes(&starts), &stream)?;
    backend.memcpy_h2d_sync(&en_buf, &i32_slice_to_bytes(&ends), &stream)?;
    backend.zero_device_buf(&out_buf, &stream)?;

    let tq = HgTensor::row_major_3d(q_buf.ptr, sq, nh, hd, HG_BF16);
    let tk = HgTensor::row_major_2d(k_buf.ptr, skv, hd, HG_BF16);
    let tw = HgTensor::row_major_2d(w_buf.ptr, sq, nh, HG_BF16);
    let tst = HgTensor::row_major_1d(st_buf.ptr, sq, HG_I32);
    let ten = HgTensor::row_major_1d(en_buf.ptr, sq, HG_I32);
    let mut tsc = HgTensor::row_major_2d(sc_buf.ptr, sq, skv, HG_BF16);
    let mut tout = HgTensor::row_major_2d(out_buf.ptr, sq, topk as i64, HG_I32);

    let args = HgIndexerArgs {
        q: &tq,
        k: &tk,
        weights: &tw,
        cu_seq_len_k_start: &tst,
        cu_seq_len_k_end: &ten,
        scores: &mut tsc,
        topk_indices: &mut tout,
        top_k: topk,
        reserved: 0,
        softmax_scale: (hd as f32).powf(-0.5),
        head_scale: 1.0 / (nh as f32),
    };

    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "indexer_topk_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    run_sys_compliance_harness(
        backend,
        spec,
        label,
        &stream,
        &out_buf,
        (sq * (topk as i64) * 4) as usize,
        || {
            backend.check(
                unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
                "indexer_topk",
            )
        },
    )
}

fn check_rmsnorm_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-B1_sys";
    let Some(ws_fn) = backend.vt().rmsnorm_quant_workspace else {
        return Ok(skipped_entry(label, "rmsnorm_quant_workspace is NULL"));
    };
    let Some(run_fn) = backend.vt().rmsnorm_quant else {
        return Ok(skipped_entry(label, "rmsnorm_quant is NULL"));
    };

    let fix = RmsNormFixture::generate(32, 5120, 32, true, true, spec.meta.rms_norm_eps, 2025);
    let stream = backend.stream_create()?;
    let xb = u16_slice_to_bytes(&fix.x_u16);
    let wb = u16_slice_to_bytes(&fix.w_u16);
    let rb = u16_slice_to_bytes(&fix.res_u16);

    let x_buf = backend.malloc(xb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let r_buf = backend.malloc(rb.len())?;
    let ro_buf = backend.malloc(xb.len())?;
    let yo_buf = backend.malloc(xb.len())?;
    let y_buf = backend.malloc((fix.m * fix.d) as usize)?;
    let groups = (fix.d / (fix.group_size as i64)) as usize;
    let sf_buf = backend.malloc((fix.m as usize) * groups)?;

    backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.memcpy_h2d_sync(&r_buf, &rb, &stream)?;
    backend.zero_device_buf(&y_buf, &stream)?;
    backend.zero_device_buf(&sf_buf, &stream)?;

    let tx = HgTensor::row_major_2d(x_buf.ptr, fix.m, fix.d, HG_BF16);
    let tw = HgTensor::row_major_1d(w_buf.ptr, fix.d, HG_BF16);
    let tres = HgTensor::row_major_2d(r_buf.ptr, fix.m, fix.d, HG_BF16);
    let mut tro = HgTensor::row_major_2d(ro_buf.ptr, fix.m, fix.d, HG_BF16);
    let mut tyo = HgTensor::row_major_2d(yo_buf.ptr, fix.m, fix.d, HG_BF16);
    let mut ty = HgTensor::row_major_2d(y_buf.ptr, fix.m, fix.d, HG_FP8_E4M3);
    ty.scale_data = sf_buf.ptr;
    ty.scale_ndim = 2;
    ty.scale_dtype = HG_UE8M0;
    ty.scale_shape[0] = fix.m;
    ty.scale_shape[1] = groups as i64;
    ty.scale_stride[0] = groups as i64;
    ty.scale_stride[1] = 1;

    let args = HgRmsnormQuantArgs {
        x: &tx,
        w: &tw,
        residual: &tres,
        y: &mut ty,
        residual_out: &mut tro,
        y_origin: &mut tyo,
        eps: fix.eps,
        out_scale: 1.0,
        group_size: fix.group_size,
        round_sf_ue8m0: 1,
    };

    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "rmsnorm_quant_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    run_sys_compliance_harness(backend, spec, label, &stream, &y_buf, (fix.m * fix.d) as usize, || {
        backend.check(
            unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
            "rmsnorm_quant",
        )
    })
}

fn check_kv_norm_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-B2_sys";
    let Some(ws_fn) = backend.vt().kv_norm_rope_write_workspace else {
        return Ok(skipped_entry(label, "kv_norm_rope_write_workspace is NULL"));
    };
    let Some(run_fn) = backend.vt().kv_norm_rope_write else {
        return Ok(skipped_entry(label, "kv_norm_rope_write is NULL"));
    };

    let (n, d, rd) = (32i64, 512i64, 64i32);
    let mut rng = Rng::new(5051);
    let kvb = vec_to_bf16_bytes(&(0..(n * d) as usize).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<_>>());
    let wb = vec_to_bf16_bytes(&(0..d as usize).map(|_| rng.next_f32(0.5, 1.5)).collect::<Vec<_>>());
    let pos: Vec<i32> = (0..n as i32).collect();
    let max_pos = (n + 8) as usize;
    let mut cs = vec![0.0f32; max_pos * (rd as usize)];
    for p in 0..max_pos {
        for j in 0..(rd as usize / 2) {
            let ang = (p as f32) * 0.01f32 * ((j + 1) as f32);
            cs[p * (rd as usize) + j] = ang.cos();
            cs[p * (rd as usize) + (rd as usize / 2) + j] = ang.sin();
        }
    }
    let slots: Vec<i32> = (0..n as i32).collect();
    let block_size = 64i64;
    let blocks = (n + block_size - 1) / block_size;

    let stream = backend.stream_create()?;
    let kv_buf = backend.malloc(kvb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let pos_buf = backend.malloc(pos.len() * 4)?;
    let cs_buf = backend.malloc(cs.len() * 4)?;
    let out_buf = backend.malloc(kvb.len())?;
    let cache_buf = backend.malloc((blocks * block_size * 528) as usize)?;
    let slot_buf = backend.malloc(slots.len() * 4)?;
    backend.memcpy_h2d_sync(&kv_buf, &kvb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.memcpy_h2d_sync(&pos_buf, &i32_slice_to_bytes(&pos), &stream)?;
    backend.memcpy_h2d_sync(&cs_buf, &f32_slice_to_bytes(&cs), &stream)?;
    backend.memcpy_h2d_sync(&slot_buf, &i32_slice_to_bytes(&slots), &stream)?;
    backend.zero_device_buf(&out_buf, &stream)?;
    backend.zero_device_buf(&cache_buf, &stream)?;

    let tkv = HgTensor::row_major_3d(kv_buf.ptr, n, 1, d, HG_BF16);
    let tw = HgTensor::row_major_1d(w_buf.ptr, d, HG_BF16);
    let tpos = HgTensor::row_major_1d(pos_buf.ptr, n, HG_I32);
    let tcs = HgTensor::row_major_2d(cs_buf.ptr, max_pos as i64, rd as i64, HG_F32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, n, 1, d, HG_BF16);
    let mut tcache = HgTensor::row_major_3d(cache_buf.ptr, blocks, block_size, 528, HG_U8);
    let tslot = HgTensor::row_major_1d(slot_buf.ptr, n, HG_I32);

    let args = HgKvNormRopeArgs {
        kv: &tkv,
        weight: &tw,
        positions: &tpos,
        cos_sin_cache: &tcs,
        out: &mut tout,
        kv_cache: &mut tcache,
        slot_mapping: &tslot,
        norm_eps: spec.meta.rms_norm_eps,
        rope_dim: rd,
        rope_offset: (d as i32) - rd,
        cast_back: 1,
        group_size: 32,
        reserved: 0,
    };

    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "kv_norm_rope_write_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    run_sys_compliance_harness(backend, spec, label, &stream, &out_buf, kvb.len(), || {
        backend.check(
            unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
            "kv_norm_rope_write",
        )
    })
}

fn check_router_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-B3_sys";
    let Some(ws_fn) = backend.vt().moe_router_gate_workspace else {
        return Ok(skipped_entry(label, "moe_router_gate_workspace is NULL"));
    };
    let Some(run_fn) = backend.vt().moe_router_gate else {
        return Ok(skipped_entry(label, "moe_router_gate is NULL"));
    };

    let (t, e, h, k) = if backend.caps.is_reference_cpu != 0 {
        (4i64, 32i64, 128i64, 6i32)
    } else {
        (32i64, 384i64, 5120i64, 6i32)
    };
    let mut rng = Rng::new(6061);
    let xb = vec_to_bf16_bytes(&(0..(t * h) as usize).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<_>>());
    let wb = vec_to_bf16_bytes(&(0..(e * h) as usize).map(|_| rng.next_f32(-0.2, 0.2)).collect::<Vec<_>>());
    let bias: Vec<f32> = (0..e as usize).map(|_| rng.next_f32(-0.1, 0.1)).collect();

    let stream = backend.stream_create()?;
    let x_buf = backend.malloc(xb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let b_buf = backend.malloc(bias.len() * 4)?;
    let idx_buf = backend.malloc((t * (k as i64) * 4) as usize)?;
    let wt_buf = backend.malloc((t * (k as i64) * 4) as usize)?;
    backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.memcpy_h2d_sync(&b_buf, &f32_slice_to_bytes(&bias), &stream)?;
    backend.zero_device_buf(&wt_buf, &stream)?;

    let tx = HgTensor::row_major_2d(x_buf.ptr, t, h, HG_BF16);
    let tw = HgTensor::row_major_2d(w_buf.ptr, e, h, HG_BF16);
    let tb = HgTensor::row_major_1d(b_buf.ptr, e, HG_F32);
    let mut tidx = HgTensor::row_major_2d(idx_buf.ptr, t, k as i64, HG_I32);
    let mut twt = HgTensor::row_major_2d(wt_buf.ptr, t, k as i64, HG_F32);

    let args = HgMoeGateArgs {
        x: &tx,
        weight: &tw,
        bias: &tb,
        mask: ptr::null(),
        topk_idx: &mut tidx,
        topk_weights: &mut twt,
        expert_counts: ptr::null_mut(),
        permute_indices: ptr::null_mut(),
        num_topk: k,
        routed_scaling_factor: 2.5,
    };

    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "moe_router_gate_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    run_sys_compliance_harness(
        backend,
        spec,
        label,
        &stream,
        &wt_buf,
        (t * (k as i64) * 4) as usize,
        || {
            backend.check(
                unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
                "moe_router_gate",
            )
        },
    )
}

fn check_mhc_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-B4_sys";
    let Some(pre_ws) = backend.vt().mhc_pre_mix_workspace else {
        return Ok(skipped_entry(label, "mhc_pre_mix_workspace is NULL"));
    };
    let Some(pre_fn) = backend.vt().mhc_pre_mix else {
        return Ok(skipped_entry(label, "mhc_pre_mix is NULL"));
    };
    let Some(post_fn) = backend.vt().mhc_post_mix else {
        return Ok(skipped_entry(label, "mhc_post_mix is NULL"));
    };

    let (n, h) = (32i64, 5120i64);
    let mut rng = Rng::new(7071);
    let trb = vec_to_bf16_bytes(&(0..(n * 4 * h) as usize).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<_>>());
    let im: Vec<f32> = (0..(n * 24) as usize).map(|_| rng.next_f32(-0.2, 0.2)).collect();
    let sc = vec![0.1f32, 0.1f32, 0.1f32];
    let base: Vec<f32> = (0..24).map(|_| rng.next_f32(-0.1, 0.1)).collect();
    let loutb = vec_to_bf16_bytes(&(0..(n * h) as usize).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<_>>());

    let stream = backend.stream_create()?;
    let tr_buf = backend.malloc(trb.len())?;
    let im_buf = backend.malloc(im.len() * 4)?;
    let sc_buf = backend.malloc(12)?;
    let bs_buf = backend.malloc(24 * 4)?;
    let pre_buf = backend.malloc((n * 4 * 4) as usize)?;
    let post_buf = backend.malloc((n * 4 * 4) as usize)?;
    let comb_buf = backend.malloc((n * 16 * 4) as usize)?;
    let mix_buf = backend.malloc(loutb.len())?;
    let lout_buf = backend.malloc(loutb.len())?;
    let out_buf = backend.malloc(trb.len())?;

    backend.memcpy_h2d_sync(&tr_buf, &trb, &stream)?;
    backend.memcpy_h2d_sync(&im_buf, &f32_slice_to_bytes(&im), &stream)?;
    backend.memcpy_h2d_sync(&sc_buf, &f32_slice_to_bytes(&sc), &stream)?;
    backend.memcpy_h2d_sync(&bs_buf, &f32_slice_to_bytes(&base), &stream)?;
    backend.memcpy_h2d_sync(&lout_buf, &loutb, &stream)?;
    backend.zero_device_buf(&out_buf, &stream)?;

    let ttr = HgTensor::row_major_3d(tr_buf.ptr, n, 4, h, HG_BF16);
    let tim = HgTensor::row_major_2d(im_buf.ptr, n, 24, HG_F32);
    let tsc = HgTensor::row_major_1d(sc_buf.ptr, 3, HG_F32);
    let tbs = HgTensor::row_major_1d(bs_buf.ptr, 24, HG_F32);
    let mut tpre = HgTensor::row_major_2d(pre_buf.ptr, n, 4, HG_F32);
    let mut tpost = HgTensor::row_major_2d(post_buf.ptr, n, 4, HG_F32);
    let mut tcomb = HgTensor::row_major_3d(comb_buf.ptr, n, 4, 4, HG_F32);
    let mut tmix = HgTensor::row_major_2d(mix_buf.ptr, n, h, HG_BF16);
    let tlout = HgTensor::row_major_2d(lout_buf.ptr, n, h, HG_BF16);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, n, 4, h, HG_BF16);

    let pre_args = HgMhcPreArgs {
        x_trunk: &ttr,
        input_mixes: &tim,
        mhc_scale: &tsc,
        mhc_base: &tbs,
        pre_mix: &mut tpre,
        post_mix: &mut tpost,
        comb_sinkhorn: &mut tcomb,
        out_mixed: &mut tmix,
        sinkhorn_eps: spec.meta.hc_eps,
        sinkhorn_iters: spec.meta.sinkhorn_iters,
    };
    let post_args = HgMhcPostArgs {
        comb_sinkhorn: &tcomb,
        residual: &ttr,
        post_mix: &tpost,
        layer_out: &tlout,
        out_trunk: &mut tout,
    };

    let mut ws_bytes = 0usize;
    backend.check(unsafe { pre_ws(&pre_args, &mut ws_bytes) }, "mhc_pre_mix_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    run_sys_compliance_harness(backend, spec, label, &stream, &out_buf, trb.len(), || {
        backend.check(
            unsafe { pre_fn(&pre_args, ws.ptr, ws.bytes, stream.ptr) },
            "mhc_pre_mix",
        )?;
        backend.check(
            unsafe { post_fn(&post_args, ptr::null_mut(), 0, stream.ptr) },
            "mhc_post_mix",
        )
    })
}

fn check_sampling_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-B5_sys";
    let Some(ws_fn) = backend.vt().sampling_top2_workspace else {
        return Ok(skipped_entry(label, "sampling_top2_workspace is NULL"));
    };
    let Some(run_fn) = backend.vt().sampling_top2 else {
        return Ok(skipped_entry(label, "sampling_top2 is NULL"));
    };

    let (b, v) = if backend.caps.is_reference_cpu != 0 {
        (1i64, 2048i64)
    } else {
        (8i64, 129280i64)
    };
    let mut rng = Rng::new(8081);
    let lb = vec_to_bf16_bytes(&(0..(b * v) as usize).map(|_| rng.next_f32(-4.0, 4.0)).collect::<Vec<_>>());
    let stream = backend.stream_create()?;
    let l_buf = backend.malloc(lb.len())?;
    let i1_buf = backend.malloc((b * 4) as usize)?;
    let i2_buf = backend.malloc((b * 4) as usize)?;
    let v1_buf = backend.malloc((b * 4) as usize)?;
    let v2_buf = backend.malloc((b * 4) as usize)?;
    let nf_buf = backend.malloc((b * 4) as usize)?;
    backend.memcpy_h2d_sync(&l_buf, &lb, &stream)?;
    backend.zero_device_buf(&i1_buf, &stream)?;

    let tl = HgTensor::row_major_2d(l_buf.ptr, b, v, HG_BF16);
    let mut ti1 = HgTensor::row_major_1d(i1_buf.ptr, b, HG_I32);
    let mut ti2 = HgTensor::row_major_1d(i2_buf.ptr, b, HG_I32);
    let mut tv1 = HgTensor::row_major_1d(v1_buf.ptr, b, HG_F32);
    let mut tv2 = HgTensor::row_major_1d(v2_buf.ptr, b, HG_F32);
    let mut tnf = HgTensor::row_major_1d(nf_buf.ptr, b, HG_I32);

    let args = HgSamplingTop2Args {
        logits: &tl,
        top1_index: &mut ti1,
        top2_index: &mut ti2,
        top1_value: &mut tv1,
        top2_value: &mut tv2,
        nonfinite: &mut tnf,
    };

    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "sampling_top2_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    run_sys_compliance_harness(backend, spec, label, &stream, &i1_buf, (b * 4) as usize, || {
        backend.check(
            unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
            "sampling_top2",
        )
    })
}

fn check_ep8_multiprocess(backend: &LoadedBackend) -> Result<Gate2Entry> {
    if backend.vt().ep_create.is_none() || backend.vt().ep_dispatch.is_none() {
        return Ok(skipped_entry("ep8_8process_concurrency", "OP-A5 not implemented"));
    }
    if backend.caps.is_reference_cpu == 0 && backend.caps.num_devices < 8 {
        return Ok(skipped_entry(
            "ep8_8process_concurrency",
            &format!(
                "requires 8 devices for multi-GPU EP8 (visible={})",
                backend.caps.num_devices
            ),
        ));
    }

    let exe = std::env::current_exe().context("cannot resolve current executable path")?;
    let dir = std::env::temp_dir().join(format!("hg_ep8_g2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let tag = format!("ep8_{}", std::process::id());

    let mut children = Vec::new();
    for rank in 0..8 {
        let child = Command::new(&exe)
            .arg("--ep-worker")
            .arg("--backend")
            .arg(&backend.path)
            .arg("--ep-dir")
            .arg(&dir)
            .arg("--ep-tag")
            .arg(&tag)
            .arg("--ep-rank")
            .arg(rank.to_string())
            .arg("--ep-ranks")
            .arg("8")
            .spawn()
            .with_context(|| format!("failed to spawn EP worker rank {}", rank))?;
        children.push((rank, child));
    }

    let mut failed = Vec::new();
    for (rank, mut child) in children {
        let status = child.wait()?;
        if !status.success() {
            failed.push(format!("rank{}={:?}", rank, status.code()));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);

    let ok = failed.is_empty();
    Ok(Gate2Entry {
        check: "ep8_8process_concurrency".into(),
        status: if ok { "PASS" } else { "FAIL" }.into(),
        mem_delta_bytes: None,
        host_launch_us: None,
        graph_match: None,
        detail: if ok {
            "8 OS processes completed ep_create+selftest+dispatch+combine cleanly".into()
        } else {
            format!("failed workers: {}", failed.join(", "))
        },
    })
}

fn check_engram_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-C1_sys";
    let Some(ws_fn) = backend.vt().engram_gate_workspace else {
        return Ok(skipped_entry(label, "engram_gate_workspace is NULL (Phase 2)"));
    };
    let Some(run_fn) = backend.vt().engram_gate else {
        return Ok(skipped_entry(label, "engram_gate is NULL (Phase 2)"));
    };
    let (tok, hc, h) = if backend.caps.is_reference_cpu != 0 {
        (4i64, 4i64, 128i64)
    } else {
        (32i64, 4i64, spec.meta.hidden_size)
    };
    let mut rng = Rng::new(7101);
    let xb = u16_slice_to_bytes(&(0..(tok * hc * h) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let kvb = u16_slice_to_bytes(&(0..(tok * (hc + 1) * h) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let wfb = f32_slice_to_bytes(&(0..(hc * h) as usize).map(|_| rng.next_f32(0.5, 1.5)).collect::<Vec<_>>());
    let stream = backend.stream_create()?;
    let x_buf = backend.malloc(xb.len())?;
    let kv_buf = backend.malloc(kvb.len())?;
    let wf_buf = backend.malloc(wfb.len())?;
    let out_buf = backend.malloc(xb.len())?;
    backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
    backend.memcpy_h2d_sync(&kv_buf, &kvb, &stream)?;
    backend.memcpy_h2d_sync(&wf_buf, &wfb, &stream)?;
    backend.zero_device_buf(&out_buf, &stream)?;

    let tx = HgTensor::row_major_3d(x_buf.ptr, tok, hc, h, HG_BF16);
    let tkv = HgTensor::row_major_3d(kv_buf.ptr, tok, hc + 1, h, HG_BF16);
    let twf = HgTensor::row_major_2d(wf_buf.ptr, hc, h, HG_F32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, tok, hc, h, HG_BF16);
    let args = HgEngramGateArgs {
        hidden: &tx,
        kv: &tkv,
        weight_fused: &twf,
        image_mask: ptr::null(),
        out: &mut tout,
        eps: 1e-20,
        clamp_value: 1e-6,
    };
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "engram_gate_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    run_sys_compliance_harness(backend, spec, label, &stream, &out_buf, xb.len(), || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "engram_gate")
    })
}

fn check_draft_conf_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-C2_sys";
    let Some(ws_fn) = backend.vt().draft_confidence_workspace else {
        return Ok(skipped_entry(label, "draft_confidence_workspace is NULL (Phase 2)"));
    };
    let Some(run_fn) = backend.vt().draft_confidence else {
        return Ok(skipped_entry(label, "draft_confidence is NULL (Phase 2)"));
    };
    let (rows, n_embed, mr) = if backend.caps.is_reference_cpu != 0 {
        (8i64, 128i64, 16i64)
    } else {
        (32i64, 2048i64, 64i64)
    };
    let mut rng = Rng::new(7201);
    let x0b = u16_slice_to_bytes(&(0..(rows * n_embed) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let x1b = u16_slice_to_bytes(&(0..(rows * mr) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let wb = u16_slice_to_bytes(&(0..(n_embed + mr) as usize).map(|_| rng.next_bf16(-0.2, 0.2)).collect::<Vec<_>>());
    let stream = backend.stream_create()?;
    let x0_buf = backend.malloc(x0b.len())?;
    let x1_buf = backend.malloc(x1b.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let out_buf = backend.malloc((rows * 4) as usize)?;
    backend.memcpy_h2d_sync(&x0_buf, &x0b, &stream)?;
    backend.memcpy_h2d_sync(&x1_buf, &x1b, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.zero_device_buf(&out_buf, &stream)?;

    let tx0 = HgTensor::row_major_2d(x0_buf.ptr, rows, n_embed, HG_BF16);
    let tx1 = HgTensor::row_major_2d(x1_buf.ptr, rows, mr, HG_BF16);
    let tw = HgTensor::row_major_1d(w_buf.ptr, n_embed + mr, HG_BF16);
    let mut tout = HgTensor::row_major_1d(out_buf.ptr, rows, HG_F32);
    let args = HgDraftConfidenceArgs {
        x0: &tx0,
        x1: &tx1,
        weight: &tw,
        out: &mut tout,
        temperature: 1.5,
        has_markov_emb: 1,
    };
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "draft_confidence_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    run_sys_compliance_harness(backend, spec, label, &stream, &out_buf, (rows * 4) as usize, || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "draft_confidence")
    })
}

fn check_vision_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-C3_sys";
    let Some(attn_ws_fn) = backend.vt().vision_attn_varlen_workspace else {
        return Ok(skipped_entry(label, "vision_attn_varlen_workspace is NULL (Phase 2)"));
    };
    let Some(attn_fn) = backend.vt().vision_attn_varlen else {
        return Ok(skipped_entry(label, "vision_attn_varlen is NULL (Phase 2)"));
    };
    let (batch, ppi, nh, hd) = if backend.caps.is_reference_cpu != 0 {
        (2i64, 16i64, 4i64, 64i64)
    } else {
        (2i64, 128i64, 16i64, 64i64)
    };
    let total = batch * ppi;
    let mut rng = Rng::new(7301);
    let qb = u16_slice_to_bytes(&(0..(total * nh * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let kb = u16_slice_to_bytes(&(0..(total * nh * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let vb = u16_slice_to_bytes(&(0..(total * nh * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let cu: Vec<i32> = (0..=batch).map(|b| (b * ppi) as i32).collect();
    let cub = i32_slice_to_bytes(&cu);

    let stream = backend.stream_create()?;
    let q_buf = backend.malloc(qb.len())?;
    let k_buf = backend.malloc(kb.len())?;
    let v_buf = backend.malloc(vb.len())?;
    let cu_buf = backend.malloc(cub.len())?;
    let out_buf = backend.malloc(qb.len())?;
    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&k_buf, &kb, &stream)?;
    backend.memcpy_h2d_sync(&v_buf, &vb, &stream)?;
    backend.memcpy_h2d_sync(&cu_buf, &cub, &stream)?;
    backend.zero_device_buf(&out_buf, &stream)?;

    let tq = HgTensor::row_major_3d(q_buf.ptr, total, nh, hd, HG_BF16);
    let tk = HgTensor::row_major_3d(k_buf.ptr, total, nh, hd, HG_BF16);
    let tv = HgTensor::row_major_3d(v_buf.ptr, total, nh, hd, HG_BF16);
    let tcu = HgTensor::row_major_1d(cu_buf.ptr, batch + 1, HG_I32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, total, nh, hd, HG_BF16);
    let args = HgVisionAttnArgs {
        q: &tq,
        k: &tk,
        v: &tv,
        cu_seqlens: &tcu,
        out: &mut tout,
        softmax_scale: (hd as f32).powf(-0.5),
        is_causal: 0,
    };
    let mut ws_bytes = 0usize;
    backend.check(unsafe { attn_ws_fn(&args, &mut ws_bytes) }, "vision_attn_varlen_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    run_sys_compliance_harness(backend, spec, label, &stream, &out_buf, qb.len(), || {
        backend.check(unsafe { attn_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "vision_attn_varlen")
    })
}

fn check_adaln_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-C4_sys";
    let Some(mod_ws) = backend.vt().adaln_modulate_workspace else {
        return Ok(skipped_entry(label, "adaln_modulate_workspace is NULL (Phase 2 Video)"));
    };
    let Some(mod_fn) = backend.vt().adaln_modulate else {
        return Ok(skipped_entry(label, "adaln_modulate is NULL (Phase 2 Video)"));
    };
    let Some(gate_fn) = backend.vt().adaln_gate_residual else {
        return Ok(skipped_entry(label, "adaln_gate_residual is NULL (Phase 2 Video)"));
    };
    let (rows, h, nm) = if backend.caps.is_reference_cpu != 0 {
        (8i64, 512i64, 3i64)
    } else {
        (632i64, 5376i64, 12i64)
    };
    let mut rng = Rng::new(7401);
    let xb = u16_slice_to_bytes(&(0..(rows * h) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let wb = u16_slice_to_bytes(&(0..h as usize).map(|_| rng.next_bf16(0.5, 1.5)).collect::<Vec<_>>());
    let mb = u16_slice_to_bytes(&(0..(nm * 6 * h) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let ob = u16_slice_to_bytes(&(0..(rows * h) as usize).map(|_| rng.next_bf16(-0.8, 0.8)).collect::<Vec<_>>());
    let idx: Vec<i32> = (0..rows).map(|r| (r % nm) as i32).collect();
    let ib = i32_slice_to_bytes(&idx);

    let stream = backend.stream_create()?;
    let x_buf = backend.malloc(xb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let m_buf = backend.malloc(mb.len())?;
    let oth_buf = backend.malloc(ob.len())?;
    let i_buf = backend.malloc(ib.len())?;
    let mid_buf = backend.malloc(xb.len())?;
    let out_buf = backend.malloc(xb.len())?;
    backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.memcpy_h2d_sync(&m_buf, &mb, &stream)?;
    backend.memcpy_h2d_sync(&oth_buf, &ob, &stream)?;
    backend.memcpy_h2d_sync(&i_buf, &ib, &stream)?;
    backend.zero_device_buf(&out_buf, &stream)?;

    let tx = HgTensor::row_major_2d(x_buf.ptr, rows, h, HG_BF16);
    let tw = HgTensor::row_major_1d(w_buf.ptr, h, HG_BF16);
    let tm = HgTensor::row_major_2d(m_buf.ptr, nm, 6 * h, HG_BF16);
    let toth = HgTensor::row_major_2d(oth_buf.ptr, rows, h, HG_BF16);
    let ti = HgTensor::row_major_1d(i_buf.ptr, rows, HG_I32);
    let mut tmid = HgTensor::row_major_2d(mid_buf.ptr, rows, h, HG_BF16);
    let mut tout = HgTensor::row_major_2d(out_buf.ptr, rows, h, HG_BF16);
    let margs = HgAdalnModulateArgs {
        x: &tx, weight: &tw, mod_table: &tm, indices: &ti, out: &mut tmid,
        shift_col_offset: 0, scale_col_offset: h, eps: 1e-5, do_rmsnorm: 1,
    };
    let gargs = HgAdalnGateResidualArgs {
        residual: &tmid, other: &toth, mod_table: &tm, indices: &ti, out: &mut tout,
        gate_col_offset: 2 * h,
    };
    let mut ws_b = 0usize;
    backend.check(unsafe { mod_ws(&margs, &mut ws_b) }, "adaln_modulate_workspace")?;
    let ws = backend.malloc(ws_b)?;
    run_sys_compliance_harness(backend, spec, label, &stream, &out_buf, xb.len(), || {
        backend.check(unsafe { mod_fn(&margs, ws.ptr, ws.bytes, stream.ptr) }, "adaln_modulate")?;
        backend.check(unsafe { gate_fn(&gargs, ptr::null_mut(), 0, stream.ptr) }, "adaln_gate_residual")
    })
}

fn check_qknorm_rope_3d_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-C5_sys";
    let Some(ws_fn) = backend.vt().qknorm_rope_3d_workspace else {
        return Ok(skipped_entry(label, "qknorm_rope_3d_workspace is NULL (Phase 2 Video)"));
    };
    let Some(run_fn) = backend.vt().qknorm_rope_3d else {
        return Ok(skipped_entry(label, "qknorm_rope_3d is NULL (Phase 2 Video)"));
    };
    let (tok, nh, hd, rd) = if backend.caps.is_reference_cpu != 0 {
        (8i64, 4i64, 128i64, 96i32)
    } else {
        (512i64, 56i64, 128i64, 96i32)
    };
    let mut rng = Rng::new(7501);
    let qb = u16_slice_to_bytes(&(0..(tok * nh * hd) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let kb = u16_slice_to_bytes(&(0..(tok * nh * hd) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let wb = u16_slice_to_bytes(&(0..hd as usize).map(|_| rng.next_bf16(0.5, 1.5)).collect::<Vec<_>>());
    let csb = u16_slice_to_bytes(&(0..(tok * rd as i64) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let pos: Vec<i32> = (0..tok as i32).collect();
    let pb = i32_slice_to_bytes(&pos);

    let stream = backend.stream_create()?;
    let q_buf = backend.malloc(qb.len())?;
    let k_buf = backend.malloc(kb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let cs_buf = backend.malloc(csb.len())?;
    let p_buf = backend.malloc(pb.len())?;
    let qo_buf = backend.malloc(qb.len())?;
    let ko_buf = backend.malloc(kb.len())?;
    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&k_buf, &kb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.memcpy_h2d_sync(&cs_buf, &csb, &stream)?;
    backend.memcpy_h2d_sync(&p_buf, &pb, &stream)?;
    backend.zero_device_buf(&qo_buf, &stream)?;

    let tq = HgTensor::row_major_3d(q_buf.ptr, tok, nh, hd, HG_BF16);
    let tk = HgTensor::row_major_3d(k_buf.ptr, tok, nh, hd, HG_BF16);
    let tw = HgTensor::row_major_1d(w_buf.ptr, hd, HG_BF16);
    let tcs = HgTensor::row_major_2d(cs_buf.ptr, tok, rd as i64, HG_BF16);
    let tp = HgTensor::row_major_1d(p_buf.ptr, tok, HG_I32);
    let mut tqo = HgTensor::row_major_3d(qo_buf.ptr, tok, nh, hd, HG_BF16);
    let mut tko = HgTensor::row_major_3d(ko_buf.ptr, tok, nh, hd, HG_BF16);
    let args = HgQknormRope3dArgs {
        q: &tq, k: &tk, q_weight: &tw, k_weight: &tw, cos_sin_cache: &tcs, positions: &tp,
        q_out: &mut tqo, k_out: &mut tko, rot_dim: rd, eps: 1e-5,
    };
    let mut ws_b = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_b) }, "qknorm_rope_3d_workspace")?;
    let ws = backend.malloc(ws_b)?;
    run_sys_compliance_harness(backend, spec, label, &stream, &qo_buf, qb.len(), || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "qknorm_rope_3d")
    })
}

fn check_dit_attn_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-C6_sys";
    let Some(ws_fn) = backend.vt().dit_attn_varlen_workspace else {
        return Ok(skipped_entry(label, "dit_attn_varlen_workspace is NULL (Phase 2 Video)"));
    };
    let Some(run_fn) = backend.vt().dit_attn_varlen else {
        return Ok(skipped_entry(label, "dit_attn_varlen is NULL (Phase 2 Video)"));
    };
    let (seq, nh, hd) = if backend.caps.is_reference_cpu != 0 {
        (32i64, 2i64, 128i64)
    } else {
        (512i64, 7i64, 128i64)
    };
    let mut rng = Rng::new(7601);
    let qb = u16_slice_to_bytes(&(0..(seq * nh * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let kb = u16_slice_to_bytes(&(0..(seq * nh * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let vb = u16_slice_to_bytes(&(0..(seq * nh * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let cu = vec![0i32, seq as i32];
    let cub = i32_slice_to_bytes(&cu);

    let stream = backend.stream_create()?;
    let q_buf = backend.malloc(qb.len())?;
    let k_buf = backend.malloc(kb.len())?;
    let v_buf = backend.malloc(vb.len())?;
    let cu_buf = backend.malloc(cub.len())?;
    let out_buf = backend.malloc(qb.len())?;
    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&k_buf, &kb, &stream)?;
    backend.memcpy_h2d_sync(&v_buf, &vb, &stream)?;
    backend.memcpy_h2d_sync(&cu_buf, &cub, &stream)?;
    backend.zero_device_buf(&out_buf, &stream)?;

    let tq = HgTensor::row_major_3d(q_buf.ptr, seq, nh, hd, HG_BF16);
    let tk = HgTensor::row_major_3d(k_buf.ptr, seq, nh, hd, HG_BF16);
    let tv = HgTensor::row_major_3d(v_buf.ptr, seq, nh, hd, HG_BF16);
    let tcu = HgTensor::row_major_1d(cu_buf.ptr, 2, HG_I32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, seq, nh, hd, HG_BF16);
    let args = HgDitAttnVarlenArgs {
        q: &tq, k: &tk, v: &tv, cu_seqlens: &tcu, out: &mut tout,
        softmax_scale: (hd as f32).powf(-0.5),
        descale_q: 1.0, descale_k: 1.0, descale_v: 1.0, is_causal: 0,
    };
    let mut ws_b = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_b) }, "dit_attn_varlen_workspace")?;
    let ws = backend.malloc(ws_b)?;
    run_sys_compliance_harness(backend, spec, label, &stream, &out_buf, qb.len(), || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "dit_attn_varlen")
    })
}

fn check_ulysses_pack_merge_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-C7_pack_merge_sys";
    let Some(pack_fn) = backend.vt().ulysses_pack_qkv else {
        return Ok(skipped_entry(label, "ulysses_pack_qkv is NULL (Phase 2 Video)"));
    };
    let Some(merge_fn) = backend.vt().ulysses_merge_heads else {
        return Ok(skipped_entry(label, "ulysses_merge_heads is NULL (Phase 2 Video)"));
    };
    let (rows, nh, hd, ws_sp) = if backend.caps.is_reference_cpu != 0 {
        (8i64, 16i64, 128i64, 8i32)
    } else {
        (256i64, 56i64, 128i64, 8i32)
    };
    let hl = nh / (ws_sp as i64);
    let mut rng = Rng::new(7701);
    let qb = u16_slice_to_bytes(&(0..(rows * nh * hd) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let stream = backend.stream_create()?;
    let q_buf = backend.malloc(qb.len())?;
    let pack_buf = backend.malloc(qb.len() * 3)?;
    let out_buf = backend.malloc(qb.len())?;
    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.zero_device_buf(&pack_buf, &stream)?;
    backend.zero_device_buf(&out_buf, &stream)?;

    let tq = HgTensor::row_major_3d(q_buf.ptr, rows, nh, hd, HG_BF16);
    let mut tpack = HgTensor::row_major_2d(pack_buf.ptr, ws_sp as i64, rows * hl * 3 * hd, HG_BF16);
    let pargs = HgUlyssesPackQkvArgs { q: &tq, k: &tq, v: &tq, packed_out: &mut tpack, world_size: ws_sp };
    let mut trecv = HgTensor::default();
    trecv.data = q_buf.ptr;
    trecv.dtype = HG_BF16;
    trecv.ndim = 4;
    trecv.shape = [ws_sp as i64, rows, hl, hd];
    trecv.stride = [rows * hl * hd, hl * hd, hd, 1];
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, rows, nh, hd, HG_BF16);
    let margs = HgUlyssesMergeHeadsArgs { recv_buf: &trecv, out: &mut tout, world_size: ws_sp };
    run_sys_compliance_harness(backend, spec, label, &stream, &out_buf, qb.len(), || {
        backend.check(unsafe { pack_fn(&pargs, ptr::null_mut(), 0, stream.ptr) }, "ulysses_pack_qkv")?;
        backend.check(unsafe { merge_fn(&margs, ptr::null_mut(), 0, stream.ptr) }, "ulysses_merge_heads")
    })
}

fn check_ulysses8_multiprocess(backend: &LoadedBackend) -> Result<Gate2Entry> {
    let label = "ulysses8_8process_nvlink_a2a";
    if backend.vt().ulysses_a2a.is_none() || backend.vt().ep_create.is_none() {
        return Ok(skipped_entry(label, "OP-C7 ulysses_a2a not implemented"));
    }
    if backend.caps.is_reference_cpu != 0 {
        return Ok(skipped_entry(label, "single-host CPU reference skips 8-GPU NVLink P2P"));
    }
    if backend.caps.num_devices < 8 {
        return Ok(skipped_entry(
            label,
            &format!("requires 8 devices for Ulysses SP8 (visible={})", backend.caps.num_devices),
        ));
    }
    let exe = std::env::current_exe().context("cannot resolve current executable path")?;
    let dir = std::env::temp_dir().join(format!("hg_ul8_g2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let tag = format!("ul8_{}", std::process::id());

    let mut handles = Vec::new();
    for rank in 0..8 {
        let h = Command::new(&exe)
            .arg("--ulysses-worker")
            .arg("--backend")
            .arg(&backend.path)
            .arg("--ep-dir")
            .arg(&dir)
            .arg("--ep-tag")
            .arg(&tag)
            .arg("--ep-rank")
            .arg(rank.to_string())
            .arg("--ep-ranks")
            .arg("8")
            .spawn()
            .with_context(|| format!("failed spawning ulysses worker rank {}", rank))?;
        handles.push((rank, h));
    }
    let mut failed = Vec::new();
    for (rank, mut h) in handles {
        let st = h.wait()?;
        if !st.success() {
            failed.push(format!("rank {} exit {:?}", rank, st.code()));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(Gate2Entry {
        check: label.into(),
        status: if failed.is_empty() { "PASS" } else { "FAIL" }.into(),
        mem_delta_bytes: None,
        host_launch_us: None,
        graph_match: None,
        detail: if failed.is_empty() {
            "8 OS processes completed NVLink P2P ulysses_a2a with exact peer verification".into()
        } else {
            failed.join("; ")
        },
    })
}

fn check_swiglu_quant_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-C8_sys";
    let Some(ws_fn) = backend.vt().swiglu_quant_workspace else {
        return Ok(skipped_entry(label, "swiglu_quant_workspace is NULL (Phase 2 Video)"));
    };
    let Some(run_fn) = backend.vt().swiglu_quant else {
        return Ok(skipped_entry(label, "swiglu_quant is NULL (Phase 2 Video)"));
    };
    let (rows, ffn) = if backend.caps.is_reference_cpu != 0 {
        (8i64, 512i64)
    } else {
        (512i64, 14336i64)
    };
    let mut rng = Rng::new(7801);
    let gub = u16_slice_to_bytes(&(0..(rows * 2 * ffn) as usize).map(|_| rng.next_bf16(-1.5, 1.5)).collect::<Vec<_>>());
    let kb = ffn / 32;
    let r_pad = ((rows + 127) / 128) * 128;
    let kb_pad = ((kb + 3) / 4) * 4;
    let stream = backend.stream_create()?;
    let gu_buf = backend.malloc(gub.len())?;
    let out_buf = backend.malloc((rows * ffn) as usize)?;
    let sf_buf = backend.malloc((r_pad * kb_pad) as usize)?;
    backend.memcpy_h2d_sync(&gu_buf, &gub, &stream)?;
    backend.zero_device_buf(&out_buf, &stream)?;
    backend.zero_device_buf(&sf_buf, &stream)?;

    let tgu = HgTensor::row_major_2d(gu_buf.ptr, rows, 2 * ffn, HG_BF16);
    let mut tout = HgTensor::row_major_2d(out_buf.ptr, rows, ffn, HG_FP8_E4M3);
    let mut tsf = HgTensor::row_major_2d(sf_buf.ptr, rows, kb, HG_UE8M0);
    let args = HgSwigluQuantArgs {
        gate_up: &tgu, out: &mut tout, out_scale: &mut tsf, group_size: 32, swizzle_32_4_4: 1,
    };
    let mut ws_b = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_b) }, "swiglu_quant_workspace")?;
    let ws = backend.malloc(ws_b)?;
    run_sys_compliance_harness(backend, spec, label, &stream, &out_buf, (rows * ffn) as usize, || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "swiglu_quant")
    })
}

fn check_temporal_groupnorm_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let label = "OP-C9_sys";
    let Some(ws_fn) = backend.vt().temporal_groupnorm_silu_workspace else {
        return Ok(skipped_entry(label, "temporal_groupnorm_silu_workspace is NULL (Phase 2 Video)"));
    };
    let Some(run_fn) = backend.vt().temporal_groupnorm_silu else {
        return Ok(skipped_entry(label, "temporal_groupnorm_silu is NULL (Phase 2 Video)"));
    };
    let (t, c, s) = if backend.caps.is_reference_cpu != 0 {
        (2i64, 64i64, 64i64)
    } else {
        (5i64, 256i64, 4096i64)
    };
    let mut rng = Rng::new(7901);
    let xb = f32_slice_to_bytes(&(0..(t * c * s) as usize).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<_>>());
    let wb = f32_slice_to_bytes(&(0..c as usize).map(|_| rng.next_f32(0.5, 1.5)).collect::<Vec<_>>());
    let bb = f32_slice_to_bytes(&(0..c as usize).map(|_| rng.next_f32(-0.2, 0.2)).collect::<Vec<_>>());
    let stream = backend.stream_create()?;
    let x_buf = backend.malloc(xb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let b_buf = backend.malloc(bb.len())?;
    let out_buf = backend.malloc(xb.len())?;
    backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.memcpy_h2d_sync(&b_buf, &bb, &stream)?;
    backend.zero_device_buf(&out_buf, &stream)?;

    let tx = HgTensor::row_major_3d(x_buf.ptr, t, c, s, HG_F32);
    let tw = HgTensor::row_major_1d(w_buf.ptr, c, HG_F32);
    let tb = HgTensor::row_major_1d(b_buf.ptr, c, HG_F32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, t, c, s, HG_F32);
    let args = HgTemporalGroupnormSiluArgs {
        x: &tx, weight: &tw, bias: &tb, out: &mut tout, num_groups: 32, eps: 1e-6, do_silu: 1,
    };
    let mut ws_b = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_b) }, "temporal_groupnorm_silu_workspace")?;
    let ws = backend.malloc(ws_b)?;
    run_sys_compliance_harness(backend, spec, label, &stream, &out_buf, xb.len(), || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "temporal_groupnorm_silu")
    })
}

pub fn run_gate2(
    backend: &LoadedBackend,
    spec: &SpecConfig,
    ops: &[OpId],
    strict_b200: bool,
) -> Result<Vec<Gate2Entry>> {
    let mut entries = Vec::new();
    entries.push(check_ldd(&backend.path, strict_b200)?);

    if ops.contains(&OpId::OpA1) && !spec.op_a1.is_empty() {
        entries.push(check_gemm_system_compliance(backend, spec, false)?);
        if (backend.caps.supported_quants & HG_QUANT_FP8_UE8M0_32X32) != 0 {
            entries.push(check_gemm_system_compliance(backend, spec, true)?);
        }
    }
    if ops.contains(&OpId::OpA2) && !spec.op_a2.is_empty() {
        entries.push(check_moe_system_compliance(backend, spec, None)?);
        if (backend.caps.supported_quants & HG_QUANT_FP8_UE8M0_32X32) != 0 {
            entries.push(check_moe_system_compliance(backend, spec, Some(false))?);
        }
        if (backend.caps.supported_quants & HG_QUANT_MXFP4_FP8) != 0 {
            entries.push(check_moe_system_compliance(backend, spec, Some(true))?);
        }
    }
    if ops.contains(&OpId::OpA3) && !spec.op_a3.is_empty() {
        entries.push(check_mla_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpA4) && !spec.op_a4.is_empty() {
        entries.push(check_indexer_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpA5) && !spec.op_a5.is_empty() {
        entries.push(check_ep8_multiprocess(backend)?);
    }
    if ops.contains(&OpId::OpB1) && !spec.op_b1.is_empty() {
        entries.push(check_rmsnorm_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpB2) && !spec.op_b2.is_empty() {
        entries.push(check_kv_norm_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpB3) && !spec.op_b3.is_empty() {
        entries.push(check_router_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpB4) && !spec.op_b4.is_empty() {
        entries.push(check_mhc_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpB5) && !spec.op_b5.is_empty() {
        entries.push(check_sampling_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpC1) && !spec.op_c1.is_empty() {
        entries.push(check_engram_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpC2) && !spec.op_c2.is_empty() {
        entries.push(check_draft_conf_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpC3) && !spec.op_c3.is_empty() {
        entries.push(check_vision_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpC4) && !spec.op_c4.is_empty() {
        entries.push(check_adaln_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpC5) && !spec.op_c5.is_empty() {
        entries.push(check_qknorm_rope_3d_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpC6) && !spec.op_c6.is_empty() {
        entries.push(check_dit_attn_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpC7) && !spec.op_c7.is_empty() {
        entries.push(check_ulysses_pack_merge_system_compliance(backend, spec)?);
        entries.push(check_ulysses8_multiprocess(backend)?);
    }
    if ops.contains(&OpId::OpC8) && !spec.op_c8.is_empty() {
        entries.push(check_swiglu_quant_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpC9) && !spec.op_c9.is_empty() {
        entries.push(check_temporal_groupnorm_system_compliance(backend, spec)?);
    }
    Ok(entries)
}
