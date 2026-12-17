//! Gate 3: Empirical Roofline measurement (`beta_peak`, `F_peak`, `B_comm`,
//! Graph-Replay median latency, MBU, MFU, and Host Gap) across all Phase 1 ops.

use anyhow::{bail, Result};
use hg_abi_sys::*;
use serde::Serialize;
use std::ptr;
use std::time::Instant;

use crate::math::{f32_slice_to_bytes, i32_slice_to_bytes, u16_slice_to_bytes, Rng};
use crate::ops_data::{
    make_moe_fixture, maybe_repack_weight, vec_to_bf16_bytes, GemmNtFixture, MoeQuantFixture, OpId,
    RmsNormFixture,
};
use crate::spec::{
    OpA2Shape, OpA3Shape, OpA4Shape, OpB2Shape, OpB3Shape, OpB4Shape, OpB5Shape, OpC1Shape,
    OpC2Shape, OpC3Shape, OpC4Shape, OpC5Shape, OpC6Shape, OpC7Shape, OpC8Shape, OpC9Shape,
    SpecConfig,
};

#[derive(Debug, Clone)]
pub struct Gate3Config {
    pub all_shapes: bool,
    pub retest_on_jitter: bool,
    pub max_jitter_pct: f64,
    pub max_retests: usize,
    pub allow_occupied: bool,
    pub occupied_warn_mb: f64,
}

impl Default for Gate3Config {
    fn default() -> Self {
        Self {
            all_shapes: false,
            retest_on_jitter: false,
            max_jitter_pct: 5.0,
            max_retests: 2,
            allow_occupied: true,
            occupied_warn_mb: 4096.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TimingOpts {
    warmups: usize,
    iters: usize,
    retest_on_jitter: bool,
    max_jitter_pct: f64,
    max_retests: usize,
}

#[derive(Debug, Clone, Copy)]
struct TimingSample {
    median_us: f64,
    host_gap_ratio: f64,
    jitter_pct: f64,
    retests: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct HardwareBaseline {
    pub beta_peak_gbs: f64,
    pub beta_rw_peak_gbs: f64,
    pub launch_floor_t0_us: f64,
    pub f_peak_bf16_tflops: f64,
    pub f_peak_fp8_tflops: f64,
    pub b_comm_unidir_gbs: Option<f64>,
    pub b_comm_bidir_gbs: Option<f64>,
    pub p2p_lat_4k_us: Option<f64>,
    pub precheck_used_mb: Option<f64>,
    pub precheck_total_mb: Option<f64>,
    pub device_occupied_warning: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gate3Entry {
    pub op: String,
    pub shape_name: String,
    pub regime: String, // "memory" or "compute"
    pub status: String, // "MEASURED", "L2_RESIDENT", "NOISY"
    pub bound_by: String, // "launch_bound", "memory_bound", "compute_bound", "l2_resident"
    pub bw_anchor: String, // "ro" or "rw"
    pub median_us: f64,
    pub floor_us: f64,
    pub roofline_eff: f64,
    pub host_gap_ratio: f64,
    pub jitter_pct: f64,
    pub retests: usize,
    pub bw_gbs: f64,
    pub tflops: f64,
    pub mbu: f64,
    pub mfu: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gate3Report {
    pub baseline: HardwareBaseline,
    pub entries: Vec<Gate3Entry>,
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn measure_graph_or_eager<F>(
    backend: &LoadedBackend,
    stream: &Stream<'_>,
    opts: &TimingOpts,
    mut launch: F,
) -> Result<TimingSample>
where
    F: FnMut() -> Result<()>,
{
    for _ in 0..opts.warmups {
        launch()?;
    }
    stream.sync()?;

    let graph = if backend.caps.supports_graph != 0 {
        Some(GraphExec::capture_one(stream, || launch())?)
    } else {
        None
    };

    let e0 = backend.event_create()?;
    let e1 = backend.event_create()?;
    let n1 = (opts.iters / 2).max(2);
    let n2 = (opts.iters.saturating_sub(n1)).max(2);
    let is_cpu = backend.caps.is_reference_cpu != 0;

    let mut run_pass = |graph_ref: Option<&GraphExec<'_>>| -> Result<(f64, f64, f64)> {
        let mut blk1 = Vec::with_capacity(n1);
        let mut blk2 = Vec::with_capacity(n2);
        let wall_start = Instant::now();
        for _ in 0..n1 {
            e0.record(stream)?;
            if let Some(g) = graph_ref {
                g.launch(stream)?;
            } else {
                launch()?;
            }
            e1.record(stream)?;
            stream.sync()?;
            blk1.push((e0.elapsed_ms(&e1)? as f64) * 1000.0);
        }
        for _ in 0..n2 {
            e0.record(stream)?;
            if let Some(g) = graph_ref {
                g.launch(stream)?;
            } else {
                launch()?;
            }
            e1.record(stream)?;
            stream.sync()?;
            blk2.push((e0.elapsed_ms(&e1)? as f64) * 1000.0);
        }
        let wall_total_us = wall_start.elapsed().as_secs_f64() * 1e6;
        let mut all = Vec::with_capacity(n1 + n2);
        all.extend_from_slice(&blk1);
        all.extend_from_slice(&blk2);
        let sum_dev_us: f64 = all.iter().sum();
        let host_gap = if wall_total_us > sum_dev_us && wall_total_us > 0.0 {
            (wall_total_us - sum_dev_us) / wall_total_us
        } else {
            0.0
        };
        let m1 = median_f64(&mut blk1);
        let m2 = median_f64(&mut blk2);
        let denom = m1.min(m2);
        let jitter_pct = if denom > 0.0 {
            ((m1 - m2).abs() / denom) * 100.0
        } else {
            0.0
        };
        Ok((median_f64(&mut all), host_gap, jitter_pct))
    };

    let (mut best_med, mut best_gap, mut best_jitter) = run_pass(graph.as_ref())?;
    let mut retests = 0usize;
    if opts.retest_on_jitter && !is_cpu && best_jitter > opts.max_jitter_pct {
        for _ in 0..opts.max_retests {
            retests += 1;
            let (m, g, j) = run_pass(graph.as_ref())?;
            if j < best_jitter {
                best_med = m;
                best_gap = g;
                best_jitter = j;
            }
            if best_jitter <= opts.max_jitter_pct {
                break;
            }
        }
    }

    Ok(TimingSample {
        median_us: best_med,
        host_gap_ratio: best_gap,
        jitter_pct: best_jitter,
        retests,
    })
}

fn measure_rw_hbm_bw(backend: &LoadedBackend, probe_bytes: usize) -> Result<f64> {
    if backend.vt().rt_memcpy_async.is_none() {
        return Ok(0.0);
    }
    let eff_bytes = if let Ok((free_b, _)) = backend.mem_info() {
        probe_bytes.min((free_b / 4).max(1024 * 1024))
    } else {
        probe_bytes
    };
    let stream = backend.stream_create()?;
    let src = backend.malloc(eff_bytes)?;
    let dst = backend.malloc(eff_bytes)?;
    backend.zero_device_buf(&src, &stream)?;
    backend.zero_device_buf(&dst, &stream)?;

    let e0 = backend.event_create()?;
    let e1 = backend.event_create()?;
    // Warmup
    backend.memcpy_d2d_async(&dst, &src, eff_bytes, &stream)?;
    stream.sync()?;

    let mut samples = Vec::with_capacity(3);
    for _ in 0..3 {
        e0.record(&stream)?;
        for _ in 0..3 {
            backend.memcpy_d2d_async(&dst, &src, eff_bytes, &stream)?;
        }
        e1.record(&stream)?;
        stream.sync()?;
        let sec = ((e0.elapsed_ms(&e1)? as f64) * 1e-3).max(1e-9);
        // D2D copy reads eff_bytes and writes eff_bytes => 2 * eff_bytes per iter.
        let gbs = (2.0 * (eff_bytes as f64) * 3.0) / sec / 1e9;
        samples.push(gbs);
    }
    Ok(median_f64(&mut samples).max(0.0))
}

fn measure_launch_floor_t0(backend: &LoadedBackend, opts: &TimingOpts) -> Result<f64> {
    if backend.vt().rt_memcpy_async.is_none() {
        return Ok(0.0);
    }
    let stream = backend.stream_create()?;
    let src = backend.malloc(64)?;
    let dst = backend.malloc(64)?;
    backend.zero_device_buf(&src, &stream)?;
    backend.zero_device_buf(&dst, &stream)?;
    let t0_opts = TimingOpts {
        warmups: opts.warmups.min(5),
        iters: opts.iters.min(20),
        retest_on_jitter: false,
        max_jitter_pct: opts.max_jitter_pct,
        max_retests: 0,
    };
    let sample = measure_graph_or_eager(backend, &stream, &t0_opts, || {
        backend.memcpy_d2d_async(&dst, &src, 64, &stream)
    })?;
    Ok(sample.median_us.max(0.0))
}

fn make_entry(
    op: &str,
    shape_name: String,
    regime: &str,
    bw_anchor: &str,
    sample: TimingSample,
    bytes: f64,
    flops: f64,
    beta_ro_gbs: f64,
    beta_rw_gbs: f64,
    t0_us: f64,
    f_peak_tflops: f64,
    is_cpu: bool,
    max_jitter_pct: f64,
) -> Gate3Entry {
    let med_us = sample.median_us;
    let t_s = (med_us * 1e-6).max(1e-12);
    let bw_gbs = bytes / t_s / 1e9;
    let tflops = flops / t_s / 1e12;
    let anchor_gbs = if bw_anchor == "rw" && beta_rw_gbs > 0.0 {
        beta_rw_gbs
    } else {
        beta_ro_gbs
    };
    let mbu = if anchor_gbs > 0.0 {
        bw_gbs / anchor_gbs
    } else {
        0.0
    };
    let mfu = if f_peak_tflops > 0.0 {
        tflops / f_peak_tflops
    } else {
        0.0
    };

    let t_mem_us = if anchor_gbs > 0.0 {
        (bytes / (anchor_gbs * 1e9)) * 1e6
    } else {
        0.0
    };
    let t_comp_us = if f_peak_tflops > 0.0 && flops > 0.0 {
        (flops / (f_peak_tflops * 1e12)) * 1e6
    } else {
        0.0
    };
    let floor_us = t0_us.max(t_mem_us).max(t_comp_us);
    let roofline_eff = if med_us > 0.0 { floor_us / med_us } else { 0.0 };

    let bound_by = if mbu > 1.0 && t_mem_us >= t_comp_us && t_mem_us >= t0_us {
        "l2_resident"
    } else if t0_us >= t_mem_us && t0_us >= t_comp_us {
        "launch_bound"
    } else if t_comp_us >= t_mem_us {
        "compute_bound"
    } else {
        "memory_bound"
    };

    let status = if !is_cpu && sample.jitter_pct > max_jitter_pct {
        "NOISY"
    } else if bound_by == "l2_resident" {
        "L2_RESIDENT"
    } else {
        "MEASURED"
    };

    Gate3Entry {
        op: op.into(),
        shape_name,
        regime: regime.into(),
        status: status.into(),
        bound_by: bound_by.into(),
        bw_anchor: bw_anchor.into(),
        median_us: med_us,
        floor_us,
        roofline_eff,
        host_gap_ratio: sample.host_gap_ratio,
        jitter_pct: sample.jitter_pct,
        retests: sample.retests,
        bw_gbs,
        tflops,
        mbu,
        mfu,
    }
}

fn time_gemm_shape(
    backend: &LoadedBackend,
    m: i64,
    n: i64,
    k: i64,
    is_fp8: bool,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let fix = GemmNtFixture::generate(m, n, k, is_fp8, 777 + (m as u64));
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

    let ws_fn = backend.vt().gemm_nt_workspace.unwrap();
    let run_fn = backend.vt().gemm_nt.unwrap();
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&ta, b_arg, &td, &mut ws_bytes) }, "gemm_nt_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(
            unsafe { run_fn(&ta, b_arg, &mut td, ws.ptr, ws.bytes, stream.ptr) },
            "gemm_nt",
        )
    })
}

fn time_moe_shape(
    backend: &LoadedBackend,
    shape: &OpA2Shape,
    dtype_name: &str,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let stream = backend.stream_create()?;
    let ws_fn = backend.vt().moe_grouped_gemm_workspace.unwrap();
    let run_fn = backend.vt().moe_grouped_gemm.unwrap();

    if dtype_name == "bf16" {
        let (x_u16, w1_u16, w2_u16, offs_i32) = make_moe_fixture(
            shape.num_experts,
            shape.total_tokens,
            shape.hidden,
            shape.intermediate,
            901 + (shape.total_tokens as u64),
        );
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

        let tx = HgTensor::row_major_2d(x_buf.ptr, shape.total_tokens, shape.hidden, HG_BF16);
        let tw1 = HgTensor::row_major_3d(
            w1_buf.ptr,
            shape.num_experts,
            2 * shape.intermediate,
            shape.hidden,
            HG_BF16,
        );
        let tw2 = HgTensor::row_major_3d(
            w2_buf.ptr,
            shape.num_experts,
            shape.hidden,
            shape.intermediate,
            HG_BF16,
        );
        let toff = HgTensor::row_major_1d(off_buf.ptr, shape.num_experts + 1, HG_I32);
        let mut tout = HgTensor::row_major_2d(out_buf.ptr, shape.total_tokens, shape.hidden, HG_BF16);

        let mut ws_bytes = 0usize;
        backend.check(
            unsafe { ws_fn(&tx, &tw1, &tw2, &toff, &tout, &mut ws_bytes) },
            "moe_grouped_gemm_workspace",
        )?;
        let ws = backend.malloc(ws_bytes)?;

        return measure_graph_or_eager(backend, &stream, opts, || {
            backend.check(
                unsafe { run_fn(&tx, &tw1, &tw2, &toff, &mut tout, 10.0, ws.ptr, ws.bytes, stream.ptr) },
                "moe_grouped_gemm",
            )
        });
    }

    let is_mxfp4 = dtype_name == "mxfp4";
    let fix = MoeQuantFixture::generate(
        shape.num_experts,
        shape.total_tokens,
        shape.hidden,
        shape.intermediate,
        is_mxfp4,
        if is_mxfp4 { 931 } else { 917 } + (shape.total_tokens as u64),
    );
    let ob = i32_slice_to_bytes(&fix.offsets);
    let x_buf = backend.malloc(fix.x_bytes.len())?;
    let sfx_buf = backend.malloc(fix.sfx_bytes.len())?;
    let w1_buf = backend.malloc(fix.w1_bytes.len())?;
    let sfw1_buf = backend.malloc(fix.sfw1_bytes.len())?;
    let w2_buf = backend.malloc(fix.w2_bytes.len())?;
    let sfw2_buf = backend.malloc(fix.sfw2_bytes.len())?;
    let off_buf = backend.malloc(ob.len())?;
    let out_buf = backend.malloc((shape.total_tokens * shape.hidden * 2) as usize)?;
    backend.memcpy_h2d_sync(&x_buf, &fix.x_bytes, &stream)?;
    backend.memcpy_h2d_sync(&sfx_buf, &fix.sfx_bytes, &stream)?;
    backend.memcpy_h2d_sync(&w1_buf, &fix.w1_bytes, &stream)?;
    backend.memcpy_h2d_sync(&sfw1_buf, &fix.sfw1_bytes, &stream)?;
    backend.memcpy_h2d_sync(&w2_buf, &fix.w2_bytes, &stream)?;
    backend.memcpy_h2d_sync(&sfw2_buf, &fix.sfw2_bytes, &stream)?;
    backend.memcpy_h2d_sync(&off_buf, &ob, &stream)?;

    let kb_h = shape.hidden / 32;
    let kb_i = shape.intermediate / 32;
    let w_dtype = if is_mxfp4 { HG_MXFP4 } else { HG_FP8_E4M3 };
    let w1_cols = if is_mxfp4 { shape.hidden / 2 } else { shape.hidden };
    let w2_cols = if is_mxfp4 { shape.intermediate / 2 } else { shape.intermediate };

    let mut tx = HgTensor::row_major_2d(x_buf.ptr, shape.total_tokens, shape.hidden, HG_FP8_E4M3);
    tx.scale_data = sfx_buf.ptr;
    tx.scale_ndim = 2;
    tx.scale_dtype = HG_UE8M0;
    tx.scale_shape[0] = shape.total_tokens;
    tx.scale_shape[1] = kb_h;
    tx.scale_stride[0] = kb_h;
    tx.scale_stride[1] = 1;

    let mut tw1 = HgTensor::row_major_3d(
        w1_buf.ptr,
        shape.num_experts,
        2 * shape.intermediate,
        w1_cols,
        w_dtype,
    );
    tw1.scale_data = sfw1_buf.ptr;
    tw1.scale_ndim = 3;
    tw1.scale_dtype = HG_UE8M0;
    tw1.scale_shape[0] = shape.num_experts;
    tw1.scale_shape[1] = 2 * shape.intermediate;
    tw1.scale_shape[2] = kb_h;
    tw1.scale_stride[0] = 2 * shape.intermediate * kb_h;
    tw1.scale_stride[1] = kb_h;
    tw1.scale_stride[2] = 1;

    let mut tw2 = HgTensor::row_major_3d(
        w2_buf.ptr,
        shape.num_experts,
        shape.hidden,
        w2_cols,
        w_dtype,
    );
    tw2.scale_data = sfw2_buf.ptr;
    tw2.scale_ndim = 3;
    tw2.scale_dtype = HG_UE8M0;
    tw2.scale_shape[0] = shape.num_experts;
    tw2.scale_shape[1] = shape.hidden;
    tw2.scale_shape[2] = kb_i;
    tw2.scale_stride[0] = shape.hidden * kb_i;
    tw2.scale_stride[1] = kb_i;
    tw2.scale_stride[2] = 1;

    let repacked1 = maybe_repack_weight(backend, &tw1, HG_OP_MOE_GROUPED_GEMM, &stream)?;
    let repacked2 = maybe_repack_weight(backend, &tw2, HG_OP_MOE_GROUPED_GEMM, &stream)?;
    let w1_arg = repacked1.as_ref().map_or(&tw1, |r| &r.tensor);
    let w2_arg = repacked2.as_ref().map_or(&tw2, |r| &r.tensor);

    let toff = HgTensor::row_major_1d(off_buf.ptr, shape.num_experts + 1, HG_I32);
    let mut tout = HgTensor::row_major_2d(out_buf.ptr, shape.total_tokens, shape.hidden, HG_BF16);

    let mut ws_bytes = 0usize;
    backend.check(
        unsafe { ws_fn(&tx, w1_arg, w2_arg, &toff, &tout, &mut ws_bytes) },
        "moe_grouped_gemm_workspace",
    )?;
    let ws = backend.malloc(ws_bytes)?;

    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(
            unsafe { run_fn(&tx, w1_arg, w2_arg, &toff, &mut tout, 10.0, ws.ptr, ws.bytes, stream.ptr) },
            "moe_grouped_gemm",
        )
    })
}

fn time_mla_shape(
    backend: &LoadedBackend,
    spec: &SpecConfig,
    shape: &OpA3Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let total_q = shape.batch * shape.seq_q;
    let skv = shape.seq_kv;
    let hq = shape.n_heads;
    let hd = shape.head_dim;
    let rd = shape.rope_dim;
    let topk = shape.topk;

    let mut rng = Rng::new(1003 + (total_q as u64));
    let qb = vec_to_bf16_bytes(&(0..(total_q * hq * hd) as usize).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<_>>());
    let kvb = vec_to_bf16_bytes(&(0..(skv * hd) as usize).map(|_| rng.next_f32(-0.5, 0.5)).collect::<Vec<_>>());
    let mut idx = vec![0i32; (total_q * topk) as usize];
    for t in 0..(total_q as usize) {
        for j in 0..(topk as usize) {
            idx[t * (topk as usize) + j] = ((t * 13 + j) % (skv as usize)) as i32;
        }
    }
    let pos: Vec<i32> = (0..total_q as i32).collect();
    let max_pos = (total_q + 8) as usize;
    let mut cs = vec![0.0f32; max_pos * (rd as usize)];
    for p in 0..max_pos {
        for j in 0..(rd as usize / 2) {
            let ang = (p as f32) * (1.0f32 / (10000.0f32.powf((2 * j) as f32 / (rd as f32))));
            cs[p * (rd as usize) + j] = ang.cos();
            cs[p * (rd as usize) + (rd as usize / 2) + j] = ang.sin();
        }
    }

    let stream = backend.stream_create()?;
    let q_buf = backend.malloc(qb.len())?;
    let kv_buf = backend.malloc(kvb.len())?;
    let idx_buf = backend.malloc(idx.len() * 4)?;
    let pos_buf = backend.malloc(pos.len() * 4)?;
    let cs_buf = backend.malloc(cs.len() * 4)?;
    let out_buf = backend.malloc(qb.len())?;
    let lse_buf = backend.malloc((total_q * hq * 4) as usize)?;
    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&kv_buf, &kvb, &stream)?;
    backend.memcpy_h2d_sync(&idx_buf, &i32_slice_to_bytes(&idx), &stream)?;
    backend.memcpy_h2d_sync(&pos_buf, &i32_slice_to_bytes(&pos), &stream)?;
    backend.memcpy_h2d_sync(&cs_buf, &f32_slice_to_bytes(&cs), &stream)?;

    let tq = HgTensor::row_major_3d(q_buf.ptr, total_q, hq, hd, HG_BF16);
    let tkv = HgTensor::row_major_3d(kv_buf.ptr, skv, 1, hd, HG_BF16);
    let tidx = HgTensor::row_major_3d(idx_buf.ptr, total_q, 1, topk, HG_I32);
    let tpos = HgTensor::row_major_1d(pos_buf.ptr, total_q, HG_I32);
    let tcs = HgTensor::row_major_2d(cs_buf.ptr, max_pos as i64, rd, HG_F32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, total_q, hq, hd, HG_BF16);
    let mut tlse = HgTensor::row_major_2d(lse_buf.ptr, total_q, hq, HG_F32);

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
        sliding_window: shape.sliding_window as i32,
        rope_dim: rd as i32,
        is_causal: 1,
        is_decode: if shape.is_decode { 1 } else { 0 },
        reserved: 0,
    };

    let (ws_fn, run_fn) = if shape.is_decode {
        (
            backend.vt().mla_decode_workspace.unwrap(),
            backend.vt().mla_decode.unwrap(),
        )
    } else {
        (
            backend.vt().mla_prefill_workspace.unwrap(),
            backend.vt().mla_prefill.unwrap(),
        )
    };
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "mla_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "mla")
    })
}

fn time_indexer_shape(
    backend: &LoadedBackend,
    shape: &OpA4Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let (sq, skv, nh, hd, topk) = (
        shape.seq_q,
        shape.seq_kv,
        shape.n_heads,
        shape.head_dim,
        shape.topk as i32,
    );
    let mut rng = Rng::new(1104 + (sq as u64));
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

    let ws_fn = backend.vt().indexer_topk_workspace.unwrap();
    let run_fn = backend.vt().indexer_topk.unwrap();
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "indexer_topk_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "indexer_topk")
    })
}

fn time_rmsnorm_shape(
    backend: &LoadedBackend,
    spec: &SpecConfig,
    m: i64,
    d: i64,
    group_size: i32,
    do_quant: bool,
    has_residual: bool,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let fix = RmsNormFixture::generate(
        m,
        d,
        group_size,
        do_quant,
        has_residual,
        spec.meta.rms_norm_eps,
        888 + (m as u64),
    );
    let stream = backend.stream_create()?;
    let xb = u16_slice_to_bytes(&fix.x_u16);
    let wb = u16_slice_to_bytes(&fix.w_u16);
    let rb = u16_slice_to_bytes(&fix.res_u16);

    let x_buf = backend.malloc(xb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let res_buf = if has_residual {
        let b = backend.malloc(rb.len())?;
        backend.memcpy_h2d_sync(&b, &rb, &stream)?;
        Some(b)
    } else {
        None
    };
    let ro_buf = if has_residual {
        Some(backend.malloc(xb.len())?)
    } else {
        None
    };
    let yo_buf = if do_quant {
        Some(backend.malloc(xb.len())?)
    } else {
        None
    };
    let y_buf = backend.malloc(if do_quant { (m * d) as usize } else { xb.len() })?;
    let groups = (d / (group_size as i64)) as usize;
    let sf_buf = if do_quant {
        Some(backend.malloc((m as usize) * groups)?)
    } else {
        None
    };
    backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;

    let tx = HgTensor::row_major_2d(x_buf.ptr, m, d, HG_BF16);
    let tw = HgTensor::row_major_1d(w_buf.ptr, d, HG_BF16);
    let tres = res_buf.as_ref().map(|b| HgTensor::row_major_2d(b.ptr, m, d, HG_BF16));
    let mut tro = ro_buf.as_ref().map(|b| HgTensor::row_major_2d(b.ptr, m, d, HG_BF16));
    let mut tyo = yo_buf.as_ref().map(|b| HgTensor::row_major_2d(b.ptr, m, d, HG_BF16));
    let mut ty = HgTensor::row_major_2d(y_buf.ptr, m, d, if do_quant { HG_FP8_E4M3 } else { HG_BF16 });
    if do_quant {
        ty.scale_data = sf_buf.as_ref().unwrap().ptr;
        ty.scale_ndim = 2;
        ty.scale_dtype = HG_UE8M0;
        ty.scale_shape[0] = m;
        ty.scale_shape[1] = groups as i64;
        ty.scale_stride[0] = groups as i64;
        ty.scale_stride[1] = 1;
    }

    let args = HgRmsnormQuantArgs {
        x: &tx,
        w: &tw,
        residual: tres.as_ref().map_or(ptr::null(), |t| t as *const HgTensor),
        y: &mut ty,
        residual_out: tro.as_mut().map_or(ptr::null_mut(), |t| t as *mut HgTensor),
        y_origin: tyo.as_mut().map_or(ptr::null_mut(), |t| t as *mut HgTensor),
        eps: fix.eps,
        out_scale: 1.0,
        group_size: if do_quant { group_size } else { 0 },
        round_sf_ue8m0: 1,
    };

    let ws_fn = backend.vt().rmsnorm_quant_workspace.unwrap();
    let run_fn = backend.vt().rmsnorm_quant.unwrap();
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "rmsnorm_quant_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(
            unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
            "rmsnorm_quant",
        )
    })
}

fn time_kv_norm_shape(
    backend: &LoadedBackend,
    spec: &SpecConfig,
    shape: &OpB2Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let (n, d, rd) = (shape.n, shape.d, shape.rope_dim);
    let mut rng = Rng::new(1202 + (n as u64));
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
        cast_back: shape.cast_back,
        group_size: 32,
        reserved: 0,
    };

    let ws_fn = backend.vt().kv_norm_rope_write_workspace.unwrap();
    let run_fn = backend.vt().kv_norm_rope_write.unwrap();
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "kv_norm_rope_write_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(
            unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
            "kv_norm_rope_write",
        )
    })
}

fn time_router_shape(
    backend: &LoadedBackend,
    shape: &OpB3Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let (t, e, h, k) = (shape.tokens, shape.num_experts, shape.hidden, shape.num_topk);
    let mut rng = Rng::new(1303 + (t as u64));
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

    let ws_fn = backend.vt().moe_router_gate_workspace.unwrap();
    let run_fn = backend.vt().moe_router_gate.unwrap();
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "moe_router_gate_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(
            unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
            "moe_router_gate",
        )
    })
}

fn time_mhc_shape(
    backend: &LoadedBackend,
    spec: &SpecConfig,
    shape: &OpB4Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let (n, h) = (shape.tokens, shape.hidden);
    let mut rng = Rng::new(1404 + (n as u64));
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
        sinkhorn_iters: shape.sinkhorn_iters,
    };
    let post_args = HgMhcPostArgs {
        comb_sinkhorn: &tcomb,
        residual: &ttr,
        post_mix: &tpost,
        layer_out: &tlout,
        out_trunk: &mut tout,
    };

    let pre_ws = backend.vt().mhc_pre_mix_workspace.unwrap();
    let pre_fn = backend.vt().mhc_pre_mix.unwrap();
    let post_fn = backend.vt().mhc_post_mix.unwrap();
    let mut ws_bytes = 0usize;
    backend.check(unsafe { pre_ws(&pre_args, &mut ws_bytes) }, "mhc_pre_mix_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    measure_graph_or_eager(backend, &stream, opts, || {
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

fn time_sampling_shape(
    backend: &LoadedBackend,
    shape: &OpB5Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let (b, v) = (shape.batch, shape.vocab);
    let mut rng = Rng::new(1505 + (b as u64));
    let lb = vec_to_bf16_bytes(&(0..(b * v) as usize).map(|_| rng.next_f32(-4.0, 4.0)).collect::<Vec<_>>());
    let stream = backend.stream_create()?;
    let l_buf = backend.malloc(lb.len())?;
    let i1_buf = backend.malloc((b * 4) as usize)?;
    let i2_buf = backend.malloc((b * 4) as usize)?;
    let v1_buf = backend.malloc((b * 4) as usize)?;
    let v2_buf = backend.malloc((b * 4) as usize)?;
    let nf_buf = backend.malloc((b * 4) as usize)?;
    backend.memcpy_h2d_sync(&l_buf, &lb, &stream)?;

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

    let ws_fn = backend.vt().sampling_top2_workspace.unwrap();
    let run_fn = backend.vt().sampling_top2.unwrap();
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "sampling_top2_workspace")?;
    let ws = backend.malloc(ws_bytes)?;

    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(
            unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
            "sampling_top2",
        )
    })
}

fn time_engram_shape(
    backend: &LoadedBackend,
    shape: &OpC1Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let (tok, hc, h) = (shape.tokens, shape.hc_mult, shape.hidden);
    let mut rng = Rng::new(1601 + (tok as u64));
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
    let ws_fn = backend.vt().engram_gate_workspace.unwrap();
    let run_fn = backend.vt().engram_gate.unwrap();
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "engram_gate_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "engram_gate")
    })
}

fn time_draft_conf_shape(
    backend: &LoadedBackend,
    shape: &OpC2Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let (rows, ne, mr) = (shape.rows, shape.n_embed, shape.markov_rank);
    let mut rng = Rng::new(1701 + (rows as u64));
    let x0b = u16_slice_to_bytes(&(0..(rows * ne) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let x1b = if shape.has_markov_emb && mr > 0 {
        u16_slice_to_bytes(&(0..(rows * mr) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>())
    } else {
        Vec::new()
    };
    let wb = u16_slice_to_bytes(&(0..(ne + mr) as usize).map(|_| rng.next_bf16(-0.2, 0.2)).collect::<Vec<_>>());
    let stream = backend.stream_create()?;
    let x0_buf = backend.malloc(x0b.len())?;
    let x1_buf = if !x1b.is_empty() {
        let b = backend.malloc(x1b.len())?;
        backend.memcpy_h2d_sync(&b, &x1b, &stream)?;
        Some(b)
    } else {
        None
    };
    let w_buf = backend.malloc(wb.len())?;
    let out_buf = backend.malloc((rows * 4) as usize)?;
    backend.memcpy_h2d_sync(&x0_buf, &x0b, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;

    let tx0 = HgTensor::row_major_2d(x0_buf.ptr, rows, ne, HG_BF16);
    let tx1 = x1_buf.as_ref().map(|b| HgTensor::row_major_2d(b.ptr, rows, mr, HG_BF16));
    let tw = HgTensor::row_major_1d(w_buf.ptr, ne + mr, HG_BF16);
    let mut tout = HgTensor::row_major_1d(out_buf.ptr, rows, HG_F32);
    let args = HgDraftConfidenceArgs {
        x0: &tx0,
        x1: tx1.as_ref().map_or(ptr::null(), |t| t as *const HgTensor),
        weight: &tw,
        out: &mut tout,
        temperature: 1.5,
        has_markov_emb: if shape.has_markov_emb { 1 } else { 0 },
    };
    let ws_fn = backend.vt().draft_confidence_workspace.unwrap();
    let run_fn = backend.vt().draft_confidence.unwrap();
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "draft_confidence_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "draft_confidence")
    })
}

fn time_vision_shape(
    backend: &LoadedBackend,
    shape: &OpC3Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let total = shape.batch * shape.patches_per_image;
    let (nh, hd) = (shape.n_heads, shape.head_dim);
    let mut rng = Rng::new(1801 + (total as u64));
    let qb = u16_slice_to_bytes(&(0..(total * nh * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let kb = u16_slice_to_bytes(&(0..(total * nh * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let vb = u16_slice_to_bytes(&(0..(total * nh * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let cu: Vec<i32> = (0..=shape.batch).map(|b| (b * shape.patches_per_image) as i32).collect();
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

    let tq = HgTensor::row_major_3d(q_buf.ptr, total, nh, hd, HG_BF16);
    let tk = HgTensor::row_major_3d(k_buf.ptr, total, nh, hd, HG_BF16);
    let tv = HgTensor::row_major_3d(v_buf.ptr, total, nh, hd, HG_BF16);
    let tcu = HgTensor::row_major_1d(cu_buf.ptr, shape.batch + 1, HG_I32);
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
    let ws_fn = backend.vt().vision_attn_varlen_workspace.unwrap();
    let run_fn = backend.vt().vision_attn_varlen.unwrap();
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "vision_attn_varlen_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "vision_attn_varlen")
    })
}

fn time_adaln_shape(
    backend: &LoadedBackend,
    shape: &OpC4Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let (rows, h, nm) = (shape.rows, shape.hidden, shape.num_mod_rows);
    let mut rng = Rng::new(1901 + (rows as u64));
    let xb = u16_slice_to_bytes(&(0..(rows * h) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let wb = u16_slice_to_bytes(&(0..h as usize).map(|_| rng.next_bf16(0.5, 1.5)).collect::<Vec<_>>());
    let mb = u16_slice_to_bytes(&(0..(nm * 6 * h) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let idx: Vec<i32> = (0..rows).map(|r| (r % nm) as i32).collect();
    let ib = i32_slice_to_bytes(&idx);

    let stream = backend.stream_create()?;
    let x_buf = backend.malloc(xb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let m_buf = backend.malloc(mb.len())?;
    let i_buf = backend.malloc(ib.len())?;
    let out_buf = backend.malloc(xb.len())?;
    backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.memcpy_h2d_sync(&m_buf, &mb, &stream)?;
    backend.memcpy_h2d_sync(&i_buf, &ib, &stream)?;

    let tx = HgTensor::row_major_2d(x_buf.ptr, rows, h, HG_BF16);
    let tw = HgTensor::row_major_1d(w_buf.ptr, h, HG_BF16);
    let tm = HgTensor::row_major_2d(m_buf.ptr, nm, 6 * h, HG_BF16);
    let ti = HgTensor::row_major_1d(i_buf.ptr, rows, HG_I32);
    let mut tout = HgTensor::row_major_2d(out_buf.ptr, rows, h, HG_BF16);
    let args = HgAdalnModulateArgs {
        x: &tx, weight: &tw, mod_table: &tm, indices: &ti, out: &mut tout,
        shift_col_offset: 0, scale_col_offset: h, eps: 1e-5,
        do_rmsnorm: if shape.do_rmsnorm { 1 } else { 0 },
    };
    let ws_fn = backend.vt().adaln_modulate_workspace.unwrap();
    let run_fn = backend.vt().adaln_modulate.unwrap();
    let mut ws_b = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_b) }, "adaln_modulate_workspace")?;
    let ws = backend.malloc(ws_b)?;
    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "adaln_modulate")
    })
}

fn time_qknorm_rope_3d_shape(
    backend: &LoadedBackend,
    shape: &OpC5Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let (tok, hq, hk, hd, rd) = (shape.tokens, shape.n_heads_q, shape.n_heads_kv, shape.head_dim, shape.rot_dim);
    let mut rng = Rng::new(2001 + (tok as u64));
    let qb = u16_slice_to_bytes(&(0..(tok * hq * hd) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let kb = u16_slice_to_bytes(&(0..(tok * hk * hd) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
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

    let tq = HgTensor::row_major_3d(q_buf.ptr, tok, hq, hd, HG_BF16);
    let tk = HgTensor::row_major_3d(k_buf.ptr, tok, hk, hd, HG_BF16);
    let tw = HgTensor::row_major_1d(w_buf.ptr, hd, HG_BF16);
    let tcs = HgTensor::row_major_2d(cs_buf.ptr, tok, rd as i64, HG_BF16);
    let tp = HgTensor::row_major_1d(p_buf.ptr, tok, HG_I32);
    let mut tqo = HgTensor::row_major_3d(qo_buf.ptr, tok, hq, hd, HG_BF16);
    let mut tko = HgTensor::row_major_3d(ko_buf.ptr, tok, hk, hd, HG_BF16);
    let args = HgQknormRope3dArgs {
        q: &tq, k: &tk, q_weight: &tw, k_weight: &tw, cos_sin_cache: &tcs, positions: &tp,
        q_out: &mut tqo, k_out: &mut tko, rot_dim: rd, eps: 1e-5,
    };
    let ws_fn = backend.vt().qknorm_rope_3d_workspace.unwrap();
    let run_fn = backend.vt().qknorm_rope_3d.unwrap();
    let mut ws_b = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_b) }, "qknorm_rope_3d_workspace")?;
    let ws = backend.malloc(ws_b)?;
    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "qknorm_rope_3d")
    })
}

fn time_dit_attn_shape(
    backend: &LoadedBackend,
    shape: &OpC6Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let total = shape.batch * shape.seq_len;
    let (hq, hkv, hd) = (shape.n_heads_q, shape.n_heads_kv, shape.head_dim);
    let mut rng = Rng::new(2101 + (total as u64));
    let (qb, kb, vb) = if shape.is_fp8 {
        (
            (0..(total * hq * hd) as usize).map(|_| rng.next_fp8_e4m3()).collect::<Vec<_>>(),
            (0..(total * hkv * hd) as usize).map(|_| rng.next_fp8_e4m3()).collect::<Vec<_>>(),
            (0..(total * hkv * hd) as usize).map(|_| rng.next_fp8_e4m3()).collect::<Vec<_>>(),
        )
    } else {
        (
            u16_slice_to_bytes(&(0..(total * hq * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>()),
            u16_slice_to_bytes(&(0..(total * hkv * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>()),
            u16_slice_to_bytes(&(0..(total * hkv * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>()),
        )
    };
    let cu: Vec<i32> = (0..=shape.batch).map(|b| (b * shape.seq_len) as i32).collect();
    let cub = i32_slice_to_bytes(&cu);

    let stream = backend.stream_create()?;
    let q_buf = backend.malloc(qb.len())?;
    let k_buf = backend.malloc(kb.len())?;
    let v_buf = backend.malloc(vb.len())?;
    let cu_buf = backend.malloc(cub.len())?;
    let out_buf = backend.malloc((total * hq * hd * 2) as usize)?;
    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&k_buf, &kb, &stream)?;
    backend.memcpy_h2d_sync(&v_buf, &vb, &stream)?;
    backend.memcpy_h2d_sync(&cu_buf, &cub, &stream)?;

    let dt = if shape.is_fp8 { HG_FP8_E4M3 } else { HG_BF16 };
    let tq = HgTensor::row_major_3d(q_buf.ptr, total, hq, hd, dt);
    let tk = HgTensor::row_major_3d(k_buf.ptr, total, hkv, hd, dt);
    let tv = HgTensor::row_major_3d(v_buf.ptr, total, hkv, hd, dt);
    let tcu = HgTensor::row_major_1d(cu_buf.ptr, shape.batch + 1, HG_I32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, total, hq, hd, HG_BF16);
    let args = HgDitAttnVarlenArgs {
        q: &tq, k: &tk, v: &tv, cu_seqlens: &tcu, out: &mut tout,
        softmax_scale: (hd as f32).powf(-0.5),
        descale_q: if shape.is_fp8 { 0.25 } else { 1.0 },
        descale_k: if shape.is_fp8 { 0.25 } else { 1.0 },
        descale_v: if shape.is_fp8 { 0.25 } else { 1.0 },
        is_causal: if shape.is_causal { 1 } else { 0 },
    };
    let ws_fn = backend.vt().dit_attn_varlen_workspace.unwrap();
    let run_fn = backend.vt().dit_attn_varlen.unwrap();
    let mut ws_b = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_b) }, "dit_attn_varlen_workspace")?;
    let ws = backend.malloc(ws_b)?;
    let eff_opts = TimingOpts {
        warmups: if total >= 16384 { opts.warmups.min(5) } else { opts.warmups },
        iters: if total >= 16384 { opts.iters.min(20) } else { opts.iters },
        ..*opts
    };
    measure_graph_or_eager(backend, &stream, &eff_opts, || {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "dit_attn_varlen")
    })
}

fn time_ulysses_pack_shape(
    backend: &LoadedBackend,
    shape: &OpC7Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let (rows, nh, hd, ws_sp) = (shape.local_rows, shape.n_heads, shape.head_dim, shape.world_size);
    let hl = nh / (ws_sp as i64);
    let mut rng = Rng::new(2201 + (rows as u64));
    let qb = u16_slice_to_bytes(&(0..(rows * nh * hd) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let stream = backend.stream_create()?;
    let q_buf = backend.malloc(qb.len())?;
    let k_buf = backend.malloc(qb.len())?;
    let v_buf = backend.malloc(qb.len())?;
    let pack_buf = backend.malloc(qb.len() * 3)?;
    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&k_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&v_buf, &qb, &stream)?;

    let tq = HgTensor::row_major_3d(q_buf.ptr, rows, nh, hd, HG_BF16);
    let tk = HgTensor::row_major_3d(k_buf.ptr, rows, nh, hd, HG_BF16);
    let tv = HgTensor::row_major_3d(v_buf.ptr, rows, nh, hd, HG_BF16);
    let mut tpack = HgTensor::row_major_2d(pack_buf.ptr, ws_sp as i64, rows * hl * 3 * hd, HG_BF16);
    let args = HgUlyssesPackQkvArgs { q: &tq, k: &tk, v: &tv, packed_out: &mut tpack, world_size: ws_sp };
    let run_fn = backend.vt().ulysses_pack_qkv.unwrap();
    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(unsafe { run_fn(&args, ptr::null_mut(), 0, stream.ptr) }, "ulysses_pack_qkv")
    })
}

fn time_swiglu_quant_shape(
    backend: &LoadedBackend,
    shape: &OpC8Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let (rows, ffn) = (shape.rows, shape.ffn_dim);
    let mut rng = Rng::new(2301 + (rows as u64));
    let gub = u16_slice_to_bytes(&(0..(rows * 2 * ffn) as usize).map(|_| rng.next_bf16(-1.5, 1.5)).collect::<Vec<_>>());
    let kb = ffn / 32;
    let r_pad = ((rows + 127) / 128) * 128;
    let kb_pad = ((kb + 3) / 4) * 4;

    let stream = backend.stream_create()?;
    let gu_buf = backend.malloc(gub.len())?;
    let out_buf = backend.malloc(if shape.do_quant { (rows * ffn) as usize } else { (rows * ffn * 2) as usize })?;
    let sf_buf = if shape.do_quant { Some(backend.malloc((r_pad * kb_pad) as usize)?) } else { None };
    backend.memcpy_h2d_sync(&gu_buf, &gub, &stream)?;

    let tgu = HgTensor::row_major_2d(gu_buf.ptr, rows, 2 * ffn, HG_BF16);
    let mut tout = HgTensor::row_major_2d(out_buf.ptr, rows, ffn, if shape.do_quant { HG_FP8_E4M3 } else { HG_BF16 });
    let mut tsf = sf_buf.as_ref().map(|b| HgTensor::row_major_2d(b.ptr, rows, kb, HG_UE8M0));
    let args = HgSwigluQuantArgs {
        gate_up: &tgu, out: &mut tout,
        out_scale: tsf.as_mut().map_or(ptr::null_mut(), |t| t as *mut HgTensor),
        group_size: 32, swizzle_32_4_4: if shape.swizzle_32_4_4 { 1 } else { 0 },
    };
    let run_fn = backend.vt().swiglu_quant.unwrap();
    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(unsafe { run_fn(&args, ptr::null_mut(), 0, stream.ptr) }, "swiglu_quant")
    })
}

fn time_temporal_groupnorm_shape(
    backend: &LoadedBackend,
    shape: &OpC9Shape,
    opts: &TimingOpts,
) -> Result<TimingSample> {
    let (t, c, s) = (shape.frames, shape.channels, shape.spatial);
    let mut rng = Rng::new(2401 + (t as u64));
    let n = (t * c * s) as usize;
    let xb = if shape.is_bf16 {
        u16_slice_to_bytes(&(0..n).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>())
    } else {
        f32_slice_to_bytes(&(0..n).map(|_| rng.next_f32(-1.0, 1.0)).collect::<Vec<_>>())
    };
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

    let dt = if shape.is_bf16 { HG_BF16 } else { HG_F32 };
    let tx = HgTensor::row_major_3d(x_buf.ptr, t, c, s, dt);
    let tw = HgTensor::row_major_1d(w_buf.ptr, c, HG_F32);
    let tb = HgTensor::row_major_1d(b_buf.ptr, c, HG_F32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, t, c, s, dt);
    let args = HgTemporalGroupnormSiluArgs {
        x: &tx, weight: &tw, bias: &tb, out: &mut tout,
        num_groups: shape.num_groups, eps: 1e-6,
        do_silu: if shape.do_silu { 1 } else { 0 },
    };
    let run_fn = backend.vt().temporal_groupnorm_silu.unwrap();
    measure_graph_or_eager(backend, &stream, opts, || {
        backend.check(unsafe { run_fn(&args, ptr::null_mut(), 0, stream.ptr) }, "temporal_groupnorm_silu")
    })
}

pub fn run_gate3(
    backend: &LoadedBackend,
    spec: &SpecConfig,
    ops: &[OpId],
    cfg: &Gate3Config,
) -> Result<Gate3Report> {
    let is_cpu = backend.caps.is_reference_cpu != 0;
    let opts = TimingOpts {
        warmups: if is_cpu { 2 } else { spec.gates.system.warmups },
        iters: if is_cpu { 5 } else { spec.gates.system.measure_iters },
        retest_on_jitter: cfg.retest_on_jitter,
        max_jitter_pct: cfg.max_jitter_pct,
        max_retests: cfg.max_retests,
    };

    // 0. Device idle precheck via RT-01 rt_mem_info (before allocating benchmark buffers)
    let mut precheck_used_mb = None;
    let mut precheck_total_mb = None;
    let mut device_occupied_warning = false;
    if !is_cpu && backend.vt().rt_mem_info.is_some() {
        if let Ok((free_b, total_b)) = backend.mem_info() {
            let used_mb = total_b.saturating_sub(free_b) as f64 / (1024.0 * 1024.0);
            let total_mb = total_b as f64 / (1024.0 * 1024.0);
            precheck_used_mb = Some(used_mb);
            precheck_total_mb = Some(total_mb);
            if used_mb > cfg.occupied_warn_mb {
                device_occupied_warning = true;
                eprintln!(
                    "[hg-verify] WARNING: device {} reports {:.1} MiB / {:.1} MiB used before Gate 3 (threshold {:.1} MiB)",
                    backend.device_id, used_mb, total_mb, cfg.occupied_warn_mb
                );
                if !cfg.allow_occupied {
                    bail!(
                        "device {} is occupied ({:.1} MiB used > {:.1} MiB threshold); pass without --strict-idle to override",
                        backend.device_id,
                        used_mb,
                        cfg.occupied_warn_mb
                    );
                }
            }
        }
    }

    let probe_bytes = if is_cpu {
        32 * 1024 * 1024
    } else {
        spec.gates.roofline.hbm_probe_bytes
    };

    // 1. Empirical Read-Only beta_peak from RT-04 (median of 3 runs)
    let mut beta_peak_gbs = 1.0f64;
    if let Some(probe) = backend.vt().rt_probe_hbm_read_bw {
        let mut samples = Vec::new();
        for _ in 0..3 {
            let mut gbs = 0.0f64;
            backend.check(
                unsafe { probe(backend.device_id, probe_bytes, 3, &mut gbs) },
                "rt_probe_hbm_read_bw",
            )?;
            samples.push(gbs);
        }
        beta_peak_gbs = median_f64(&mut samples).max(1e-6);
    }

    // 1b. Empirical Read-Write streaming bandwidth via RT-02 D2D copy (zero ABI change)
    let beta_rw_peak_gbs = {
        let rw = measure_rw_hbm_bw(backend, probe_bytes).unwrap_or(0.0);
        if rw > 0.0 { rw } else { beta_peak_gbs }
    };

    // 1c. Empirical minimal dispatch / Graph-Replay launch floor t0_us (zero ABI change)
    let launch_floor_t0_us = measure_launch_floor_t0(backend, &opts).unwrap_or(0.0);

    // 2. Empirical B_comm from RT-05
    let mut b_comm_uni = None;
    let mut b_comm_bi = None;
    let mut lat_4k = None;
    if let Some(p2p) = backend.vt().rt_probe_p2p_bw {
        if backend.caps.supports_p2p != 0 && backend.caps.num_devices >= 2 {
            let dst = (backend.device_id + 1) % backend.caps.num_devices;
            let mut res = HgP2pProbeResult::default();
            if unsafe { p2p(backend.device_id, dst, 64 * 1024 * 1024, 5, &mut res) } == HG_OK {
                b_comm_uni = Some(res.p2p_unidir_gbs);
                b_comm_bi = Some(res.p2p_bidir_gbs);
                lat_4k = Some(res.small_msg_us);
            }
        }
    }

    // 3. Empirical F_peak from OP-A1 large GEMM
    let mut f_peak_bf16 = 0.0f64;
    let mut f_peak_fp8 = 0.0f64;
    if backend.vt().gemm_nt.is_some() && ops.contains(&OpId::OpA1) {
        let (pm, pn, pk) = if is_cpu { (32, 1280, 5120) } else { (8192, 5120, 5120) };
        let flops = 2.0 * (pm as f64) * (pn as f64) * (pk as f64);
        let t_bf16 = time_gemm_shape(backend, pm, pn, pk, false, &opts)?;
        f_peak_bf16 = flops / (t_bf16.median_us * 1e-6) / 1e12;
        if (backend.caps.supported_quants & HG_QUANT_FP8_UE8M0_32X32) != 0 {
            let t_fp8 = time_gemm_shape(backend, pm, pn, pk, true, &opts)?;
            f_peak_fp8 = flops / (t_fp8.median_us * 1e-6) / 1e12;
        }
    }

    let mut entries = Vec::new();
    let mut push_entry = |op: &str,
                          shape_name: String,
                          regime: &str,
                          bw_anchor: &str,
                          sample: TimingSample,
                          bytes: f64,
                          flops: f64,
                          f_denom: f64| {
        entries.push(make_entry(
            op,
            shape_name,
            regime,
            bw_anchor,
            sample,
            bytes,
            flops,
            beta_peak_gbs,
            beta_rw_peak_gbs,
            launch_floor_t0_us,
            f_denom,
            is_cpu,
            cfg.max_jitter_pct,
        ));
    };

    if ops.contains(&OpId::OpA1) && backend.vt().gemm_nt.is_some() {
        for shape in &spec.op_a1 {
            if is_cpu && !cfg.all_shapes && shape.profile != "parity" {
                continue;
            }
            for dt in &shape.dtypes {
                let is_fp8 = dt == "fp8";
                if is_fp8 && (backend.caps.supported_quants & HG_QUANT_FP8_UE8M0_32X32) == 0 {
                    continue;
                }
                let sample = time_gemm_shape(backend, shape.m, shape.n, shape.k, is_fp8, &opts)?;
                let flops = 2.0 * (shape.m as f64) * (shape.n as f64) * (shape.k as f64);
                let elem_ab = if is_fp8 { 1.0 } else { 2.0 };
                let sf_bytes = if is_fp8 {
                    ((shape.m * shape.k / 32) + (shape.n * shape.k / 128 * 4)) as f64
                } else {
                    0.0
                };
                let bytes = (shape.m * shape.k) as f64 * elem_ab
                    + (shape.n * shape.k) as f64 * elem_ab
                    + (shape.m * shape.n) as f64 * 2.0
                    + sf_bytes;
                let f_denom = if is_fp8 { f_peak_fp8 } else { f_peak_bf16 };
                push_entry("OP-A1", format!("{}_{}", shape.name, dt), &shape.regime, "ro", sample, bytes, flops, f_denom);
            }
        }
    }

    if !is_cpu && ops.contains(&OpId::OpA2) && backend.vt().moe_grouped_gemm.is_some() {
        for shape in &spec.op_a2 {
            for dtype_name in &shape.dtypes {
                let d_lower = dtype_name.to_ascii_lowercase();
                if d_lower == "fp8"
                    && (backend.caps.supported_quants & HG_QUANT_FP8_UE8M0_32X32) == 0
                {
                    continue;
                }
                if d_lower == "mxfp4"
                    && (backend.caps.supported_quants & HG_QUANT_MXFP4_FP8) == 0
                {
                    continue;
                }
                let sample = time_moe_shape(backend, shape, &d_lower, &opts)?;
                let flops = 6.0
                    * (shape.total_tokens as f64)
                    * (shape.hidden as f64)
                    * (shape.intermediate as f64);
                let active_experts = (shape.num_experts as f64).min(shape.total_tokens as f64);
                let (w_bytes_per_elem, io_bytes_per_tok, f_denom) = match d_lower.as_str() {
                    "fp8" => (1.0 + 1.0 / 32.0, 3.0 + 1.0 / 32.0, f_peak_fp8),
                    "mxfp4" => (0.5 + 1.0 / 32.0, 3.0 + 1.0 / 32.0, f_peak_fp8),
                    _ => (2.0, 4.0, f_peak_bf16),
                };
                let bytes = (shape.total_tokens as f64) * (shape.hidden as f64) * io_bytes_per_tok
                    + active_experts
                        * (3.0 * (shape.intermediate as f64) * (shape.hidden as f64) * w_bytes_per_elem);
                push_entry("OP-A2", format!("{}_{}", shape.name, d_lower), &shape.regime, "ro", sample, bytes, flops, f_denom);
            }
        }
    }

    if !is_cpu && ops.contains(&OpId::OpA3) && backend.vt().mla_prefill.is_some() {
        for shape in &spec.op_a3 {
            let sample = time_mla_shape(backend, spec, shape, &opts)?;
            let total_q = shape.batch * shape.seq_q;
            let flops = 4.0
                * (total_q as f64)
                * (shape.n_heads as f64)
                * (shape.topk as f64)
                * (shape.head_dim as f64);
            let bytes = ((total_q * shape.n_heads * shape.head_dim * 4)
                + (total_q * shape.topk * shape.head_dim * 2)) as f64;
            push_entry("OP-A3", shape.name.clone(), &shape.regime, "ro", sample, bytes, flops, f_peak_bf16);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpA4) && backend.vt().indexer_topk.is_some() {
        for shape in &spec.op_a4 {
            let sample = time_indexer_shape(backend, shape, &opts)?;
            let flops = 2.0
                * (shape.seq_q as f64)
                * (shape.seq_kv as f64)
                * (shape.n_heads as f64)
                * (shape.head_dim as f64);
            let bytes = ((shape.seq_q * shape.n_heads * shape.head_dim * 2)
                + (shape.seq_kv * shape.head_dim * 2)
                + (shape.seq_q * shape.seq_kv * 2)
                + (shape.seq_q * shape.topk * 4)) as f64;
            push_entry("OP-A4", shape.name.clone(), &shape.regime, "ro", sample, bytes, flops, f_peak_bf16);
        }
    }

    if ops.contains(&OpId::OpB1) && backend.vt().rmsnorm_quant.is_some() {
        for shape in &spec.op_b1 {
            if is_cpu && !cfg.all_shapes && shape.profile != "parity" {
                continue;
            }
            let sample = time_rmsnorm_shape(
                backend,
                spec,
                shape.m,
                shape.d,
                shape.group_size,
                shape.do_quant,
                shape.has_residual,
                &opts,
            )?;
            let mut bytes = (shape.m * shape.d * 2) as f64;
            if shape.has_residual {
                bytes += (shape.m * shape.d * 4) as f64;
            }
            if shape.do_quant {
                bytes += (shape.m * shape.d) as f64;
                bytes += (shape.m * shape.d * 2) as f64;
                bytes += (shape.m * shape.d / (shape.group_size as i64)) as f64;
            } else {
                bytes += (shape.m * shape.d * 2) as f64;
            }
            bytes += (shape.d * 2) as f64;
            push_entry("OP-B1", shape.name.clone(), &shape.regime, "rw", sample, bytes, 0.0, 0.0);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpB2) && backend.vt().kv_norm_rope_write.is_some() {
        for shape in &spec.op_b2 {
            let sample = time_kv_norm_shape(backend, spec, shape, &opts)?;
            let bytes = ((shape.n * shape.d * 4) + (shape.n * 528) + (shape.d * 2)) as f64;
            push_entry("OP-B2", shape.name.clone(), &shape.regime, "rw", sample, bytes, 0.0, 0.0);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpB3) && backend.vt().moe_router_gate.is_some() {
        for shape in &spec.op_b3 {
            let sample = time_router_shape(backend, shape, &opts)?;
            let flops = 2.0 * (shape.tokens as f64) * (shape.num_experts as f64) * (shape.hidden as f64);
            let bytes = ((shape.tokens * shape.hidden * 2)
                + (shape.num_experts * shape.hidden * 2)
                + (shape.tokens * (shape.num_topk as i64) * 8)) as f64;
            push_entry("OP-B3", shape.name.clone(), &shape.regime, "ro", sample, bytes, flops, f_peak_bf16);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpB4) && backend.vt().mhc_pre_mix.is_some() {
        for shape in &spec.op_b4 {
            let sample = time_mhc_shape(backend, spec, shape, &opts)?;
            // Pre reads x_trunk (4*H*2) + writes out_mixed (H*2); post reads x_trunk (4*H*2) + layer_out (H*2) + writes out_trunk (4*H*2)
            let bytes = (shape.tokens * shape.hidden * 28) as f64;
            push_entry("OP-B4", shape.name.clone(), &shape.regime, "rw", sample, bytes, 0.0, 0.0);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpB5) && backend.vt().sampling_top2.is_some() {
        for shape in &spec.op_b5 {
            let sample = time_sampling_shape(backend, shape, &opts)?;
            let bytes = (shape.batch * shape.vocab * 2) as f64;
            push_entry("OP-B5", shape.name.clone(), &shape.regime, "ro", sample, bytes, 0.0, 0.0);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpC1) && backend.vt().engram_gate.is_some() {
        for shape in &spec.op_c1 {
            let sample = time_engram_shape(backend, shape, &opts)?;
            let bytes = (shape.tokens * (3 * shape.hc_mult + 1) * shape.hidden * 2) as f64
                + (shape.hc_mult * shape.hidden * 4) as f64;
            push_entry("OP-C1", shape.name.clone(), &shape.regime, "rw", sample, bytes, 0.0, 0.0);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpC2) && backend.vt().draft_confidence.is_some() {
        for shape in &spec.op_c2 {
            let sample = time_draft_conf_shape(backend, shape, &opts)?;
            let cols = shape.n_embed + if shape.has_markov_emb { shape.markov_rank } else { 0 };
            let bytes = ((shape.rows * cols + cols) * 2 + shape.rows * 4) as f64;
            let flops = (2 * shape.rows * cols) as f64;
            push_entry("OP-C2", shape.name.clone(), &shape.regime, "ro", sample, bytes, flops, f_peak_bf16);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpC3) && backend.vt().vision_attn_varlen.is_some() {
        for shape in &spec.op_c3 {
            let sample = time_vision_shape(backend, shape, &opts)?;
            let total = shape.batch * shape.patches_per_image;
            let bytes = (total * shape.n_heads * shape.head_dim * 8) as f64;
            let flops = 4.0
                * (shape.batch as f64)
                * (shape.n_heads as f64)
                * ((shape.patches_per_image * shape.patches_per_image) as f64)
                * (shape.head_dim as f64);
            push_entry("OP-C3", shape.name.clone(), &shape.regime, "ro", sample, bytes, flops, f_peak_bf16);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpC4) && backend.vt().adaln_modulate.is_some() {
        for shape in &spec.op_c4 {
            let sample = time_adaln_shape(backend, shape, &opts)?;
            let bytes = ((shape.rows * shape.hidden * 4) + (shape.num_mod_rows * shape.hidden * 4)) as f64;
            push_entry("OP-C4", shape.name.clone(), &shape.regime, "rw", sample, bytes, 0.0, 0.0);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpC5) && backend.vt().qknorm_rope_3d.is_some() {
        for shape in &spec.op_c5 {
            let sample = time_qknorm_rope_3d_shape(backend, shape, &opts)?;
            let bytes = (shape.tokens * (shape.n_heads_q + shape.n_heads_kv) * shape.head_dim * 4
                + shape.tokens * (shape.rot_dim as i64) * 2) as f64;
            push_entry("OP-C5", shape.name.clone(), &shape.regime, "rw", sample, bytes, 0.0, 0.0);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpC6) && backend.vt().dit_attn_varlen.is_some() {
        for shape in &spec.op_c6 {
            let sample = time_dit_attn_shape(backend, shape, &opts)?;
            let total = shape.batch * shape.seq_len;
            let in_eb = if shape.is_fp8 { 1i64 } else { 2i64 };
            let bytes = (total * (shape.n_heads_q * (in_eb + 2) + shape.n_heads_kv * 2 * in_eb) * shape.head_dim) as f64;
            let causal_div = if shape.is_causal { 2.0 } else { 1.0 };
            let flops = (4.0 / causal_div)
                * (shape.batch as f64)
                * (shape.n_heads_q as f64)
                * ((shape.seq_len * shape.seq_len) as f64)
                * (shape.head_dim as f64);
            let fp = if shape.is_fp8 { f_peak_fp8 } else { f_peak_bf16 };
            push_entry("OP-C6", shape.name.clone(), &shape.regime, "ro", sample, bytes, flops, fp);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpC7) && backend.vt().ulysses_pack_qkv.is_some() {
        for shape in &spec.op_c7 {
            let sample = time_ulysses_pack_shape(backend, shape, &opts)?;
            let bytes = (shape.local_rows * shape.n_heads * shape.head_dim * 3 * 2 * 2) as f64;
            push_entry("OP-C7", shape.name.clone(), &shape.regime, "rw", sample, bytes, 0.0, 0.0);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpC8) && backend.vt().swiglu_quant.is_some() {
        for shape in &spec.op_c8 {
            let sample = time_swiglu_quant_shape(backend, shape, &opts)?;
            let out_eb = if shape.do_quant { 1i64 } else { 2i64 };
            let sf_b = if shape.do_quant { shape.rows * (shape.ffn_dim / 32) } else { 0 };
            let bytes = (shape.rows * (2 * shape.ffn_dim * 2 + shape.ffn_dim * out_eb) + sf_b) as f64;
            push_entry("OP-C8", shape.name.clone(), &shape.regime, "rw", sample, bytes, 0.0, 0.0);
        }
    }

    if !is_cpu && ops.contains(&OpId::OpC9) && backend.vt().temporal_groupnorm_silu.is_some() {
        for shape in &spec.op_c9 {
            let sample = time_temporal_groupnorm_shape(backend, shape, &opts)?;
            let eb = if shape.is_bf16 { 2i64 } else { 4i64 };
            let bytes = (shape.frames * shape.channels * shape.spatial * eb * 2) as f64;
            push_entry("OP-C9", shape.name.clone(), &shape.regime, "rw", sample, bytes, 0.0, 0.0);
        }
    }

    Ok(Gate3Report {
        baseline: HardwareBaseline {
            beta_peak_gbs,
            beta_rw_peak_gbs,
            launch_floor_t0_us,
            f_peak_bf16_tflops: f_peak_bf16,
            f_peak_fp8_tflops: f_peak_fp8,
            b_comm_unidir_gbs: b_comm_uni,
            b_comm_bidir_gbs: b_comm_bi,
            p2p_lat_4k_us: lat_4k,
            precheck_used_mb,
            precheck_total_mb,
            device_occupied_warning,
        },
        entries,
    })
}
