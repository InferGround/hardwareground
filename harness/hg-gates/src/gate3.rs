//! Gate 3: Empirical Roofline measurement (`beta_peak`, `F_peak`, `B_comm`,
//! Graph-Replay median latency, MBU, MFU, and Host Gap).

use anyhow::Result;
use hg_abi_sys::*;
use serde::Serialize;
use std::ptr;
use std::time::Instant;

use crate::ops_data::{maybe_repack_weight, GemmNtFixture, OpId, RmsNormFixture};
use crate::spec::SpecConfig;

#[derive(Debug, Clone, Serialize)]
pub struct HardwareBaseline {
    pub beta_peak_gbs: f64,
    pub f_peak_bf16_tflops: f64,
    pub f_peak_fp8_tflops: f64,
    pub b_comm_unidir_gbs: Option<f64>,
    pub b_comm_bidir_gbs: Option<f64>,
    pub p2p_lat_4k_us: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Gate3Entry {
    pub op: String,
    pub shape_name: String,
    pub regime: String, // "memory" or "compute"
    pub status: String,
    pub median_us: f64,
    pub host_gap_ratio: f64,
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

fn time_gemm_shape(
    backend: &LoadedBackend,
    m: i64,
    n: i64,
    k: i64,
    is_fp8: bool,
    warmups: usize,
    iters: usize,
) -> Result<(f64, f64)> {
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

    // Warmup before Graph capture
    for _ in 0..warmups {
        backend.check(unsafe { run_fn(&ta, b_arg, &mut td, ws.ptr, ws.bytes, stream.ptr) }, "gemm_nt warmup")?;
    }
    stream.sync()?;

    let graph = if backend.caps.supports_graph != 0 {
        Some(GraphExec::capture_one(&stream, || {
            backend.check(unsafe { run_fn(&ta, b_arg, &mut td, ws.ptr, ws.bytes, stream.ptr) }, "gemm_nt graph")
        })?)
    } else {
        None
    };

    let e0 = backend.event_create()?;
    let e1 = backend.event_create()?;
    let mut dev_us = Vec::with_capacity(iters);
    let wall_start = Instant::now();
    for _ in 0..iters {
        e0.record(&stream)?;
        if let Some(ref g) = graph {
            g.launch(&stream)?;
        } else {
            backend.check(unsafe { run_fn(&ta, b_arg, &mut td, ws.ptr, ws.bytes, stream.ptr) }, "gemm_nt run")?;
        }
        e1.record(&stream)?;
        stream.sync()?;
        dev_us.push((e0.elapsed_ms(&e1)? as f64) * 1000.0);
    }
    let wall_total_us = wall_start.elapsed().as_secs_f64() * 1e6;
    let sum_dev_us: f64 = dev_us.iter().sum();
    let host_gap = if wall_total_us > sum_dev_us && wall_total_us > 0.0 {
        (wall_total_us - sum_dev_us) / wall_total_us
    } else {
        0.0
    };
    Ok((median_f64(&mut dev_us), host_gap))
}

fn time_rmsnorm_shape(
    backend: &LoadedBackend,
    spec: &SpecConfig,
    m: i64,
    d: i64,
    group_size: i32,
    do_quant: bool,
    has_residual: bool,
    warmups: usize,
    iters: usize,
) -> Result<(f64, f64)> {
    let fix = RmsNormFixture::generate(m, d, group_size, do_quant, has_residual, spec.meta.rms_norm_eps, 888 + (m as u64));
    let stream = backend.stream_create()?;
    let xb = crate::math::u16_slice_to_bytes(&fix.x_u16);
    let wb = crate::math::u16_slice_to_bytes(&fix.w_u16);
    let rb = crate::math::u16_slice_to_bytes(&fix.res_u16);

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

    for _ in 0..warmups {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "rmsnorm_quant warmup")?;
    }
    stream.sync()?;

    let graph = if backend.caps.supports_graph != 0 {
        Some(GraphExec::capture_one(&stream, || {
            backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "rmsnorm_quant graph")
        })?)
    } else {
        None
    };

    let e0 = backend.event_create()?;
    let e1 = backend.event_create()?;
    let mut dev_us = Vec::with_capacity(iters);
    let wall_start = Instant::now();
    for _ in 0..iters {
        e0.record(&stream)?;
        if let Some(ref g) = graph {
            g.launch(&stream)?;
        } else {
            backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "rmsnorm_quant run")?;
        }
        e1.record(&stream)?;
        stream.sync()?;
        dev_us.push((e0.elapsed_ms(&e1)? as f64) * 1000.0);
    }
    let wall_total_us = wall_start.elapsed().as_secs_f64() * 1e6;
    let sum_dev_us: f64 = dev_us.iter().sum();
    let host_gap = if wall_total_us > sum_dev_us && wall_total_us > 0.0 {
        (wall_total_us - sum_dev_us) / wall_total_us
    } else {
        0.0
    };
    Ok((median_f64(&mut dev_us), host_gap))
}

pub fn run_gate3(
    backend: &LoadedBackend,
    spec: &SpecConfig,
    ops: &[OpId],
    all_shapes: bool,
) -> Result<Gate3Report> {
    let is_cpu = backend.caps.is_reference_cpu != 0;
    let warmups = if is_cpu { 2 } else { spec.gates.system.warmups };
    let iters = if is_cpu { 5 } else { spec.gates.system.measure_iters };

    // 1. Empirical beta_peak from RT-04 (median of 3 runs)
    let mut beta_peak_gbs = 1.0f64;
    if let Some(probe) = backend.vt().rt_probe_hbm_read_bw {
        let probe_bytes = if is_cpu {
            32 * 1024 * 1024
        } else {
            spec.gates.roofline.hbm_probe_bytes
        };
        let mut samples = Vec::new();
        for _ in 0..3 {
            let mut gbs = 0.0f64;
            backend.check(unsafe { probe(backend.device_id, probe_bytes, 3, &mut gbs) }, "rt_probe_hbm_read_bw")?;
            samples.push(gbs);
        }
        beta_peak_gbs = median_f64(&mut samples).max(1e-6);
    }

    // 2. Empirical B_comm from RT-05
    let mut b_comm_uni = None;
    let mut b_comm_bi = None;
    let mut lat_4k = None;
    if let Some(p2p) = backend.vt().rt_probe_p2p_bw {
        if backend.caps.supports_p2p != 0 && backend.caps.num_devices >= 2 {
            let dst = (backend.device_id + 1) % backend.caps.num_devices;
            let mut res = HgP2pProbeResult::default();
            if unsafe { p2p(backend.device_id, dst, 16 * 1024 * 1024, 5, &mut res) } == HG_OK {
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
        let (t_bf16_us, _) = time_gemm_shape(backend, pm, pn, pk, false, warmups, iters)?;
        f_peak_bf16 = flops / (t_bf16_us * 1e-6) / 1e12;
        if (backend.caps.supported_quants & HG_QUANT_FP8_UE8M0_32X32) != 0 {
            let (t_fp8_us, _) = time_gemm_shape(backend, pm, pn, pk, true, warmups, iters)?;
            f_peak_fp8 = flops / (t_fp8_us * 1e-6) / 1e12;
        }
    }

    let mut entries = Vec::new();

    if ops.contains(&OpId::OpA1) && backend.vt().gemm_nt.is_some() {
        for shape in &spec.op_a1 {
            if is_cpu && !all_shapes && shape.profile != "parity" {
                continue;
            }
            for dt in &shape.dtypes {
                let is_fp8 = dt == "fp8";
                if is_fp8 && (backend.caps.supported_quants & HG_QUANT_FP8_UE8M0_32X32) == 0 {
                    continue;
                }
                let (med_us, host_gap) = time_gemm_shape(backend, shape.m, shape.n, shape.k, is_fp8, warmups, iters)?;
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
                let t_s = (med_us * 1e-6).max(1e-12);
                let bw_gbs = bytes / t_s / 1e9;
                let tflops = flops / t_s / 1e12;
                let f_denom = if is_fp8 { f_peak_fp8 } else { f_peak_bf16 };
                let mbu = (bw_gbs / beta_peak_gbs).min(1.0);
                let mfu = if f_denom > 0.0 { (tflops / f_denom).min(1.0) } else { 0.0 };
                entries.push(Gate3Entry {
                    op: "OP-A1".into(),
                    shape_name: format!("{}_{}", shape.name, dt),
                    regime: shape.regime.clone(),
                    status: "MEASURED".into(),
                    median_us: med_us,
                    host_gap_ratio: host_gap,
                    bw_gbs,
                    tflops,
                    mbu,
                    mfu,
                });
            }
        }
    }

    if ops.contains(&OpId::OpB1) && backend.vt().rmsnorm_quant.is_some() {
        for shape in &spec.op_b1 {
            if is_cpu && !all_shapes && shape.profile != "parity" {
                continue;
            }
            let (med_us, host_gap) = time_rmsnorm_shape(
                backend,
                spec,
                shape.m,
                shape.d,
                shape.group_size,
                shape.do_quant,
                shape.has_residual,
                warmups,
                iters,
            )?;
            let mut bytes = (shape.m * shape.d * 2) as f64; // read x
            if shape.has_residual {
                bytes += (shape.m * shape.d * 2 * 2) as f64; // read residual + write residual_out
            }
            if shape.do_quant {
                bytes += (shape.m * shape.d) as f64; // write fp8 y
                bytes += (shape.m * shape.d * 2) as f64; // write bf16 y_origin
                bytes += (shape.m * shape.d / (shape.group_size as i64)) as f64; // write sf
            } else {
                bytes += (shape.m * shape.d * 2) as f64; // write bf16 y
            }
            bytes += (shape.d * 2) as f64; // read w
            let t_s = (med_us * 1e-6).max(1e-12);
            let bw_gbs = bytes / t_s / 1e9;
            let mbu = (bw_gbs / beta_peak_gbs).min(1.0);
            entries.push(Gate3Entry {
                op: "OP-B1".into(),
                shape_name: shape.name.clone(),
                regime: shape.regime.clone(),
                status: "MEASURED".into(),
                median_us: med_us,
                host_gap_ratio: host_gap,
                bw_gbs,
                tflops: 0.0,
                mbu,
                mfu: 0.0,
            });
        }
    }

    Ok(Gate3Report {
        baseline: HardwareBaseline {
            beta_peak_gbs,
            f_peak_bf16_tflops: f_peak_bf16,
            f_peak_fp8_tflops: f_peak_fp8,
            b_comm_unidir_gbs: b_comm_uni,
            b_comm_bidir_gbs: b_comm_bi,
            p2p_lat_4k_us: lat_4k,
        },
        entries,
    })
}
