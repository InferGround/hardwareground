//! Gate 2: System compliance checks (zero hot-path malloc, async launch < 20us,
//! Graph Capture & 100x Replay, 8-process EP8 concurrency, and ldd dependency gate).

use anyhow::{bail, Context, Result};
use hg_abi_sys::*;
use serde::Serialize;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use crate::math::sha256_bytes;
use crate::ops_data::{maybe_repack_weight, GemmNtFixture, OpId, RmsNormFixture};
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
        check: if strict_b200 { "ldd_b200_pure_source" } else { "ldd_dependencies" }.into(),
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
        return Ok(Gate2Entry {
            check: label.into(),
            status: "SKIPPED".into(),
            mem_delta_bytes: None,
            host_launch_us: None,
            graph_match: None,
            detail: "gemm_nt_workspace is NULL".into(),
        });
    };
    let Some(run_fn) = backend.vt().gemm_nt else {
        return Ok(Gate2Entry {
            check: label.into(),
            status: "SKIPPED".into(),
            mem_delta_bytes: None,
            host_launch_us: None,
            graph_match: None,
            detail: "gemm_nt is NULL".into(),
        });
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

    // Warmup before memory-delta & async latency measurement
    backend.check(unsafe { run_fn(&ta, b_arg, &mut td, ws.ptr, ws.bytes, stream.ptr) }, "gemm_nt warmup")?;
    stream.sync()?;

    let mut eager_bytes = vec![0u8; (m * n * 2) as usize];
    backend.memcpy_d2h_sync(&mut eager_bytes, &d_buf, &stream)?;
    let eager_hash = sha256_bytes(&eager_bytes);

    let (free_before, _) = backend.mem_info()?;
    let n_async = if backend.caps.is_reference_cpu != 0 { 5 } else { 100 };
    let t0 = Instant::now();
    for _ in 0..n_async {
        backend.check(unsafe { run_fn(&ta, b_arg, &mut td, ws.ptr, ws.bytes, stream.ptr) }, "gemm_nt async")?;
    }
    let host_elapsed_us = (t0.elapsed().as_secs_f64() * 1e6) / (n_async as f64);
    stream.sync()?;
    let (free_after, _) = backend.mem_info()?;
    let mem_delta = (free_before as i64) - (free_after as i64);

    let mut graph_match = None;
    if backend.caps.supports_graph != 0 {
        let gexec = GraphExec::capture_one(&stream, || {
            backend.check(unsafe { run_fn(&ta, b_arg, &mut td, ws.ptr, ws.bytes, stream.ptr) }, "gemm_nt graph")
        })?;
        backend.zero_device_buf(&d_buf, &stream)?;
        for _ in 0..spec.gates.system.graph_replays {
            gexec.launch(&stream)?;
        }
        stream.sync()?;
        let mut graph_bytes = vec![0u8; (m * n * 2) as usize];
        backend.memcpy_d2h_sync(&mut graph_bytes, &d_buf, &stream)?;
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

fn check_rmsnorm_system_compliance(backend: &LoadedBackend, spec: &SpecConfig) -> Result<Gate2Entry> {
    let Some(ws_fn) = backend.vt().rmsnorm_quant_workspace else {
        return Ok(Gate2Entry {
            check: "OP-B1_sys".into(),
            status: "SKIPPED".into(),
            mem_delta_bytes: None,
            host_launch_us: None,
            graph_match: None,
            detail: "rmsnorm_quant_workspace is NULL".into(),
        });
    };
    let Some(run_fn) = backend.vt().rmsnorm_quant else {
        return Ok(Gate2Entry {
            check: "OP-B1_sys".into(),
            status: "SKIPPED".into(),
            mem_delta_bytes: None,
            host_launch_us: None,
            graph_match: None,
            detail: "rmsnorm_quant is NULL".into(),
        });
    };

    let fix = RmsNormFixture::generate(32, 5120, 32, true, true, spec.meta.rms_norm_eps, 2025);
    let stream = backend.stream_create()?;
    let xb = crate::math::u16_slice_to_bytes(&fix.x_u16);
    let wb = crate::math::u16_slice_to_bytes(&fix.w_u16);
    let rb = crate::math::u16_slice_to_bytes(&fix.res_u16);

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

    backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "rmsnorm_quant warmup")?;
    stream.sync()?;
    let mut eager_y = vec![0u8; (fix.m * fix.d) as usize];
    backend.memcpy_d2h_sync(&mut eager_y, &y_buf, &stream)?;
    let eager_hash = sha256_bytes(&eager_y);

    let (free_before, _) = backend.mem_info()?;
    let n_async = if backend.caps.is_reference_cpu != 0 { 10 } else { 100 };
    let t0 = Instant::now();
    for _ in 0..n_async {
        backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "rmsnorm_quant async")?;
    }
    let host_elapsed_us = (t0.elapsed().as_secs_f64() * 1e6) / (n_async as f64);
    stream.sync()?;
    let (free_after, _) = backend.mem_info()?;
    let mem_delta = (free_before as i64) - (free_after as i64);

    let mut graph_match = None;
    if backend.caps.supports_graph != 0 {
        let gexec = GraphExec::capture_one(&stream, || {
            backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "rmsnorm_quant graph")
        })?;
        backend.zero_device_buf(&y_buf, &stream)?;
        for _ in 0..spec.gates.system.graph_replays {
            gexec.launch(&stream)?;
        }
        stream.sync()?;
        let mut gy = vec![0u8; (fix.m * fix.d) as usize];
        backend.memcpy_d2h_sync(&mut gy, &y_buf, &stream)?;
        graph_match = Some(sha256_bytes(&gy) == eager_hash);
    }

    let async_ok = backend.caps.is_reference_cpu != 0
        || host_elapsed_us < spec.gates.system.max_host_launch_us;
    let ok = mem_delta == 0 && async_ok && graph_match.unwrap_or(true);
    Ok(Gate2Entry {
        check: "OP-B1_sys".into(),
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

fn check_ep8_multiprocess(backend: &LoadedBackend) -> Result<Gate2Entry> {
    if backend.vt().ep_create.is_none() || backend.vt().ep_dispatch.is_none() {
        return Ok(Gate2Entry {
            check: "ep8_8process_concurrency".into(),
            status: "SKIPPED".into(),
            mem_delta_bytes: None,
            host_launch_us: None,
            graph_match: None,
            detail: "OP-A5 not implemented".into(),
        });
    }
    if backend.caps.is_reference_cpu == 0 && backend.caps.num_devices < 8 {
        return Ok(Gate2Entry {
            check: "ep8_8process_concurrency".into(),
            status: "SKIPPED".into(),
            mem_delta_bytes: None,
            host_launch_us: None,
            graph_match: None,
            detail: format!("requires 8 devices for multi-GPU EP8 (visible={})", backend.caps.num_devices),
        });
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

pub fn run_gate2(
    backend: &LoadedBackend,
    spec: &SpecConfig,
    ops: &[OpId],
    strict_b200: bool,
) -> Result<Vec<Gate2Entry>> {
    let mut entries = Vec::new();
    entries.push(check_ldd(&backend.path, strict_b200)?);

    if ops.contains(&OpId::OpA1) {
        entries.push(check_gemm_system_compliance(backend, spec, false)?);
        if (backend.caps.supported_quants & HG_QUANT_FP8_UE8M0_32X32) != 0 {
            entries.push(check_gemm_system_compliance(backend, spec, true)?);
        }
    }
    if ops.contains(&OpId::OpB1) {
        entries.push(check_rmsnorm_system_compliance(backend, spec)?);
    }
    if ops.contains(&OpId::OpA5) {
        entries.push(check_ep8_multiprocess(backend)?);
    }
    Ok(entries)
}
