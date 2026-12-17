//! HardwareGround 3-gate verification library (`hg-gates`).

pub mod anti_drift;
pub mod gate1;
pub mod gate2;
pub mod gate3;
pub mod math;
pub mod ops_data;
pub mod oracle;
pub mod spec;

use anyhow::{bail, Context, Result};
use hg_abi_sys::LoadedBackend;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::gate1::Gate1Entry;
use crate::gate2::Gate2Entry;
use crate::gate3::{Gate3Config, Gate3Report};
use crate::math::sha256_bytes;
pub use ops_data::run_ulysses_worker;
use crate::ops_data::{run_ep_single_rank_on_backend, OpId};
use crate::spec::SpecConfig;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GateMode {
    All,
    Gate1,
    Gate2,
    Gate3,
}

impl GateMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "1" | "gate1" => Ok(Self::Gate1),
            "2" | "gate2" => Ok(Self::Gate2),
            "3" | "gate3" => Ok(Self::Gate3),
            _ => bail!("invalid gate mode: {} (expected all|1|2|3)", s),
        }
    }

    pub fn includes_gate1(&self) -> bool {
        matches!(self, Self::All | Self::Gate1)
    }
    pub fn includes_gate2(&self) -> bool {
        matches!(self, Self::All | Self::Gate2)
    }
    pub fn includes_gate3(&self) -> bool {
        matches!(self, Self::All | Self::Gate3)
    }
}

#[derive(Debug, Clone)]
pub struct VerifyConfig {
    pub backend_path: PathBuf,
    pub ref_backend_path: Option<PathBuf>,
    pub spec_path: PathBuf,
    pub gate: GateMode,
    pub ops: Option<Vec<OpId>>,
    pub device_id: i32,
    pub strict_b200: bool,
    pub all_shapes: bool,
    pub retest_on_jitter: bool,
    pub max_jitter_pct: f64,
    pub strict_idle: bool,
    pub report_md: Option<PathBuf>,
    pub report_json: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReportProvenance {
    pub hg_verify_version: String,
    pub timestamp_utc: String,
    pub hostname: String,
    pub os_kernel: String,
    pub backend_path: String,
    pub backend_sha256: String,
    pub backend_size_bytes: u64,
    pub ref_backend_sha256: Option<String>,
    pub spec_path: String,
    pub spec_sha256: String,
    pub ldd_needed: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BackendSummary {
    pub backend_name: String,
    pub device_name: String,
    pub arch_name: String,
    pub num_devices: i32,
    pub is_reference_cpu: bool,
    pub supports_graph: bool,
    pub supports_p2p: bool,
    pub broker_job_id: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    pub spec: String,
    pub provenance: ReportProvenance,
    pub backend: BackendSummary,
    pub gate1: Vec<Gate1Entry>,
    pub gate2: Vec<Gate2Entry>,
    pub gate3: Option<Gate3Report>,
    pub overall_pass: bool,
}

fn format_unix_utc(secs: u64) -> String {
    // Civil date from Unix epoch seconds (Howard Hinnant algorithm).
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year, m, d, hour, min, sec
    )
}

fn read_cmd_trimmed(prog: &str, args: &[&str]) -> String {
    Command::new(prog)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

fn hash_file_with_size(path: &Path) -> Result<(String, u64)> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("failed reading file for provenance hash: {}", path.display()))?;
    let sz = bytes.len() as u64;
    Ok((sha256_bytes(&bytes), sz))
}

fn collect_ldd_needed(path: &Path) -> Vec<String> {
    let Ok(output) = Command::new("ldd").arg(path).output() else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut libs = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(tok) = trimmed.split_whitespace().next() {
            libs.push(tok.to_string());
        }
    }
    libs
}

pub fn collect_provenance(
    backend_path: &Path,
    ref_backend_path: Option<&Path>,
    spec_path: &Path,
) -> Result<ReportProvenance> {
    let abs_backend = std::fs::canonicalize(backend_path).unwrap_or_else(|_| backend_path.to_path_buf());
    let (backend_sha256, backend_size_bytes) = hash_file_with_size(&abs_backend)?;
    let ref_backend_sha256 = match ref_backend_path {
        Some(p) => Some(hash_file_with_size(p)?.0),
        None => None,
    };
    let (spec_sha256, _) = hash_file_with_size(spec_path)?;
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let hostname = std::fs::read_to_string("/etc/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| read_cmd_trimmed("uname", &["-n"]));
    let os_kernel = read_cmd_trimmed("uname", &["-sr"]);
    let ldd_needed = collect_ldd_needed(&abs_backend);

    Ok(ReportProvenance {
        hg_verify_version: env!("CARGO_PKG_VERSION").to_string(),
        timestamp_utc: format_unix_utc(secs),
        hostname,
        os_kernel,
        backend_path: abs_backend.display().to_string(),
        backend_sha256,
        backend_size_bytes,
        ref_backend_sha256,
        spec_path: spec_path.display().to_string(),
        spec_sha256,
        ldd_needed,
    })
}

pub fn run_ep_worker(
    backend_path: &Path,
    dir: &str,
    tag: &str,
    rank: i32,
    ranks: i32,
) -> Result<()> {
    let backend = LoadedBackend::load(backend_path, rank, true, None)?;
    let _ = run_ep_single_rank_on_backend(
        &backend,
        tag,
        ranks,
        rank,
        8,
        512,
        64,
        6,
        dir,
        1024,
    )?;
    Ok(())
}

pub fn run_verification(cfg: &VerifyConfig) -> Result<VerifyReport> {
    let spec = SpecConfig::load(&cfg.spec_path)?;
    let provenance = collect_provenance(
        &cfg.backend_path,
        cfg.ref_backend_path.as_deref(),
        &cfg.spec_path,
    )?;
    let strict_requested = cfg.ops.is_some();
    let ops = cfg.ops.clone().unwrap_or_else(OpId::all);

    let target = LoadedBackend::load(&cfg.backend_path, cfg.device_id, true, None)
        .with_context(|| format!("failed to load target backend {}", cfg.backend_path.display()))?;
    let ref_backend = cfg
        .ref_backend_path
        .as_ref()
        .map(|p| LoadedBackend::load(p, 0, true, None))
        .transpose()
        .context("failed to load reference backend")?;

    let broker_job_id = std::env::var("DS_B200_JOB_ID")
        .ok()
        .filter(|s| !s.is_empty());

    let summary = BackendSummary {
        backend_name: target.caps.backend_name_str(),
        device_name: target.caps.device_name_str(),
        arch_name: target.caps.arch_name_str(),
        num_devices: target.caps.num_devices,
        is_reference_cpu: target.caps.is_reference_cpu != 0,
        supports_graph: target.caps.supports_graph != 0,
        supports_p2p: target.caps.supports_p2p != 0,
        broker_job_id,
    };

    let gate1 = if cfg.gate.includes_gate1() {
        eprintln!("[hg-verify] running Gate 1 on {} ops...", ops.len());
        gate1::run_gate1(&target, ref_backend.as_ref(), &spec, &ops, strict_requested)?
    } else {
        Vec::new()
    };

    let gate2 = if cfg.gate.includes_gate2() {
        eprintln!("[hg-verify] running Gate 2 (strict_b200={})...", cfg.strict_b200);
        gate2::run_gate2(&target, &spec, &ops, cfg.strict_b200)?
    } else {
        Vec::new()
    };

    let gate3 = if cfg.gate.includes_gate3() {
        eprintln!("[hg-verify] running Gate 3 empirical Roofline...");
        drop(target);
        let fast_target = LoadedBackend::load(&cfg.backend_path, cfg.device_id, false, None)?;
        let g3_cfg = Gate3Config {
            all_shapes: cfg.all_shapes,
            retest_on_jitter: cfg.retest_on_jitter,
            max_jitter_pct: cfg.max_jitter_pct,
            max_retests: 2,
            allow_occupied: !cfg.strict_idle,
            occupied_warn_mb: 4096.0,
        };
        Some(gate3::run_gate3(&fast_target, &spec, &ops, &g3_cfg)?)
    } else {
        None
    };
    eprintln!("[hg-verify] verification complete.");

    let g1_ok = gate1.iter().all(|e| e.status != "FAIL");
    let g2_ok = gate2.iter().all(|e| e.status != "FAIL");
    let overall_pass = g1_ok && g2_ok;

    let report = VerifyReport {
        spec: spec.meta.spec.clone(),
        provenance,
        backend: summary,
        gate1,
        gate2,
        gate3,
        overall_pass,
    };

    if let Some(ref md_path) = cfg.report_md {
        if let Some(parent) = md_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(md_path, format_markdown(&report))?;
    }
    if let Some(ref json_path) = cfg.report_json {
        if let Some(parent) = json_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(json_path, serde_json::to_string_pretty(&report)?)?;
    }

    Ok(report)
}

pub fn format_markdown(r: &VerifyReport) -> String {
    let mut s = String::new();
    s.push_str(&format!("# HardwareGround Verification Report (`{}`)\n\n", r.spec));
    s.push_str(&format!("- **Backend**: `{}`\n", r.backend.backend_name));
    s.push_str(&format!("- **Device**: `{}` (`{}` x{})\n", r.backend.device_name, r.backend.arch_name, r.backend.num_devices));
    s.push_str(&format!("- **Graph Support**: `{}` | **P2P Support**: `{}`\n", r.backend.supports_graph, r.backend.supports_p2p));
    if let Some(ref jid) = r.backend.broker_job_id {
        s.push_str(&format!("- **Broker Job ID**: `{}`\n", jid));
    }
    s.push_str(&format!(
        "- **Overall Verdict**: **{}**\n",
        if r.overall_pass { "PASS" } else { "FAIL" }
    ));
    s.push_str(&format!(
        "- **Provenance**: `backend_sha256={}` ({} B) | `spec_sha256={}` | `host={}` (`{}`) | `utc={}`\n\n",
        &r.provenance.backend_sha256[..16.min(r.provenance.backend_sha256.len())],
        r.provenance.backend_size_bytes,
        &r.provenance.spec_sha256[..16.min(r.provenance.spec_sha256.len())],
        r.provenance.hostname,
        r.provenance.os_kernel,
        r.provenance.timestamp_utc
    ));

    if !r.gate1.is_empty() {
        s.push_str("## Gate 1: Numerical Correctness, Negatives & Determinism\n\n");
        s.push_str("| Op | Case | Status | Cosine | Rel L2 | Negatives | Deterministic | Detail |\n");
        s.push_str("| -- | -- | -- | -- | -- | -- | -- | -- |\n");
        for e in &r.gate1 {
            let cos = e.cosine.map_or("-".into(), |v| format!("{:.6}", v));
            let l2 = e.rel_l2.map_or("-".into(), |v| format!("{:.3e}", v));
            s.push_str(&format!(
                "| `{}` | `{}` | **{}** | {} | {} | {} | {} | {} |\n",
                e.op, e.case_name, e.status, cos, l2, e.negatives_ok, e.deterministic_ok, e.detail
            ));
        }
        s.push('\n');
    }

    if !r.gate2.is_empty() {
        s.push_str("## Gate 2: System Compliance\n\n");
        s.push_str("| Check | Status | Mem Delta (B) | Host Launch (us) | Graph Match | Detail |\n");
        s.push_str("| -- | -- | -- | -- | -- | -- |\n");
        for e in &r.gate2 {
            let md = e.mem_delta_bytes.map_or("-".into(), |v| v.to_string());
            let hl = e.host_launch_us.map_or("-".into(), |v| format!("{:.2}", v));
            let gm = e.graph_match.map_or("-".into(), |v| v.to_string());
            s.push_str(&format!(
                "| `{}` | **{}** | {} | {} | {} | {} |\n",
                e.check, e.status, md, hl, gm, e.detail
            ));
        }
        s.push('\n');
    }

    if let Some(ref g3) = r.gate3 {
        s.push_str("## Gate 3: Empirical Roofline\n\n");
        s.push_str(&format!(
            "- **Measured `beta_ro_peak` (`RT-04`) / `beta_rw_peak` (`RT-02` D2D)**: `{:.2} / {:.2} GB/s`\n",
            g3.baseline.beta_peak_gbs, g3.baseline.beta_rw_peak_gbs
        ));
        s.push_str(&format!(
            "- **Measured Dispatch Floor `t0`**: `{:.2} us`\n",
            g3.baseline.launch_floor_t0_us
        ));
        s.push_str(&format!(
            "- **Measured `F_peak` BF16 / FP8 (`OP-A1`)**: `{:.2} / {:.2} TFLOPS`\n",
            g3.baseline.f_peak_bf16_tflops, g3.baseline.f_peak_fp8_tflops
        ));
        if let (Some(used), Some(tot)) = (g3.baseline.precheck_used_mb, g3.baseline.precheck_total_mb) {
            s.push_str(&format!(
                "- **Device Idle Precheck (`RT-01`)**: `{:.1} / {:.1} MiB` used{}\n",
                used,
                tot,
                if g3.baseline.device_occupied_warning { " (**OCCUPIED WARNING**)" } else { "" }
            ));
        }
        if let (Some(u), Some(b), Some(l)) = (
            g3.baseline.b_comm_unidir_gbs,
            g3.baseline.b_comm_bidir_gbs,
            g3.baseline.p2p_lat_4k_us,
        ) {
            s.push_str(&format!(
                "- **Measured `B_comm` (`RT-05`)**: uni `{:.2} GB/s`, bi `{:.2} GB/s`, 4KB lat `{:.2} us`\n",
                u, b, l
            ));
        }
        s.push('\n');
        if !g3.entries.is_empty() {
            s.push_str("| Op | Shape | Anchor | Bound | Status | Median (us) | Floor (us) | Eff (%) | BW (GB/s) | TFLOPS | MBU (%) | MFU (%) | Jitter (%) | Host Gap (%) |\n");
            s.push_str("| -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |\n");
            for e in &g3.entries {
                s.push_str(&format!(
                    "| `{}` | `{}` | {} | {} | {} | {:.2} | {:.2} | {:.1}% | {:.2} | {:.2} | {:.1}% | {:.1}% | {:.1}% | {:.1}% |\n",
                    e.op,
                    e.shape_name,
                    e.bw_anchor,
                    e.bound_by,
                    e.status,
                    e.median_us,
                    e.floor_us,
                    e.roofline_eff * 100.0,
                    e.bw_gbs,
                    e.tflops,
                    e.mbu * 100.0,
                    e.mfu * 100.0,
                    e.jitter_pct,
                    e.host_gap_ratio * 100.0
                ));
            }
            s.push('\n');
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_timestamp_formatting_matches_known_epochs() {
        assert_eq!(format_unix_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_unix_utc(1_700_000_000), "2023-11-14T22:13:20Z");
    }
}
