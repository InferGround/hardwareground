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

use crate::gate1::Gate1Entry;
use crate::gate2::Gate2Entry;
use crate::gate3::Gate3Report;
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
    pub report_md: Option<PathBuf>,
    pub report_json: Option<PathBuf>,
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
    pub backend: BackendSummary,
    pub gate1: Vec<Gate1Entry>,
    pub gate2: Vec<Gate2Entry>,
    pub gate3: Option<Gate3Report>,
    pub overall_pass: bool,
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
        Some(gate3::run_gate3(&fast_target, &spec, &ops, cfg.all_shapes)?)
    } else {
        None
    };
    eprintln!("[hg-verify] verification complete.");

    let g1_ok = gate1.iter().all(|e| e.status != "FAIL");
    let g2_ok = gate2.iter().all(|e| e.status != "FAIL");
    let overall_pass = g1_ok && g2_ok;

    let report = VerifyReport {
        spec: spec.meta.spec.clone(),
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
        "- **Overall Verdict**: **{}**\n\n",
        if r.overall_pass { "PASS" } else { "FAIL" }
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
            "- **Measured `beta_peak` (`RT-04`)**: `{:.2} GB/s`\n",
            g3.baseline.beta_peak_gbs
        ));
        s.push_str(&format!(
            "- **Measured `F_peak` BF16 / FP8 (`OP-A1`)**: `{:.2} / {:.2} TFLOPS`\n",
            g3.baseline.f_peak_bf16_tflops, g3.baseline.f_peak_fp8_tflops
        ));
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
            s.push_str("| Op | Shape | Regime | Median (us) | BW (GB/s) | TFLOPS | MBU (%) | MFU (%) | Host Gap (%) |\n");
            s.push_str("| -- | -- | -- | -- | -- | -- | -- | -- | -- |\n");
            for e in &g3.entries {
                s.push_str(&format!(
                    "| `{}` | `{}` | {} | {:.2} | {:.2} | {:.2} | {:.1}% | {:.1}% | {:.1}% |\n",
                    e.op,
                    e.shape_name,
                    e.regime,
                    e.median_us,
                    e.bw_gbs,
                    e.tflops,
                    e.mbu * 100.0,
                    e.mfu * 100.0,
                    e.host_gap_ratio * 100.0
                ));
            }
            s.push('\n');
        }
    }
    s
}
