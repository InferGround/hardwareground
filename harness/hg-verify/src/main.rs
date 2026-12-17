//! `hg-verify` CLI entrypoint.

use anyhow::Result;
use clap::Parser;
use hg_gates::ops_data::OpId;
use hg_gates::{run_ep_worker, run_ulysses_worker, run_verification, GateMode, VerifyConfig};
use std::path::PathBuf;
use std::process;

#[derive(Parser, Debug)]
#[command(name = "hg-verify", about = "HardwareGround 3-Gate ABI Verification CLI")]
struct Args {
    #[arg(long, help = "Path to target backend shared library (libhg_*.so)")]
    backend: PathBuf,

    #[arg(long, help = "Optional reference backend shared library (e.g. libhg_cpu_ref.so)")]
    ref_backend: Option<PathBuf>,

    #[arg(long, default_value = "spec/dsv41f/v1/shapes.toml", help = "Path to shapes.toml")]
    spec: PathBuf,

    #[arg(long, default_value = "all", help = "Gate selection: all | 1 | 2 | 3")]
    gate: String,

    #[arg(long, help = "Comma-separated op filter (e.g. rt01,rt04,op_a1,op_b1)")]
    ops: Option<String>,

    #[arg(long, default_value_t = 0, help = "Target device ordinal")]
    device: i32,

    #[arg(long, default_value_t = false, help = "Enforce strict B200 pure-source ldd whitelist")]
    strict_b200: bool,

    #[arg(long, default_value_t = false, help = "Benchmark non-parity shapes even on CPU reference")]
    all_shapes: bool,

    #[arg(long, default_value_t = false, help = "Run chained dsv41f single-layer + 4-step decode anti-drift verification")]
    anti_drift: bool,

    #[arg(long, default_value_t = false, help = "Automatically retest Gate 3 shapes whose two-block jitter exceeds --max-jitter-pct")]
    retest_on_jitter: bool,

    #[arg(long, default_value_t = 5.0, help = "Jitter threshold (%) for Gate 3 NOISY flag and --retest-on-jitter")]
    max_jitter_pct: f64,

    #[arg(long, default_value_t = false, help = "Abort Gate 3 if RT-01 rt_mem_info precheck detects an occupied device")]
    strict_idle: bool,

    #[arg(long, default_value_t = false, help = "Print pure JSON report to stdout (ideal for Coding Agents and CI parsers)")]
    json_stdout: bool,

    #[arg(long, help = "Write Markdown report to this path")]
    report_md: Option<PathBuf>,

    #[arg(long, help = "Write JSON report to this path")]
    report_json: Option<PathBuf>,

    #[arg(long, hide = true)]
    ep_worker: bool,
    #[arg(long, hide = true)]
    ulysses_worker: bool,
    #[arg(long, hide = true)]
    ep_dir: Option<String>,
    #[arg(long, hide = true)]
    ep_tag: Option<String>,
    #[arg(long, hide = true, default_value_t = 0)]
    ep_rank: i32,
    #[arg(long, hide = true, default_value_t = 8)]
    ep_ranks: i32,
}

fn main() {
    match run_cli() {
        Ok(true) => process::exit(0),
        Ok(false) => process::exit(1),
        Err(err) => {
            eprintln!("Error: {:?}", err);
            process::exit(2);
        }
    }
}

fn run_cli() -> Result<bool> {
    let args = Args::parse();
    if args.ep_worker {
        let dir = args.ep_dir.as_deref().unwrap_or("/tmp");
        let tag = args.ep_tag.as_deref().unwrap_or("ep");
        run_ep_worker(&args.backend, dir, tag, args.ep_rank, args.ep_ranks)?;
        return Ok(true);
    }
    if args.ulysses_worker {
        let dir = args.ep_dir.as_deref().unwrap_or("/tmp");
        let tag = args.ep_tag.as_deref().unwrap_or("ul");
        run_ulysses_worker(&args.backend, dir, tag, args.ep_rank, args.ep_ranks)?;
        return Ok(true);
    }

    if args.anti_drift {
        let spec = hg_gates::spec::SpecConfig::load(&args.spec)?;
        let ref_path = args.ref_backend.as_deref().unwrap_or(&args.backend);
        let report = hg_gates::anti_drift::run_anti_drift(
            &args.backend,
            ref_path,
            &args.spec,
            args.device,
            spec.meta.rms_norm_eps,
            spec.meta.hc_eps,
        )?;
        let md = hg_gates::anti_drift::format_anti_drift_markdown(&report);
        let json_str = serde_json::to_string_pretty(&report)?;
        if let Some(ref md_path) = args.report_md {
            if let Some(parent) = md_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(md_path, &md)?;
        }
        if let Some(ref json_path) = args.report_json {
            if let Some(parent) = json_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(json_path, &json_str)?;
        }
        if args.json_stdout {
            println!("{}", json_str);
        } else {
            println!("{}", md);
        }
        return Ok(report.overall_pass);
    }

    let gate = GateMode::parse(&args.gate)?;
    let ops = args
        .ops
        .as_deref()
        .map(|s| {
            s.split(',')
                .filter(|t| !t.trim().is_empty())
                .map(OpId::parse)
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;

    let cfg = VerifyConfig {
        backend_path: args.backend,
        ref_backend_path: args.ref_backend,
        spec_path: args.spec,
        gate,
        ops,
        device_id: args.device,
        strict_b200: args.strict_b200,
        all_shapes: args.all_shapes,
        retest_on_jitter: args.retest_on_jitter,
        max_jitter_pct: args.max_jitter_pct,
        strict_idle: args.strict_idle,
        report_md: args.report_md,
        report_json: args.report_json,
    };

    let report = run_verification(&cfg)?;
    if args.json_stdout {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("{}", hg_gates::format_markdown(&report));
    }

    Ok(report.overall_pass)
}
