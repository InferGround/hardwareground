//! `hg-verify` CLI entrypoint.

use anyhow::Result;
use clap::Parser;
use hg_gates::ops_data::OpId;
use hg_gates::{run_ep_worker, run_verification, GateMode, VerifyConfig};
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

    #[arg(long, help = "Write Markdown report to this path")]
    report_md: Option<PathBuf>,

    #[arg(long, help = "Write JSON report to this path")]
    report_json: Option<PathBuf>,

    #[arg(long, hide = true)]
    ep_worker: bool,
    #[arg(long, hide = true)]
    ep_dir: Option<String>,
    #[arg(long, hide = true)]
    ep_tag: Option<String>,
    #[arg(long, hide = true, default_value_t = 0)]
    ep_rank: i32,
    #[arg(long, hide = true, default_value_t = 8)]
    ep_ranks: i32,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.ep_worker {
        let dir = args.ep_dir.as_deref().unwrap_or("/tmp");
        let tag = args.ep_tag.as_deref().unwrap_or("ep");
        return run_ep_worker(&args.backend, dir, tag, args.ep_rank, args.ep_ranks);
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
        report_md: args.report_md,
        report_json: args.report_json,
    };

    let report = run_verification(&cfg)?;
    println!("{}", hg_gates::format_markdown(&report));

    if !report.overall_pass {
        process::exit(1);
    }
    Ok(())
}
