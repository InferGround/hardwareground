#!/usr/bin/env bash
# scripts/check-anti-drift.sh -- verify dsv41f/v1 spec constants against
# InferGround (when available), check B200 vendor snapshot integrity, and run
# chained single-layer + 4-step decode anti-drift verification.
#
# Usage:
#   ./scripts/check-anti-drift.sh [--b200] [--backend PATH] [--out-md PATH] [--out-json PATH]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IG_ROOT="${HG_INFERGROUND_ROOT:-/data/agy/inferground}"
USE_B200=0
BACKEND=""
OUT_MD=""
OUT_JSON=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --b200) USE_B200=1; shift ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --out-md) OUT_MD="$2"; shift 2 ;;
    --out-json) OUT_JSON="$2"; shift 2 ;;
    -h|--help)
      echo "usage: $0 [--b200] [--backend PATH] [--out-md PATH] [--out-json PATH]"
      exit 0
      ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

echo "[1/3] Checking dsv41f/v1 spec metadata invariants..."
python3 - "$REPO_ROOT/spec/dsv41f/v1/shapes.toml" "$IG_ROOT" <<'PY'
import os, re, sys, tomllib

shapes_path, ig_root = sys.argv[1], sys.argv[2]
with open(shapes_path, "rb") as fh:
    meta = tomllib.load(fh)["meta"]

expected = {
    "hidden_size": 5120,
    "vocab_size": 129280,
    "num_layers": 40,
    "num_routed_experts": 384,
    "num_experts_per_rank": 48,
    "num_topk": 6,
    "moe_intermediate": 2304,
    "head_dim": 512,
    "rope_dim": 64,
    "n_heads": 64,
    "n_kv_heads": 1,
    "sliding_window": 128,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "hc_mult": 4,
    "sinkhorn_iters": 20,
}
for k, v in expected.items():
    got = meta.get(k)
    if got != v:
        print(f"ANTI-DRIFT SPEC FAIL: meta.{k}={got!r} != {v!r}", file=sys.stderr)
        sys.exit(1)

cfg_rs = os.path.join(ig_root, "models/dsv41f/b200x8/src/config.rs")
if os.path.isfile(cfg_rs):
    txt = open(cfg_rs, "r", encoding="utf-8", errors="replace").read()
    for token in ("5120", "129280", "384", "2304", "512"):
        if token not in txt:
            print(f"ANTI-DRIFT WARN: expected dsv41f constant {token} not found in {cfg_rs}", file=sys.stderr)
    print(f"ANTI-DRIFT SPEC: OK (matched {shapes_path} and checked against {cfg_rs})")
else:
    print(f"ANTI-DRIFT SPEC: OK (standalone spec invariant check on {shapes_path})")
PY

echo "[2/3] Checking B200 pure-source vendor snapshot integrity..."
if [[ -f "$REPO_ROOT/backends/b200/vendor/PIN" ]]; then
  bash "$REPO_ROOT/scripts/snapshot-b200-deps.sh" --check
else
  echo "SNAPSHOT-CHECK: SKIPPED (no local backends/b200/vendor snapshot)"
fi

echo "[3/3] Running chained single-layer + 4-step decode anti-drift verification..."
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
HG_VERIFY="$REPO_ROOT/target/release/hg-verify"
CPU_REF="$REPO_ROOT/backends/cpu-ref/build/libhg_cpu_ref.so"

if [[ "$USE_B200" -eq 1 ]]; then
  BROKER_RUN="$IG_ROOT/scripts/b200/b200-run"
  if [[ ! -x "$BROKER_RUN" ]]; then
    echo "check-anti-drift: B200 broker not found at $BROKER_RUN" >&2
    exit 2
  fi
  OUT_MD="${OUT_MD:-$REPO_ROOT/reports/b200-anti-drift-v1.md}"
  OUT_JSON="${OUT_JSON:-$REPO_ROOT/reports/b200-anti-drift-v1.json}"
  DEEPGEMM_DIR="$REPO_ROOT/backends/b200/vendor/DeepGEMM"
  if [[ ! -d "$DEEPGEMM_DIR/deep_gemm/include" ]]; then
    DEEPGEMM_DIR="$IG_ROOT/models/dsv41f/b200x8/vendor/DeepGEMM"
  fi
  CMD="export PATH=\"$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"; "
  CMD+="export HG_DEEPGEMM_ROOT=\"$DEEPGEMM_DIR\"; "
  CMD+="export HG_CUTLASS_DIR=\"${HG_CUTLASS_DIR:-/home/codex/dsv41f-deps/cutlass/include}\"; "
  CMD+="\"$HG_VERIFY\" --anti-drift --backend \"$REPO_ROOT/backends/b200/build/libhg_b200.so\" "
  CMD+="--ref-backend \"$CPU_REF\" --spec \"$REPO_ROOT/spec/dsv41f/v1/shapes.toml\" "
  CMD+="--report-md \"$OUT_MD\" --report-json \"$OUT_JSON\""
  export B200_RUN_HOLDER_WAIT_S="${B200_RUN_HOLDER_WAIT_S:-3600}"
  exec "$BROKER_RUN" --gpus 1 --time 10m --cwd "$REPO_ROOT" \
    --why "HardwareGround M2 B200 anti-drift single-layer decode smoke" -- bash -lc "$CMD"
fi

TARGET="${BACKEND:-$CPU_REF}"
EXTRA=()
if [[ -n "$OUT_MD" ]]; then EXTRA+=(--report-md "$OUT_MD"); fi
if [[ -n "$OUT_JSON" ]]; then EXTRA+=(--report-json "$OUT_JSON"); fi
exec "$HG_VERIFY" --anti-drift --backend "$TARGET" --ref-backend "$CPU_REF" \
  --spec "$REPO_ROOT/spec/dsv41f/v1/shapes.toml" "${EXTRA[@]}"
