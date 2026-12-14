#!/usr/bin/env bash
# scripts/b200-verify.sh -- run HardwareGround verification on B200 strictly
# through the InferGround B200 GPU broker (never bypassing the broker).
#
# Usage:
#   HG_INFERGROUND_ROOT=/data/agy/inferground ./scripts/b200-verify.sh [--gpus 1] [--time 15m] [--gate all] [--ops ...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IG_ROOT="${HG_INFERGROUND_ROOT:-/data/agy/inferground}"
BROKER_RUN="$IG_ROOT/scripts/b200/b200-run"

if [[ ! -x "$BROKER_RUN" ]]; then
  echo "b200-verify: broker script not found at $BROKER_RUN" >&2
  exit 2
fi

GPUS=1
TIME_LIMIT="15m"
GATE="all"
OPS_ARG=""
OUT_MD="$REPO_ROOT/reports/b200-dsv41f-v1.md"
OUT_JSON="$REPO_ROOT/reports/b200-dsv41f-v1.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus) GPUS="$2"; shift 2 ;;
    --time) TIME_LIMIT="$2"; shift 2 ;;
    --gate) GATE="$2"; shift 2 ;;
    --ops) OPS_ARG="$2"; shift 2 ;;
    --out-md) OUT_MD="$2"; shift 2 ;;
    --out-json) OUT_JSON="$2"; shift 2 ;;
    -h|--help)
      echo "usage: $0 [--gpus N] [--time 15m] [--gate all|1|2|3] [--ops OP1,OP2] [--out-md PATH] [--out-json PATH]"
      exit 0
      ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

# CPU-only pre-build outside the GPU lease (per B200 broker discipline).
echo "[1/3] CPU-only build of harness, cpu-ref, and b200 backend..."
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export HG_INFERGROUND_ROOT="$IG_ROOT"

cargo build --release --offline --manifest-path "$REPO_ROOT/Cargo.toml"
bash "$REPO_ROOT/backends/cpu-ref/build.sh"
bash "$REPO_ROOT/backends/b200/build.sh"

# Enforce Option B pure-source ldd gate before touching any GPU.
echo "[2/3] Checking pure-source ldd whitelist..."
bash "$REPO_ROOT/scripts/check-no-python.sh" --strict-b200 "$REPO_ROOT/backends/b200/build/libhg_b200.so"
bash "$REPO_ROOT/scripts/check-no-python.sh" "$REPO_ROOT/backends/cpu-ref/build/libhg_cpu_ref.so"

DEEPGEMM_DIR="$REPO_ROOT/backends/b200/vendor/DeepGEMM"
if [[ ! -d "$DEEPGEMM_DIR/deep_gemm/include" ]]; then
  DEEPGEMM_DIR="$IG_ROOT/models/dsv41f/b200x8/vendor/DeepGEMM"
fi

CMD="export PATH=\"$HOME/.cargo/bin:/usr/local/cuda/bin:\$PATH\"; "
CMD+="export HG_INFERGROUND_ROOT=\"$IG_ROOT\"; "
CMD+="export HG_DEEPGEMM_ROOT=\"$DEEPGEMM_DIR\"; "
CMD+="export HG_CUTLASS_DIR=\"${HG_CUTLASS_DIR:-/home/codex/dsv41f-deps/cutlass/include}\"; "
CMD+="\"$REPO_ROOT/target/release/hg-verify\" "
CMD+="--backend \"$REPO_ROOT/backends/b200/build/libhg_b200.so\" "
CMD+="--ref-backend \"$REPO_ROOT/backends/cpu-ref/build/libhg_cpu_ref.so\" "
CMD+="--spec \"$REPO_ROOT/spec/dsv41f/v1/shapes.toml\" "
CMD+="--gate \"$GATE\" --strict-b200 "
if [[ -n "$OPS_ARG" ]]; then
  CMD+="--ops \"$OPS_ARG\" "
fi
CMD+="--report-md \"$OUT_MD\" --report-json \"$OUT_JSON\""

echo "[3/3] Acquiring B200 broker lease (gpus=$GPUS time=$TIME_LIMIT)..."
export B200_RUN_HOLDER_WAIT_S="${B200_RUN_HOLDER_WAIT_S:-3600}"
exec "$BROKER_RUN" --gpus "$GPUS" --time "$TIME_LIMIT" --cwd "$REPO_ROOT" \
  --why "HardwareGround B200 verification (gate=$GATE)" -- bash -lc "$CMD"
