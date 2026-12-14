#!/usr/bin/env bash
# scripts/check-abi-clean.sh -- verify spec/dsv41f/v1/hg_abi.h is pure C99 POD
# with zero CUDA, C++, PyTorch, Python, or cuBLAS pollution.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ABI_HDR="${1:-$REPO_ROOT/spec/dsv41f/v1/hg_abi.h}"

if [[ ! -f "$ABI_HDR" ]]; then
  echo "check-abi-clean: missing header $ABI_HDR" >&2
  exit 2
fi

# 1. Forbidden tokens / headers check
FORBIDDEN_RE='(cuda_runtime\.h|<cuda\.h>|cublas|torch/|ATen/|c10/|pybind11|Python\.h|std::|namespace[[:space:]]|template[[:space:]]*<|class[[:space:]]+hg_|at::Tensor)'
if grep -nE "$FORBIDDEN_RE" "$ABI_HDR"; then
  echo "CHECK-ABI-CLEAN: FAIL (forbidden C++/CUDA/Torch/Python token in $ABI_HDR)" >&2
  exit 1
fi

# 2. Strict C99 compilation check
TMP_C="$(mktemp --suffix=.c)"
TMP_CPP="$(mktemp --suffix=.cpp)"
trap 'rm -f "$TMP_C" "$TMP_CPP"' EXIT

cat > "$TMP_C" <<EOF
#include "$ABI_HDR"
int hg_abi_c99_probe(const hg_vtable_t* vt) {
    return vt != NULL && vt->abi_version == HG_ABI_VERSION ? 0 : 1;
}
EOF

cat > "$TMP_CPP" <<EOF
#include "$ABI_HDR"
int hg_abi_cpp_probe(const hg_vtable_t* vt) {
    return vt != nullptr && vt->abi_version == HG_ABI_VERSION ? 0 : 1;
}
EOF

gcc -std=c99 -Wall -Wextra -Werror -pedantic -fsyntax-only "$TMP_C"
g++ -std=c++17 -Wall -Wextra -Werror -fsyntax-only "$TMP_CPP"

echo "CHECK-ABI-CLEAN: OK ($ABI_HDR compiles cleanly as strict C99 and C++17)"
