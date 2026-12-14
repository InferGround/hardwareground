#!/usr/bin/env bash
# scripts/check-no-python.sh -- verify delivered shared library dependencies.
# Default mode: forbids libpython / libtorch / libc10.
# --strict-b200 mode: additionally forbids libcublas / libcublasLt and any
# non-whitelisted shared library (Option B pure-source policy).
set -euo pipefail

STRICT_B200=0
TARGET=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --strict-b200) STRICT_B200=1; shift ;;
    -h|--help)
      echo "usage: $0 [--strict-b200] <path/to/libhg_xxx.so>"
      exit 0
      ;;
    *) TARGET="$1"; shift ;;
  esac
done

if [[ -z "$TARGET" || ! -f "$TARGET" ]]; then
  echo "check-no-python: target shared library not found: ${TARGET:-<empty>}" >&2
  exit 2
fi

LDD_OUT="$(ldd "$TARGET" 2>&1)"
echo "$LDD_OUT"

if echo "$LDD_OUT" | grep -qiE 'libpython|libtorch|libc10'; then
  echo "CHECK-NO-PYTHON: FAIL (forbidden Python or Torch runtime detected in $TARGET)" >&2
  exit 1
fi

if [[ "$STRICT_B200" -eq 1 ]]; then
  if echo "$LDD_OUT" | grep -qiE 'libcublas|libnvshmem|libnccl'; then
    echo "CHECK-STRICT-B200: FAIL (forbidden precompiled math/comm library detected in $TARGET)" >&2
    exit 1
  fi
  # Whitelist: platform CUDA runtime/driver/NVRTC + standard C/C++ runtime + dynamic loader
  BAD_LIBS="$(echo "$LDD_OUT" | awk '
    /=>/ { lib=$1 }
    !/=>/ { lib=$1 }
    {
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", lib)
      if (lib == "" || lib ~ /^linux-vdso\.so/) next
      if (lib ~ /^\/lib64\/ld-linux-x86-64\.so/) next
      if (lib ~ /^ld-linux-x86-64\.so/) next
      if (lib ~ /^libcudart\.so/) next
      if (lib ~ /^libcuda\.so/) next
      if (lib ~ /^libnvrtc\.so/) next
      if (lib ~ /^libstdc\+\+\.so/) next
      if (lib ~ /^libgcc_s\.so/) next
      if (lib ~ /^libc\.so/) next
      if (lib ~ /^libm\.so/) next
      if (lib ~ /^libpthread\.so/) next
      if (lib ~ /^libdl\.so/) next
      if (lib ~ /^librt\.so/) next
      print lib
    }
  ')"
  if [[ -n "$BAD_LIBS" ]]; then
    echo "CHECK-STRICT-B200: FAIL (non-whitelisted dependency in $TARGET):" >&2
    echo "$BAD_LIBS" >&2
    exit 1
  fi
  echo "CHECK-STRICT-B200: OK ($TARGET passes Option B pure-source ldd whitelist)"
else
  echo "CHECK-NO-PYTHON: OK ($TARGET has zero libpython/libtorch dependencies)"
fi
