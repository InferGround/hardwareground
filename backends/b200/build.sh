#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make -j"$(nproc)"
ls -lh build/libhg_b200.so
ldd build/libhg_b200.so
