#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make -j"$(nproc)"
ls -lh build/libhg_cpu_ref.so
