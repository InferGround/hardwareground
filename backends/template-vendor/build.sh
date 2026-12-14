#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make -j"$(nproc)"
ls -lh build/libhg_template_vendor.so
