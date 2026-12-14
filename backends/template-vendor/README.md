# Vendor Backend Onboarding Template

Minimal standalone C++17 skeleton implementing the HardwareGround `dsv41f/v1` C99 ABI (`spec/dsv41f/v1/hg_abi.h`).

## Quick Start

1. Build the unmodified template:
   ```bash
   ./build.sh
   ```
2. Verify symbol export, zero Python/Torch dependency linkage, and Phase 0 bootstrap probes (`RT-01`, `RT-02`):
   ```bash
   cd ../..
   ./scripts/check-no-python.sh ./backends/template-vendor/build/libhg_template_vendor.so
   ./target/release/hg-verify \
     --backend ./backends/template-vendor/build/libhg_template_vendor.so \
     --spec ./spec/dsv41f/v1/shapes.toml \
     --gate all \
     --ops rt01,rt02
   ```
3. Implement `RT-01..RT-05` with your vendor runtime API, then bring up operators incrementally starting with `OP-B1` (RMSNorm) and `OP-A1` (Dense GEMM).
4. Once implemented, verify numerical parity and Roofline performance against `cpu-ref`:
   ```bash
   ./target/release/hg-verify \
     --backend ./backends/template-vendor/build/libhg_template_vendor.so \
     --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so \
     --spec ./spec/dsv41f/v1/shapes.toml \
     --gate all \
     --ops rt01,rt02,rt03,rt04,rt05,op_a1,op_b1 \
     --report-md ./reports/vendor-report.md \
     --report-json ./reports/vendor-report.json
   ```
