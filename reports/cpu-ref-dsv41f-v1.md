# HardwareGround Verification Report (`dsv41f/v1`)

- **Backend**: `cpu-ref`
- **Device**: `Host CPU Reference (FP32/BF16)` (`x86_64` x1)
- **Graph Support**: `false` | **P2P Support**: `false`
- **Overall Verdict**: **PASS**

## Gate 1: Numerical Correctness, Negatives & Determinism

| Op | Case | Status | Cosine | Rel L2 | Negatives | Deterministic | Detail |
| -- | -- | -- | -- | -- | -- | -- | -- |
| `RT-01` | `malloc_h2d_d2h` | **PASS** | - | - | true | true | 4096B roundtrip exact |
| `RT-02` | `stream_event_sync` | **PASS** | - | - | true | true | elapsed=0.0002 ms |
| `RT-03` | `graph_capture_replay` | **SKIPPED** | - | - | true | true | backend reports supports_graph=0 |
| `RT-04` | `hbm_streaming_read` | **PASS** | - | - | true | true | beta_peak=14.08 GB/s (32 MiB) |
| `RT-05` | `p2p_0_to_0` | **PASS** | - | - | true | true | uni=13.24 GB/s bi=13.24 GB/s lat4k=0.02 us |
| `OP-A1` | `decode_m1_qkv_bf16` | **PASS** | 1.000000 | 0.000e0 | true | true | M=1 N=1280 K=5120 max_abs=0.000e0 |
| `OP-A1` | `decode_m1_qkv_fp8` | **PASS** | 1.000000 | 0.000e0 | true | true | M=1 N=1280 K=5120 max_abs=0.000e0 |
| `OP-A1` | `decode_m1_kv_bf16` | **PASS** | 1.000000 | 0.000e0 | true | true | M=1 N=576 K=5120 max_abs=0.000e0 |
| `OP-A1` | `decode_m1_kv_fp8` | **PASS** | 1.000000 | 0.000e0 | true | true | M=1 N=576 K=5120 max_abs=0.000e0 |
| `OP-A1` | `decode_m32_oproj_bf16` | **PASS** | 1.000000 | 0.000e0 | true | true | M=32 N=5120 K=1024 max_abs=0.000e0 |
| `OP-A1` | `decode_m32_oproj_fp8` | **PASS** | 1.000000 | 0.000e0 | true | true | M=32 N=5120 K=1024 max_abs=0.000e0 |
| `OP-A1` | `decode_m8_lmhead_parity_bf16` | **PASS** | 1.000000 | 0.000e0 | true | true | M=8 N=1280 K=5120 max_abs=0.000e0 |
| `OP-A1` | `decode_m8_lmhead_parity_fp8` | **PASS** | 1.000000 | 0.000e0 | true | true | M=8 N=1280 K=5120 max_abs=0.000e0 |
| `OP-A2` | `moe_decode_t6_parity` | **PASS** | 1.000000 | 0.000e0 | true | true | E=48 T=6 H=5120 I=2304 |
| `OP-A3` | `mla_decode_b1_sq1_kv512_parity` | **PASS** | 1.000000 | 0.000e0 | true | true | decode=true B=1 sq=1 kv=512 |
| `OP-A3` | `mla_prefill_sq64_kv256_parity` | **PASS** | 1.000000 | 0.000e0 | true | true | decode=false B=2 sq=32 kv=256 |
| `OP-A4` | `indexer_sq8_kv1024_parity` | **PASS** | 1.000000 | 0.000e0 | true | true | sq=8 kv=1024 idx_exact=true |
| `OP-A5` | `ep_decode_m8_parity` | **PASS** | 1.000000 | 0.000e0 | true | true | single_rank_roundtrip T=8 H=5120 |
| `OP-B1` | `rmsnorm_m1_d5120_bf16` | **PASS** | 1.000000 | 0.000e0 | true | true | M=1 D=5120 quant=false resid=false max_abs=0.000e0 |
| `OP-B1` | `rmsnorm_m32_d5120_fp8_resid` | **PASS** | 1.000000 | 0.000e0 | true | true | M=32 D=5120 quant=true resid=true max_abs=0.000e0 |
| `OP-B1` | `rmsnorm_m32_d1280_fp8` | **PASS** | 1.000000 | 0.000e0 | true | true | M=32 D=1280 quant=true resid=false max_abs=0.000e0 |
| `OP-B1` | `rmsnorm_m192_d512_bf16` | **PASS** | 1.000000 | 0.000e0 | true | true | M=192 D=512 quant=false resid=false max_abs=0.000e0 |
| `OP-B2` | `kvnorm_m1_d512_decode` | **PASS** | 1.000000 | 0.000e0 | true | true | N=1 D=512 cast_back=1 |
| `OP-B2` | `kvnorm_m32_d512_decode` | **PASS** | 1.000000 | 0.000e0 | true | true | N=32 D=512 cast_back=1 |
| `OP-B3` | `router_m1_e384` | **PASS** | 1.000000 | 0.000e0 | true | true | T=1 E=384 idx_exact=true |
| `OP-B3` | `router_m32_e384` | **PASS** | 1.000000 | 0.000e0 | true | true | T=32 E=384 idx_exact=true |
| `OP-B4` | `mhc_m1_d5120` | **PASS** | 1.000000 | 0.000e0 | true | true | T=1 H=5120 iters=20 |
| `OP-B4` | `mhc_m32_d5120` | **PASS** | 1.000000 | 0.000e0 | true | true | T=32 H=5120 iters=20 |
| `OP-B5` | `sampling_b1_v129280` | **PASS** | 1.000000 | 0.000e0 | true | true | B=1 V=129280 top2_exact=true tok=[12015] |

## Gate 2: System Compliance

| Check | Status | Mem Delta (B) | Host Launch (us) | Graph Match | Detail |
| -- | -- | -- | -- | -- | -- |
| `ldd_dependencies` | **PASS** | - | - | - | zero libpython/libtorch dependencies |
| `OP-A1_bf16_sys` | **PASS** | 0 | 230841.58 | - | mem_delta=0B host_launch=230841.58us graph_match=None |
| `OP-A1_fp8_sys` | **PASS** | 0 | 3576358.04 | - | mem_delta=0B host_launch=3576358.04us graph_match=None |
| `OP-B1_sys` | **PASS** | 0 | 3782.95 | - | mem_delta=0B host_launch=3782.95us graph_match=None |
| `ep8_8process_concurrency` | **PASS** | - | - | - | 8 OS processes completed ep_create+selftest+dispatch+combine cleanly |

## Gate 3: Empirical Roofline

- **Measured `beta_peak` (`RT-04`)**: `15.62 GB/s`
- **Measured `F_peak` BF16 / FP8 (`OP-A1`)**: `0.00 / 0.00 TFLOPS`

| Op | Shape | Regime | Median (us) | BW (GB/s) | TFLOPS | MBU (%) | MFU (%) | Host Gap (%) |
| -- | -- | -- | -- | -- | -- | -- | -- | -- |
| `OP-A1` | `decode_m1_qkv_bf16` | memory | 7741.64 | 1.69 | 0.00 | 10.8% | 95.2% | 0.0% |
| `OP-A1` | `decode_m1_qkv_fp8` | memory | 111412.12 | 0.06 | 0.00 | 0.4% | 100.0% | 0.0% |
| `OP-A1` | `decode_m1_kv_bf16` | memory | 3483.10 | 1.70 | 0.00 | 10.9% | 95.2% | 0.0% |
| `OP-A1` | `decode_m1_kv_fp8` | memory | 50066.39 | 0.06 | 0.00 | 0.4% | 100.0% | 0.0% |
| `OP-A1` | `decode_m32_oproj_bf16` | memory | 177075.10 | 0.06 | 0.00 | 0.4% | 100.0% | 0.0% |
| `OP-A1` | `decode_m32_oproj_fp8` | memory | 2822437.01 | 0.00 | 0.00 | 0.0% | 100.0% | 0.0% |
| `OP-A1` | `decode_m8_lmhead_parity_bf16` | memory | 58761.90 | 0.22 | 0.00 | 1.4% | 100.0% | 0.0% |
| `OP-A1` | `decode_m8_lmhead_parity_fp8` | memory | 895597.60 | 0.01 | 0.00 | 0.0% | 99.7% | 0.0% |
| `OP-B1` | `rmsnorm_m1_d5120_bf16` | memory | 15.56 | 1.97 | 0.00 | 12.6% | 0.0% | 0.4% |
| `OP-B1` | `rmsnorm_m32_d5120_fp8_resid` | memory | 3806.68 | 0.39 | 0.00 | 2.5% | 0.0% | 0.0% |
| `OP-B1` | `rmsnorm_m32_d1280_fp8` | memory | 883.93 | 0.24 | 0.00 | 1.5% | 0.0% | 0.0% |
| `OP-B1` | `rmsnorm_m192_d512_bf16` | memory | 303.05 | 1.30 | 0.00 | 8.3% | 0.0% | 0.0% |

