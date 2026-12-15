# HardwareGround Anti-Drift Single-Layer & Decode Report (`dsv41f/v1`)

- **Target Backend**: `b200-pure-source`
- **Reference Backend**: `cpu-ref`
- **Broker Job ID**: `20261215-074433-0944`
- **Overall Verdict**: **PASS**

| Stage | Status | Cosine | Rel L2 | Exact Match | Detail |
| -- | -- | -- | -- | -- | -- |
| `prefill_attn_sublayer` | **PASS** | 0.999996 | 2.763e-3 | true | OP-B4+B1+A1(FP8)+B2+A4+A3+A1+B4 indexer_exact=true |
| `prefill_moe_sublayer` | **PASS** | 0.999979 | 6.565e-3 | true | OP-B4+B1+B3+A5+A2+A5+B4 router_exact=true |
| `decode_step_0` | **PASS** | 0.999929 | 1.206e-2 | true | top1=32 (ref=32) sampled=32 (ref=32) |
| `decode_step_1` | **PASS** | 0.999761 | 2.444e-2 | true | top1=2 (ref=2) sampled=589 (ref=589) |
| `decode_step_2` | **PASS** | 0.999814 | 2.291e-2 | true | top1=2 (ref=2) sampled=2 (ref=2) |
| `decode_step_3` | **PASS** | 0.999831 | 1.855e-2 | true | top1=2 (ref=2) sampled=2 (ref=2) |

