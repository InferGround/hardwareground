# HardwareGround Specification: `glm53/v1` (`GLM-5.3`)

- **Model**: `zai-org/GLM-5.3` (FP8 checkpoint)
- **ABI**: Reuses the frozen hardware-neutral pure C99 ABI ([hg_abi.h](../../dsv41f/v1/hg_abi.h)) with zero backend recompilation required.
- **Shape Matrix**: [shapes.toml](shapes.toml)

## Model Architecture Summary

| Parameter | Value | Notes |
| -- | -- | -- |
| `hidden_size` | `6144` | Dense & MoE residual width |
| `vocab_size` | `154880` | LM head & device sampling vocabulary |
| `num_layers` | `78` (+ 1 MTP) | 3 dense layers + 75 MoE layers |
| `num_routed_experts` / `top_k` | `256` / `8` | EP8 = `32` local experts/rank + 1 shared expert |
| `moe_intermediate` | `2048` | Gate/Up `[32, 4096, 6144]`, Down `[32, 6144, 2048]` |
| `MLA` (`n_heads`, `kv_lora_rank`, `q_lora_rank`, `rope_dim`) | `64`, `512`, `2048`, `64` | `QkvA: [2624, 6144]`, `QueryB: [16384, 2048]`, `IndexQ: [4096, 2048]` |
| `Lightning Indexer` (`index_n_heads`, `index_head_dim`) | `32`, `128` | 21 full indexer layers (upstream `index_topk=2048`; CTS validates `512` ceiling) |
| `Residual Stream` | Standard (`hc_mult = 1`) | No mHC (`OP-B4` omitted from `shapes.toml`) |
| `rms_norm_eps` | `1e-5` | Standard RMSNorm |

## Running Verification

```bash
./target/release/hg-verify \
  --backend ./backends/b200/build/libhg_b200.so \
  --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so \
  --spec ./spec/glm53/v1/shapes.toml \
  --gate all --strict-b200 \
  --report-md ./reports/b200-glm53-v1.md \
  --report-json ./reports/b200-glm53-v1.json
```
