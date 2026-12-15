# HardwareGround Specification: `hy4/v1` (`Hy4-FP8`)

- **Model**: `Hy4-FP8` (78 trunk layers, Gated MLA, 4-stream iHC residual, ViT vision encoder)
- **ABI**: Reuses the frozen hardware-neutral pure C99 ABI ([hg_abi.h](../../dsv41f/v1/hg_abi.h)) with zero backend recompilation required.
- **Shape Matrix**: [shapes.toml](shapes.toml)

## Model Architecture Summary

| Parameter | Value | Notes |
| -- | -- | -- |
| `hidden_size` | `6144` | 4-stream iHC flattened width `24576` (`4 x 6144`) |
| `vocab_size` | `120832` | LM head & device sampling vocabulary |
| `num_layers` | `78` | 1 dense layer (`intermediate=18432`) + 77 MoE layers |
| `num_routed_experts` / `top_k` | `256` / `8` | EP8 = `32` local experts/rank, `moe_intermediate = 2048`, `routed_scaling = 2.827` |
| `Gated MLA` (`n_heads`, `kv_lora_rank`, `q_lora_rank`, `rope_dim`) | `64`, `512`, `2048`, `64` | `output_gate_width = 16384` (`linear_gate [16384, 6144]`), mRoPE `[12, 10, 10]` |
| `Lightning Indexer` (`index_n_heads`, `index_head_dim`) | `32`, `128` | 21 full indexer layers |
| `Multi-Stream Residual` (`hc_mult`, `hc_eps`) | `4`, `1e-6` | Covered via `OP-B4` (`ihc_m32_d6144`, `ihc_m8192_d6144`) |
| `Vision Tower` (`OP-C3`) | `16 x 64` ViT | 2D RoPE + Non-Causal Varlen Attention |

## Running Verification

```bash
./target/release/hg-verify \
  --backend ./backends/b200/build/libhg_b200.so \
  --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so \
  --spec ./spec/hy4/v1/shapes.toml \
  --gate all --strict-b200 \
  --report-md ./reports/b200-hy4-v1.md \
  --report-json ./reports/b200-hy4-v1.json
```
