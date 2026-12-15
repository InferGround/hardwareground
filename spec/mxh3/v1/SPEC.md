# HardwareGround Specification: `mxh3/v1`

> **Model Target**: MiniMax-H3 (`MiniMaxAI/MiniMax-H3`, Unified Video + Audio + Text DiT)  
> **ABI Header**: [`../../dsv41f/v1/hg_abi.h`](../../dsv41f/v1/hg_abi.h) (shared pure C99 ABI, Phase 2 video extensions `OP-C4..C9`)  
> **Acceptance Shapes**: [`shapes.toml`](shapes.toml)

---

## 1. Architecture Summary

`mxh3` is a CFG-distilled single-branch (`batch = 1`) multimodal diffusion transformer for joint Video + Audio generation, paired with a 3D ViT Video VAE Decoder, 3D Causal CNN Video VAE Encoder, and truncated Qwen3-VL-32B text/vision encoder:

| Subsystem | Key Dimensions | Parallelism (8× B200) |
| -- | -- | -- |
| **DiT Backbone (FL2VA / Ref2VA)** | `L=50`, `H=5376`, `56×128` MHA (`QKV=21504`), SwiGLU `FFN=14336`, 3-modality AdaLN-Zero (`2688 -> 96768`), Partial 3D Axial RoPE (`rot_dim=96 / 128`) | **Ulysses SP=8** (`7` local heads/rank, `local_rows = seq / 8`, e.g. `4720` for 5s `1344×768` / `14704` for 15s cap) |
| **Video VAE Decoder (`ViT3DDecoder`)** | `L=36`, `H=2048`, `32×64` MHA (`rot_dim=48`), SwiGLU `FFN=8192`, `1797` tokens/tile (`[B=4, 1797] = 7188` rows/rank) | **Tile-Parallel=8** |
| **Video VAE Encoder (`EncoderFCN3D`)** | 6-stage 3D causal CNN (`C=[128,256,256,512,512,1024]`), `TemporalIsolatedGroupNorm(groups=32, eps=1e-6) + SiLU`, `17 -> 5` frames | **Tile-Parallel=8** |
| **Text/Vision Encoder (`Qwen3-VL-32B`)** | Text: `L=50`, `H=5120`, `64/8` GQA `128`, causal FA, `V=151936`; Vision: `L=27`, `H=1152`, `16×72` | **TP=8** |

---

## 2. Operator Mapping (Reused + Video Phase 2 Extensions)

1. **`OP-A1` (Dense GEMM)**: Covers DiT projections (`adaln_proj 4×96768×2688`, `qkv 4720×21504×5376`, `fc1 4720×28672×5376`, `fc2 4720×5376×14336`), ViT3D VAE (`7188×16384×2048`), and `F_peak` probe (`8192×5376×5376`) in BF16 and MXFP8.
2. **`OP-B1` (RMSNorm + Block-32 Quant)**: Covers DiT (`D=5376`) and ViT3D VAE (`D=2048`).
3. **`OP-C4` (Multimodal AdaLN-Zero)**:
   - `adaln_modulate`: Fused RMSNorm (optional `do_rmsnorm`) + per-token indexed `(scale, shift)` affine modulation from `[num_mod_rows, 6*H]` (`rstd` in FP32, RNE BF16 intermediate, `y = xn * (1 + scale[idx]) + shift[idx]`).
   - `adaln_gate_residual`: `out = bf16(residual + bf16(gate[idx] * other))`.
4. **`OP-C5` (Fused Per-Head QK-RMSNorm + Partial 3D Axial RoPE)**:
   - Per-head RMSNorm over full `head_dim` (`128` DiT / `64` ViT3D VAE, `eps=1e-5`) followed by partial NeoX `rotate_half` on `[0, rot_dim)` (`96` DiT / `48` VAE) via `positions[t]` lookup into `cos_sin_cache[max_pos, rot_dim]` and pass-through on `[rot_dim, head_dim)`.
5. **`OP-C6` (Bidirectional / Causal Packed Varlen Attention)**:
   - Packed `cu_seqlens` multi-head / GQA attention for `head_dim=128` (DiT `H=7`, `S=5056..37760`, BF16 & per-tensor FP8-E4M3; Qwen3-VL causal GQA `8:1`) and `head_dim=64` (ViT3D VAE `B=4, H=32, S=1797`).
6. **`OP-C7` (Ulysses Sequence-Parallel Pack, NVLink All-to-All & Head Merge)**:
   - `ulysses_pack_qkv`: strided `[local_rows, H, D]` Q/K/V -> `[world_size, local_rows, H/world_size, 3, D]` destination-major BF16.
   - `ulysses_a2a`: equal-split `world_size`-rank NVLink P2P All-to-All (verified across 8 concurrent OS processes on 8× B200 with zero NCCL).
   - `ulysses_merge_heads`: `[world_size, local_rows, H_local, D]` -> `[local_rows, H, D]`.
7. **`OP-C8` (Dense Fused SwiGLU + Optional MXFP8 `SWIZZLE_32_4_4` Quantization)**:
   - `[rows, 2*FFN]` BF16 -> `bf16(silu(gate)) * up` (`FFN=14336` DiT / `8192` VAE) in BF16 or block-32 `FP8_E4M3` + `UE8M0` scales in either row-major or Blackwell `SWIZZLE_32_4_4` (`[ceil(rows/128), ceil(kb/4), 32, 4, 4]`) layout.
8. **`OP-C9` (Video VAE Temporal-Isolated GroupNorm + Optional SiLU)**:
   - Independent per-frame GroupNorm (`G=32, eps=1e-6`) over `[T, C, spatial]` (`F32` / `BF16`) with fused affine `(weight, bias)` and optional `SiLU`.
9. *(Deferred to Phase 3 `OP-D*`)*: 5D Causal Conv3D (`EncoderFCN3D`) and 1D Anti-Aliased ConvTranspose1d / `SnakeBeta` (`DacAudioVAE`).

---

## 3. Running Verification

```bash
# CPU-only Gate 1 sanity check
./target/release/hg-verify \
  --backend ./backends/cpu-ref/build/libhg_cpu_ref.so \
  --spec ./spec/mxh3/v1/shapes.toml \
  --gate 1

# Full 8xB200 Gate 1+2+3 (including 8-process NVLink Ulysses SP8)
./target/release/hg-verify \
  --backend ./backends/b200/build/libhg_b200.so \
  --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so \
  --spec ./spec/mxh3/v1/shapes.toml \
  --gate all --strict-b200 \
  --report-md ./reports/b200-mxh3-v1.md \
  --report-json ./reports/b200-mxh3-v1.json
```
