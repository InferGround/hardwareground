# Chapter 2: Target Model Architectures & Dataflows

> [中文版 (Chinese)](../02-models-architecture.md) | **English** | [Handbook Index](README.md)
>
> This chapter breaks down all four frontier models covered by `HardwareGround` to the operator level so you can see exactly **where every operator sits in the computation graph, what tensor shapes flow in and out, and why every detail matters**.

---

## 2.1 Four-Model Parameter & Operator Requirement Matrix

| Feature / Dimension | `dsv41f/v1` (DeepSeek-V4.1-Flash) | `glm53/v1` (GLM-5.3) | `hy4/v1` (Hy4-FP8) | `mxh3/v1` (MiniMax-H3 Video) |
| -- | -- | -- | -- | -- |
| **Model Class** | Sparse MoE + MLA Multimodal LLM | Sparse MoE + MLA LLM | Sparse MoE + Gated MLA Multimodal LLM | Unified Video+Audio+Text DiT + ViT3D VAE |
| **Backbone Depth `L`** | Sparse MoE architecture | 78 layers (3 dense + 75 MoE) | 78 layers (1 dense + 77 MoE) | 50 DiT layers (50 steps) + 36 ViT3D VAE layers |
| **Hidden Width `H`** | `5120` | `6144` | `6144` | `5376` (DiT) / `2048` (ViT3D VAE) |
| **Vocab Size `V`** | `129280` | `154880` | `120832` | `151936` (Qwen3-VL Text Encoder) |
| **Multi-Stream Residual** | mHC `hc_mult=4` + Sinkhorn-20 | None (standard residual) | iHC `hc_mult=4` + Sinkhorn-20 | None (3-modality AdaLN-Zero gated residual) |
| **Attention Mechanism** | Sparse MLA (`64×512`, RoPE `64`, Top-512) | Sparse MLA (`64×512`, RoPE `64`, Top-512) | Gated Sparse MLA (`64×512` + `linear_gate=16384`) | Bidirectional MHA (DiT `56×128`, `rot=96`; VAE `32×64`, `rot=48`) |
| **Sparse Indexer** | `32×128`, Top-512 | `32×128`, Top-512 | `32×128`, Top-512 | None |
| **MoE / FFN Config** | 384 experts (48/rank EP8), Top-6, `I=2304` | 256 experts (32/rank EP8), Top-8, `I=2048` | 256 experts (32/rank EP8), Top-8, `I=2048` (dense `18432`) | Dense SwiGLU (`FFN=14336` DiT / `8192` VAE) |
| **8-Device Parallelism** | DP8 + EP8 | DP8 + EP8 | DP8 + EP8 | **Ulysses SP8** (DiT) + TP8 (Encoder) + Tile-8 (VAE) |
| **Phase 1 Ops Used** | `OP-A1~A5`, `OP-B1~B5` | `OP-A1~A5`, `OP-B1~B3, B5` | `OP-A1~A5`, `OP-B1~B5` | `OP-A1`, `OP-B1` |
| **Phase 2 Ops Used** | `OP-C1` (Engram), `OP-C2` (Draft), `OP-C3` (ViT) | None | `OP-C3` (ViT) | **`OP-C4 ~ OP-C9`** |

> **Key Insight**: All three frontier LLMs share the same **10 Phase 1 operator groups** with different dimensions, while the video DiT model (`mxh3`) reuses `OP-A1`/`OP-B1` and adds six video-specific extensions (`OP-C4 ~ OP-C9`) — **one single pure C99 ABI covers all four models**.

---

## 2.2 `dsv41f/v1` (DeepSeek-V4.1-Flash) Single-Layer Dataflow

`dsv41f` combines four state-of-the-art inference techniques: **4-stream Hyper-Connections (mHC-4)**, **Sparse Multi-head Latent Attention (Sparse MLA)**, **384-expert fine-grained MoE (EP8)**, and **FP8/MXFP4 mixed low-precision**.

### Single-Layer Forward Graph (Also Executed End-to-End by `--anti-drift`)

```mermaid
flowchart TD
    In["4-Stream Residual x_trunk [T, 4, 5120] BF16"] --> B4Pre1["OP-B4 mhc_pre_mix<br/>Sinkhorn-20 merges 4 streams -> [T, 5120]"]
    B4Pre1 --> B1A["OP-B1 rmsnorm_quant<br/>RMSNorm + Block-32 FP8 Quantization"]
    B1A --> A1QKV["OP-A1 gemm_nt (FP8/BF16)<br/>Q/K/V & Indexer Projections"]
    A1QKV --> B2["OP-B2 kv_norm_rope_write<br/>KV RMSNorm + YaRN RoPE + 528B Paged KV Write"]
    A1QKV --> A4["OP-A4 indexer_topk + candidate_chain<br/>32x128 Sparse Scoring -> Top-512 KV Indices"]
    B2 --> A3["OP-A3 mla_prefill / mla_decode<br/>64x512 Sparse MLA Attention + Conjugate RoPE"]
    A4 --> A3
    A3 --> A1O["OP-A1 gemm_nt<br/>O_proj Output Projection -> [T, 5120]"]
    A1O --> B4Post1["OP-B4 mhc_post_mix<br/>Update 4-Stream Residual [T, 4, 5120]"]

    B4Post1 --> C1["(Optional) OP-C1 engram_gate<br/>External Memory KV Gated Residual Update"]
    C1 --> B4Pre2["OP-B4 mhc_pre_mix (Pre-MoE)"]
    B4Pre2 --> B1M["OP-B1 rmsnorm_quant"]
    B1M --> B3["OP-B3 moe_router_gate<br/>384-Expert Scoring -> Top-6 Indices & Weights"]
    B3 --> A5D["OP-A5 ep_dispatch (8-GPU NVLink)<br/>Route Tokens to Expert-Owning Ranks"]
    A5D --> A2["OP-A2 moe_grouped_gemm (BF16/FP8/MXFP4)<br/>48 Local Experts: Gate/Up + SwiGLU(limit=10) + Down"]
    A2 --> A5C["OP-A5 ep_combine (8-GPU NVLink)<br/>Weighted Top-6 Reduction Back to Source Ranks"]
    A5C --> B4Post2["OP-B4 mhc_post_mix (Layer Output)"]
    B4Post2 --> Head["Final Layer: OP-A1 LMHead [M, 129280] -> OP-B5 Sampling"]
```

### Intuitive Explanations of Key Modules

1. **Why a 4-stream residual `[T, 4, 5120]` (`mHC-4`)?**
   Standard Transformers maintain one residual highway (`x = x + f(x)`). `dsv41f` (and `hy4` iHC) maintains **4 parallel residual streams**. Before each sublayer, `OP-B4` runs **Sinkhorn-20** to produce a `4×4` doubly-stochastic mixing matrix, collapses 4 streams into `[T, 5120]` for compute, and mixes the result back into 4 streams afterwards.
2. **What is Sparse MLA + Paged KV (`OP-A3` & `OP-B2`)?**
   Instead of storing 64 separate K and V heads, MLA compresses KV into a **single shared 512-dim latent vector + 64-dim RoPE vector** quantized into a compact **528-byte paged slot** (`512B FP8 + 16B UE8M0`), cutting KV cache memory by an order of magnitude.
3. **What is the Sparse Indexer (`OP-A4`)?**
   For 32K–128K contexts, scoring every token at full 512-dim is expensive. `OP-A4` performs a lightweight `32×128` scan to select the **Top-512** most relevant historical positions (combined with the local `128`-token sliding window) for `OP-A3`.
4. **Where do Phase 2 extensions (`OP-C1 / C2 / C3`) fit?**
   - **`OP-C1` Engram Gate**: Gated residual injection from external table-fetched K/V memory (`image_mask=1` passes tokens through untouched).
   - **`OP-C2` Draft Confidence Head**: Predicts acceptance probability `[0, 1]` for 3-layer speculative draft tokens (DFlash).
   - **`OP-C3` Vision Tower**: 2D NeoX RoPE + non-causal varlen attention (`16×64`) for multimodal image patches.

---

## 2.3 `glm53/v1` (GLM-5.3) & `hy4/v1` (Hy4-FP8)

Both specs validate cross-model generality — the exact same `libhg_<vendor>.so` runs all three LLM specs just by changing `--spec`:

- **`glm53/v1`** ([`spec/glm53/v1/shapes.toml`](../../../spec/glm53/v1/shapes.toml)): 78 layers (3 dense + 75 MoE), wider hidden dim `H = 6144`, `V = 154880`, 256 routed experts (`32`/rank EP8, `Top-8`, `I = 2048`), standard single-stream residual (**no `OP-B4` mHC**).
- **`hy4/v1`** ([`spec/hy4/v1/shapes.toml`](../../../spec/hy4/v1/shapes.toml)): 78 layers (1 large dense MLP `18432` + 77 MoE), `H = 6144`, `V = 120832`, 256 experts (`32`/rank, `Top-8`, `I = 2048`), **Gated MLA** (`linear_gate = 16384`), **iHC 4-stream residual (`OP-B4`)**, and **ViT (`OP-C3`)**.

---

## 2.4 `mxh3/v1` (MiniMax-H3 Video Generation Model) Dataflow

`mxh3` is a **CFG-distilled single-branch (`batch = 1`) unified Video + Audio + Text DiT**. For a canonical **5-second `1344×768` (24fps, 124 frames)** video:
- Video (`37,296` patches) + stereo audio (`414` rows) + text tokens pack to **`seq = 37,760`** (up to `117,632` for 15s);
- Under **8-GPU Ulysses SP=8**, each rank holds **`local_rows = seq / 8 = 4,720`** (up to `14,704` for 15s) during GEMM/norms, and `7` local heads (`56 / 8`) over the full `37,760` sequence during attention.

### Single DiT Denoising Block (50 Layers × 50 Steps = 2,500 Calls/Request)

```mermaid
flowchart TD
    Time["Denoise Timestep t (M<=4) + 3 Modality Tags<br/>0=Video, 1=Text, 2=Audio"] --> AdaProj["OP-A1 adaln_proj<br/>[M, 2688] -> mod_table [3M, 6x5376]"]
    X["Local Hidden State x [4720, 5376] BF16"] --> C4A["OP-C4 adaln_modulate<br/>RMSNorm + Indexed (scale, shift) Modulation"]
    AdaProj --> C4A
    C4A --> QKV["OP-A1 qkv_proj<br/>[4720, 5376] -> [4720, 21504] (56x128x3)"]
    QKV --> C5["OP-C5 qknorm_rope_3d<br/>Per-Head QK-RMSNorm + Partial 3D Axial RoPE (rot=96/128)"]
    C5 --> C7P["OP-C7 ulysses_pack_qkv<br/>Destination-Major Relayout [8, 4720, 7, 3, 128]"]
    C7P --> C7A["OP-C7 ulysses_a2a (8-GPU NVLink All-to-All)<br/>Seq-Shard -> Head-Shard [37760, 7, 3, 128]"]
    C7A --> C6["OP-C6 dit_attn_varlen (BF16 / FP8)<br/>Bidirectional Packed Varlen Attention (S=37760, H=7, D=128)"]
    C6 --> C7B["OP-C7 Reverse ulysses_a2a + ulysses_merge_heads<br/>Restore Local [4720, 56x128=7168]"]
    C7B --> OutP["OP-A1 out_proj [4720, 7168] -> [4720, 5376]"]
    OutP --> C4G1["OP-C4 adaln_gate_residual<br/>x = x + gate_msa[idx] * out"]
    C4G1 --> C4M["OP-C4 adaln_modulate (Pre-MLP)"]
    C4M --> FC1["OP-A1 mlp.fc1 [4720, 5376] -> [4720, 28672]"]
    FC1 --> C8["OP-C8 swiglu_quant<br/>SwiGLU -> [4720, 14336] (BF16 or MXFP8 SWIZZLE_32_4_4)"]
    C8 --> FC2["OP-A1 mlp.fc2 [4720, 14336] -> [4720, 5376]"]
    FC2 --> C4G2["OP-C4 adaln_gate_residual<br/>x = x + gate_mlp[idx] * mlp_out"]
```

### Video VAE Decoder (`ViT3DDecoder`) & Encoder (`EncoderFCN3D`)

- **Video VAE Decoder is a 36-layer 3D ViT (NOT a 3D CNN)**: Each rank processes `B = 4` tiles (`4 × 1797 = 7188` rows), width `2048`, `32×64` heads (`rot_dim = 48`), SwiGLU `FFN = 8192`. Every layer **100% reuses** `OP-A1` + `OP-B1 (D=2048)` + `OP-C5 (D=64, rot=48)` + `OP-C6 (B=4, S=1797, H=32, D=64)` + `OP-C8 (FFN=8192)`.
- **Video VAE Encoder (`EncoderFCN3D`)**: A 6-stage 3D causal CNN whose core normalization is **`OP-C9` Temporal-Isolated GroupNorm (`G=32, eps=1e-6`) + SiLU**, normalizing each frame `[C, H×W]` independently to preserve temporal causality.

---

> Next: [Chapter 3: Complete Reference for All 24 Primitives & Operators](03-operators-reference.md)
