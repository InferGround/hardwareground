# 第 2 章：四大目标模型架构全景与数据流图

> **中文版** | [English Edition](en/02-models-architecture.md) | [手册总目录](README.md)
>
> 本章将 `HardwareGround` 覆盖的 4 个真实前沿模型拆解到算子级别。即使你从未接触过这些模型，也能通过数据流图一眼看清**每个算子处在模型的哪一环、上下游输入输出是什么形状、为什么不能删掉或改错**。

---

## 2.1 四大模型核心参数与算子需求总对照表

| 特性 / 维度 | `dsv41f/v1` (DeepSeek-V4.1-Flash) | `glm53/v1` (GLM-5.3) | `hy4/v1` (Hy4-FP8) | `mxh3/v1` (MiniMax-H3 视频) |
| -- | -- | -- | -- | -- |
| **模型类型** | 稀疏 MoE + MLA 多模态 LLM | 稀疏 MoE + MLA LLM | 稀疏 MoE + 门控 MLA 多模态 LLM | 统一 Video+Audio+Text DiT + ViT3D VAE |
| **主干层数 `L`** | 稀疏 MoE 架构 | 78 层（3 稠密 + 75 MoE） | 78 层（1 稠密 + 77 MoE） | 50 层 DiT（50 步去噪）+ 36 层 ViT3D VAE |
| **隐藏维度 `H`** | `5120` | `6144` | `6144` | `5376`（DiT） / `2048`（ViT3D VAE） |
| **词表大小 `V`** | `129280` | `154880` | `120832` | `151936`（Qwen3-VL 文本编码器） |
| **多流残差（mHC/iHC）** | mHC `hc_mult=4` + Sinkhorn-20 | 无（标准单流残差） | iHC `hc_mult=4` + Sinkhorn-20 | 无（3-模态 AdaLN-Zero 门控残差） |
| **注意力结构** | 稀疏 MLA（64 头 × 512 维，RoPE 64，Top-512） | 稀疏 MLA（64 头 × 512 维，RoPE 64，Top-512） | 门控稀疏 MLA（64 头 × 512 维 + `linear_gate=16384`） | 双向长序列 MHA（DiT `56×128`，`rot=96`；VAE `32×64`，`rot=48`） |
| **稀疏索引器** | 32 头 × 128 维，Top-512 | 32 头 × 128 维，Top-512 | 32 头 × 128 维，Top-512 | 无 |
| **MoE 专家配置** | 384 专家（EP8 每卡 48），Top-6，`I=2304` | 256 专家（EP8 每卡 32），Top-8，`I=2048` | 256 专家（EP8 每卡 32），Top-8，`I=2048`（首层稠密 `18432`） | 无 MoE（稠密 SwiGLU `FFN=14336` / VAE `8192`） |
| **8 卡并行策略** | DP8 + EP8 | DP8 + EP8 | DP8 + EP8 | **Ulysses SP8**（DiT）+ TP8（编码器）+ Tile-8（VAE） |
| **所需 Phase 1 算子** | `OP-A1~A5`, `OP-B1~B5` | `OP-A1~A5`, `OP-B1~B3, B5` | `OP-A1~A5`, `OP-B1~B5` | `OP-A1`, `OP-B1` |
| **所需 Phase 2 算子** | `OP-C1` (Engram), `OP-C2` (Draft), `OP-C3` (ViT) | 无 | `OP-C3` (ViT) | **`OP-C4 ~ OP-C9`** |

> **关键洞察**：三大 LLM（`dsv41f`、`glm53`、`hy4`）共享几乎同一套 **Phase 1 十大算子**，只是维度参数不同；而视频模型 `mxh3` 复用 `OP-A1`/`OP-B1`，并补齐 6 组视频专用算子 `OP-C4 ~ OP-C9`。**一套 C99 ABI 通吃四大前沿模型！**

---

## 2.2 `dsv41f/v1`（DeepSeek-V4.1-Flash）单层全链路数据流

`dsv41f` 是 HardwareGround 的首发基准规格，融合了当前 LLM 推理最先进的四大技术：**多流超连接残差（mHC-4）**、**稀疏多头潜在注意力（Sparse MLA）**、**超大规模细粒度 MoE（384 专家 EP8）** 以及 **FP8/MXFP4 混合低精度**。

### 单层前向计算图（也是 `--anti-drift` 防漂移套件的真实串联链路）

```mermaid
flowchart TD
    In["多流残差输入 x_trunk [T, 4, 5120] BF16"] --> B4Pre1["OP-B4 mhc_pre_mix<br/>Sinkhorn-20 合并 4 流 → [T, 5120]"]
    B4Pre1 --> B1A["OP-B1 rmsnorm_quant<br/>RMSNorm + Block-32 FP8 量化"]
    B1A --> A1QKV["OP-A1 gemm_nt (FP8/BF16)<br/>Q/K/V 与 Indexer 投影"]
    A1QKV --> B2["OP-B2 kv_norm_rope_write<br/>KV RMSNorm + YaRN RoPE + 528B Paged KV 写入"]
    A1QKV --> A4["OP-A4 indexer_topk + candidate_chain<br/>32×128 稀疏打分 → 选出 Top-512 KV 索引"]
    B2 --> A3["OP-A3 mla_prefill / mla_decode<br/>64×512 Sparse MLA 注意力 + 共轭 RoPE"]
    A4 --> A3
    A3 --> A1O["OP-A1 gemm_nt<br/>O_proj 输出投影 → [T, 5120]"]
    A1O --> B4Post1["OP-B4 mhc_post_mix<br/>回写更新 4 流残差 [T, 4, 5120]"]

    B4Post1 --> C1["(可选) OP-C1 engram_gate<br/>外部记忆表 KV 门控残差更新"]
    C1 --> B4Pre2["OP-B4 mhc_pre_mix (MoE 前)"]
    B4Pre2 --> B1M["OP-B1 rmsnorm_quant"]
    B1M --> B3["OP-B3 moe_router_gate<br/>384 专家路由打分 → Top-6 索引与权重"]
    B3 --> A5D["OP-A5 ep_dispatch (8 卡 NVLink)<br/>把 Token 发送给对应专家所在卡"]
    A5D --> A2["OP-A2 moe_grouped_gemm (BF16/FP8/MXFP4)<br/>本卡 48 专家 Gate/Up + SwiGLU(limit=10) + Down"]
    A2 --> A5C["OP-A5 ep_combine (8 卡 NVLink)<br/>按 Top-6 权重加权汇总回原卡"]
    A5C --> B4Post2["OP-B4 mhc_post_mix (层末)"]
    B4Post2 --> Head["最后一层: OP-A1 LMHead [M, 129280] → OP-B5 Sampling"]
```

### 几个容易让新手困惑的模块解释

1. **为什么残差不是 `[T, 5120]` 而是 `[T, 4, 5120]`（mHC-4）？**
   传统 Transformer 只有 1 条主干残差通道（`x = x + f(x)`）。`dsv41f`（和 `hy4` 的 iHC）扩展成了 **4 条并行残差高速公路**。每进一个子层前，先用 `OP-B4` 通过 **Sinkhorn-20** 算出一个 `4×4` 双随机混合矩阵，把 4 条路混成 1 条 `[T, 5120]` 送去计算；算完后再用 `mhc_post_mix` 混回 4 条通道。
2. **什么是 MLA（Multi-head Latent Attention）和 Paged KV？**
   标准 MHA 需要为 64 个头分别存 Key 和 Value，显存爆炸。MLA 把 KV 压缩进一个共享的 **512 维潜在向量 + 64 维 RoPE 位置向量**（所有 64 个头共用这 1 份压缩 KV！），并用 FP8+UE8M0 打包成每个 Token 仅 **528 字节**（`512B FP8 + 16B UE8M0`）的分页内存槽，显存占用降低一个数量级。
3. **什么是 Sparse Indexer（`OP-A4`）？**
   上下文长到 32K~128K Token 时，逐个算 512 维注意力太慢。`OP-A4` 先用轻量的 `32×128` 索引头快速扫一遍所有历史 Token，选出最相关的 **Top-512** 个历史位置（加上最近 `128` 个滑动窗口位置），`OP-A3` 只对这 `<= 640` 个位置做精细注意力计算。
4. **Phase 2 扩展算子 `OP-C1 / C2 / C3` 在哪里用？**
   - **`OP-C1` Engram Gate**：从外部知识/记忆表检索出 K/V 后，对 4 条残差流做归一化点积门控注入（遇到图像 Token `image_mask=1` 时直接透传不改写）。
   - **`OP-C2` Draft Confidence Head**：投机解码（Speculative Decoding / DFlash 3 层草稿模型）用它预测草稿 Token 的接受置信度（0~1 概率），决定动态起草长度。
   - **`OP-C3` Vision Tower**：多模态输入图片切成若干 Patch 后，做 2D NeoX RoPE 和非因果变长自注意力（`16 头 × 64 维`）。

---

## 2.3 `glm53/v1`（GLM-5.3）与 `hy4/v1`（Hy4-FP8）架构特点

这两个模型验证了 HardwareGround 契约的**跨模型通用性**——同一份 `libhg_<vendor>.so` 无需改任何 ABI，只需切换 `--spec` 即可完成认证。

### `glm53/v1`（`spec/glm53/v1/shapes.toml`）
- **核心特征**：78 层（3 稠密 + 75 MoE）、隐藏维 `H = 6144`（比 `dsv41f` 宽 20%）、词表 `V = 154880`、256 路由专家（EP8 每卡 `32` 个、每次激活 `Top-8`、单专家中间维 `I = 2048`）。
- **与 `dsv41f` 的区别**：采用标准单流残差（**不需要 `OP-B4` mHC**，也不需要 `OP-C1~C3`）；`OP-A1` 中有独特的宽投影形状（`QkvA=2624`、`QueryB=16384`、`IndexQ=4096`、`LMHead=154880`）；`OP-B1` RMSNorm 维度变为 `D = 6144`。

### `hy4/v1`（`spec/hy4/v1/shapes.toml`）
- **核心特征**：78 层（1 层大稠密 MLP `dense_I = 18432` + 77 层 MoE）、隐藏维 `H = 6144`、词表 `V = 120832`、256 专家（EP8 每卡 `32` 个、`Top-8`、`I = 2048`）。
- **与前两者的区别**：
  1. **门控 MLA（Gated MLA）**：在注意力投影中多了 `linear_gate = 16384` 的宽矩阵（`OP-A1` `decode_m32_linear_gate`）；
  2. **iHC 4 流残差**：复用 `OP-B4`（`hc_mult = 4, D = 6144, Sinkhorn-20`）；
  3. **内置视觉塔**：复用 `OP-C3`（ViT 2D RoPE + 变长非因果 Attention）。

---

## 2.4 `mxh3/v1`（MiniMax-H3 视频生成模型）全链路数据流

`mxh3` 是一个 **CFG 蒸馏单分支（`batch = 1`）的多模态视频+音频+文本统一 DiT**。以最典型的 **5 秒 `1344×768`（24fps, 124 帧）生成任务**为例：
- 视频隐空间经 `1×2×2` 分块后共 `37,296` 个视频 Token + `414` 个立体声音频 Token + 文本 Token，对齐 64 后打包为 **`seq = 37,760`**（15 秒上限可达 `117,632`）；
- 在 **8 卡 Ulysses SP=8** 下，每张卡本地只持有 `local_rows = seq / 8 = 4,720` 行（15 秒上限 `14,704` 行），但算 Attention 时要看到全部 `37,760` 个 Token 中的 `7` 个注意力头（`56 / 8 = 7`）。

### DiT 单层去噪块数据流（共 50 层 × 50 去噪步 = 2,500 次/请求）

```mermaid
flowchart TD
    Time["去噪时间步 t (M<=4) + 3 模态标签<br/>0=视频, 1=文本, 2=音频"] --> AdaProj["OP-A1 adaln_proj<br/>[M, 2688] → mod_table [3M, 6×5376]"]
    X["本地序列隐状态 x [4720, 5376] BF16"] --> C4A["OP-C4 adaln_modulate<br/>RMSNorm + 按模态索引 (scale, shift) 调制"]
    AdaProj --> C4A
    C4A --> QKV["OP-A1 qkv_proj<br/>[4720, 5376] → [4720, 21504] (56×128×3)"]
    QKV --> C5["OP-C5 qknorm_rope_3d<br/>Per-Head QK-RMSNorm + 部分 3D Axial RoPE (rot=96/128)"]
    C5 --> C7P["OP-C7 ulysses_pack_qkv<br/>重排为目标卡优先 [8, 4720, 7, 3, 128]"]
    C7P --> C7A["OP-C7 ulysses_a2a (8 卡 NVLink All-to-All)<br/>序列切分 → 头切分 [37760, 7, 3, 128]"]
    C7A --> C6["OP-C6 dit_attn_varlen (BF16 / FP8)<br/>双向打包变长 Attention (S=37760, H=7, D=128)"]
    C6 --> C7B["OP-C7 反向 ulysses_a2a + ulysses_merge_heads<br/>恢复本地 [4720, 56×128=7168]"]
    C7B --> OutP["OP-A1 out_proj [4720, 7168] → [4720, 5376]"]
    OutP --> C4G1["OP-C4 adaln_gate_residual<br/>x = x + gate_msa[idx] * out"]
    C4G1 --> C4M["OP-C4 adaln_modulate (MLP 前)"]
    C4M --> FC1["OP-A1 mlp.fc1 [4720, 5376] → [4720, 28672]"]
    FC1 --> C8["OP-C8 swiglu_quant<br/>SwiGLU → [4720, 14336] (BF16 或 MXFP8 SWIZZLE_32_4_4)"]
    C8 --> FC2["OP-A1 mlp.fc2 [4720, 14336] → [4720, 5376]"]
    FC2 --> C4G2["OP-C4 adaln_gate_residual<br/>x = x + gate_mlp[idx] * mlp_out"]
```

### 视频 VAE 解码器（`ViT3DDecoder`）与编码器（`EncoderFCN3D`）

- **Video VAE 解码器不是 3D CNN，而是 36 层 3D ViT！**
  每张卡按 Tile 并行处理 `B = 4` 个时空分块（每块 `1797` Token，合计 `7188` 行），宽度 `2048`、`32 头 × 64 维`（`rot_dim = 48`）、SwiGLU `FFN = 8192`。因此它 **100% 复用** `OP-A1` + `OP-B1 (D=2048)` + `OP-C5 (D=64, rot=48)` + `OP-C6 (B=4, S=1797, H=32, D=64)` + `OP-C8 (FFN=8192)`！
- **Video VAE 编码器（`EncoderFCN3D`，用于首尾帧/参考视频编码）**：
  采用 6 级 3D 因果卷积网络，核心归一化层是 **`OP-C9` Temporal-Isolated GroupNorm（`G=32, eps=1e-6`）+ SiLU**——之所以叫“帧间隔离”，是因为每帧 `[C, H×W]` 独立求均值和方差，绝不跨时间帧混算，从而保证时间因果性。

---

> 下一章：[第 3 章：全部 24 组原语与算子逐项精讲](03-operators-reference.md)
