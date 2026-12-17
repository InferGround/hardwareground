# 第 1 章：大模型与视频模型底层基础知识（零基础入门）

> [English](en/01-foundations.md) | **中文版** | [手册总目录](README.md)
>
> 本章用硬件工程师熟悉的视角（**矩阵运算、字节搬运、缓存命中、通信同步**）解释现代 LLM 与视频生成模型的核心工作机制，帮助你彻底看懂后续所有算子为什么这样设计。

---

## 1.1 语言模型（LLM）与视频生成模型（Video DiT）是怎么工作的？

### 1.1.1 大语言模型推理的两个阶段：Prefill vs Decode

给大模型输入一段 2000 字的提示词（Prompt），让它生成 500 字的回答，硬件上实际经历两个截然不同的阶段：

| 对比维度 | **Prefill（预填充 / 首字阶段）** | **Decode（解码 / 逐字生成阶段）** |
| -- | -- | -- |
| **干什么** | 一次性并行处理用户输入的全部 `S` 个词元（Token，如 `S = 2048 ~ 8192`），建立历史记忆（KV Cache）并吐出第 1 个字 | 每次只输入最新生成的 `1` 个字（合批 `B` 个并发请求就是 `M = B` 个 Token，如 `M = 1 ~ 192`），查历史 KV Cache 吐出下一个字 |
| **矩阵形状** | 矩阵乘法 `A[M, K] × B[N, K]^T` 中 **`M` 很大**（数千） | **`M` 很小**（`1` 到几十，最多几百） |
| **核心瓶颈** | **计算受限（Compute-Bound）**——权重读一次可以复用于数千个 Token，主要拼芯片的张量核心算力（TFLOPS） | **访存受限（Memory-Bound）**——每次生成 1 个字也要把几十 GB 的模型权重和 KV Cache 全读一遍，主要拼 HBM 显存带宽（GB/s） |
| **延迟敏感度** | 决定 **TTFT**（首字延迟），通常数十到数百毫秒 | 决定 **TPOT / TPS**（吐字速度），单层耗时往往只有几十微秒，对 **Host 发射延迟（`< 20 us`）和静态图**极度敏感 |

> **关键认知**：同一张芯片，Prefill 跑出 90% 算力利用率不代表 Decode 快；反之亦然。因此 `shapes.toml` 里每个算子都明确区分了 `phase = "prefill"` 与 `phase = "decode"`、`regime = "compute"` 与 `regime = "memory"`。

### 1.1.2 视频生成模型（DiT + VAE）与 LLM 的本质区别

以 **`mxh3`（MiniMax-H3）** 为例，生成一段 5 秒 `1344×768` 的带音频视频包含三大阶段：

```mermaid
flowchart LR
    Prompt["文本 / 参考图 / 参考视频"] --> Enc["1. 多模态编码器<br/>Qwen3-VL-32B (TP=8)"]
    Enc --> DiT["2. 统一多模态 DiT 去噪<br/>50 层 × 50 步迭代 (Ulysses SP=8)<br/>长序列双向 Attention + 大稠密 GEMM"]
    DiT --> VAE["3. 视频 & 音频 VAE 解码<br/>ViT3D 解码器 (Tile-Parallel=8)<br/>+ BigVGAN 音频解码"]
    VAE --> Video["输出 24fps 视频 + 32kHz 立体声"]
```

视频模型在算子层与 LLM 有 **4 个最显著的差异**：
1. **几乎全程 Compute-Bound，但序列极长**：单张视频隐空间被切成 `37,760` ~ `117,632` 个时空 Patch Token，哪怕 `batch = 1`，每个线性层的 `M` 在 8 卡切分后仍有 `4,720 ~ 14,704`；
2. **注意力是“双向”的（Bidirectional / Non-Causal）**：LLM 看前面已经生成的字（下三角因果掩码），视频生成中每一帧的每个像素块都需要同时看到整段视频的所有时空块（全矩阵注意力），计算量是同长度因果注意力的 **2 倍**；
3. **没有 KV Cache、没有 MoE 专家路由，但有 AdaLN-Zero 和 3D RoPE**：视频去噪每一步都要把“当前去噪时间步 `t` + 模态标签（视频/文本/音频）”通过 **AdaLN-Zero** 注入每一层，并用 **3D 轴向旋转位置编码（T/H/W 三维坐标）** 标定每个 Patch 的时空位置；
4. **多卡并行以序列并行（Ulysses SP）为主**：因为序列太长单卡算不完，8 张卡把长序列按 Token 切 8 份，算完 QKV 投影后通过 **All-to-All** 切换成“按注意力头切 8 份（每卡 7 个头，看完整 `37,760` 序列）”，算完 Attention 再 All-to-All 换回来。

---

## 1.2 Roofline 屋顶线模型：如何科学评价一个算子的性能？

新手常问：“我的算子跑了 `80 us`，这算快还是慢？”——脱离硬件天花板谈绝对微秒数没有意义。HardwareGround Gate 3 采用工业界标准的 **实测屋顶线模型（Empirical Roofline）**。

### 1.2.1 实测硬件锚点（而不是 PPT 理论值）

芯片规格书（Datasheet）上的峰值往往是理想频率/零散热降频下的上限。HardwareGround 要求在验收开始时，用目标芯片自己跑出 **4 组真实物理锚点**：

1. **双显存带宽锚点 `beta_ro_peak` 与 `beta_rw_peak`（GB/s）**：
   - **只读归约带宽 `beta_ro_peak`（`RT-04`）**：通过计算核心流式顺序读取 `>= 512 MiB` HBM 测得（B200 实测约 `6,740 ~ 6,820 GB/s`，约为理论 8,000 GB/s 的 85%）。用于锚定权重读取主导的算子（`OP-A1/A2/A3/A4`、`OP-B3/B5`、`OP-C2/C3/C6`）。
   - **读写流带宽 `beta_rw_peak`（`RT-02` D2D 拷贝）**：对大缓冲区执行设备内拷贝（读 N + 写 N = 2N 字节）测得，真实 HBM 上通常比纯只读低 10%–20%。用于锚定流式读写算子（`OP-B1/B2/B4`、`OP-C1/C4/C5/C7/C8/C9`）。
2. **硬件最小发射下界 `t0`（us）**：通过 `RT-02`/`RT-03` 测量最小 64B D2D 拷贝的图重放中位耗时，刻画小形状（如 Decode `M=1..16`）的固定发射开销下限。
3. **实测张量算力 `F_peak`（TFLOPS）**：由 `OP-A1` 大方阵（如 `8192×5120×5120`）测得，分 BF16 与 FP8 两档（B200 实测约 `1,635 TFLOPS` BF16 / `3,000 TFLOPS` FP8）。
4. **实测卡间互联带宽 `B_comm`（GB/s）与小包延迟**：由 `RT-05` 测得 GPU 0↔1 单向/双向 P2P 带宽及 4 KB 小消息延迟（B200 NVLink 实测单向 `~708 GB/s`、双向 `~1,170 GB/s`、4 KB 延迟 `~3.6 us`）。

### 1.2.2 算术强度、可达时间下界、MBU/MFU 与 `L2_RESIDENT`

对任意算子的一次调用，令其最小理论计算量为 $\text{FLOPs}$，最小理论显存读写字节数为 $\text{Bytes}$，对应带宽锚点为 $\beta_{\text{anchor}} \in \{\beta_{\text{ro}}, \beta_{\text{rw}}\}$，实测中位耗时为 $t$（秒）：

- **算术强度**：$\text{AI} = \dfrac{\text{FLOPs}}{\text{Bytes}}$（单位：FLOP/Byte）
- **芯片屋顶线拐点（Ridge Point）**：$\text{AI}_{\text{ridge}} = \dfrac{F_{\text{peak}}}{\beta_{\text{anchor}}}$
  - 以 B200 为例：BF16 拐点约为 `240 FLOP/Byte`，FP8 拐点约为 `441 FLOP/Byte`。
  - **MBU（显存带宽利用率）** 与 **MFU（有效算力利用率）** 均**不做 100% 截断**，如实输出：
    $$\text{MBU} = \frac{\text{Bytes} / t}{\beta_{\text{anchor}}} \times 100\%, \qquad \text{MFU} = \frac{\text{FLOPs} / t}{F_{\text{peak}}} \times 100\%$$
- **可达物理下界与瓶颈归因（`bound_by` 与 `Eff %`）**：
  $$t_{\text{floor}} = \max\!\left(t_0,\; \frac{\text{Bytes}}{\beta_{\text{anchor}}},\; \frac{\text{FLOPs}}{F_{\text{peak}}}\right), \qquad \text{Eff} = \frac{t_{\text{floor}}}{t} \times 100\%$$
  - **`launch_bound`（发射受限）**：$t_0$ 主导——小形状（例如 `M=1` 的 RMSNorm）总字节极少，耗时卡在硬件固定发射延迟上。此时 MBU 数值偏低并不代表算子写得差，应重点看相对 `t0` 的可达效率 `Eff %`。
  - **`memory_bound`（访存受限）**：$\text{Bytes}/\beta_{\text{anchor}}$ 主导——优化核心是算子融合与 128-bit 宽向量读写。
  - **`compute_bound`（计算受限）**：$\text{FLOPs}/F_{\text{peak}}$ 主导——优化核心是片上 SRAM 分块与矩阵计算单元打满。
  - **`l2_resident`（状态标为 `L2_RESIDENT`）**：当小工作集在连续重放中常驻 L2/片上缓存时，有效带宽可能超过 HBM 峰值（MBU > 100%）。Gate 3 不再静默压成 `100%`，而是如实输出并打标提醒。

> **核心工程推论**：
> - 对 `RMSNorm`、`RoPE`、`AdaLN`、`SwiGLU`、`mHC`、`Decode M=1~64 GEMM`、`MoE Decode` 等算子，算术强度只有 `0.5 ~ 60 FLOP/Byte`，优化目标不是“省几次乘法”，而是**把所有零散算子融合成一次显存读+一次显存写（Kernel Fusion），并用 128-bit 宽向量读写打满 HBM 总线（MBU 冲到 75%~94%）**！
> - 对大矩阵 `Prefill GEMM`、`DiT QKV/FC1`、`FlashAttention`，优化目标是用片上 SRAM/Shared Memory 分块复用数据，喂饱矩阵乘单元（Tensor Core / Cube / NPU Matrix Unit），把 MFU 推到 `85%~100%`。

### 1.2.3 什么是 Host Gap（主机端空泡率）？

如果一个内核在设备上只需 `10 us`，但 CPU 侧发射一次命令花了 `15 us`，那芯片有一半时间在干等 CPU！Gate 3 同时测量 **设备 Event 耗时 $t_{\text{dev}}$** 与 **主机端墙钟总耗时 $t_{\text{wall}}$**：
$$\text{Host Gap} = \frac{t_{\text{wall}} - t_{\text{dev}}}{t_{\text{wall}}} \times 100\%$$
对于单次耗时较长的大算子，Host Gap 应小于 `5%`；而对于极小算子（`< 15 us`），生产引擎必须借助 **静态图（Static Graph，见 1.5 节）** 把整层几十个核打包成 1 次提交来消除 Host 开销。

---

## 1.3 低精度数值格式与量化基础（位级精讲）

算子精度踩坑，**80% 都源于没吃透数据格式的位排布与缩放规则**。HardwareGround 涉及以下 6 种核心数值格式：

| ABI 枚举 | 位宽 | 位域（符号-指数-尾数） | 动态范围（最大有限值） | 典型用途 |
| -- | -- | -- | -- | -- |
| `HG_F32` | 32 bit | `1s + 8e + 23m` | $\pm 3.4 \times 10^{38}$ | 规约累加器（点积、Softmax、RMS、Sinkhorn）、缩放因子、Audio/Video VAE 编码器 |
| `HG_BF16` | 16 bit | `1s + 8e + 7m` | $\pm 3.39 \times 10^{38}$ | **主力激活与残差格式**：指数范围与 FP32 相同（极不易溢出），有效精度约 3 位十进制 |
| `HG_FP16` | 16 bit | `1s + 5e + 10m` | $\pm 65504$ | 精度略高于 BF16 但极易溢出；仅用于特定模块（如 `mxh3` ViT3D VAE 内部） |
| `HG_FP8_E4M3` | 8 bit | `1s + 4e + 3m`（bias=7） | **$\pm 448.0$**（无 Inf；`0x7F`/`0xFF` 为 NaN） | **主力低精度矩阵乘与 KV Cache 格式**：比 BF16 带宽减半、算力翻倍 |
| `HG_UE8M0` | 8 bit | `0s + 8e + 0m`（bias=127） | $2^{-127} \sim 2^{+127}$（`0xFF` 保留 NaN） | **纯 2 的整数次幂共享缩放因子**：一个字节 $e$ 直接代表 $2^{e - 127}$，零尾数、硬件乘法只需加指数 |
| `HG_MXFP4` | 4 bit | `1s + 2e + 1m`（E2M1，2 个值打包进 1 字节） | **$\pm 6.0$**（仅 16 个离散值） | **极致访存压缩权重格式**（`OP-A2` MoE）：比 FP8 权重再省一半显存与带宽 |

### 1.3.1 Block-32 动态量化与 UE8M0 缩放公式（必考！）

由于 FP8 E4M3 最大值只有 `448.0`，直接把 BF16 强转 FP8 会严重溢出或精度归零。现代大模型（DeepSeek-V4 / GLM-5.3 / Hy4 / MiniMax-H3 MXFP8）普遍采用 **每 32 个连续通道共享一个 UE8M0 缩放因子（Block-32 Microscaling）**：

给定一组 32 个元素 $x_0, \dots, x_{31}$：
1. 求组内绝对值最大值，并加下限保护防除零：
   $$\text{amax} = \max\left(\max_{i=0..31} |x_i|,\; 10^{-4}\right)$$
2. 求**向上取整到 2 的整数次幂**的缩放指数 $e$（确保缩放后绝不超过 `448.0`）：
   $$e = \left\lceil \log_2\left(\frac{\text{amax}}{448.0}\right) \right\rceil, \quad \text{scale} = 2^e$$
3. 存入 `HG_UE8M0` 字节：$\text{sf\_byte} = \text{clamp}(e + 127,\; 0,\; 254)$；
4. 量化每个元素并饱和截断到 E4M3：
   $$q_i = \text{fp8\_e4m3\_sat}\left(x_i \cdot 2^{-e}\right)$$
5. 还原（反量化）时极其简单：
   $$\hat{x}_i = \text{e4m3\_to\_f32}(q_i) \times 2^{\text{sf\_byte} - 127}$$

> **高频易错点**：
> - 向上取整技巧：对正的 IEEE-754 FP32 数 `s = safe_amax / 448.0f`，位运算 `(((bits - 1u) >> 23) + 1u) - 127u` 可以不调 `log2f`/`ceilf` 就精确算出 $\lceil \log_2(s) \rceil$！
> - **符号千万别搞反**：`sf_byte` 存的是正缩放因子 `scale = 2^e`（用于反量化乘法），而量化时乘的是倒数 `inv_scale = 2^{-e}`。

### 1.3.2 MXFP4（E2M1）的打包约定

`HG_MXFP4` 每 2 个 4-bit 逻辑元素打包进 1 个字节（因此内层维度 `shape` 和 `stride` 按**字节数 `K / 2`** 计数）：
- **偶数索引 `2i`** 占据低 4 位（`byte & 0x0F`）；
- **奇数索引 `2i + 1`** 占据高 4 位（`(byte >> 4) & 0x0F`）；
- 4-bit E2M1 查表映射：符号位 `bit 3`（1 为负），幅值位 `bits [2:0]` 严格对应 `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`。

---

## 1.4 张量内存排布（Layout）、Stride 与加载期权重重排

### 1.4.1 `hg_tensor_t` 的通用步长（Stride）寻址

HardwareGround 中所有张量都用 `hg_tensor_t` 描述，支持 1D~4D 任意非连续切片（例如把 Q、K、V 拼在一个大矩阵 `[tokens, 21504]` 里，分别取视图）：
$$\text{elem\_offset}(i_0, i_1, i_2) = i_0 \cdot \text{stride}[0] + i_1 \cdot \text{stride}[1] + i_2 \cdot \text{stride}[2]$$
> **注意**：`stride` 的单位是**元素个数**（对 `HG_MXFP4` 是打包字节个数），**不是字节数**！千万不要假设 `stride[0] == shape[1]`，很多算子（如 `OP-C5` 的 Packed QKV、`OP-C4` 的 `mod_table`、`OP-B1` 的切片）都会传入大于 `shape` 的 `stride`。

### 1.4.2 为什么矩阵乘统一用 NT 布局（`D = A @ B^T`）？

在 `OP-A1` 中，输入激活是 `A[M, K]`，权重是 `B[N, K]`，输出是 `D[M, N]`，计算 `D[m, n] = sum_k A[m, k] * B[n, k]`。原因很简单：
- 在行主序（Row-Major）内存里，`A` 的第 `m` 行和 `B` 的第 `n` 行沿归约维 `K` **都是连续存储的**，天然满足所有芯片矩阵乘指令的宽向量加载与点积要求，且与 PyTorch `nn.Linear(in_features=K, out_features=N)` 的权重存储完全一致。

### 1.4.3 加载期权重重排（`weight_repack_query` / `weight_repack`）

不同芯片的矩阵乘单元对权重排布有各自的硬件偏好（例如 NVIDIA Blackwell 的 TMA 128B 交错与 I32 打包缩放因子、昇腾的 FRACTAL_NZ、其他 NPU 的 `K×N` 分块交错）。

如果每次推理都在热路径里现转布局，会浪费大量带宽。HardwareGround 设计了**冷路径重排钩子**：
1. 加载权重时，调用方先调 `weight_repack_query(src_w, op_kind, ...)` 询问后端：“你需要把权重/缩放因子转成什么大小和布局？”
2. 如果不需要重排，返回 `out_data_bytes = 0, out_scale_bytes = 0`；
3. 如果需要重排，调用方分配新缓冲区并调用一次 `weight_repack(src_w, dst_w, op_kind, stream)`。**此过程在 Gate 3 测速循环之外执行**，保证每家硬件都能在热路径跑出最原生、最优的布局！

---

## 1.5 系统级关键概念：异步流、静态图与多卡并行

很多算子“单测精度满分，一上真机就掉速 3 倍”，根源都在系统层。

### 1.5.1 异步流（Stream）与“零热路径分配”红线

- **CPU 只管发命令，不要等**：调用 `vtable->gemm_nt(..., stream)` 时，CPU 只需把核函数参数压入设备队列（耗时应 `< 20 us`）就立刻返回，绝不能在算子内部调 `cudaStreamSynchronize` / `aclrtSynchronizeStream`。
- **Caller-Owned Workspace（调用方托管临时显存）**：如果某个算子（比如 MoE 或 FlashMLA）需要临时显存，**绝对禁止**在算子执行函数里 `malloc/free`！必须通过配套的 `*_workspace(args, &bytes)` 提前报出所需字节数，由调用方统一分配好传进来。Gate 2 会用 `rt_mem_info` 在热身前后检查显存变化，要求严格 `== 0 B`。

### 1.5.2 静态图捕获与重放（Static Graph Capture & Replay）

在 Decode 阶段，一个 50 层的模型每秒要发射数万个小 Kernel。逐个发射时 CPU 调度开销会吞掉大半性能。主流加速卡都提供 **Static Graph**（CUDA Graph / ACL Graph / HIP Graph）：
1. **捕获（Capture）**：开启捕获后执行一遍算子，驱动只记录“启动了哪些核、参数是什么、依赖关系如何”，并不真正执行；
2. **实例化与重放（Instantiate & Replay）**：把整张图固化为硬件命令缓冲，之后每次推理 CPU 只需 1 次 `rt_graph_launch`，几十微秒内零干预跑完全部算子。

> **破坏静态图的三大禁忌（Gate 2 必查）**：
> 1. 在热路径里把设备上的某个长度（如 `expert_offsets`、`cu_seqlens`、`seq_lens`）拷回 CPU（D2H 同步）再决定启动多少个线程块；——**正确做法**：固定启动最大合法网格，在核函数内部由 GPU 自己读取设备指针并提前返回；
> 2. 在热路径里动态 `malloc`；
> 3. 把主机临时栈指针传给设备核函数（重放时栈已销毁）。

### 1.5.3 三种多卡并行模式速览（8 卡整机）

| 并行模式 | 英文全称 | 切分什么 | 核心通信原语 | 应用场景 |
| -- | -- | -- | -- | -- |
| **TP8** | Tensor Parallelism | 把单层大矩阵按行/列切给 8 张卡 | `AllReduce` | 稠密层、Qwen3-VL 文本/视觉编码器 |
| **EP8** | Expert Parallelism | 把 384/256 个 MoE 专家均分给 8 张卡（每卡 48/32 个） | **`Dispatch` + `Combine`（`OP-A5`）** | `dsv41f` / `glm53` / `hy4` 的 MoE 层 |
| **Ulysses SP8** | Sequence Parallelism | 线性层按序列长度切 8 份；Attention 前切回“按头数切 8 份” | **`All-to-All`（`OP-C7`）** | `mxh3` 超长序列视频 DiT |

---

> 下一章：[第 2 章：四大目标模型架构全景与数据流图](02-models-architecture.md)
