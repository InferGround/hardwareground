# HardwareGround 合作伙伴完整技术手册

> **中文版** | [English Edition](en/README.md) | [厂商 30 分钟快速接入指南](../VENDOR_ONBOARDING.md)
>
> **适用读者**：AI 芯片 / NPU / GPU 合作伙伴的**底层算子工程师、驱动与运行时工程师、编译器工程师、系统集成与测试工程师**。  
> **前置要求**：熟悉 C/C++ 与基本硬件概念（显存、片上缓存、多线程/向量计算）即可，**无需提前了解大模型算法或扩散模型数学背景**。

---

## 为什么需要这本手册？

在传统的大模型硬件适配中，芯片厂商常常陷入“黑盒泥潭”：上千个 Python 框架文件、PyTorch/Triton 隐式行为、难复现的端到端精度漂移，以及无法与标杆硬件公平对比的“玄学性能”。

**HardwareGround** 把四大前沿模型（**DeepSeek-V4.1-Flash**、**GLM-5.3**、**Hy4-FP8**、**MiniMax-H3 视频生成模型**）的底层硬件需求，精准收敛成：
1. **一份纯 C99 头文件**（[`spec/dsv41f/v1/hg_abi.h`](../../spec/dsv41f/v1/hg_abi.h)）——不依赖 Python、不依赖 PyTorch、不依赖任何闭源库；
2. **一套可读的 CPU 黄金参考后端**（[`backends/cpu-ref/`](../../backends/cpu-ref/)）——每行代码都是“活的数学公式”；
3. **一套自动化三道门验收工具**（`hg-verify`）——自动校验**数值精度 / 确定性 / 零内存泄漏 / 静态图 / 8 卡多进程通信 / 实测 Roofline 效率**；
4. **一套 100% 纯开源源码编译的 8×NVIDIA B200 实测标杆**（[`backends/b200/`](../../backends/b200/) 与 [`reports/`](../../reports/)）。

本手册旨在帮助合作伙伴团队**从零建立对大模型与视频模型算子层的系统认知**，做到“**看得懂模型怎么跑、写得对每个算子公式、过得了三道自动化门、调得出高屋顶线效率**”。

---

## 手册章节导航

| 章节 | 文件 | 核心内容 | 预计阅读时间 |
| -- | -- | -- | -- |
| **第 1 章** | [01-foundations.md](01-foundations.md) | **大模型与视频模型底层基础**：Prefill vs Decode、扩散去噪、Roofline 屋顶线（MBU/MFU/算术强度）、BF16/FP8/UE8M0/MXFP4 位级原理、Tensor Stride 与权重重排、异步流/静态图/多卡并行 | 30 分钟 |
| **第 2 章** | [02-models-architecture.md](02-models-architecture.md) | **四大目标模型架构全景与数据流图**：`dsv41f/v1`、`glm53/v1`、`hy4/v1` 与视频模型 `mxh3/v1` 的逐层计算图、维度参数与算子需求总对照表 | 25 分钟 |
| **第 3 章** | [03-operators-reference.md](03-operators-reference.md) | **全部 24 组原语与算子逐项精讲**：`RT-01~05`、`OP-A1~A5`、`OP-B1~B5`、`OP-C1~C9` 的物理意义、精确公式、内存布局、典型陷阱与高性能实现技巧 | 60 分钟（可按需查阅） |
| **第 4 章** | [04-abi-verification-and-debugging.md](04-abi-verification-and-debugging.md) | **ABI 接入、三道门验收与排错手册**：从零编译对接、`hg-verify` 命令速查、Gate 1/2/3 判定细则、12 类真实故障排查与 B200 成绩单同口径解读 | 35 分钟 |

---

## 按工程师角色推荐阅读路径

- **芯片架构师 / 技术负责人**：先读 [第 1 章（Roofline 与量化）](01-foundations.md) → [第 2 章（四模型算子矩阵）](02-models-architecture.md) → [第 4 章 4.5 节（B200 标杆解读）](04-abi-verification-and-debugging.md)。
- **驱动与运行时（Runtime）工程师**：精读 [第 1 章 1.5 节](01-foundations.md) → [第 3 章 3.1 节（`RT-01~05`）](03-operators-reference.md) → [第 3 章 `OP-A5` / `OP-C7` 多卡通信](03-operators-reference.md) → [第 4 章 Gate 2 合规](04-abi-verification-and-debugging.md)。
- **算子 / Kernel / 编译器工程师**：精读 [第 1 章（数值格式、Layout、Roofline）](01-foundations.md) → 按开发顺序逐个查阅 [第 3 章对应算子](03-operators-reference.md) → 遇到精度或性能问题查 [第 4 章 4.4 节排错表](04-abi-verification-and-debugging.md)。
- **集成测试与 QA 工程师**：先看 [厂商 30 分钟速查](../VENDOR_ONBOARDING.md) → 精读 [第 4 章（`hg-verify` 与三道门）](04-abi-verification-and-debugging.md)。

---

## 推荐的渐进式交付里程碑（Milestone）

合作伙伴**不需要**一次性实现全部 24 组算子。HardwareGround 允许未实现的槽位填 `NULL`（验收工具会自动标记为 `SKIPPED` 而不报错），推荐按以下 5 步滚动交付：

1. **阶段 0（1–3 天）**：完成 `query_caps` + `RT-01 ~ RT-05`，拿到目标芯片的实测 `beta_peak`（显存带宽）与 `B_comm`（卡间互联带宽）。
2. **阶段 1（1 周）**：完成 `OP-A1`（稠密 GEMM + `weight_repack`）和 `OP-B1`（RMSNorm + 动态分块量化），拿到目标芯片的实测 `F_peak`（BF16/FP8 算力）。
3. **阶段 2（2 周）**：补齐 LLM 基础链路 `OP-B2 ~ OP-B5` 与 `OP-A2 ~ OP-A4`，在单卡跑通 `dsv41f/v1` / `glm53/v1` / `hy4/v1` Gate 1+2+3。
4. **阶段 3（1 周）**：补齐多卡通信 `OP-A5`（EP8），跑通 8 卡并发验收与 `--anti-drift` 单层+4 步解码防漂移对拍。
5. **阶段 4（按产品线选配）**：
   - 多模态/投机解码产品线：补齐 `OP-C1`（Engram）、`OP-C2`（Draft Confidence）、`OP-C3`（ViT 2D RoPE + Attention）；
   - 视频生成产品线（`mxh3/v1`）：补齐 `OP-C4 ~ OP-C9`（AdaLN-Zero、3D RoPE、长序列双向 Attention、Ulysses SP8、稠密 SwiGLU+MXFP8、帧间隔离 GroupNorm）。
