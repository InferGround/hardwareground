# 第 3 章：全部 24 组原语与算子逐项精讲

> **中文版** | [English Edition](en/03-operators-reference.md) | [手册总目录](README.md)
>
> 本章是算子与驱动工程师的**核心案头参考手册**。每个算子均包含：**通俗作用、精确数学语义、关键张量与 ABI 约定、常见踩坑点、高性能调优技巧**。  
> 所有算子的绝对语义基准以 [`backends/cpu-ref/src/`](../../backends/cpu-ref/src/) 中的 C++ 参考代码为准。

---

## 3.1 Phase 0 运行时基座原语（`RT-01 ~ RT-05`）

Phase 0 是整套验证框架的地基，**无需实现任何计算算子即可独立验收**。

### `RT-01` 显存管理与内存观测
- **接口**：`rt_malloc`、`rt_free`、`rt_malloc_host_pinned`、`rt_free_host_pinned`、`rt_mem_info`。
- **核心作用**：提供设备 HBM 显存与主机锁页内存（Pinned Memory）的分配/释放，以及查询当前设备剩余显存。
- **关键坑点**：`rt_mem_info(device_id, &free_bytes, &total_bytes)` 会被 **Gate 2** 直接用于检测热路径是否偷摸 `malloc`（要求 `free_before - free_after == 0`）。请确保它返回的是真实准确的可用显存字节数，且驱动侧不要在正常推理启动时惰性扩张隐藏内存池（如有必要，请在 `backend_init` 或首次 warmup 阶段一次性预分配完成）。

### `RT-02` 异步流、事件计时与拷贝
- **接口**：`rt_stream_create/destroy/sync`、`rt_event_create/destroy/record/elapsed_ms`、`rt_stream_wait_event`、`rt_memcpy_async`。
- **核心作用**：`hg-verify` 使用 `rt_event_record` + `rt_event_elapsed_ms` 在设备侧精准打点计时，剥离 CPU 干扰。
- **关键坑点**：`rt_memcpy_async` 必须支持 `H2D`、`D2H`、`D2D` 三种方向；在 `stream` 上异步执行，直到 `rt_stream_sync` 返回后数据才保证主机可见。

### `RT-03` 静态图捕获与重放
- **接口**：`rt_graph_capture_begin/end`、`rt_graph_instantiate`、`rt_graph_launch`、`rt_graph_destroy`、`rt_graph_node_count`。
- **核心作用**：在 Gate 2 验证任意算子能否零修改被捕获进静态图并连续重放 100 次（结果与 Eager 模式 SHA-256 完全一致）；在 Gate 3 用于剥离 CPU 发射开销测算真实核耗时。
- **提示**：若芯片驱动早期尚未实现图捕获，可在 `hg_caps_t.supports_graph` 填 `0` 临时跳过；但量产认证强烈建议支持。

### `RT-04` 实测 HBM 顺序读带宽探针（`beta_peak`）
- **接口**：`rt_probe_hbm_read_bw(device_id, bytes, iters, &out_gbs)`。
- **核心作用**：测量当前硬件真实的顺序读取带宽天花板 `beta_peak`（GB/s），作为 Gate 3 所有访存型算子 MBU 的分母。
- **必须遵守的纪律**：
  1. 缓冲大小 `>= 512 MiB`（远大于任何芯片的 L2/LLC 缓存，防止测出虚高的片上缓存带宽）；
  2. **必须通过计算核心（Vector/ALU 线程）用宽向量（如 128-bit/256-bit）流式读取并做极简规约写出**，**严禁**调用 DMA Copy Engine（`memcpy`），因为算子真实跑在计算核心上。

### `RT-05` 多卡 P2P 互联带宽与小包延迟探针（`B_comm`）
- **接口**：`rt_probe_p2p_bw(src_dev, dst_dev, bytes, iters, &out_result)`。
- **核心作用**：测量两张卡之间的单向带宽 `p2p_unidir_gbs`、双向同时对发带宽 `p2p_bidir_gbs`，以及 `4 KB` 小消息延迟 `small_msg_us`。

---

## 3.2 Phase 1 Group A：核心重计算与多卡通信算子（`OP-A1 ~ OP-A5`）

### `OP-A1` 稠密量化矩阵乘（Dense Quantized GEMM）
- **干什么**：所有大模型与视频模型的“心脏”，承担 QKV/O 投影、稠密 FFN、LMHead、DiT AdaLN 投影等 50%~80% 的总计算量。
- **数学公式（NT 布局）**：
  $$D[m, n] = \sum_{k=0}^{K-1} \text{dequant}(A[m, k]) \cdot \text{dequant}(B[n, k]), \quad A \in \mathbb{R}^{M \times K},\; B \in \mathbb{R}^{N \times K},\; D \in \mathbb{R}^{M \times N}$$
- **精度与缩放模式**：
  - **BF16**：`A, B` 为 `HG_BF16`，`D` 为 `HG_BF16`（内部 FP32 累加）；
  - **FP8 UE8M0 Block-32**：`A` 为 `HG_FP8_E4M3` + 每 `(1, 32)` 一个 `HG_UE8M0` 缩放因子（shape `[M, K/32]`）；`B` 为 `HG_FP8_E4M3` + 每 `(32, 32)` 一个 `HG_UE8M0` 缩放因子（shape `[ceil(N/32), K/32]`）。
- **权重重排优化**：强烈建议实现 `weight_repack_query` / `weight_repack`，把 `B` 及其缩放因子在加载期一次性重排为芯片原生张量核最优布局（如 TMA-aligned I32 缩放因子或分块交错权重），Gate 3 会自动在测速前调用一次重排。
- **典型陷阱与调优**：
  - **Decode 小 `M`（`M = 1, 8, 32`）** 属于纯访存受限，必须使用 Split-K 或专门的小 M GEMV/Warp-Specialized 分块，否则 SM/Core 利用率极低；
  - **Host 发射延迟**：不要在每次 `gemm_nt` 调用时重新做启发式搜索或编码硬件描述符，应按 `(M, N, K, dtype, ptr)` 缓存编译好的核函数与描述符（B200 加缓存后发射延迟从 `37 us` 降至 `3.3–12.0 us`）。

### `OP-A2` MoE 分组矩阵乘（MoE Grouped GEMM）
- **干什么**：在混合专家模型（`dsv41f` 48 专家/卡、`glm53` & `hy4` 32 专家/卡）中，每个 Token 被路由到不同专家。按专家排好序后，每个专家 `e` 拥有变长的 `M_e = offsets[e+1] - offsets[e]` 行（有的专家 0 行，热门专家可能有几十行）。
- **数学公式**（对每个局部专家 $e \in [0, E-1]$ 的行区间 $[s_e, t_e)$）：
  1. `gate_up = X[s_e:t_e] @ W_gate_up[e]^T`（输出 `[M_e, 2*I]`，前 `I` 列为 `gate`，后 `I` 列为 `up`；若 `layout_tag == HG_LAYOUT_MOE_INTERLEAVED` 则按 8 通道交错）；
  2. **带上限裁剪的 SwiGLU**：
     $$\text{act} = \text{silu}\big(\min(\text{gate},\; L)\big) \cdot \min(\text{up},\; L), \quad L = \text{swiglu\_limit} = 10.0$$
  3. `out[s_e:t_e] = act @ W_down[e]^T`（输出 `[M_e, H]`）。
- **支持精度**：`BF16`、`FP8×FP8`（激活 FP8 + 权重 FP8）、`FP8×MXFP4`（激活 FP8 + 4-bit MXFP4 权重，Decode 访存再减半、提速 `2.6×`！）。
- **关键坑点**：
  - **绝对禁止**把 `expert_offsets` 拷回 CPU 再用 `for (e = 0; e < 48; ++e)` 调 48 次小 GEMM！这会导致严重的 D2H 同步（直接挂掉 Gate 2 Graph Capture）和高达数百微秒的 Launch 开销；
  - **正确做法**：在 GPU 上用一次 Scatter/Pad 核把活跃 Token 按硬件块大小对齐（例如 128 对齐），配合单次 Persistent Grouped GEMM 核一次算完所有专家，再融合 SwiGLU (+ 动态 FP8 量化) → 第 2 次 Grouped GEMM → Unpad 写回。

### `OP-A3` 稀疏多头潜在注意力（Sparse MLA Prefill & Decode）
- **干什么**：`dsv41f` / `glm53` / `hy4` 的核心注意力算子。64 个 Query 头共享 1 份 512 维压缩 KV 潜在空间 + 64 维 RoPE。
- **精确链路**：
  1. 若 `enable_q_norm != 0`：对 `Q` 做 Per-Head RMSNorm（`eps = 1e-20`）；
  2. 对 `Q` 尾部 64 维 `[448..512)` 施加 **Interleaved（相邻奇偶对）** RoPE；
  3. 从分页 KV Cache（528B/token：`512B FP8 + 16B UE8M0`）按 `indices`（Top-512 稀疏索引）+ 最近 `sliding_window = 128` 局部因果窗口读取压缩 KV；
  4. 计算稀疏多头注意力，可选在 Softmax 分母加上 `exp(attn_sink[h])`；
  5. 对输出 `O` 的尾部 64 维施加 **共轭 RoPE（即 `-sin`）**。
- **调优经验（B200 实测）**：前后处理的 `Q` Norm+RoPE 和输出共轭 RoPE 必须使用 `uint4` 128-bit 向量化合并访存，不能用标量 16-bit 读写（B200 上将前后处理向量化后，`mla_prefill_packed2048` 直接从 `442 us (44.9% MBU)` 降至 **`262 us (75.5% MBU)`**！）。

### `OP-A4` 稀疏索引器与候选链（Sparse Indexer & Candidate Chain）
- **干什么**：在长上下文（如 `seq_kv = 16384`）中快速筛选出最相关的 Top-512 历史 Token 给 `OP-A3`。
- **数学公式**：
  - **Indexer**：对每个查询 `t` 与历史位置 `j`，在有效区间 `[start[t], end[t])` 内计算：
    $$\text{score}(t, j) = \sum_{h=0}^{31} \text{ReLU}\!\left(Q[t, h, :] \cdot K[j, :]\right) \cdot \left(W[t, h] \cdot \text{softmax\_scale} \cdot \text{head\_scale}\right)$$
    区间外置为 $-\infty$，选出得分最高的 `top_k = 512` 个索引（**并列时取较小索引**，不足时补 `-1`，输出按要求排序）。
  - **Candidate Chain**：每 8 个相邻位置取块最大值（强制最后一个有效块为 $+\infty$ 确保不被丢弃），选 Top-2048 块，再紧缩筛选 Top-512 Token。
- **调优经验**：千万不要用标量循环算 `Q[sq, 32, 128] @ K[skv, 128]^T`！把它 reshape 成 `GEMM((sq*32), skv, 128)` 走矩阵乘单元，再做 ReLU+加权规约+并行 TopK，B200 上实测从 `757 us` 飙升至 **`58 us`（13× 加速）**！

### `OP-A5` 专家并行 8 卡通信（EP8 Dispatch & Combine）
- **干什么**：在 8 卡整机上，`ep_dispatch` 把每张卡的 Token 发送给其 Top-K 选中的目标专家所在卡，并按 `(local_expert 升序, src_token_global 升序, slot 升序)` 排布（每个专家按 `128` 行对齐）；专家算完后，`ep_combine` 把结果按 Top-K 权重加权汇总回原卡并加上可选 `bias`。
- **关键坑点**：
  - **确定性顺序**：`ep_combine` 必须按固定顺序（如按目标 Rank 升序 / slot 升序）累加，保证多次运行 SHA-256 逐字节一致；
  - **Gate 2 8 进程并发**：`hg-verify` 会实际拉起 **8 个独立操作系统进程**（绑定 8 张物理卡）并发执行 `ep_create → ep_selftest → ep_dispatch → ep_combine → ep_destroy`，请确保进程间握手（IPC/RDMA/HCCL/自定义 P2P）无死锁且退出时清理资源。

---

## 3.3 Phase 1 Group B：高频融合访存与控制算子（`OP-B1 ~ OP-B5`）

Group B 全部是**纯访存受限算子**，看似计算量小，但每层调用多次，若不融合或未向量化，会直接拖垮整机 Decode 吞吐！

### `OP-B1` 融合残差 + RMSNorm + 动态分块量化（`rmsnorm_quant`）
- **数学公式**（输入 `x[M, D]`、`w[D]`、可选 `residual[M, D]`、`eps`）：
  1. 若 `residual != NULL`：$x' = \text{round\_dtype}(x + \text{residual})$，并写出 `residual_out = x'`；
  2. FP32 规约求均方根倒数：$\text{rstd} = \left(\frac{1}{D}\sum_{j=0}^{D-1} x'_j{}^2 + \varepsilon\right)^{-1/2}$；
  3. 归一化：$y_{\text{norm}}[j] = x'_j \cdot \text{rstd} \cdot (w_j \cdot \text{out\_scale})$（若 `y_origin != NULL` 写出 BF16）；
  4. 若输出 `y->dtype == HG_FP8_E4M3`：按 1.3.1 节公式每 `group_size = 32` 通道求 `amax = max(max_abs(round_dtype(y_norm[g])), 1e-4)`，写出 FP8 `y` 与 UE8M0 `scale_data`。
- **高性能必杀技（实战血泪教训）**：
  - 用 **128-bit 宽向量加载**（每线程一次读 8 个 BF16）、**4 个相邻线程负责 1 个 32-通道量化组**（组内用 Warp Shuffle 2 条指令完成 `amax` 规约，零 Shared Memory 冲突！）、**64-bit 打包写 FP8**（8 字节一次写回），并把整个行常驻寄存器，只做 **1 次 Block 同步**！
  - 实测效果：B200 上标量核跑 `306 us (18% MBU)`，改成 128-bit 向量化 + 4 线程/组后飙升至 **`73.6 us (75.9% MBU)`**（`D=5120`）与 **`83.0 us (81.3% MBU)`**（`D=6144`）！

### `OP-B2` KV Norm + YaRN RoPE + 分页 KV 写入（`kv_norm_rope_write`）
- **干什么**：对 MLA 的压缩 KV（`[N, 1, 512]`）做 RMSNorm，对尾部 64 维 `[448..512)` 施加 **Interleaved 旋转位置编码**：
  $$y_{2j} = x_{2j} \cos\theta_j - x_{2j+1} \sin\theta_j, \qquad y_{2j+1} = x_{2j+1} \cos\theta_j + x_{2j} \sin\theta_j$$
  （其中 `cos = cos_sin_cache[pos, 0..32]`，`sin = cos_sin_cache[pos, 32..64]`），然后当 `cast_back != 0` 时做 Block-32 FP8+UE8M0 量化，并按 `slot_mapping[n]` 写入分页 KV Cache 的 **528 字节紧凑槽位** `[512B FP8 | 16B UE8M0]`。

### `OP-B3` MoE 路由门控（`moe_router_gate`）
- **干什么**：决定每个 Token 该发往哪 `Top-K` 个专家（`dsv41f`: `E=384, Top-6`；`glm53`/`hy4`: `E=256, Top-8`）。
- **精确公式（注意 bias 只参与排序、不参与权重归一化！）**：
  1. `logit[e] = W[e] · x[t]`（FP32 点积）；
  2. $\text{score}[e] = \sqrt{\text{softplus}(\text{logit}[e])} = \sqrt{\ln(1 + e^{\text{logit}[e]})}$；
  3. 按 `score[e] + bias[e]` 降序选出 Top-K 专家索引 `e_0 .. e_{K-1}`（**并列时取较小专家编号 `e`**）；
  4. 路由权重用**未加 bias 的原始 `score`** 归一化并乘以路由缩放系数（`dsv41f` 为 `1.5`）：
     $$w_j = \frac{\text{score}[e_j]}{\sum_{r=0}^{K-1} \text{score}[e_r]} \times \text{route\_scale}$$

### `OP-B4` mHC / iHC 多流残差混合与 Sinkhorn-20（`mhc_pre_mix` / `mhc_post_mix`）
- **精确公式（极易写错 1 行导致精度不达标！）**：
  1. 从 `input_mixes[t, 0..24]` 计算：
     - `pre[0..4] = sigmoid(in[0..4] * s0 + b[0..4]) + eps`
     - `post[0..4] = sigmoid(in[4..8] * s1 + b[4..8]) * 2.0`
     - `raw_comb[0..16] = in[8..24] * s2 + b[8..24]`（视为 `4×4` 矩阵）
  2. **Sinkhorn-20 双随机化**（`eps = 1e-6`）：
     - **第 0 轮**：先做逐行 Softmax（分母**不加** `eps`），Softmax 结果出来后**每个元素 `+ eps`**，再做逐列归一化 `val / (col_sum + eps)`；
     - **第 1~19 轮**：交替做逐行归一化 `val / (row_sum + eps)` 和逐列归一化 `val / (col_sum + eps)`。
  3. `pre_mix`：`out_mixed[t, h] = sum_{m=0..3} pre[t, m] * x_trunk[t, m, h]`；
  4. `post_mix`：`out_trunk[t, m, h] = post[t, m] * layer_out[t, h] + sum_{j=0..3} comb[t, j, m] * residual[t, j, h]`（注意 `comb` 的下标是 `[j, m]`！）。
- **调优**：`mhc_post_mix` 访存极其规则，用 128-bit 向量化在 B200 上可打到 **`92.1% ~ 94.3% MBU`（`6,424 GB/s`）**！

### `OP-B5` 设备侧采样与贪婪 Top-2（`sampling_top2` / `sampling_sample`）
- **`sampling_top2`**：在词表 `V`（`120K ~ 155K`）上扫描严格 `>` 找最大值的最小索引 `top1` 和次大值（排除 `top1`）的最小索引 `top2`（无则 `-1`），同时统计非有限值（NaN/Inf）个数 `nonfinite`。
- **`sampling_sample`**：温度缩放 → 可选文法位掩码 `bitmask`（bit 为 0 处 logits 置 $-\infty$）→ Top-K / Top-P / Min-P 过滤 → 用 `uniform_draws`（确定性测试）或设备 RNG 做多项式抽样。

---

## 3.4 Phase 2 扩展算子：LLM 多模态与投机解码（`OP-C1 ~ OP-C3`）

### `OP-C1` Engram Gate（外部记忆门控残差）
- **输入**：`hidden[T, hc, H]`、`kv[T, hc+1, H]`（前 `hc` 份是 `K`，最后 1 份是共享 `V`）、`weight_fused[hc, H]`（FP32，预乘好的 `wh * we`）、可选 `image_mask[T]`（`U8`）。
- **精确公式**：
  - 若 `image_mask != NULL && image_mask[t] != 0`：直接 `out[t, m, :] = hidden[t, m, :]`（图像 Token 透传）；
  - 否则对每个 `(t, m)`：
    $$\text{dot} = \left(\sum_{d=0}^{H-1} x_d \cdot w_d \cdot k_d\right) \cdot \text{rstd}_x \cdot \text{rstd}_k \cdot H^{-1/2}$$
    $$\text{signed} = \sqrt{\max(|\text{dot}|,\; \text{clamp})} \cdot \text{sign}(\text{dot}), \quad \text{out}_d = \text{bf16}\big(x_d + \sigma(\text{signed}) \cdot v_d\big)$$

### `OP-C2` 3 层草稿置信度头（`draft_confidence`）
- **精确公式**：对第 `i` 行计算点积 $\text{acc} = x_0[i] \cdot w[0..E) + (\text{has\_markov} ?\; x_1[i] \cdot w[E..E+R) : 0)$，然后限幅求 Sigmoid 输出 FP32：
  $$\text{out}[i] = \sigma\!\left(\text{clamp}\!\left(\frac{\text{acc}}{\text{temperature}},\; -60.0,\; +60.0\right)\right)$$

### `OP-C3` 视觉塔 2D RoPE 与变长非因果 Attention（`vision_rope_2d` / `vision_attn_varlen`）
- **重要对比（RoPE 两大流派千万别做反！）**：
  - **Interleaved（交错奇偶对）**：用于 `OP-A3` MLA 和 `OP-B2` KV Norm——配对 `(2j, 2j+1)`；
  - **NeoX Half-Split（前后半区配对）**：用于 **`OP-C3a` Vision 2D RoPE** 和 **`OP-C5` 视频 3D RoPE**——配对 `(d, d + half)`：
    $$y_d = x_d c_d - x_{d+\text{half}} s_d, \qquad y_{d+\text{half}} = x_{d+\text{half}} c_d + x_d s_d$$
- **`OP-C3a` 边界规则**：若 `pos = seqlen_offset + t` 超出 `cos_sin_cache` 行数，该位置必须写零。
- **`OP-C3b`**：对多张图片打包而成的变长序列（`cu_seqlens[B+1]`），做**非因果**（`is_causal = 0`）多头注意力（`16 头 × 64 维`）。

---

## 3.5 Phase 2 视频模型核心算子（`OP-C4 ~ OP-C9`，`mxh3/v1`）

### `OP-C4` 多模态 AdaLN-Zero（`adaln_modulate` + `adaln_gate_residual`）
- **干什么**：DiT 每一层都要根据“当前去噪时间步 + Token 所属模态（0=视频、1=文本、2=音频）”从一张极小的调制表 `mod_table[3M, 6H]`（`M <= 4`）里查出 `shift / scale / gate` 对全序列做仿射调制与残差门控。
- **精确公式**（注意 BF16 中间舍入！）：
  - `adaln_modulate`：若 `do_rmsnorm != 0`，先算 $x_n = \text{bf16}(x_{r,j} \cdot \text{rstd}_r \cdot w_j)$，否则 $x_n = x_{r,j}$；再计算：
    $$y_{r,j} = \text{bf16}\Big(x_n \cdot \big(1 + \text{scale}_{\text{idx}[r], j}\big) + \text{shift}_{\text{idx}[r], j}\Big)$$
  - `adaln_gate_residual`：
    $$\text{out}_{r,j} = \text{bf16}\Big(\text{residual}_{r,j} + \text{bf16}\big(\text{gate}_{\text{idx}[r], j} \cdot \text{other}_{r,j}\big)\Big)$$
- **调优**：`mod_table` 只有几百 KB，会 100% 命中 L1/L2 缓存；主输入/输出用 128-bit 向量化即可轻松跑出高带宽。

### `OP-C5` 融合 QK-RMSNorm + 部分 3D 轴向 RoPE（`qknorm_rope_3d`）
- **干什么**：单次启动同时完成 Q 和 K 的 Per-Head RMSNorm（跨完整 `head_dim`，`eps=1e-5`）与**部分维度 NeoX 3D RoPE**。
- **为什么叫“部分（Partial）”RoPE？**
  - `mxh3` DiT：`head_dim = 128`，但只有前 `rot_dim = 96` 维（3 个时空轴 T/H/W 各占 32 维）旋转，尾部 `[96..128)` 保持 RMSNorm 后的值原样透传！
  - `mxh3` ViT3D Video VAE：`head_dim = 64`，前 `rot_dim = 48` 维旋转，尾部 `[48..64)` 原样透传！
- **关键坑点**：必须支持任意 `stride[0]` / `stride[1]`（以直接就地操作打包的 `QKV [tokens, 21504]`），并且按 `p = positions[t]` 间接查表 `cos_sin_cache[p, 0..rot_dim)`。

### `OP-C6` 双向 / 因果打包变长注意力（`dit_attn_varlen`）
- **干什么**：统一支撑视频 DiT 双向长序列注意力（`D=128, H=7, S=37760, BF16 / per-tensor FP8-E4M3`）、ViT3D VAE 注意力（`D=64, B=4, S=1797, H=32`）以及 Qwen3-VL 文本编码器因果 GQA 注意力（`D=128, 8:1 GQA, is_causal=1`）。
- **FP8 Per-Tensor 语义**：当 `Q/K/V` 为 `HG_FP8_E4M3` 时，有效点积缩放为 `softmax_scale * descale_q * descale_k`，最终归一化输出乘以 `descale_v` 并以 `HG_BF16` 写出。
- **工程要点**：不要假设 `seq_len` 是 64 的倍数（例如 ViT3D VAE 的 `seq_len = 1797`！），必须正确处理跨 segment 边界与尾块掩码，且不能做 D2H 同步读取 `cu_seqlens`。

### `OP-C7` Ulysses SP8 序列并行三件套（`ulysses_pack_qkv` / `ulysses_a2a` / `ulysses_merge_heads`）
- **数据变换全过程（以 8 卡、每卡 `4720` 行、56 头为例）**：
  1. `ulysses_pack_qkv`：把本地 `[4720, 56, 128]` 的 Q/K/V 重排为目标卡优先的 `[8, 4720, 7, 3, 128]`；
  2. `ulysses_a2a`：8 卡等分 NVLink / 互联全对全交换（`send[8, chunk] → recv[8, chunk]`），交换后每张卡拿到完整序列 `[37760, 7, 3, 128]`（7 个本地头）；
  3. 算完 `OP-C6` 注意力得到 `[37760, 7, 128]`，再做一次反向 `ulysses_a2a` 变成 `[8, 4720, 7, 128]`；
  4. `ulysses_merge_heads`：把 `[8, 4720, 7, 128]` 合并还原回连续的 `[4720, 56, 128]` 送给 `out_proj`。
- **验收要点**：Gate 2 会实际拉起 **8 个独立进程** 在 8 张卡上执行 `ulysses_a2a` 并逐 Peer 校验传输结果精确一致。

### `OP-C8` 稠密融合 SwiGLU + 可选 MXFP8 `SWIZZLE_32_4_4` 量化（`swiglu_quant`）
- **干什么**：对 `gate_up[rows, 2 * FFN]` 计算 $y = \text{bf16}(\text{silu}(\text{gate})) \cdot \text{up}$，可选直接输出 BF16 或输出 Block-32 FP8 + UE8M0 缩放因子。
- **难点解析：什么是 `SWIZZLE_32_4_4` 缩放因子排布？**
  当 `swizzle_32_4_4 = 1` 时，缩放因子不再按行主序 `[rows, kb]`（`kb = FFN / 32`）存放，而是按 `128 × 4` 大块（padding 到 `ceil(rows/128)*128` 行、`ceil(kb/4)*4` 列，空白填 `0`）重排为硬件张量核原生 `512B` 瓦片。第 `r` 行、第 `b` 块的精确字节偏移公式如下（`kb_tiles = ceil(kb / 4)`）：
  ```c
  int64_t tile_r    = r / 128;      int64_t in_r = r % 128;
  int64_t row_group = in_r % 32;    int64_t quad = in_r / 32;   // 0..3
  int64_t tile_c    = b / 4;        int64_t in_c = b % 4;       // 0..3
  int64_t offset    = ((tile_r * kb_tiles + tile_c) * 32 + row_group) * 16
                      + quad * 4 + in_c;
  ```
  > 记住这个公式，可以确保你算出的 `out_scale` 与 CPU 参考和 B200 标杆 **100% 逐字节一致**！

### `OP-C9` 视频 VAE 帧间隔离 GroupNorm + SiLU（`temporal_groupnorm_silu`）
- **输入**：`x[T, C, spatial]`（`F32` 或 `BF16`，`C` 能被 `num_groups = 32` 整除）、可选 `weight[C]`、`bias[C]`（FP32）。
- **精确公式**：对**每一帧 `t` 的每一个通道组 `g`**（包含 `cpg = C / G` 个通道、共 `N = cpg * spatial` 个元素）独立计算均值 $\mu_{t,g}$ 与方差 $\sigma^2_{t,g}$（建议用 FP64 累加避免长空间分辨率下的大数吃小数！）：
  $$y = \frac{x - \mu_{t,g}}{\sqrt{\sigma^2_{t,g} + \varepsilon}} \cdot w_c + b_c, \quad \text{若 } \text{do\_silu}=1:\; y \leftarrow \frac{y}{1 + e^{-y}}$$
- **调优**：每个线程块处理 1 个 `(t, g)` 组，对 `F32` 使用 `float4` 128-bit 向量化加载与写出（B200 上实测从 `186 us` 直接加速 `3.16×` 到 **`59.0 us / 2,415 GB/s`**！）。

---

> 下一章：[第 4 章：C99 ABI 接入、三道门验收标准与常见故障排查手册](04-abi-verification-and-debugging.md)
