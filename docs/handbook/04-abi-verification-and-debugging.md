# 第 4 章：C99 ABI 接入、三道门验收与排错手册

> [English](en/04-abi-verification-and-debugging.md) | **中文版** | [手册总目录](README.md)
>
> 本章手把手带你跑通从“空白动态库”到“拿到官方认证成绩单”的全流程，并汇总了 **14 类真实开发与验收踩坑的排查方案**，帮你把调试时间从数天缩短到数分钟。

---

## 4.1 ABI 契约与工程接入规范

### 4.1.1 极简零侵入接入（Zero-NDA）

合作伙伴**无需修改 HardwareGround 的任何 Rust 代码**，甚至可以把自己的芯片驱动与内核源码完全留在内部私有仓库中。你只需：
1. 引入单个头文件 [`spec/dsv41f/v1/hg_abi.h`](../../spec/dsv41f/v1/hg_abi.h)；
2. 编译出一个共享库 `libhg_<your_vendor>.so`，导出**唯一必需符号**：
   ```c
   const hg_vtable_t* hg_get_vtable(uint32_t abi_version);
   ```
3. `hg-verify` 在运行时通过 `dlopen` 加载该 `.so` 并执行全部测试。

### 4.1.2 向后兼容与渐进式实现机制

- `hg_vtable_t` 带有 `abi_version`（当前 `0x00010000`）和 `struct_size = sizeof(hg_vtable_t)`。
- `hg-verify` 在加载时会按 `struct_size` 将你的表安全拷贝到零初始化的完整 `HgVtable` 中：
  - **老版本 `.so` 永不崩**：即使你在旧版头文件上只编译了 Phase 1 槽位，新版 `hg-verify` 依然能无痛加载，尾部未实现的 Phase 2 槽位自动补 `NULL`。
  - **渐进交付**：任何暂未实现的算子槽位填 `NULL` 即可，默认全量运行时自动标为 `SKIPPED`；只有当你显式用 `--ops op_c4` 指定测它时才会报错提醒。

### 4.1.3 错误码与负例检查（Negatives）

每个 ABI 函数均返回 `int32_t`（`hg_status_t`），失败时必须设置线程局部错误字符串（通过 `vtable->last_error()` 返回，供调用方打印清晰报错）：

| 返回码 | 含义 | 触发场景示例 |
| -- | -- | -- |
| `HG_OK` (`0`) | 成功 | 正常完成 |
| `HG_ERR_INVALID` (`1`) | 空指针或非法标量参数 | `args == NULL`、`out_bytes == NULL`、`temperature <= 0` |
| `HG_ERR_SHAPE` (`2`) | 维度或对齐不匹配 | GEMM `K` 不一致、MoE `K % 32 != 0`、`n_heads % world_size != 0` |
| `HG_ERR_UNSUPPORTED` (`3`) | 不支持的数据类型/配置 | 传入未支持的 `dtype` 或 `head_dim` |
| `HG_ERR_WORKSPACE` (`4`) | 临时显存不足 | `workspace_bytes < required_bytes` 或 `workspace == NULL` |
| `HG_ERR_BACKEND` (`5`) | 硬件/驱动内部运行错误 | 核函数启动失败、显存不足、多卡同步超时 |

---

## 4.2 `hg-verify` 常用命令速查表

先在任意 Linux 机器编译验证工具和 CPU 黄金参考后端（约 15 秒）：

```bash
cargo build --release
./backends/cpu-ref/build.sh
./backends/template-vendor/build.sh
```

| 使用场景 | 推荐命令 |
| -- | -- |
| **1. 用空白模板验证环境** | `./target/release/hg-verify --backend ./backends/template-vendor/build/libhg_template_vendor.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --gate 1 --ops rt01,rt02` |
| **2. 只测单个算子（日常开发最快闭环）** | `./target/release/hg-verify --backend ./libhg_vendor.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --spec ./spec/dsv41f/v1/shapes.toml --gate 1 --ops opb1` |
| **3. 只测系统合规门（内存泄漏/发射延迟/静态图）** | `./target/release/hg-verify --backend ./libhg_vendor.so --spec ./spec/dsv41f/v1/shapes.toml --gate 2 --ops opb1` |
| **4. 跑完整 `dsv41f/v1` 三道门并出报告（带防抖动与空闲检查）** | `./target/release/hg-verify --backend ./libhg_vendor.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --spec ./spec/dsv41f/v1/shapes.toml --gate all --retest-on-jitter --strict-idle --report-md ./reports/vendor-dsv41f-v1.md --report-json ./reports/vendor-dsv41f-v1.json` |
| **5. 跑 `dsv41f` 单层+4 步解码防漂移串联验证** | `./target/release/hg-verify --anti-drift --backend ./libhg_vendor.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --spec ./spec/dsv41f/v1/shapes.toml --report-md ./reports/vendor-anti-drift-v1.md` |
| **6. 切换验证 `glm53/v1` 或 `hy4/v1`** | 把 `--spec` 改为 `./spec/glm53/v1/shapes.toml` 或 `./spec/hy4/v1/shapes.toml` 即可 |
| **7. 切换验证视频模型 `mxh3/v1`（含 `OP-C4~C9`）** | `./target/release/hg-verify --backend ./libhg_vendor.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --spec ./spec/mxh3/v1/shapes.toml --gate all --retest-on-jitter --report-md ./reports/vendor-mxh3-v1.md` |
| **8. Coding Agent / CI 单算子快速 JSON 打分** | `./target/release/hg-verify --backend ./libhg_vendor.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --spec ./spec/dsv41f/v1/shapes.toml --gate all --ops opb1 --retest-on-jitter --json-stdout` |
| **9. 检查 `.so` 依赖是否违规链接 Python/PyTorch** | `./scripts/check-no-python.sh ./libhg_vendor.so` |

**退出码约定**：`0` = 全部已执行的 Gate 1 & Gate 2 通过（`overall_pass == true`）；`1` = 验证完成但至少一项 Gate 1/2 失败（`overall_pass == false`）；`2` = 命令行参数、`dlopen`、运行时异常或 `--strict-idle` 检测到设备被占用而中止。

---

## 4.3 三道自动化验收门判定标准详解

### Gate 1：数值正确性、负例、确定性与防作弊门
1. **数值对拍（Target vs `cpu-ref`）**：
   - 余弦相似度：$\cos(u, v) = \dfrac{u \cdot v}{\|u\|_2 \|v\|_2}$
   - 相对 L2 误差：$\text{rel\_L2}(u, v) = \dfrac{\|u - v\|_2}{\|v\|_2}$
   - 过门阈值（零 NaN/Inf 为前提）：
     - **BF16 / F32**：$\cos \ge 0.9999$ 且 $\text{rel\_L2} \le 10^{-2}$
     - **FP8**：$\cos \ge 0.999$ 且 $\text{rel\_L2} \le 3 \times 10^{-2}$
     - **MXFP4**：$\cos \ge 0.995$ 且 $\text{rel\_L2} \le 8 \times 10^{-2}$
     - **离散索引类**（`OP-A4` Top-512、`OP-B3` Router Top-K、`OP-B5` Top-2 / 采样 token ID、`OP-C7` Ulysses 重排）：**100% 精确一致**。
2. **负例测试（Negatives）**：故意传入空指针、错误 `K`、不足的 `workspace_bytes`，要求返回非零错误码且进程不崩溃。
3. **确定性（Determinism）**：在 `backend_init(deterministic = 1)` 下连续跑多次，输出字节流的 **SHA-256 必须逐比特完全相同**。
4. **脏缓冲预填充与原地输入篡改（Anti-Caching）**：
   - 全部全量覆写型输出缓冲在调用前都会预填非零脏哨兵字节（`0xA5`），一旦算子漏写尾部或边界元素立刻暴露；
   - 核心算子（`OP-A1`、`OP-B1`）额外执行 `anti_caching_inplace_mutation` 校验：**复用完全相同的设备指针地址**原地覆写输入、交替用 `0xA5`/`0x5A` 填脏输出，验证输出随之变化且与参考真值对齐（防止指针缓存作弊）。

### Gate 2：系统合规门
1. **依赖纯净（`ldd`）**：严禁链接 `libpython`、`libtorch`、`libc10`（纯源码 B200 标杆额外禁止 `libcublas*`、`libnccl`、`libnvshmem`、`libcudnn`）。
2. **零热路径显存分配**：热身之后连续提交 100 次异步调用，`rt_mem_info` 前后差值严格等于 **`0 B`**。
3. **异步发射延迟**：100 次连续异步调用的 CPU 平均耗时严格 **`< 20 us`**。
4. **静态图捕获与 100× 重放**：把算子捕获进静态图后清零输出缓冲、连续重放 100 次，最终输出字节 SHA-256 必须与 Eager 模式**逐比特一致**。
5. **8 进程多卡并发**：`OP-A5`（EP8）与 `OP-C7`（Ulysses SP8）在 8 卡机器上实际派生 8 个独立 OS 进程并行跑完并精确校验结果。

### Gate 3：实测 Roofline、抖动防护与报告溯源（Provenance）
- **设备空闲预检**：分配测速缓冲前先调 `RT-01 rt_mem_info` 检查已用显存；若被外部任务占用则发出 `OCCUPIED WARNING`，开启 `--strict-idle` 时直接以退出码 `2` 中止。
- **双带宽锚点与发射下界**：自动实测只读归约 `beta_ro_peak`（`RT-04`）、读写流 `beta_rw_peak`（`RT-02` D2D 拷贝）、最小发射下界 `t0`（`us`）、`F_peak` BF16/FP8（`OP-A1`）与 `B_comm`（`RT-05`）。
- **两段式抖动检测与不截断 Roofline**：对 `shapes.toml` 中全部生产矩阵做 `20 次热身 + 100 次静态图重放计时`（拆成前后两段统计 `Jitter (%)`，开启 `--retest-on-jitter` 超限自动重测最多 2 次，仍超限标 `NOISY`），输出 `Median (us)`、`Floor (us)`、`Eff (%)`、`Bound`（`launch_bound` / `memory_bound` / `compute_bound` / `l2_resident`）、不封顶的 `MBU (%)` / `MFU (%)` 与 `Host Gap (%)`。
- **交付物溯源指纹（`provenance`）**：所有 JSON 与 Markdown 报告均自动内嵌被测 `.so` 与 `shapes.toml` 的 `SHA-256`、文件大小、`ldd` 动态库列表、主机名、内核版本与 UTC 时间戳，方便闭源交付审计防替换。

### 端到端防漂移冒烟（`--anti-drift`）
- 串联 `OP-B4 + B1 + A1(FP8) + B2 + A4 + A3 + A1 + B4`（完整 Attention 子层）与 `OP-B4 + B1 + B3 + A5 + A2 + A5 + B4`（完整 MoE 子层），并连续执行 **4 步自回归解码**；
- 要求隐状态余弦相似度高度贴合 `cpu-ref`，且每一步的 `top1` 和采样 `token_id` **与 CPU 参考 100% 一致**。这一关能瞬间揪出单算子阈值里藏不住的累计误差！

---

## 4.4 常见故障排查手册（14 类真实踩坑速查）

| 现象 / 报错 | 最常见根因 | 精准定位与修复方案 |
| -- | -- | -- |
| **1. `OP-B1`/`OP-C8` FP8 量化 `cos ≈ 0.85`, `rel_L2 ≈ 1.0`** | **UE8M0 指数符号搞反**（把 `1/scale` 存进了 `scale_data`），或忘记加 `max(amax, 1e-4)` 下限 | 用 `e4m3_to_f32(q) * 2^(sf_byte - 127)` 反算第一个元素对比原始输入，确认 `sf_byte` 存的是正缩放因子 `ceil(log2(amax/448)) + 127` |
| **2. `OP-B2` 或 `OP-C3`/`OP-C5` RoPE `cos` 只有 `0.5 ~ 0.8`** | **Interleaved 与 NeoX 旋转配对做反了！** | 牢记：`OP-A3` MLA & `OP-B2` KV Norm 是 **Interleaved `(2j, 2j+1)`**；`OP-C3a` Vision & `OP-C5` 视频 3D RoPE 是 **NeoX `(d, d+half)`** |
| **3. `OP-C5` 视频 3D RoPE 精度不对** | 把整个 `head_dim` 都旋转了，或 `positions` 索引漏用了 | DiT `D=128` 只旋转前 `96` 维、VAE `D=64` 只旋转前 `48` 维，**尾部 `[rot_dim..head_dim)` 必须保持 RMSNorm 后的值原样透传** |
| **4. `OP-B4` Sinkhorn-20 `rel_L2` 在 `1e-2` 边缘波动** | 第 0 轮 Softmax 分母加了 `eps` 或忘了在 Softmax 后加 `eps` | 严格按 3.3 节公式：第 0 轮 `exp(x - max) / sum(exp)`（无 `eps`）→ **结果每个元素 `+ eps`** → 列归一 `/(col_sum + eps)` → 19 轮行列归一 |
| **5. `OP-B3` Router 或 `OP-A4` Indexer 索引偶尔差 1 位** | 相同得分的 **Tie-Break（并列规则）** 不一致，或 `OP-B3` 把 `bias` 混进了权重归一化 | 并列必须选**更小的索引**；`OP-B3` 排序用 `score + bias`，归一化权重只用原始 `score` |
| **6. Gate 1 确定性 `deterministic_ok = false`** | 归约用了非确定顺序的原子加（`atomicAdd`），或输出缓冲的 padding 区域没清零（读到脏显存） | 改用固定顺序树形归约（Warp Shuffle + Shared Memory）；padding 区域（如 `SWIZZLE_32_4_4` 尾部、OOB RoPE 位置）显式填 `0` |
| **7. Gate 2 `mem_delta_bytes != 0`** | 算子内部调用了 `malloc`，或驱动/运行时在首次执行时懒分配了隐藏显存池 | 一律改用 `*_workspace` 由调用方托管；把静态元数据/内核缓存初始化放到 `backend_init` 或第一次 warmup |
| **8. Gate 2 `host_launch_us > 20 us`** | 每次调用都在 CPU 侧重新搜索分块策略、查哈希表构造长字符串或重复编码 TMA 描述符 | 增加轻量指针/形状键缓存（如 1-slot 描述符缓存），热路径只做纯结构体参数拷贝与 1 次异步 Launch（B200 实测全算子 `3.1–14.8 us`） |
| **9. Gate 2 Graph Capture 失败或报错 `StreamCaptureUnsupported`** | 核函数前后做了 **D2H 同步**（如把 `expert_offsets` 或 `cu_seqlens` 拷回 CPU）或在捕获期间 `malloc` | 彻底消除热路径 D2H；`cu_seqlens` / `expert_offsets` 直接在设备核内二分查找或线程判断越界提前返回 |
| **10. Gate 2 Graph Replay 哈希与 Eager 不一致** | 核函数读取了某块**未初始化的 workspace**，或就地修改了某个输入缓冲导致 100 次重放时输入被破坏 | 非就地算子禁止修改 `const` 输入；静态图重放 100 次要求算子是幂等的（同样输入每次跑出同样输出） |
| **11. Gate 3 访存型算子 MBU 只有 `20% ~ 35%`** | 逐个读取 16-bit BF16 / 8-bit FP8，内存事务未合并；或每行做了 2~3 次全局显存遍历 | 改为 **128-bit 向量化加载/写出**（8×BF16 / 4×FP32）+ 行数据驻留片上寄存器/SRAM + 尽量缩减到 **1 次 Block 同步**（可把 MBU 拉到 `75% ~ 94%`） |
| **12. `OP-A5` / `OP-C7` 8 进程并发卡死或超时** | 8 个进程使用了相同的物理卡号 `device 0`，或卡间 P2P 访问未开启，或退出时没删临时握手文件 | 确保每个 worker 绑定到对应 `cfg->device_id = rank`；检查驱动 P2P 使能与多进程 IPC 权限；以唯一 `session_tag` 隔离握手目录 |
| **13. Gate 1 出现 `0xA5`/`0x5A` 残留报错或 `anti_caching_inplace_mutation` 失败** | 核函数漏写了尾部/边界输出元素（过去全 0 缓冲掩盖了该 Bug），或后端按输入设备指针地址做了结果缓存 | 核对网格边界条件（确保每个有效输出元素都被写入）；禁止以原始输入指针地址作为键缓存计算结果 |
| **14. Gate 3 出现 `NOISY`、`OCCUPIED WARNING`，或 `L2_RESIDENT` / `launch_bound`** | 共享测试机抢卡或温控降频（`NOISY`/`OCCUPIED WARNING`）；小形状工作集驻留 L2（`L2_RESIDENT`，MBU > 100%）或撞到硬件固定发射下界 `t0`（`launch_bound`） | 切换到独占空闲卡并加 `--strict-idle --retest-on-jitter` 重跑；`L2_RESIDENT` 属正常缓存命中现象，`launch_bound` 形状应按 `Eff (%)` 而非裸 MBU 评估效率 |

---

## 4.5 如何正确解读并与 8×NVIDIA B200 标杆成绩单对比？

HardwareGround 在 [`reports/`](../../reports/) 中固化了 **4 份 100% 纯开源源码编译的 8×NVIDIA B200 真机成绩单**（零闭源 cuBLAS/cuDNN/NCCL）：

| 模型规格 | 实测报告 | Gate 1 / Gate 2 | 实测 `beta_peak` / `F_peak` (BF16 / FP8) |
| -- | -- | -- | -- |
| **`dsv41f/v1`** | [b200-dsv41f-v1.md](../../reports/b200-dsv41f-v1.md) & [Anti-Drift](../../reports/b200-anti-drift-v1.md) | 36/36 & 17/17 PASS（Anti-Drift 6/6） | `6779.6 GB/s` / `1637.8 / 3006.0 TFLOPS` |
| **`glm53/v1`** | [b200-glm53-v1.md](../../reports/b200-glm53-v1.md) | 19/19 & 13/13 PASS | `6740.5 GB/s` / `1637.8 / 3005.0 TFLOPS` |
| **`hy4/v1`** | [b200-hy4-v1.md](../../reports/b200-hy4-v1.md) | 21/21 & 15/15 PASS | `6814.5 GB/s` / `1639.4 / 3003.0 TFLOPS` |
| **`mxh3/v1`** | [b200-mxh3-v1.md](../../reports/b200-mxh3-v1.md) | 23/23 & 11/11 PASS（含 8 卡 Ulysses P2P） | `6821.9 GB/s` / `1635.7 / 2995.3 TFLOPS` |

### 跨芯片公平对比的正确方法（三步法）

1. **先看“自己相对自己硬件天花板的效率”（MBU / MFU）**：
   - 假如你的芯片 `beta_peak = 2,000 GB/s`，`OP-B1` 跑出 `1,600 GB/s`（**`80% MBU`**），而 B200 在 `OP-B1` 上是 `76% ~ 81% MBU`，说明你的 **软件算子已经打到了与 B200 同等级别的极致效率**！
   - 反之如果 MBU 只有 `25%`，说明还有 **3 倍纯软件优化空间**，不需要怪硬件。
2. **再看“小形状 Host 延迟与图重放能力”（Gate 2）**：
   - 在 Decode 阶段（`M = 1 ~ 32`），绝对耗时高度取决于 Host 发射延迟和静态图开销。把 `host_launch_us` 压到 `< 10 us` 并打通 Graph Replay，往往比微调核内指令收益更大。
3. **最后看“量化格式带来的端到端加速比”**：
   - 例如观察你的芯片在 `OP-A2` MoE Decode 上 `BF16 → FP8 → MXFP4` 是否带来接近理论值的 `1.8× → 2.6×` 加速（参考 B200：`562.6 us → 301.0 us → 212.9 us`）。如果量化后没变快，通常说明**反量化开销盖过了带宽收益**，需要融合反量化进寄存器或使用硬件原生低精度矩阵指令。

---

> 返回 [手册总目录](README.md) | 查看 [厂商 30 分钟快速接入指南](../VENDOR_ONBOARDING.md)
