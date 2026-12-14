# HardwareGround（硬件厂商可执行算子契约与自动化认证套件）

[English README](README.md)

`HardwareGround` 是 `InferGround` 生态面向**新硬件 / 国产 AI 芯片厂商**的**可执行算子契约与自动化认证套件（Executable Spec & CTS）**。首发规格 `spec/dsv41f/v1` 基于 `DeepSeek-V4.1-Flash`，将底层计算与通信原语收口为硬件中立的**纯 C99 ABI**（`spec/dsv41f/v1/hg_abi.h`），并提供：

1. **语义参考后端（`backends/cpu-ref`）**：无黑魔法的纯 C++ FP32/BF16 参考实现，完整覆盖 Phase 0（`RT-01~05`）与 Phase 1（`OP-A1~A5`、`OP-B1~B5`），任意 Linux CPU 环境秒级编译；
2. **B200 纯源码极限标杆（`backends/b200`）**：100% 从开源源码编译（`nvcc`/`g++`），**零 `libtorch`、零 `libpython`、零 `cuBLAS`/`cuBLASLt`**，通过极薄 `aten_shim/` 复用 `DeepGEMM`、`DeepJIT`、`FlashMLA`、`DeepSelect`、`TileLang` 模板与自有 CUDA 内核；
3. **三道自动化验收门（`harness/hg-verify`）**：通过 `dlopen` 加载任意厂商交付的 `libhg_<vendor>.so`（厂商无需修改任何 Rust 代码），自动验证：
   - **Gate 1（正确性门）**：与 `cpu-ref` 对拍数值精度、负例错误码校验、`deterministic=1` 下 3 次 SHA-256 逐字节一致；
   - **Gate 2（系统合规门）**：热路径零显存分配（`== 0 B`）、异步发射延迟（`< 20 us`）、静态图捕获与 100 次重放一致性、8 进程并发 EP8、以及 `ldd` 依赖白名单门禁；
   - **Gate 3（实测 Roofline 门）**：以真机实测 `beta_peak`（`RT-04`）、`F_peak`（`OP-A1`）、`B_comm`（`RT-05`）为分母，计算真实 `shapes.toml` 矩阵下的 MBU 与 MFU 并产出 `.md`/`.json` 成绩单；
4. **厂商 30 分钟接入模板（`backends/template-vendor`）**：空白 C ABI 桩工程与一键自测脚本。

## 30 分钟厂商接入步骤

1. 拷贝 `backends/template-vendor` 为 `backends/<your-chip>`；
2. 实现 `hg_get_vtable()` 中的 `query_caps` 与 `RT-01~05`（Phase 0），编译产出 `libhg_<vendor>.so`；
3. 运行 `./target/release/hg-verify --backend ./libhg_<vendor>.so --ref-backend ./backends/cpu-ref/build/libhg_cpu_ref.so --gate all --ops rt01,rt02,rt03,rt04,rt05` 获取目标硬件的实测 `beta_peak` 与硬件基线报告；
4. 逐步补齐 `OP-A1~A5` 与 `OP-B1~B5` 并通过 Gate 1 + Gate 2 + Gate 3。
