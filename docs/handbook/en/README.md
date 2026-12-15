# HardwareGround Partner Technical Handbook

> [中文版 (Chinese)](../README.md) | **English** | [30-Minute Vendor Quickstart](../../VENDOR_ONBOARDING.md)
>
> **Audience**: AI chip / NPU / GPU partner **kernel engineers, driver & runtime engineers, compiler engineers, and integration / QA engineers**.  
> **Prerequisites**: Working knowledge of C/C++ and basic hardware concepts (device memory, on-chip SRAM, vector/matrix execution). **No prior background in LLM algorithms or video diffusion math is required.**

---

## Why This Handbook Exists

Traditional hardware bring-up for frontier AI models often traps partner teams inside an opaque maze: thousands of Python framework files, undocumented PyTorch/Triton behaviors, hard-to-reproduce end-to-end accuracy drift, and apples-to-oranges performance comparisons.

**HardwareGround** distills the kernel and runtime requirements of four frontier models (**DeepSeek-V4.1-Flash**, **GLM-5.3**, **Hy4-FP8**, and **MiniMax-H3 Video DiT**) into:
1. **One pure C99 header** ([`spec/dsv41f/v1/hg_abi.h`](../../../spec/dsv41f/v1/hg_abi.h)) — zero Python, zero PyTorch, zero proprietary runtime dependencies;
2. **A readable CPU golden reference backend** ([`backends/cpu-ref/`](../../../backends/cpu-ref/)) — executable math you can read line by line;
3. **An automated 3-Gate Compliance Test Suite** (`hg-verify`) — validating **numerical parity, bitwise determinism, zero hot-path allocations, static graph replay, 8-process multi-device comms, and empirical Roofline efficiency**;
4. **A 100% open-source compiled 8×NVIDIA B200 reference benchmark** ([`backends/b200/`](../../../backends/b200/) and [`reports/`](../../../reports/)).

This handbook builds a complete, ground-up understanding of LLM and Video DiT operator engineering so your team can **understand how each model runs, implement every formula accurately, pass all three automated gates, and tune kernels close to your hardware Roofline**.

---

## Table of Contents

| Chapter | File | What You Will Learn | Est. Reading Time |
| -- | -- | -- | -- |
| **Chapter 1** | [01-foundations.md](01-foundations.md) | **LLM & Video Model Foundations**: Prefill vs. Decode, diffusion denoising, Empirical Roofline (`MBU`/`MFU`/Arithmetic Intensity), BF16/FP8/UE8M0/MXFP4 bit-level formats, Tensor Stride & weight repacking, async streams/static graphs/multi-GPU parallelism | 30 min |
| **Chapter 2** | [02-models-architecture.md](02-models-architecture.md) | **Target Model Architectures & Dataflows**: Full layer dataflow diagrams, tensor shapes, and operator matrix across `dsv41f/v1`, `glm53/v1`, `hy4/v1`, and `mxh3/v1` | 25 min |
| **Chapter 3** | [03-operators-reference.md](03-operators-reference.md) | **Complete Reference for All 24 Primitives & Operators**: `RT-01~05`, `OP-A1~A5`, `OP-B1~B5`, `OP-C1~C9` — intuition, exact equations, memory layouts, pitfalls, and high-MBU/MFU tuning techniques | 60 min (reference) |
| **Chapter 4** | [04-abi-verification-and-debugging.md](04-abi-verification-and-debugging.md) | **ABI Integration, 3-Gate Certification & Troubleshooting Playbook**: Zero-NDA bring-up, `hg-verify` CLI cheatsheet, Gate 1/2/3 rules, 12 real-world debugging recipes, and fair comparison against 8×B200 scorecards | 35 min |

---

## Recommended Reading Paths by Role

- **Chip Architects / Tech Leads**: [Chapter 1 (Roofline & Quantization)](01-foundations.md) → [Chapter 2 (4-Model Matrix)](02-models-architecture.md) → [Chapter 4 §4.5 (Reading B200 Scorecards)](04-abi-verification-and-debugging.md).
- **Driver & Runtime Engineers**: [Chapter 1 §1.5](01-foundations.md) → [Chapter 3 §3.1 (`RT-01~05`)](03-operators-reference.md) → [Chapter 3 `OP-A5` / `OP-C7` Comms](03-operators-reference.md) → [Chapter 4 Gate 2 Compliance](04-abi-verification-and-debugging.md).
- **Kernel & Compiler Engineers**: [Chapter 1 (Numerics, Layout, Roofline)](01-foundations.md) → [Chapter 3 (operator-by-operator)](03-operators-reference.md) → [Chapter 4 §4.4 Troubleshooting Playbook](04-abi-verification-and-debugging.md).
- **Integration & QA Engineers**: [30-Minute Vendor Quickstart](../../VENDOR_ONBOARDING.md) → [Chapter 4 (`hg-verify` & 3 Gates)](04-abi-verification-and-debugging.md).

---

## Recommended 5-Stage Incremental Delivery Plan

Partners do **not** need to implement all 24 operator groups before running `hg-verify`. Unimplemented vtable slots simply remain `NULL` (reported cleanly as `SKIPPED`):

1. **Stage 0 (1–3 days)**: Implement `query_caps` + `RT-01 ~ RT-05` to measure empirical `beta_peak` (HBM bandwidth) and `B_comm` (interconnect bandwidth) on your hardware.
2. **Stage 1 (1 week)**: Implement `OP-A1` (Dense GEMM + `weight_repack`) and `OP-B1` (RMSNorm + dynamic block quantization) to establish empirical `F_peak` (BF16/FP8 TFLOPS).
3. **Stage 2 (2 weeks)**: Complete single-device LLM operators (`OP-B2 ~ OP-B5`, `OP-A2 ~ OP-A4`) and pass Gate 1+2+3 for `dsv41f/v1`, `glm53/v1`, and `hy4/v1`.
4. **Stage 3 (1 week)**: Implement multi-device `OP-A5` (EP8) and pass 8-process concurrency + `--anti-drift` single-layer & 4-step decode verification.
5. **Stage 4 (by product line)**:
   - Multimodal / speculative decoding LLMs: add `OP-C1` (Engram), `OP-C2` (Draft Confidence), `OP-C3` (ViT 2D RoPE + Attention);
   - Video generation (`mxh3/v1`): add `OP-C4 ~ OP-C9` (AdaLN-Zero, 3D RoPE, bidirectional varlen Attention, Ulysses SP8, dense SwiGLU+MXFP8, Temporal-Isolated GroupNorm).
