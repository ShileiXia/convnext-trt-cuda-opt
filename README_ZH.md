# convnext-trt-cuda-opt

[![CI](https://github.com/ShileiXia/convnext-trt-cuda-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/ShileiXia/convnext-trt-cuda-opt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ShileiXia/convnext-trt-cuda-opt?color=0F766E)](https://github.com/ShileiXia/convnext-trt-cuda-opt/releases/latest)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-10.9-76B900?logo=nvidia&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

**[English](README.md) | [中文文档](README_ZH.md)**

面向 **NVIDIA GeForce RTX 5060 Laptop（Blackwell `sm_120`，`26 SM`，`32 MiB L2`，`384 GB/s GDDR7`）** 的标准 `torchvision` **ConvNeXt-Tiny** 硬件感知推理加速工程：涵盖现代 **TensorRT 10.9 C++17 接口**（`IOptimizationProfile`、`setTensorAddress`、`enqueueV3`、CUDA 12 `ThreadLocal` Graph）、**对称显式量化 INT8 Q/DQ**、**ConvNeXt 4-Stage 手写 CUDA `LayerNorm2d` 内核全家桶**（2D Padding 共享内存 + Warp-Shuffle Parallel Welford）、**零 OpenCV 单核融合双线性缩放/预处理**，以及 **Nsight Systems 2025.6.3** 剖析。

> **双生态姊妹仓联动**：[`convnext-rknn-nchw-opt`](https://github.com/ShileiXia/convnext-rknn-nchw-opt) 展示了纯 NCHW `4×(1×1) Conv2d` 图重构如何在瑞芯微 RK3588 NPU 上带来 **`7.13×` 提速**。本仓库则在 NVIDIA TensorRT 10 上量化验证了**完全相反的编译器融合结论**，并进一步延伸至自定义 CUDA 算子、动态 Batch 吞吐拐点与零拷贝双流调度。

---

## 核心工程亮点（`v2.0.0`）

- **跨硬件编译器反转实证（`v1.0.0`）**：纯 NCHW `4×(1×1) Conv2d` 重构在 RK3588 NPU 提速 **7.13×**（`382.94 → 53.74 ms`），在 RTX 5060 TensorRT 10.9 反而**慢 `1.76×–1.85×`**（`192×192`：`0.894 → 1.572 ms`；`224×224`：`0.938 → 1.734 ms`），构建耗时飙升 **`7.22×`**（`33.78 → 243.93 s`）。
- **ConvNeXt 4-Stage 手写 CUDA `LayerNorm2d` 全家桶（`v2.0.0`）**：在全部 4 个真实特征图形状（`96×56×56 → 768×7×7`）上公平实测 4 种手写 FP32/FP16 核（`naive_block_per_pixel_nchw`、`coalesced_thread_per_pixel_nchw`、**`+1` Padding 无 Bank 冲突 `tiled_smem_nchw` + Warp-Shuffle Parallel Welford**、以及 `vec4_nhwc_ref` 布局参照）。自适应调度器 `auto_nchw` 在 Stage 1 路由至 `tiled_smem_nchw`（**`9.43 µs`**），在 Stage 4（`HW=49`）切至 `naive_block_per_pixel_nchw`（**`9.75 µs`** vs. 核 B `199.44 µs`，**快 `20.6×`**）。
- **Dynamic Batch 扩展与 INT8 Q/DQ 峰值（`v2.0.0`）**：单个 `IOptimizationProfile`（`min=1, opt=8, max=32`）动态引擎实测 `B = 1, 2, 4, 8, 16, 32`。对称 **Explicit INT8 Q/DQ**（`37.38 MiB`，较 FP32 压缩 **`3.40×`**）在动态引擎下**全档位反超 FP16+Graph**，于 `B=16` 达到全场峰值 **`2,303.6 img/s`（较 FP16 `+8.1%`、较 FP32 `3.21×`、`cos = 0.9992`）**。
- **零拷贝单 CUDA Graph 与双流 `nsys` 实证（`v2.0.0`）**：将 `[H2D uint8 + 双线性缩放/预处理 + TRT enqueueV3 + D2H]` 全链路捕获进单张 `cudaStreamCaptureModeThreadLocal` CUDA Graph（`224×224`：`459.9 → 728.6 FPS`，双流双 Context 达 **`762.7 FPS`**，`+65.8%`）。在 `1080p→224` 场景下，`nsys` 诚实揭示 **`cross_stream_overlap = 0.0 µs`**：消费级单 Copy Engine + 26 SM 算力饱和使两张 Graph 在硬件队列中串行化（`562.6 → 548.8 FPS`）。

---

## 1. 跨硬件图重构反转实验（NPU vs. GPU）

![跨硬件图重构反转对比](docs/cross_hw_rewrite_compare.svg)

### 1.1 `trtexec 10.9.0.34` 双图 12 组对照实测（RTX 5060 Laptop，`sm_120`，Batch = 1）

| 分辨率 | 图结构版本 | 精度与模式 | GPU 中位延迟 (ms) | GPU p95 (ms) | 平均 Enqueue (ms) | 吞吐 (QPS) | 引擎体积 (MiB) | 融合层数 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `224×224` | 原版图 (`Transpose=46`) | FP32 (`--noTF32`) | 2.227 | 2.877 | 0.968 | 407.12 | 118.55 | 179 |
| `224×224` | 原版图 (`Transpose=46`) | FP16 | 1.568 | 2.497 | 0.866 | 525.99 | 62.17 | 168 |
| `224×224` | **原版图 (`Transpose=46`)** | **FP16 + CUDA Graph** | **0.938** | **0.942** | **0.017** | **935.20** | **62.17** | **173** |
| `224×224` | 纯 NCHW (`Transpose=0`) | FP32 (`--noTF32`) | 4.511 | 5.767 | 2.385 | 206.40 | 116.09 | 645 |
| `224×224` | 纯 NCHW (`Transpose=0`) | FP16 | 3.790 | 6.258 | 3.354 | 236.09 | 67.27 | 633 |
| `224×224` | 纯 NCHW (`Transpose=0`) | FP16 + CUDA Graph | 1.734 | 1.739 | 0.013 | 515.27 | 67.29 | 604 |
| `192×192` | 原版图 (`Transpose=46`) | FP32 (`--noTF32`) | 1.995 | 2.985 | 0.979 | 427.08 | 119.94 | 169 |
| `192×192` | 原版图 (`Transpose=46`) | FP16 | 1.548 | 2.549 | 0.775 | 542.57 | 62.19 | 164 |
| `192×192` | **原版图 (`Transpose=46`)** | **FP16 + CUDA Graph** | **0.894** | **0.898** | **0.016** | **973.23** | **62.27** | **167** |
| `192×192` | 纯 NCHW (`Transpose=0`) | FP32 (`--noTF32`) | 4.309 | 7.443 | 2.990 | 202.99 | 115.93 | 627 |
| `192×192` | 纯 NCHW (`Transpose=0`) | FP16 | 3.654 | 6.040 | 4.108 | 242.25 | 65.82 | 630 |
| `192×192` | 纯 NCHW (`Transpose=0`) | FP16 + CUDA Graph | 1.572 | 1.576 | 0.005 | 563.48 | 65.95 | 595 |

### 1.2 TensorRT 10.9 引擎 `LayerType` 详细分布（`224×224`，FP16 + CUDA Graph）

| LayerType | 原版图（`170` 层，构建 `33.78 s`） | 纯 NCHW 图（`633` 层，构建 `243.93 s`） | 根因诊断 |
| --- | ---: | ---: | --- |
| `kgen`（Myelin 融合） | **69** | 21 | 原生 `LayerNorm` 与 `Transpose` 可被 Myelin 自动融合 |
| `gemm` | **36** | 1 | 原版逐点线性映射直走高性能 GEMM |
| `CaskConvolution` | 22 | **147** | 强拆 `4×(1×1)` 静态卷积导致卷积核数量暴增 |
| `Reformat` | **21** | **163**（`7.76×`） | 融合链条断裂，触发大量中间布局重排拷贝 |
| `Constant` | 20 | 150 | 额外引入静态均值/广播常量权重 |
| `NoOp` | 0 | 79 | 残留冗余空节点 |
| `PointWiseV2` | 0 | 68 | 无法合并的逐元素缩放/相加核 |
| `CaskGemmConvolution` / `CaskPooling` / `fusion` | 0 / 1 / 1 | 3 / 1 / 0 | 分类头与池化等辅助层 |

> 总融合层数膨胀 **`3.72×`**（`170 → 633`），`Reformat` 暴涨 **`7.76×`**（`21 → 163`），构建耗时慢 **`7.22×`**（`33.78 → 243.93 s`）。

---

## 2. ConvNeXt 4-Stage 手写 CUDA `LayerNorm2d` 内核全家桶（`cuda/src/layernorm2d_kernels.cu`）

![ConvNeXt-Tiny 4-Stage CUDA LayerNorm2d 内核剖析](docs/layernorm_roofline_stages.svg)

全部 4 种核均采用 **FP32 Welford 在线高精度累加**（支持 `float` 与 `__half` 模板），并通过 `test_cuda_layernorm` 全绿校验（`FP32 MaxAbsErr < 1e-5`、`FP16 相对量化参考 < 2e-3`）：

- **Kernel A（`naive_block_per_pixel_nchw`）**：1 Block（`128` 线程）处理 1 个像素，沿 `C` 跨步 `HW` 访问，`__shfl_down_sync` + SMEM 并行 Welford 归约。
- **Kernel B（`coalesced_thread_per_pixel_nchw`）**：1 线程处理 1 像素，沿 `p` 100% 合并访存，寄存器内 Welford 累加。
- **Kernel C（`tiled_smem_nchw`）**：`32×8` 2D Block 覆盖连续空间像素，**`+1` Padding `smem[32][9]`** 消除转置 32-Way Bank Conflict，片上 Warp-Shuffle Parallel Welford 归约；`C ≤ 128`（Stage 1）启用单遍缓存 `smem[128][33]`（`20,608 B`）。
- **Kernel D（`vec4_nhwc_ref`）**：NHWC 布局 `float4` / `uint2`（`4×__half`）向量化读写参照，量化布局效率差异。

### 2.1 四阶段实测耗时（µs）与有效带宽（GB/s）\* — FP32

| Stage (`C×H×W`) | Batch | 核 A (µs) | 核 B (µs) | 核 C (µs) | `auto_nchw` (µs / 路由) | 核 D NHWC (µs) | 最高有效带宽\* (GB/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 (`96×56×56`) | `1` | 34.54 | 29.35 | **9.43** | 9.99 (`C`) | 25.77 | 255.5 (`C`) |
| S2 (`192×28×28`) | `1` | 17.08 | 53.73 | **10.80** | 11.16 (`C`) | 10.87 | 111.6 (`C`) |
| S3 (`384×14×14`) | `1` | 13.86 | 101.14 | 17.59 | 17.50 (`C`) | **7.52** | 80.5 (`D`) |
| S4 (`768×7×7`) | `1` | **9.66** | 199.44 | 31.38 | **9.75 (`A`)** | **7.14** | 43.0 (`D`) |
| S1 (`96×56×56`) | `8` | 229.28 | **38.19** | 44.26 | 44.51 (`C`) | 178.17 | 504.5\* (`B`) |
| S2 (`192×28×28`) | `8` | 100.20 | 54.61 | **22.25** | 22.08 (`C`) | 51.57 | 436.4\* (`C`) |
| S3 (`384×14×14`) | `8` | 54.92 | 105.27 | 19.05 | 19.04 (`C`) | **17.28** | 278.9 (`D`) |
| S4 (`768×7×7`) | `8` | 29.66 | 203.03 | 32.71 | 32.32 (`C`) | **9.53** | 253.3 (`D`) |

### 2.2 编译器寄存器 / 共享内存与理论占用率（`nvcc -Xptxas=-v`，`sm_120`）

> **剖析降级如实披露**：当前非提权 WSL2 环境未安装 Linux 版 `ncu`（Nsight Compute CLI），按零提权策略优雅回退为 `ptxas -v` + `cudaOccupancyMaxActiveBlocksPerMultiprocessor` + CUDA Event 有效带宽分析。

| 内核 | 线程/Block | FP32 Regs / SMEM | FP16 Regs / SMEM | 理论占用率（FP32 / FP16） |
| --- | ---: | --- | --- | --- |
| 核 A：`naive_block_per_pixel_nchw` | 128 | `48 regs` / `56 B` | `48 regs` / `56 B` | `83.3%` / `83.3%` |
| 核 B：`coalesced_thread_per_pixel_nchw` | 128 | `40 regs` / `0 B` | `40 regs` / `0 B` | `100.0%` / `100.0%` |
| 核 C：`tiled_smem_nchw` (`C ≤ 128` 缓存) | 256 | `40 regs` / `20,608 B` | `38 regs` / `20,608 B` | `66.7%` / `66.7%` |
| 核 C：`tiled_smem_nchw` (`C > 128`) | 256 | `44 regs` / `3,712 B` | `44 regs` / `3,712 B` | `83.3%` / `83.3%` |
| 核 D：`vec4_nhwc_ref` | 128 | `44 regs` / `56 B` | `38 regs` / `56 B` | `83.3%` / `100.0%` |

> \* **L2 Cache 说明**：工作集（`0.3–18.4 MiB`）可完全命中 RTX 5060 Laptop 的 **32 MiB L2 Cache**，高于 GDDR7 理论峰值 `384 GB/s` 的数值反映 **L2 + DRAM 综合有效吞吐**。

---

## 3. 单核融合 CUDA 预处理基准（`cuda/src/fused_preprocess.cu`）

支持 `uint8 HWC → 可选 RB 翻转 + HWC→NCHW + ImageNet 归一化 → FP32/FP16 NCHW`（并新增 `launch_fused_resize_preprocess_fp32` 融合 `1080p→224×224` 双线性缩放，相对 CPU `MaxAbsErr = 2.37×10⁻⁴`）：

| 分辨率 | 输出精度 | CPU 参考 (µs) | 3-Kernel CUDA (µs) | 融合 CUDA (µs) | 较 CPU 加速 | 较分步加速 | 有效带宽 (GB/s)\* | 相对 CPU 最大绝对误差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `224×224` | FP32 | 53.22 | 22.51 | **7.76** | **6.86×** | **2.90×** | 97.02 | `4.77×10⁻⁷` |
| `224×224` | FP16 | 752.46 | 22.13 | **7.20** | **104.51×** | **3.07×** | 62.72 | **`0.000`** |
| `1920×1080` | FP32 | 2,919.81 | 342.44 | **40.97** | **71.26×** | **8.36×** | 759.14\* | `4.77×10⁻⁷` |
| `1920×1080` | FP16 | 31,418.17 | 268.31 | **35.75** | **878.92×** | **7.51×** | 522.08\* | **`0.000`** |

---

## 4. Dynamic Batch 扩展曲线（`IOptimizationProfile`）与零拷贝端到端 Pipeline

![动态 Batch 扩展与双流零拷贝剖析图](docs/batch_scaling_int8_crossover.svg)

### 4.1 动态引擎批扩展（`min=1, opt=8, max=32`，`bench_batch_scaling`）

引擎体积：**FP32 = `126.90 MiB`**（构建 `20.05 s`）| **FP16 = `64.42 MiB`**（构建 `41.91 s`）| **INT8 Explicit Q/DQ = `37.38 MiB`**（构建 `36.51 s`，较 FP32 **压缩 `3.40×`**）：

| Batch | FP32 `--noTF32` (ms / img/s) | FP16 + Graph (ms / img/s) | INT8 Q/DQ + Graph (ms / img/s) | INT8 vs. FP16 | INT8 vs. FP32 | INT8 余弦相似度 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | 2.644 / 374.5 | 1.242 / 810.3 | **0.945 / 1,070.6** | **`+32.1%`** | `2.86×` | `0.9992325` |
| `2` | 3.574 / 549.8 | 1.515 / 1,332.3 | **1.263 / 1,601.2** | **`+20.2%`** | `2.91×` | `0.9992476` |
| `4` | 6.464 / 646.5 | 2.204 / 1,828.6 | **2.003 / 2,013.1** | **`+10.1%`** | `3.11×` | `0.9992019` |
| `8` | 11.354 / 729.4 | 3.527 / 2,148.2 | **3.417 / 2,263.6** | **`+5.4%`** | `3.10×` | `0.9992061` |
| `16` | 22.317 / 717.5 | 7.880 / 2,131.7 | **7.029 / 2,303.6** | **`+8.1%`** | **`3.21×`** | `0.9991990` |
| `32` | 44.840 / 713.4 | 16.135 / 2,009.4 | **14.861 / 2,190.3** | **`+9.0%`** | `3.07×` | `0.9992017` |

> **静态 vs. 动态选核洞见**：在 `v1.0.0` **静态 `B=1` 引擎**上，FP16+Graph（`0.788 ms`、`1,306.9 QPS`）因专属小内核略快于 INT8 Q/DQ（`0.847 ms`）；而在 `v2.0.0` **动态 `opt=8, max=32` 引擎**上，INT8 Q/DQ 全档位反超 FP16+Graph，并于 `B=16` 达到 **`2,303.6 img/s` 全场峰值**（较 FP16 最高 `2,148.2 img/s` 高 `+7.2%`）。  
> *校准与修复注记*：`quantize_qdq_int8.py` 使用 `QuantizeBias: False`（解决 TRT 10.9 拒绝 `INT32` 偏置 DQ 节点），默认采用 32 帧确定性合成样本（`zero_point == 0`），生产部署请通过 `--calib-dir` 替换真实校准集。

### 4.2 零拷贝端到端全链路（`uint8` H2D → 融合 Kernel → TRT `enqueueV3` → D2H）

| 模式 | `224×224` p50 (ms) / FPS | `1080p→224` p50 (ms) / FPS | 相对 FP32 H2D 载荷 | 相对 CPU 余弦 |
| --- | ---: | ---: | --- | ---: |
| `cpu_preproc_eager` | 1.951 / 459.9 | 2.558 / 381.8 | `588 KiB` (FP32) | `1.0000000` |
| `zero_copy_gpu_eager` | 1.783 / 529.6 | 2.096 / 446.2 | `147 KiB`（`224` 省 `4×`） | `0.9999994`–`1.0` |
| `zero_copy_single_graph` | 1.351 / 728.6 | **1.758 / 562.6** | `147 KiB` / `6,075 KiB` (`uint8`) | `0.9999994`–`1.0` |
| `dual_stream_dual_ctx_graph` | **1.311 / 762.7**（`+4.7%`） | 1.822 / 548.8（`-2.4%`） | 双 Context 共享权重 | `0.9999994`–`1.0` |

> *延迟口径注记*：流水线模式 `dual_stream_dual_ctx_graph` 的延迟列展示的是均摊帧间隔（`1 / FPS`），与单流同步逐帧 `p50` 区分。  
> **诚实 `nsys` 多流剖析结论（`1080p→224`，`--cuda-graph-trace=node`）**：双流 `total_union_busy_us == total_sum_stream_busy_us`（`32,999.85 µs`，**`cross_stream_overlap_us = 0.0 µs`**）。由于消费级 RTX 5060 Laptop 仅具备单 H2D Copy Engine 且 ConvNeXt 已吃满 26 个 SM，两张 CUDA Graph 在硬件队列中**实际串行化执行**。在 `224×224`（仅 `147 KiB` H2D）靠隐藏 Host 调度间隙获得 `+4.7%`；但在 `1080p`（`6.1 MiB` H2D）下双流竞争导致吞吐略降 `-2.4%`。

---

## 5. `v1.0.0` 静态 `B=1` 与 Nsight Systems 单帧逐核时间线

![Nsight Systems 逐核时间线对比](docs/nsys_cuda_graph_timeline.svg)

| 精度与执行模式（`224×224` 静态 `B=1`） | 引擎体积 (MiB) | GPU p50 (ms) | Host 发射 p50 (ms) | 吞吐 (QPS) | 余弦相似度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 严格基线 (`--noTF32`, eager) | 117.84 | 2.2191 | 0.7269 | 386.75 | `1.0000000` |
| FP16 (eager) | 62.69 | 1.3916 | 0.6680 | 675.03 | `0.9999972` |
| **FP16 + CUDA Graph** | 62.69 | **0.7879** | **0.0070** | **1,306.94**（`3.38×`） | `0.9999972` |
| INT8 Explicit Q/DQ + Graph | **37.21** | 0.8465 | 0.0077 | 1,197.84（`3.10×`） | `0.9992325` |

在静态 FP16 引擎（30 帧稳态，每帧 142 核）上，CUDA Graph 将 Launch API 调用 **`4,260 → 30`（降 `142×`）**、API CPU 耗时 **`20.36 → 0.41 ms`（降 `50.3×`）**、核间空闲气泡 **`696.89 → 47.37 µs`（`-93.2%`）**，GPU 利用率从 **`52.8%` 跃升至 `93.7%`（`+40.9 pp`）**。

---

## 6. 构建与复现指南

```bash
# 无 GPU 云端 CI 复现（与 GitHub Actions 一致）
bash scripts/run_cpu_ci_test.sh

# 本地 GPU 真机构建（CUDA 12.8+、TensorRT 10.8+，例如 sm_120）
cmake -S cpp -B cpp/build_gpu -DCMAKE_BUILD_TYPE=Release -DBUILD_CUDA_TRT=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build cpp/build_gpu -j"$(nproc)"
ctest --test-dir cpp/build_gpu --output-on-failure

# v2.0.0 全套真机基准
./cpp/build_gpu/bench_layernorm --warmup 30 --iters 80
./cpp/build_gpu/bench_batch_scaling --onnx exports/convnext_tiny_cls_dyn_224_orig.onnx \
  --int8-onnx exports/convnext_tiny_cls_dyn_224_qdq_int8.onnx --max-batch 32
./cpp/build_gpu/bench_e2e_pipeline --engine /tmp/dyn_fp16.engine --src-w 1920 --src-h 1080
```

## 开源协议

基于 [MIT License](LICENSE) 发布。仓库仅使用标准公开 `torchvision` 结构与合成校准/测试数据，不提交任何预训练权重、引擎或私有数据集。
