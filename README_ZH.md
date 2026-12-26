# convnext-trt-cuda-opt

[![CI](https://github.com/ShileiXia/convnext-trt-cuda-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/ShileiXia/convnext-trt-cuda-opt/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-10.9-76B900?logo=nvidia&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

**[English](README.md) | [中文文档](README_ZH.md)**

面向 **NVIDIA GeForce RTX 5060 Laptop（Blackwell `sm_120`）** 的标准 `torchvision` **ConvNeXt-Tiny** 硬件感知推理加速工程：完整采用现代 **TensorRT 10.9 C++17 接口**（`setTensorAddress` + `enqueueV3` + `CUDA Graph`）、**显式对称量化 INT8 Q/DQ**、**零 OpenCV 依赖的手写单核融合 CUDA 预处理 Kernel**，以及基于 **Nsight Systems 2025.6.3** 的逐核时间线剖析。

> **双生态姊妹仓联动**：[`convnext-rknn-nchw-opt`](https://github.com/ShileiXia/convnext-rknn-nchw-opt) 展示了纯 NCHW `4×(1×1) Conv2d` 图重构如何在瑞芯微 RK3588 NPU 上带来 **`7.13×` 提速**。本仓库则在 NVIDIA TensorRT 10 上量化验证了**完全相反的微架构结论**，说明端侧优化必须建立在编译器与硬件特性之上，绝不能跨平台机械套用模板。

---

## 核心工程亮点

- **跨硬件编译器反转实证**：将消除 `Transpose` 的纯 NCHW `4×(1×1) Conv2d` 重构直接迁移至 RTX 5060 TensorRT 10.9 后，引擎推理反而**变慢 `1.76×–1.85×`**（`192×192`：`0.894 → 1.572 ms`；`224×224`：`0.938 → 1.734 ms`），构建耗时飙升 **`7.22×`**（`33.78 → 243.93 s`），总层数从 `170` 炸裂至 `633`。
- **单核融合 CUDA 预处理**：零 OpenCV 依赖，单次 Kernel Launch 完成 `uint8 HWC → 可选 RB 翻转 + HWC→NCHW + ImageNet 归一化 → FP32/FP16 NCHW`；采用 `__restrict__`、合并访存、Grid-Stride Loop、锁页内存与异步流，较 3-Kernel 分步 CUDA 基线提速 **`2.90×–8.36×`**，FP16 路径相对 IEEE-754 CPU 参考实现达到 **`0.000` 比特级零误差**。
- **现代 TensorRT 10.9 C++17 引擎**：纯 RAII 资源管理（`std::unique_ptr` 自定义 Deleter）、严格 `setTensorAddress` + `enqueueV3`、引擎序列化缓存、严格 FP32（`--noTF32`）精度基线、FP16 + CUDA Graph（**`1,306.94 QPS`**，`p50 = 0.7879 ms`，Host 发射仅 **`0.0070 ms`**），以及对称 Explicit INT8 Q/DQ（引擎体积 **`37.21 MiB`**，较 FP32 压缩 **`3.17×`**）。
- **Nsight Systems 2025.6.3 逐核时间线铁证**：开启 `--cuda-graph-trace=node` 对 30 帧稳态推理（每帧 142 个真实 GPU 核）剖析，CUDA Graph 将 Launch API 调用次数减少 **`142×`**（`4,260 → 30`），API CPU 耗时压降 **`50.3×`**（`20.36 → 0.41 ms`），消除 **`93.2%` 的核间空闲气泡**（`696.89 → 47.37 µs`），单帧 GPU 忙碌利用率从 **`52.8%` 跃升至 `93.7%`（`+40.9 pp`）**。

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

通过 `trtexec --profilingVerbosity=detailed --exportLayerInfo` 提取：

| LayerType | 原版图（`170` 层，构建 `33.78 s`） | 纯 NCHW 图（`633` 层，构建 `243.93 s`） | 根因诊断 |
| --- | ---: | ---: | --- |
| `kgen`（Myelin 融合） | **69** | 21 | 原生 `LayerNorm` 与 `Transpose` 可被 Myelin 自动融合 |
| `gemm` | **36** | 1 | 原版逐点线性映射直走高性能 GEMM |
| `CaskConvolution` | 22 | **147** | 强拆 `4×(1×1)` 静态卷积导致卷积核数量暴增 |
| `Reformat` | **21** | **163** (`+7.76×`) | 融合链条断裂，触发大量中间布局重排拷贝 |
| `Constant` | 20 | 150 | 额外引入静态均值/广播常量权重 |
| `NoOp` | 0 | 79 | 残留冗余空节点 |
| `PointWiseV2` | 0 | 68 | 无法合并的逐元素缩放/相加核 |
| `CaskGemmConvolution` / `CaskPooling` / `fusion` | 0 / 1 / 1 | 3 / 1 / 0 | 分类头与池化等辅助层 |

> **工程洞见**：瑞芯微 RKNN NPU 对原生 `LayerNorm` 会回退为 `exLayerNorm` 并产生高昂空间展平代价，因此纯 NCHW 重构带来 **`7.13×` 提速**；而在 NVIDIA TensorRT 10 上，Myelin 编译器会自动把原生 `Transpose + Mean/Var/Affine` 融合成单核（如 `__myl_AddSqrtDivMulMulAddTran_*`），手工拆分成 `4×(1×1)` 卷积反而破坏融合并引发大量 `__myl_Move_*` 搬运核。

---

## 2. 单核融合 CUDA 预处理基准（`cuda/src/fused_preprocess.cu`）

使用 `cudaMallocHost` 锁页内存与非默认 `cudaStream_t`，对比纯 C++17 CPU 参考实现、3-Kernel 分步 CUDA 基线与单核融合 CUDA Kernel：

| 分辨率 | 输出精度 | CPU 参考 (µs) | 3-Kernel CUDA (µs) | 融合 CUDA (µs) | 较 CPU 加速 | 较分步加速 | 有效带宽 (GB/s)* | 相对 CPU 最大绝对误差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `224×224` | FP32 | 53.22 | 22.51 | **7.76** | **6.86×** | **2.90×** | 97.02 | `4.77×10⁻⁷` |
| `224×224` | FP16 | 752.46 | 22.13 | **7.20** | **104.51×** | **3.07×** | 62.72 | **`0.000`** |
| `1920×1080` | FP32 | 2,919.81 | 342.44 | **40.97** | **71.26×** | **8.36×** | 759.14* | `4.77×10⁻⁷` |
| `1920×1080` | FP16 | 31,418.17 | 268.31 | **35.75** | **878.92×** | **7.51×** | 522.08* | **`0.000`** |

> \* **实测严谨注记**：为抑制微秒级计时抖动，每个 GPU 测点连续批发射 `20` 次相同工作集（`1080p` FP32 输入+输出约 `31.1 MiB`，大部分可命中 RTX 5060 Laptop 的 **32 MiB L2 Cache**）。因此表中的 `GB/s` 代表 **L2 Cache + DRAM 综合有效吞吐**，并非纯片外 GDDR7 DRAM 带宽峰值。

---

## 3. 现代 TensorRT 10.9 C++17 端到端基准（`bench_trt_e2e`）

基于 `convnext_tiny_cls_b1_224_orig.onnx` 及其对称 Explicit Q/DQ INT8 模型实测（`warmup=50`，FP32 `iters=200`，FP16/INT8 `iters=300`），全程零 TRT 8 弃用 API：

| 精度与执行模式 | 引擎体积 (MiB) | 构建耗时 (s) | GPU p50 (ms) | GPU p95 (ms) | Host 发射 p50 (ms) | 吞吐 (QPS) | 较 FP32 加速 | 余弦相似度 | 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 严格基线 (`--noTF32`, eager) | 117.84 | 16.25 | 2.2191 | 2.6968 | 0.7269 | 386.75 | `1.00×` | `1.0000000` | `0` |
| FP16 (eager) | 62.69 | 38.99 | 1.3916 | 2.2155 | 0.6680 | 675.03 | `1.75×` | `0.9999972` | `5.32×10⁻³` |
| **FP16 + CUDA Graph** | 62.69 | *(复用)* | **0.7879** | **0.8231** | **0.0070** | **1,306.94** | **`3.38×`** | **`0.9999972`** | `5.32×10⁻³` |
| INT8 Explicit Q/DQ (eager) | **37.21** | 31.02 | 1.6365 | 3.1494 | 1.1994 | 584.97 | `1.51×` | `0.9992325` | `6.72×10⁻²` |
| **INT8 Explicit Q/DQ + Graph** | **37.21** | *(复用)* | **0.8465** | **0.8730** | **0.0077** | **1,197.84** | **`3.10×`** | `0.9992325` | `6.72×10⁻²` |

### INT8 Q/DQ 实战踩坑与微架构解释

1. **TensorRT 10.9 拒绝 `INT32` 偏置 `DequantizeLinear`（已修复）**：`onnxruntime.quantization.quantize_static` 默认会为偏置生成 `DequantizeLinear(INT32 → FP32)`，导致 TRT 10.9 解析报错（`IDequantizeLayer::setPrecision: A DequantizeLayer can only run in DataType::kINT8...`）。通过显式传入 `extra_options={"QuantizeBias": False}` 移除了 3 个 `INT32` 偏置 DQ 节点（`976 → 973` 节点，`Q=115`、`DQ=174`、`nonzero_zero_point_count=0`），所有权重与激活严格保持对称 INT8（`zero_point == 0`）。
2. **为何 `Batch=1` 下 INT8 Q/DQ 略慢于 FP16（`0.8465 vs. 0.7879 ms`）**：INT8 引擎体积较 FP32 压缩了 **`3.17×`**（较 FP16 再省 `40.6%`），但在 `Batch=1` 场景下，ConvNeXt-Tiny 属于典型的访存带宽与 Q/DQ 重排主导型网络，小算子无法吃满 INT8 Tensor Core 算力红利；其优势主要体现在显存受限部署与更高 Batch 吞吐。
3. **校准数据说明**：`python/quantize_qdq_int8.py` 默认使用 **32 帧确定性合成 ImageNet 归一化样本** 以便 CI 与冒烟复现；生产精度评估请通过 `--calib-dir <dir>` 传入真实预处理 `.npy` 校准集。

---

## 4. Nsight Systems 2025.6.3 逐核时间线剖析

![Nsight Systems 逐核时间线对比](docs/nsys_cuda_graph_timeline.svg)

基于同一份序列化 FP16 引擎，在 `warmup=20`、`iters=30`、NVTX 区间标记（`bench_eager` vs. `bench_graph`）及 `--cuda-graph-trace=node` 下提取真实 `CUPTI` SQLite 数据：

| 剖析指标 | Eager 模式 (`enqueueV3`) | CUDA Graph (`cudaGraphLaunch`) | 改善幅度 |
| --- | ---: | ---: | --- |
| 30 帧 Launch API 调用次数 | 4,260（`cuLaunchKernelEx=3,900`, `cudaLaunchKernel=360`） | **30**（`cudaGraphLaunch=30`） | **降 `142×`** |
| 30 帧 Launch API CPU 总耗时 | 20.36 ms（不含 `cudaMemcpy2DAsync` 2.60 ms） | **0.41 ms** | **降 `50.3×`** |
| 单帧 GPU 内核数 | 142 | 142 | 完全一致 |
| 单帧 GPU 时间跨度（中位帧） | 1,440.85 µs | **751.95 µs** | **缩短 `1.92×`** |
| 单帧核间空闲气泡总计（中位帧） | 696.89 µs（最大 `42.49 µs`、均值 `4.94 µs`） | **47.37 µs**（最大 `1.05 µs`、均值 `0.34 µs`） | **消除 `93.2%`（降 `14.7×`）** |
| 单帧 GPU 忙碌利用率（中位帧） | 52.8% | **93.7%** | **`+40.9 pp`** |

---

## 5. 仓库目录结构

```text
convnext-trt-cuda-opt/
├── .github/workflows/ci.yml              # 无 GPU 云端 CI：C++17 CPU 单测 + ONNX / INT8 QDQ 校验
├── docs/
│   ├── cross_hw_rewrite_compare.svg      # 跨硬件反转与 TRT 10.9 LayerType 分布矢量图
│   └── nsys_cuda_graph_timeline.svg      # Nsight Systems 142 核真实甘特时间线对比图
├── python/
│   ├── export_convnext_onnx.py           # 标准 torchvision ConvNeXt 原图与纯 NCHW 双图导出
│   └── quantize_qdq_int8.py              # 对称 Explicit INT8 Q/DQ 导出与零点校验
├── cuda/
│   ├── include/fused_preprocess.cuh      # 融合预处理与 3-Kernel 分步对照接口
│   └── src/fused_preprocess.cu           # 合并访存 Grid-Stride Kernel 实现（FP32 / FP16）
├── cpp/
│   ├── CMakeLists.txt                    # 双模式 CMake（-DBUILD_CUDA_TRT=ON/OFF）
│   ├── include/
│   │   ├── cpu_preprocess_ref.hpp        # 零依赖纯 C++17 参考实现与 IEEE-754 FP16 编解码
│   │   └── trt_engine.hpp                # 现代 TensorRT 10 RAII 封装（enqueueV3 + CUDA Graph）
│   ├── src/
│   │   ├── trt_engine.cpp
│   │   ├── bench_preprocess.cpp          # CPU / 分步 CUDA / 融合 CUDA 三方压测 CLI
│   │   └── bench_trt_e2e.cpp             # 多精度 TRT 10 端到端压测 CLI（含 NVTX 标记）
│   └── tests/
│       ├── test_preprocess_cpu.cpp       # 云端 CI 必跑纯 CPU 单测
│       └── test_cuda_preprocess.cpp      # GPU 真机数值一致性单测（误差 < 1e-3）
└── scripts/
    └── run_cpu_ci_test.sh                # 一键 CPU-only 构建与 CTest 脚本
```

---

## 6. 构建与复现指南

### 6.1 无 GPU 云端/CPU 校验（与 GitHub Actions CI 完全一致）

```bash
bash scripts/run_cpu_ci_test.sh
```

```bash
python python/export_convnext_onnx.py --arch convnext_tiny --input-size 224 --opset 13 --output-dir exports
python python/quantize_qdq_int8.py \
  --input exports/convnext_tiny_cls_b1_224_orig.onnx \
  --output exports/convnext_tiny_cls_b1_224_qdq_int8.onnx \
  --num-samples 32 --seed 2026
```

### 6.2 本地 NVIDIA GPU 真机构建（CUDA 12.8+ & TensorRT 10.8+，如 `sm_120`）

```bash
cmake -S cpp -B cpp/build_gpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_CUDA_TRT=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build cpp/build_gpu -j"$(nproc)"
ctest --test-dir cpp/build_gpu --output-on-failure

# 三方预处理压测
./cpp/build_gpu/bench_preprocess --warmup 50 --iters 100

# TensorRT 10 端到端压测（FP32 / FP16 / INT8 QDQ，eager 或 CUDA Graph）
./cpp/build_gpu/bench_trt_e2e \
  --onnx exports/convnext_tiny_cls_b1_224_orig.onnx \
  --precision fp16 --mode eager \
  --save-engine /tmp/convnext_fp16.engine \
  --warmup 50 --iters 300

./cpp/build_gpu/bench_trt_e2e \
  --engine /tmp/convnext_fp16.engine \
  --precision fp16 --mode graph \
  --warmup 50 --iters 300

# Nsight Systems 逐核剖析
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node \
  --sample=none --cpuctxsw=none --output=/tmp/fp16_graph \
  ./cpp/build_gpu/bench_trt_e2e --engine /tmp/convnext_fp16.engine \
  --precision fp16 --mode graph --warmup 20 --iters 30
```

> **复现环境**：全部 GPU 数据均在 Linux（WSL2 Ubuntu 22.04）下采集自 `g++ 11.4.0`、`nvcc 12.8.93`、`TensorRT 10.9.0.34`、`Nsight Systems 2025.6.3` 与 NVIDIA GeForce RTX 5060 Laptop GPU（`8,151 MiB`，`sm_120`）。如在其他架构 GPU 上编译，请替换对应的 `-DCMAKE_CUDA_ARCHITECTURES=<arch>`（例如 Ampere `86`、Ada `89`、Blackwell `120`）。

---

## 开源协议

基于 [MIT License](LICENSE) 发布。仓库仅包含标准公开 `torchvision` 网络结构与合成测试数据，不提交任何预训练权重、序列化引擎或私有数据集。
