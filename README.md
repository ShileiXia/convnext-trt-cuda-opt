# convnext-trt-cuda-opt

[![CI](https://github.com/ShileiXia/convnext-trt-cuda-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/ShileiXia/convnext-trt-cuda-opt/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-10.9-76B900?logo=nvidia&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

**[English](README.md) | [中文文档](README_ZH.md)**

Hardware-aware deployment of standard `torchvision` **ConvNeXt-Tiny** on **NVIDIA GeForce RTX 5060 Laptop (Blackwell `sm_120`)** using modern **TensorRT 10.9 C++17 APIs** (`setTensorAddress` + `enqueueV3` + `CUDA Graph`), **Explicit Quantization INT8 Q/DQ**, a **zero-OpenCV fused CUDA preprocessing kernel**, and **Nsight Systems 2025.6.3** kernel-level timeline profiling.

> **Companion Repository (Dual-Ecosystem Study)**: [`convnext-rknn-nchw-opt`](https://github.com/ShileiXia/convnext-rknn-nchw-opt) demonstrates how an identical pure-NCHW `4×(1×1) Conv2d` rewrite delivers a **7.13× speedup** on Rockchip RK3588 NPU. This repository proves the **exact opposite outcome on NVIDIA TensorRT 10** and explains why optimization must always be compiler- and hardware-aware.

---

## Key Highlights

- **Cross-Hardware Compiler Reversal**: Quantitative proof that eliminating `Transpose` via `4×(1×1) Conv2d` speeds up RK3588 NPU by **7.13×** (`382.94 → 53.74 ms`), yet **slows down RTX 5060 TensorRT 10.9 by `1.76×–1.85×`** (`0.894 → 1.572 ms` at `192×192`, `0.938 → 1.734 ms` at `224×224`) and inflates build time by **`7.22×`** (`33.78 → 243.93 s`).
- **Single-Launch Fused CUDA Preprocessing**: Zero-OpenCV `uint8 HWC → RB swap + HWC→NCHW + ImageNet normalize → FP32/FP16 NCHW` kernel with `__restrict__`, coalesced plane writes, grid-stride loops, and pinned async streams (`2.90×–8.36×` faster than a 3-kernel CUDA baseline; **bit-exact `0.000` error** in FP16 vs. IEEE-754 CPU reference).
- **Modern TensorRT 10.9 C++17 Engine**: Pure RAII (`std::unique_ptr` custom deleters), explicit `setTensorAddress` + `enqueueV3`, engine serialization cache, strict FP32 (`--noTF32`) parity harness, FP16 (**`1,306.94 QPS`**, `p50 = 0.7879 ms`, `host enqueue = 0.0070 ms`), and symmetric Explicit INT8 Q/DQ (**`37.21 MiB`**, **`3.17×` smaller** than FP32).
- **Nsight Systems 2025.6.3 Real-Trace Verification**: Using `--cuda-graph-trace=node` across 30 steady-state frames (142 real GPU kernels/frame), CUDA Graph cuts launch API calls by **`142×`** (`4,260 → 30`), shrinks API CPU time by **`50.3×`** (`20.36 → 0.41 ms`), eliminates **`93.2%` of inter-kernel idle bubbles** (`696.89 → 47.37 µs`), and drives intra-frame GPU utilization from **`52.8%` to `93.7%` (`+40.9 pp`)**.

---

## 1. Cross-Hardware Graph Rewrite Reversal (NPU vs. GPU)

![Hardware-Aware Graph Rewrite Reversal](docs/cross_hw_rewrite_compare.svg)

### 1.1 `trtexec 10.9.0.34` Paired Benchmark (RTX 5060 Laptop, `sm_120`, Batch = 1)

| Resolution | Graph Variant | Precision / Mode | GPU Median (ms) | GPU p95 (ms) | Enqueue Mean (ms) | Throughput (QPS) | Engine (MiB) | Fused Layers |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `224×224` | Original (`Transpose=46`) | FP32 (`--noTF32`) | 2.227 | 2.877 | 0.968 | 407.12 | 118.55 | 179 |
| `224×224` | Original (`Transpose=46`) | FP16 | 1.568 | 2.497 | 0.866 | 525.99 | 62.17 | 168 |
| `224×224` | **Original (`Transpose=46`)** | **FP16 + CUDA Graph** | **0.938** | **0.942** | **0.017** | **935.20** | **62.17** | **173** |
| `224×224` | Pure-NCHW (`Transpose=0`) | FP32 (`--noTF32`) | 4.511 | 5.767 | 2.385 | 206.40 | 116.09 | 645 |
| `224×224` | Pure-NCHW (`Transpose=0`) | FP16 | 3.790 | 6.258 | 3.354 | 236.09 | 67.27 | 633 |
| `224×224` | Pure-NCHW (`Transpose=0`) | FP16 + CUDA Graph | 1.734 | 1.739 | 0.013 | 515.27 | 67.29 | 604 |
| `192×192` | Original (`Transpose=46`) | FP32 (`--noTF32`) | 1.995 | 2.985 | 0.979 | 427.08 | 119.94 | 169 |
| `192×192` | Original (`Transpose=46`) | FP16 | 1.548 | 2.549 | 0.775 | 542.57 | 62.19 | 164 |
| `192×192` | **Original (`Transpose=46`)** | **FP16 + CUDA Graph** | **0.894** | **0.898** | **0.016** | **973.23** | **62.27** | **167** |
| `192×192` | Pure-NCHW (`Transpose=0`) | FP32 (`--noTF32`) | 4.309 | 7.443 | 2.990 | 202.99 | 115.93 | 627 |
| `192×192` | Pure-NCHW (`Transpose=0`) | FP16 | 3.654 | 6.040 | 4.108 | 242.25 | 65.82 | 630 |
| `192×192` | Pure-NCHW (`Transpose=0`) | FP16 + CUDA Graph | 1.572 | 1.576 | 0.005 | 563.48 | 65.95 | 595 |

### 1.2 Detailed Engine `LayerType` Breakdown (`224×224`, FP16 + CUDA Graph)

Captured with `trtexec --profilingVerbosity=detailed --exportLayerInfo`:

| LayerType | Original Graph (`170` layers, `33.78 s` build) | Pure-NCHW Rewrite (`633` layers, `243.93 s` build) | Diagnostic Meaning |
| --- | ---: | ---: | --- |
| `kgen` (Myelin fused) | **69** | 21 | Native `LayerNorm` + `Transpose` fuse cleanly inside Myelin |
| `gemm` | **36** | 1 | Original pointwise projections map directly to high-throughput GEMM |
| `CaskConvolution` | 22 | **147** | Unrolled `4×(1×1)` static convolutions explode kernel count |
| `Reformat` | **21** | **163** (`+7.76×`) | Broken layout fusion forces heavy intermediate reformat copies |
| `Constant` | 20 | 150 | Extra static reduction/broadcast filter weights |
| `NoOp` | 0 | 79 | Residual graph artifacts left uneliminated |
| `PointWiseV2` | 0 | 68 | Unfused elementwise scaling/addition passes |
| `CaskGemmConvolution` / `CaskPooling` / `fusion` | 0 / 1 / 1 | 3 / 1 / 0 | Minor classification head and pooling layers |

> **Engineering Takeaway**: On Rockchip RKNN NPUs, native `LayerNorm` falls back to `exLayerNorm` with severe layout overhead, making pure-NCHW rewriting essential (`7.13×` speedup). On NVIDIA TensorRT 10, Myelin automatically fuses `Transpose + Mean/Var/Affine` into single kernels (e.g., `__myl_AddSqrtDivMulMulAddTran_*`), so manually decomposing `LayerNorm2d` into `4×(1×1)` convolutions destroys fusion and introduces `__myl_Move_*` copy kernels.

---

## 2. Fused CUDA Preprocessing Kernel (`cuda/src/fused_preprocess.cu`)

Single-launch kernel performing `uint8 HWC → optional RB channel swap + HWC→NCHW layout transpose + ImageNet mean/std normalization → FP32/FP16 NCHW` directly on device memory, benchmarked against both a pure C++17 CPU reference and a 3-kernel unfused CUDA baseline using `cudaMallocHost` pinned memory and a non-default `cudaStream_t`:

| Resolution | Output | CPU Ref (µs) | 3-Kernel CUDA (µs) | Fused CUDA (µs) | vs. CPU | vs. Unfused | Est. BW (GB/s)* | MaxAbsErr vs. CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `224×224` | FP32 | 53.22 | 22.51 | **7.76** | **6.86×** | **2.90×** | 97.02 | `4.77×10⁻⁷` |
| `224×224` | FP16 | 752.46 | 22.13 | **7.20** | **104.51×** | **3.07×** | 62.72 | **`0.000`** |
| `1920×1080` | FP32 | 2,919.81 | 342.44 | **40.97** | **71.26×** | **8.36×** | 759.14* | `4.77×10⁻⁷` |
| `1920×1080` | FP16 | 31,418.17 | 268.31 | **35.75** | **878.92×** | **7.51×** | 522.08* | **`0.000`** |

> \* **Hardware Measurement Note**: Each CUDA timing point averages 20 back-to-back launches over a single working set (`1080p` FP32 input+output ≈ `31.1 MiB`, fitting largely inside the RTX 5060 Laptop **32 MiB L2 cache**). Reported `GB/s` values therefore represent **composite L2+DRAM effective throughput**, not pure off-chip GDDR7 DRAM bandwidth.

---

## 3. Modern TensorRT 10.9 C++17 Engine (`bench_trt_e2e`)

All benchmarks run on `convnext_tiny_cls_b1_224_orig.onnx` (and its symmetric Explicit Q/DQ INT8 variant) using `warmup=50`, `iters=200` (FP32) / `300` (FP16 & INT8), with zero deprecated TRT 8 APIs:

| Precision & Execution Mode | Engine (MiB) | Build (s) | GPU p50 (ms) | GPU p95 (ms) | Host Enqueue p50 (ms) | Throughput (QPS) | Speedup vs. FP32 | Cosine Sim | MaxAbsErr |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 strict (`--noTF32`, eager) | 117.84 | 16.25 | 2.2191 | 2.6968 | 0.7269 | 386.75 | `1.00×` | `1.0000000` | `0` |
| FP16 (eager) | 62.69 | 38.99 | 1.3916 | 2.2155 | 0.6680 | 675.03 | `1.75×` | `0.9999972` | `5.32×10⁻³` |
| **FP16 + CUDA Graph** | 62.69 | *(reused)* | **0.7879** | **0.8231** | **0.0070** | **1,306.94** | **`3.38×`** | **`0.9999972`** | `5.32×10⁻³` |
| INT8 Explicit Q/DQ (eager) | **37.21** | 31.02 | 1.6365 | 3.1494 | 1.1994 | 584.97 | `1.51×` | `0.9992325` | `6.72×10⁻²` |
| **INT8 Explicit Q/DQ + Graph** | **37.21** | *(reused)* | **0.8465** | **0.8730** | **0.0077** | **1,197.84** | **`3.10×`** | `0.9992325` | `6.72×10⁻²` |

### Practical INT8 Q/DQ Engineering Notes

1. **TensorRT 10.9 Bias-Dequantize Pitfall (Fixed)**: Default `onnxruntime.quantization.quantize_static` inserts `DequantizeLinear(INT32 → FP32)` on convolution/GEMM biases, which TensorRT 10.9 rejects (`IDequantizeLayer::setPrecision: A DequantizeLayer can only run in DataType::kINT8...`). Setting `extra_options={"QuantizeBias": False}` removes those 3 `INT32` bias DQ nodes (`976 → 973` nodes, `Q=115`, `DQ=174`, `nonzero_zero_point_count=0`) while keeping all weights and activations strictly symmetric INT8 (`zero_point == 0`).
2. **Why `Batch=1` INT8 Q/DQ Trails FP16 Slightly (`0.8465 vs. 0.7879 ms`)**: Engine size shrinks by **`3.17×`** vs. FP32 (`40.6%` smaller than FP16), yet at `batch=1`, ConvNeXt-Tiny is dominated by memory-bandwidth and Q/DQ reformat overhead rather than Tensor Core INT8 compute. INT8 Q/DQ pays off primarily under VRAM-constrained deployments or higher batch sizes.
3. **Calibration Source Disclosure**: The reproducible script `python/quantize_qdq_int8.py` defaults to **32 deterministic synthetic ImageNet-normalized calibration frames** for CI and smoke verification (pass `--calib-dir <dir>` with real preprocessed `.npy` tensors for production accuracy evaluation).

---

## 4. Nsight Systems 2025.6.3 Kernel Timeline Profiling

![Nsight Systems Kernel Timeline](docs/nsys_cuda_graph_timeline.svg)

Measured on the exact same serialized FP16 engine (`warmup=20`, `iters=30`, NVTX-scoped `bench_eager` vs. `bench_graph` with `--cuda-graph-trace=node`):

| Metric | Eager (`enqueueV3`) | CUDA Graph (`cudaGraphLaunch`) | Improvement |
| --- | ---: | ---: | --- |
| Launch API calls (30 frames) | 4,260 (`cuLaunchKernelEx=3,900`, `cudaLaunchKernel=360`) | **30** (`cudaGraphLaunch=30`) | **`142×` fewer** |
| Total Launch API CPU time (30 frames) | 20.36 ms *(excl. `cudaMemcpy2DAsync` 2.60 ms)* | **0.41 ms** | **`50.3×` lower** |
| GPU kernels per frame | 142 | 142 | Identical graph |
| Median single-frame GPU span | 1,440.85 µs | **751.95 µs** | **`1.92×` shorter** |
| Median inter-kernel idle bubbles | 696.89 µs *(max `42.49 µs`, mean `4.94 µs`)* | **47.37 µs** *(max `1.05 µs`, mean `0.34 µs`)* | **`-93.2%` (`14.7×` smaller)** |
| Median intra-frame GPU utilization | 52.8% | **93.7%** | **`+40.9 pp`** |

---

## 5. Repository Layout

```text
convnext-trt-cuda-opt/
├── .github/workflows/ci.yml              # GPU-less CI: C++17 CPU tests + ONNX & INT8 QDQ checks
├── docs/
│   ├── cross_hw_rewrite_compare.svg      # RK3588 NPU vs. RTX 5060 TRT 10.9 reversal & LayerType chart
│   └── nsys_cuda_graph_timeline.svg      # Real Nsight Systems 142-kernel Gantt timeline comparison
├── python/
│   ├── export_convnext_onnx.py           # Paired torchvision ConvNeXt (original + pure-NCHW) exporter
│   └── quantize_qdq_int8.py              # Symmetric Explicit INT8 Q/DQ exporter (zero_point == 0)
├── cuda/
│   ├── include/fused_preprocess.cuh      # Fused & 3-kernel baseline CUDA preprocessing API
│   └── src/fused_preprocess.cu           # Coalesced grid-stride kernel implementation (FP32/FP16)
├── cpp/
│   ├── CMakeLists.txt                    # Dual-mode CMake (-DBUILD_CUDA_TRT=ON/OFF)
│   ├── include/
│   │   ├── cpu_preprocess_ref.hpp        # Zero-dep C++17 reference + IEEE-754 FP16 codec
│   │   └── trt_engine.hpp                # Modern TensorRT 10 RAII wrapper (enqueueV3 + CUDA Graph)
│   ├── src/
│   │   ├── trt_engine.cpp
│   │   ├── bench_preprocess.cpp          # CPU vs. 3-kernel CUDA vs. fused CUDA benchmark CLI
│   │   └── bench_trt_e2e.cpp             # Multi-precision TRT 10 benchmark CLI with NVTX markers
│   └── tests/
│       ├── test_preprocess_cpu.cpp       # Runs on GPU-less CI
│       └── test_cuda_preprocess.cpp      # Verifies GPU kernels vs. CPU reference (< 1e-3)
└── scripts/
    └── run_cpu_ci_test.sh                # One-command CPU-only CMake build & CTest script
```

---

## 6. Build & Reproduce

### 6.1 Cloud / GPU-less CPU Verification (Same as GitHub Actions CI)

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

### 6.2 Local NVIDIA GPU Build (CUDA 12.8+ & TensorRT 10.8+, e.g., `sm_120`)

```bash
cmake -S cpp -B cpp/build_gpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_CUDA_TRT=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build cpp/build_gpu -j"$(nproc)"
ctest --test-dir cpp/build_gpu --output-on-failure

# Preprocessing benchmark (CPU vs. 3-kernel CUDA vs. single fused kernel)
./cpp/build_gpu/bench_preprocess --warmup 50 --iters 100

# TensorRT 10 end-to-end benchmark (FP32 / FP16 / INT8 QDQ, eager or CUDA Graph)
./cpp/build_gpu/bench_trt_e2e \
  --onnx exports/convnext_tiny_cls_b1_224_orig.onnx \
  --precision fp16 --mode eager \
  --save-engine /tmp/convnext_fp16.engine \
  --warmup 50 --iters 300

./cpp/build_gpu/bench_trt_e2e \
  --engine /tmp/convnext_fp16.engine \
  --precision fp16 --mode graph \
  --warmup 50 --iters 300

# Nsight Systems per-node kernel timeline profiling
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node \
  --sample=none --cpuctxsw=none --output=/tmp/fp16_graph \
  ./cpp/build_gpu/bench_trt_e2e --engine /tmp/convnext_fp16.engine \
  --precision fp16 --mode graph --warmup 20 --iters 30
```

> **Environment Note**: All GPU benchmarks were recorded on Linux (WSL2 Ubuntu 22.04) with `g++ 11.4.0`, `nvcc 12.8.93`, `TensorRT 10.9.0.34`, `Nsight Systems 2025.6.3`, and an NVIDIA GeForce RTX 5060 Laptop GPU (`8,151 MiB`, `sm_120`). On other GPU architectures, pass the matching `-DCMAKE_CUDA_ARCHITECTURES=<arch>` (e.g., `86` for Ampere, `89` for Ada, `120` for Blackwell).

---

## License

Released under the [MIT License](LICENSE). Only standard public `torchvision` architectures (and synthetic test inputs) are used; no pretrained weights, serialized engines, or private datasets are committed to this repository.
