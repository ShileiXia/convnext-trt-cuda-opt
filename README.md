# convnext-trt-cuda-opt

[![CI](https://github.com/ShileiXia/convnext-trt-cuda-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/ShileiXia/convnext-trt-cuda-opt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ShileiXia/convnext-trt-cuda-opt?color=0F766E)](https://github.com/ShileiXia/convnext-trt-cuda-opt/releases/latest)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-10.9-76B900?logo=nvidia&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

**[English](README.md) | [中文文档](README_ZH.md)**

Hardware-aware deployment of standard `torchvision` **ConvNeXt-Tiny** on **NVIDIA GeForce RTX 5060 Laptop (Blackwell `sm_120`, 26 SMs, 32 MiB L2, 384 GB/s GDDR7)** using modern **TensorRT 10.9 C++17 APIs** (`IOptimizationProfile`, `setTensorAddress`, `enqueueV3`, CUDA 12 `ThreadLocal` Graphs), **Explicit Quantization INT8 Q/DQ**, **custom 4-stage CUDA `LayerNorm2d` kernels** (2D padded SMEM + Warp-Shuffle Parallel Welford), **zero-OpenCV fused resize/preprocess kernels**, and **Nsight Systems 2025.6.3** profiling.

> **Companion Repository (Dual-Ecosystem Study)**: [`convnext-rknn-nchw-opt`](https://github.com/ShileiXia/convnext-rknn-nchw-opt) demonstrates how an identical pure-NCHW `4×(1×1) Conv2d` rewrite delivers a **7.13× speedup** on Rockchip RK3588 NPU. This repository proves the **exact opposite outcome on NVIDIA TensorRT 10** and extends the study into custom CUDA kernels, dynamic batch scaling, and zero-copy multi-stream scheduling.

---

## Key Highlights (`v2.0.0`)

- **Cross-Hardware Compiler Reversal (`v1.0.0`)**: Pure-NCHW `4×(1×1) Conv2d` rewrite speeds up RK3588 NPU by **7.13×** (`382.94 → 53.74 ms`), yet **slows down RTX 5060 TensorRT 10.9 by `1.76×–1.85×`** (`0.894 → 1.572 ms` at `192×192`, `0.938 → 1.734 ms` at `224×224`) and inflates build time by **`7.22×`** (`33.78 → 243.93 s`).
- **4-Stage Custom CUDA `LayerNorm2d` Kernel Suite (`v2.0.0`)**: Compares 4 hand-written FP32/FP16 kernels (`naive_block_per_pixel_nchw`, `coalesced_thread_per_pixel_nchw`, bank-conflict-free **`tiled_smem_nchw` with `+1` padding + Warp-Shuffle Parallel Welford**, and `vec4_nhwc_ref`) across all 4 ConvNeXt-Tiny stages (`96×56×56 → 768×7×7`). Adaptive `auto_nchw` routes Stage 1 to `tiled_smem_nchw` (**`9.43 µs`**) and Stage 4 (`HW=49`) to `naive_block_per_pixel_nchw` (**`9.75 µs`** vs. `199.44 µs`, **`20.6×` faster**).
- **Dynamic Batch Scaling & INT8 Q/DQ Peak (`v2.0.0`)**: Single `IOptimizationProfile` (`min=1, opt=8, max=32`) engine benchmarks `B = 1, 2, 4, 8, 16, 32`. Symmetric **Explicit INT8 Q/DQ** (`37.38 MiB`, **`3.40×` smaller** than FP32) outperforms FP16+Graph across **every dynamic batch**, peaking at **`2,303.6 img/s` (`B=16`, `+8.1%` vs. FP16, `3.21×` vs. FP32, `cos = 0.9992`)**.
- **Zero-Copy Single CUDA Graph & Dual-Stream `nsys` Audit (`v2.0.0`)**: Fuses `H2D uint8 + bilinear resize/preprocess + TRT enqueueV3 + D2H` into one `cudaStreamCaptureModeThreadLocal` CUDA Graph (`224×224`: `459.9 → 728.6 FPS`, dual-stream **`762.7 FPS`**, `+65.8%`). On `1080p→224`, `nsys` transparently reveals **`cross_stream_overlap = 0.0 µs`** because a single consumer Copy Engine + saturated 26 SMs serialize both Graphs (`562.6 → 548.8 FPS`).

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

| LayerType | Original Graph (`170` layers, `33.78 s` build) | Pure-NCHW Rewrite (`633` layers, `243.93 s` build) | Diagnostic Meaning |
| --- | ---: | ---: | --- |
| `kgen` (Myelin fused) | **69** | 21 | Native `LayerNorm` + `Transpose` fuse cleanly inside Myelin |
| `gemm` | **36** | 1 | Original pointwise projections map directly to high-throughput GEMM |
| `CaskConvolution` | 22 | **147** | Unrolled `4×(1×1)` static convolutions explode kernel count |
| `Reformat` | **21** | **163** (`7.76×`) | Broken layout fusion forces heavy intermediate reformat copies |
| `Constant` | 20 | 150 | Extra static reduction/broadcast filter weights |
| `NoOp` | 0 | 79 | Residual graph artifacts left uneliminated |
| `PointWiseV2` | 0 | 68 | Unfused elementwise scaling/addition passes |
| `CaskGemmConvolution` / `CaskPooling` / `fusion` | 0 / 1 / 1 | 3 / 1 / 0 | Minor classification head and pooling layers |

> Total fused layers expand **`3.72×`** (`170 → 633`) and `Reformat` jumps **`7.76×`** (`21 → 163`), driving a **`7.22×`** build-time penalty (`33.78 → 243.93 s`).

---

## 2. Custom 4-Stage CUDA `LayerNorm2d` Kernel Suite (`cuda/src/layernorm2d_kernels.cu`)

![ConvNeXt-Tiny 4-Stage CUDA LayerNorm2d Kernel Suite](docs/layernorm_roofline_stages.svg)

All 4 kernels use **FP32 Welford online accumulation** (supporting both `float` and `__half` I/O), verified in `test_cuda_layernorm` (`FP32 MaxAbsErr < 1e-5`, `FP16 vs. quantized ref < 2e-3`):

- **Kernel A (`naive_block_per_pixel_nchw`)**: 1 block (`128` threads) per pixel, striding across `C` with step `HW`, `__shfl_down_sync` + SMEM parallel Welford.
- **Kernel B (`coalesced_thread_per_pixel_nchw`)**: 1 thread per pixel, 100% coalesced spatial reads, register-resident Welford.
- **Kernel C (`tiled_smem_nchw`)**: `32×8` 2D block over contiguous spatial tiles, **`+1` padded `smem[32][9]`** eliminating 32-way bank conflicts during transpose, Warp-Shuffle Parallel Welford; for `C ≤ 128` (Stage 1), caches inputs in single-pass `smem[128][33]` (`20,608 B`).
- **Kernel D (`vec4_nhwc_ref`)**: `float4` (FP32) / `uint2` (`4×__half`) vectorized NHWC baseline quantifying layout efficiency.

### 2.1 Measured Latency (µs) & Effective Bandwidth (GB/s)\* — FP32

| Stage (`C×H×W`) | Batch | A: Block/px (µs) | B: Thread/px (µs) | C: 2D SMEM+Shfl (µs) | `auto_nchw` (µs / choice) | D: NHWC `vec4` (µs) | Peak BW\* (GB/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 (`96×56×56`) | `1` | 34.54 | 29.35 | **9.43** | 9.99 (`C`) | 25.77 | 255.5 (`C`) |
| S2 (`192×28×28`) | `1` | 17.08 | 53.73 | **10.80** | 11.16 (`C`) | 10.87 | 111.6 (`C`) |
| S3 (`384×14×14`) | `1` | 13.86 | 101.14 | 17.59 | 17.50 (`C`) | **7.52** | 80.5 (`D`) |
| S4 (`768×7×7`) | `1` | **9.66** | 199.44 | 31.38 | **9.75 (`A`)** | **7.14** | 43.0 (`D`) |
| S1 (`96×56×56`) | `8` | 229.28 | **38.19** | 44.26 | 44.51 (`C`) | 178.17 | 504.5\* (`B`) |
| S2 (`192×28×28`) | `8` | 100.20 | 54.61 | **22.25** | 22.08 (`C`) | 51.57 | 436.4\* (`C`) |
| S3 (`384×14×14`) | `8` | 54.92 | 105.27 | 19.05 | 19.04 (`C`) | **17.28** | 278.9 (`D`) |
| S4 (`768×7×7`) | `8` | 29.66 | 203.03 | 32.71 | 32.32 (`C`) | **9.53** | 253.3 (`D`) |

### 2.2 Compiler Register / SMEM & Occupancy Profile (`nvcc -Xptxas=-v`, `sm_120`)

> **Profiler Fallback Disclosure**: `ncu` (Nsight Compute CLI) is not installed in this non-privileged WSL2 container; per our zero-elevation policy, we report `ptxas -v`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, and CUDA Event bandwidth.

| Kernel | Threads/Block | FP32 Regs / SMEM | FP16 Regs / SMEM | Theoretical Occupancy (FP32 / FP16) |
| --- | ---: | --- | --- | --- |
| A: `naive_block_per_pixel_nchw` | 128 | `48 regs` / `56 B` | `48 regs` / `56 B` | `83.3%` / `83.3%` |
| B: `coalesced_thread_per_pixel_nchw` | 128 | `40 regs` / `0 B` | `40 regs` / `0 B` | `100.0%` / `100.0%` |
| C: `tiled_smem_nchw` (`C ≤ 128` cached) | 256 | `40 regs` / `20,608 B` | `38 regs` / `20,608 B` | `66.7%` / `66.7%` |
| C: `tiled_smem_nchw` (`C > 128`) | 256 | `44 regs` / `3,712 B` | `44 regs` / `3,712 B` | `83.3%` / `83.3%` |
| D: `vec4_nhwc_ref` | 128 | `44 regs` / `56 B` | `38 regs` / `56 B` | `83.3%` / `100.0%` |

> \* **Cache Note**: Working sets (`0.3–18.4 MiB`) fit inside the RTX 5060 Laptop **32 MiB L2 cache**; `GB/s` values above `384 GB/s` theoretical GDDR7 DRAM peak reflect **composite L2 + DRAM throughput**.

---

## 3. Fused CUDA Preprocessing Kernel (`cuda/src/fused_preprocess.cu`)

Single-launch `uint8 HWC → optional RB swap + HWC→NCHW + ImageNet normalize → FP32/FP16 NCHW` (plus `launch_fused_resize_preprocess_fp32` supporting fused bilinear resize `1080p → 224×224`, verified `MaxAbsErr = 2.37×10⁻⁴` vs. CPU FMA-free reference):

| Resolution | Output | CPU Ref (µs) | 3-Kernel CUDA (µs) | Fused CUDA (µs) | vs. CPU | vs. Unfused | Est. BW (GB/s)\* | MaxAbsErr vs. CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `224×224` | FP32 | 53.22 | 22.51 | **7.76** | **6.86×** | **2.90×** | 97.02 | `4.77×10⁻⁷` |
| `224×224` | FP16 | 752.46 | 22.13 | **7.20** | **104.51×** | **3.07×** | 62.72 | **`0.000`** |
| `1920×1080` | FP32 | 2,919.81 | 342.44 | **40.97** | **71.26×** | **8.36×** | 759.14\* | `4.77×10⁻⁷` |
| `1920×1080` | FP16 | 31,418.17 | 268.31 | **35.75** | **878.92×** | **7.51×** | 522.08\* | **`0.000`** |

---

## 4. Dynamic Batch Scaling (`IOptimizationProfile`) & Zero-Copy E2E Pipeline

![Dynamic Batch Scaling & Zero-Copy E2E Pipeline](docs/batch_scaling_int8_crossover.svg)

### 4.1 Dynamic Engine (`min=1, opt=8, max=32`, `bench_batch_scaling`)

Engine sizes: **FP32 = `126.90 MiB`** (`20.05 s` build) | **FP16 = `64.42 MiB`** (`41.91 s` build) | **INT8 Explicit Q/DQ = `37.38 MiB`** (`36.51 s` build, **`3.40×` smaller** than FP32):

| Batch | FP32 `--noTF32` (ms / img/s) | FP16 + Graph (ms / img/s) | INT8 Q/DQ + Graph (ms / img/s) | INT8 vs. FP16 | INT8 vs. FP32 | INT8 Cosine Sim |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | 2.644 / 374.5 | 1.242 / 810.3 | **0.945 / 1,070.6** | **`+32.1%`** | `2.86×` | `0.9992325` |
| `2` | 3.574 / 549.8 | 1.515 / 1,332.3 | **1.263 / 1,601.2** | **`+20.2%`** | `2.91×` | `0.9992476` |
| `4` | 6.464 / 646.5 | 2.204 / 1,828.6 | **2.003 / 2,013.1** | **`+10.1%`** | `3.11×` | `0.9992019` |
| `8` | 11.354 / 729.4 | 3.527 / 2,148.2 | **3.417 / 2,263.6** | **`+5.4%`** | `3.10×` | `0.9992061` |
| `16` | 22.317 / 717.5 | 7.880 / 2,131.7 | **7.029 / 2,303.6** | **`+8.1%`** | **`3.21×`** | `0.9991990` |
| `32` | 44.840 / 713.4 | 16.135 / 2,009.4 | **14.861 / 2,190.3** | **`+9.0%`** | `3.07×` | `0.9992017` |

> **Static vs. Dynamic Nuance**: On a **static `B=1` engine (`v1.0.0`)**, FP16+Graph (`0.788 ms`, `1,306.9 QPS`) beats INT8 Q/DQ (`0.847 ms`, `1,197.8 QPS`) because TRT selects specialized small-batch FP16 kernels. On a **dynamic `opt=8, max=32` engine (`v2.0.0`)**, INT8 Q/DQ beats FP16+Graph across every batch and hits the overall peak throughput of **`2,303.6 img/s` at `B=16`** (`+7.2%` over FP16's best `2,148.2 img/s` at `B=8`).  
> *Note*: INT8 Q/DQ uses `QuantizeBias: False` (fixes TRT 10.9 rejection of `INT32` bias DQ nodes) and 32 synthetic calibration frames (`zero_point == 0`); pass `--calib-dir` with real `.npy` tensors for production accuracy validation.

### 4.2 Zero-Copy E2E Pipeline (`uint8` H2D → Fused Kernel → TRT `enqueueV3` → D2H)

| Mode | `224×224` p50 (ms) / FPS | `1080p→224` p50 (ms) / FPS | H2D Payload vs. FP32 | Cosine vs. CPU Ref |
| --- | ---: | ---: | --- | ---: |
| `cpu_preproc_eager` | 1.951 / 459.9 | 2.558 / 381.8 | `588 KiB` (FP32) | `1.0000000` |
| `zero_copy_gpu_eager` | 1.783 / 529.6 | 2.096 / 446.2 | `147 KiB` (`4×` less at `224`) | `0.9999994`–`1.0` |
| `zero_copy_single_graph` | 1.351 / 728.6 | **1.758 / 562.6** | `147 KiB` / `6,075 KiB` (`uint8`) | `0.9999994`–`1.0` |
| `dual_stream_dual_ctx_graph` | **1.311 / 762.7** (`+4.7%`) | 1.822 / 548.8 (`-2.4%`) | 2× Context sharing weights | `0.9999994`–`1.0` |

> *Latency Metric Note*: For pipelined `dual_stream_dual_ctx_graph`, the latency column reports the amortized frame interval (`1 / FPS`) rather than single-frame synchronous `p50`.  
> **Honest `nsys` Multi-Stream Diagnosis (`1080p→224`, `--cuda-graph-trace=node`)**: Dual-stream `total_union_busy_us == total_sum_stream_busy_us` (`32,999.85 µs`, **`cross_stream_overlap_us = 0.0 µs`**). Because the RTX 5060 Laptop exposes a single consumer H2D Copy Engine and ConvNeXt already saturates all 26 SMs, both captured Graphs serialize in the hardware queue. At `224×224` (small `147 KiB` H2D), hiding host dispatch adds `+4.7%`; at `1080p` (`6.1 MiB` H2D), extra contention reduces throughput by `-2.4%`.

---

## 5. `v1.0.0` Static `B=1` & Nsight Systems Single-Frame Timeline

![Nsight Systems Kernel Timeline](docs/nsys_cuda_graph_timeline.svg)

| Precision & Mode (`224×224` Static `B=1`) | Engine (MiB) | GPU p50 (ms) | Host Enqueue p50 (ms) | Throughput (QPS) | Cosine Sim |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 strict (`--noTF32`, eager) | 117.84 | 2.2191 | 0.7269 | 386.75 | `1.0000000` |
| FP16 (eager) | 62.69 | 1.3916 | 0.6680 | 675.03 | `0.9999972` |
| **FP16 + CUDA Graph** | 62.69 | **0.7879** | **0.0070** | **1,306.94** (`3.38×`) | `0.9999972` |
| INT8 Explicit Q/DQ + Graph | **37.21** | 0.8465 | 0.0077 | 1,197.84 (`3.10×`) | `0.9992325` |

On the static FP16 engine (30 steady-state frames, 142 kernels/frame), CUDA Graph reduces launch API calls **`4,260 → 30` (`142×`)**, API CPU time **`20.36 → 0.41 ms` (`50.3×`)**, idle bubbles **`696.89 → 47.37 µs` (`-93.2%`)**, and raises GPU utilization **`52.8% → 93.7%` (`+40.9 pp`)**.

---

## 6. Build & Reproduce

```bash
# GPU-less CPU CI verification (matches GitHub Actions)
bash scripts/run_cpu_ci_test.sh

# Local GPU build (CUDA 12.8+, TensorRT 10.8+, e.g., sm_120)
cmake -S cpp -B cpp/build_gpu -DCMAKE_BUILD_TYPE=Release -DBUILD_CUDA_TRT=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build cpp/build_gpu -j"$(nproc)"
ctest --test-dir cpp/build_gpu --output-on-failure

# v2.0.0 Benchmarks
./cpp/build_gpu/bench_layernorm --warmup 30 --iters 80
./cpp/build_gpu/bench_batch_scaling --onnx exports/convnext_tiny_cls_dyn_224_orig.onnx \
  --int8-onnx exports/convnext_tiny_cls_dyn_224_qdq_int8.onnx --max-batch 32
./cpp/build_gpu/bench_e2e_pipeline --engine /tmp/dyn_fp16.engine --src-w 1920 --src-h 1080
```

## License

Released under the [MIT License](LICENSE). Standard public `torchvision` architectures and synthetic calibration/test inputs only; zero pretrained weights, engines, or private datasets are committed.
