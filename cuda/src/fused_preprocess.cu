#include "fused_preprocess.cuh"

#include <algorithm>

namespace convnext_trt {
namespace {

template <typename OutT>
__device__ __forceinline__ OutT cast_output(float v);

template <>
__device__ __forceinline__ float cast_output<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __half cast_output<__half>(float v) {
    return __float2half_rn(v);
}

// Single-launch fused NHWC uint8 -> NCHW FP32/FP16 normalization kernel.
// Each thread processes one spatial pixel across all 3 channels using a
// grid-stride loop; writes to each channel plane are fully coalesced across
// adjacent threads in a warp.
template <typename OutT>
__global__ void fused_preprocess_nhwc_u8_to_nchw_kernel(
    const uint8_t* __restrict__ src_hwc,
    OutT* __restrict__ dst_nchw,
    int hw,
    float mean0,
    float mean1,
    float mean2,
    float inv_std0,
    float inv_std1,
    float inv_std2,
    bool swap_rb) {
    constexpr float kInv255 = 1.0f / 255.0f;
    const int stride = static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x);
    int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
              static_cast<int>(threadIdx.x);

    for (; idx < hw; idx += stride) {
        const int base = idx * 3;
        const uint8_t raw0 = src_hwc[base + 0];
        const uint8_t raw1 = src_hwc[base + 1];
        const uint8_t raw2 = src_hwc[base + 2];

        const float c0 = static_cast<float>(swap_rb ? raw2 : raw0) * kInv255;
        const float c1 = static_cast<float>(raw1) * kInv255;
        const float c2 = static_cast<float>(swap_rb ? raw0 : raw2) * kInv255;

        dst_nchw[idx] = cast_output<OutT>((c0 - mean0) * inv_std0);
        dst_nchw[hw + idx] = cast_output<OutT>((c1 - mean1) * inv_std1);
        dst_nchw[2 * hw + idx] = cast_output<OutT>((c2 - mean2) * inv_std2);
    }
}

// Baseline Stage 1: uint8 HWC -> float32 HWC (/255 + optional RB swap).
__global__ void baseline_u8_to_f32_swap_kernel(
    const uint8_t* __restrict__ src_hwc,
    float* __restrict__ dst_hwc,
    int hw,
    bool swap_rb) {
    constexpr float kInv255 = 1.0f / 255.0f;
    const int stride = static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x);
    int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
              static_cast<int>(threadIdx.x);

    for (; idx < hw; idx += stride) {
        const int base = idx * 3;
        const uint8_t r0 = src_hwc[base + 0];
        const uint8_t r1 = src_hwc[base + 1];
        const uint8_t r2 = src_hwc[base + 2];
        dst_hwc[base + 0] = static_cast<float>(swap_rb ? r2 : r0) * kInv255;
        dst_hwc[base + 1] = static_cast<float>(r1) * kInv255;
        dst_hwc[base + 2] = static_cast<float>(swap_rb ? r0 : r2) * kInv255;
    }
}

// Baseline Stage 2: float32 HWC -> float32 NCHW layout transpose.
__global__ void baseline_hwc_to_nchw_kernel(
    const float* __restrict__ src_hwc,
    float* __restrict__ dst_nchw,
    int hw) {
    const int stride = static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x);
    int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
              static_cast<int>(threadIdx.x);

    for (; idx < hw; idx += stride) {
        const int base = idx * 3;
        dst_nchw[idx] = src_hwc[base + 0];
        dst_nchw[hw + idx] = src_hwc[base + 1];
        dst_nchw[2 * hw + idx] = src_hwc[base + 2];
    }
}

// Baseline Stage 3: float32 NCHW normalize + cast to OutT.
template <typename OutT>
__global__ void baseline_normalize_cast_kernel(
    const float* __restrict__ src_nchw,
    OutT* __restrict__ dst_nchw,
    int hw,
    float mean0,
    float mean1,
    float mean2,
    float inv_std0,
    float inv_std1,
    float inv_std2) {
    const int stride = static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x);
    int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
              static_cast<int>(threadIdx.x);

    for (; idx < hw; idx += stride) {
        dst_nchw[idx] = cast_output<OutT>((src_nchw[idx] - mean0) * inv_std0);
        dst_nchw[hw + idx] = cast_output<OutT>((src_nchw[hw + idx] - mean1) * inv_std1);
        dst_nchw[2 * hw + idx] = cast_output<OutT>((src_nchw[2 * hw + idx] - mean2) * inv_std2);
    }
}

inline int compute_grid_size(int hw, int block_size) {
    const int safe_block = std::max(32, std::min(1024, block_size));
    const int blocks = (hw + safe_block - 1) / safe_block;
    return std::max(1, std::min(blocks, 65535));
}

template <typename OutT>
cudaError_t launch_fused_impl(
    const uint8_t* src_hwc_dev,
    OutT* dst_nchw_dev,
    const PreprocessConfig& cfg,
    cudaStream_t stream,
    int block_size) {
    if (src_hwc_dev == nullptr || dst_nchw_dev == nullptr || cfg.height <= 0 || cfg.width <= 0) {
        return cudaErrorInvalidValue;
    }
    const int hw = cfg.height * cfg.width;
    const int safe_block = std::max(32, std::min(1024, block_size));
    const int grid = compute_grid_size(hw, safe_block);

    fused_preprocess_nhwc_u8_to_nchw_kernel<OutT><<<grid, safe_block, 0, stream>>>(
        src_hwc_dev,
        dst_nchw_dev,
        hw,
        cfg.mean[0],
        cfg.mean[1],
        cfg.mean[2],
        cfg.inv_std[0],
        cfg.inv_std[1],
        cfg.inv_std[2],
        cfg.swap_rb);
    return cudaGetLastError();
}

template <typename OutT>
cudaError_t launch_unfused_impl(
    const uint8_t* src_hwc_dev,
    float* scratch_hwc_fp32_dev,
    float* scratch_nchw_fp32_dev,
    OutT* dst_nchw_dev,
    const PreprocessConfig& cfg,
    cudaStream_t stream,
    int block_size) {
    if (src_hwc_dev == nullptr || scratch_hwc_fp32_dev == nullptr ||
        scratch_nchw_fp32_dev == nullptr || dst_nchw_dev == nullptr ||
        cfg.height <= 0 || cfg.width <= 0) {
        return cudaErrorInvalidValue;
    }
    const int hw = cfg.height * cfg.width;
    const int safe_block = std::max(32, std::min(1024, block_size));
    const int grid = compute_grid_size(hw, safe_block);

    baseline_u8_to_f32_swap_kernel<<<grid, safe_block, 0, stream>>>(
        src_hwc_dev, scratch_hwc_fp32_dev, hw, cfg.swap_rb);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    baseline_hwc_to_nchw_kernel<<<grid, safe_block, 0, stream>>>(
        scratch_hwc_fp32_dev, scratch_nchw_fp32_dev, hw);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    baseline_normalize_cast_kernel<OutT><<<grid, safe_block, 0, stream>>>(
        scratch_nchw_fp32_dev,
        dst_nchw_dev,
        hw,
        cfg.mean[0],
        cfg.mean[1],
        cfg.mean[2],
        cfg.inv_std[0],
        cfg.inv_std[1],
        cfg.inv_std[2]);
    return cudaGetLastError();
}

}  // namespace

cudaError_t launch_fused_preprocess_fp32(
    const uint8_t* src_hwc_dev,
    float* dst_nchw_dev,
    const PreprocessConfig& cfg,
    cudaStream_t stream,
    int block_size) {
    return launch_fused_impl<float>(src_hwc_dev, dst_nchw_dev, cfg, stream, block_size);
}

cudaError_t launch_fused_preprocess_fp16(
    const uint8_t* src_hwc_dev,
    __half* dst_nchw_dev,
    const PreprocessConfig& cfg,
    cudaStream_t stream,
    int block_size) {
    return launch_fused_impl<__half>(src_hwc_dev, dst_nchw_dev, cfg, stream, block_size);
}

cudaError_t launch_unfused_preprocess_fp32(
    const uint8_t* src_hwc_dev,
    float* scratch_hwc_fp32_dev,
    float* scratch_nchw_fp32_dev,
    float* dst_nchw_dev,
    const PreprocessConfig& cfg,
    cudaStream_t stream,
    int block_size) {
    return launch_unfused_impl<float>(
        src_hwc_dev, scratch_hwc_fp32_dev, scratch_nchw_fp32_dev, dst_nchw_dev, cfg, stream, block_size);
}

cudaError_t launch_unfused_preprocess_fp16(
    const uint8_t* src_hwc_dev,
    float* scratch_hwc_fp32_dev,
    float* scratch_nchw_fp32_dev,
    __half* dst_nchw_dev,
    const PreprocessConfig& cfg,
    cudaStream_t stream,
    int block_size) {
    return launch_unfused_impl<__half>(
        src_hwc_dev, scratch_hwc_fp32_dev, scratch_nchw_fp32_dev, dst_nchw_dev, cfg, stream, block_size);
}

}  // namespace convnext_trt
