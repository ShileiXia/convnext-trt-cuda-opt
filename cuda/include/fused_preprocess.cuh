#ifndef CONVNEXT_TRT_FUSED_PREPROCESS_CUH_
#define CONVNEXT_TRT_FUSED_PREPROCESS_CUH_

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace convnext_trt {

struct PreprocessConfig {
    int height = 224;
    int width = 224;
    float mean[3] = {0.485f, 0.456f, 0.406f};
    float inv_std[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};
    bool swap_rb = false;
};

inline PreprocessConfig make_imagenet_config(int height, int width, bool swap_rb = false) {
    PreprocessConfig cfg;
    cfg.height = height;
    cfg.width = width;
    cfg.mean[0] = 0.485f;
    cfg.mean[1] = 0.456f;
    cfg.mean[2] = 0.406f;
    cfg.inv_std[0] = 1.0f / 0.229f;
    cfg.inv_std[1] = 1.0f / 0.224f;
    cfg.inv_std[2] = 1.0f / 0.225f;
    cfg.swap_rb = swap_rb;
    return cfg;
}

// Single fused kernel: uint8 HWC -> optional RB swap + HWC->NCHW + normalize -> FP32 NCHW.
cudaError_t launch_fused_preprocess_fp32(
    const uint8_t* src_hwc_dev,
    float* dst_nchw_dev,
    const PreprocessConfig& cfg,
    cudaStream_t stream,
    int block_size = 256);

// Single fused kernel: uint8 HWC -> optional RB swap + HWC->NCHW + normalize -> FP16 NCHW.
cudaError_t launch_fused_preprocess_fp16(
    const uint8_t* src_hwc_dev,
    __half* dst_nchw_dev,
    const PreprocessConfig& cfg,
    cudaStream_t stream,
    int block_size = 256);

// Single fused kernel: arbitrary uint8 HWC -> bilinear resize + optional RB swap +
// HWC->NCHW + ImageNet normalize -> FP32 NCHW directly into TensorRT input tensor.
cudaError_t launch_fused_resize_preprocess_fp32(
    const uint8_t* src_hwc_dev,
    int src_width,
    int src_height,
    float* dst_nchw_dev,
    const PreprocessConfig& dst_cfg,
    cudaStream_t stream,
    int block_size = 256);

// Multi-step unfused baseline (3 sequential kernels using caller-provided scratch buffers):
//   1) uint8 HWC -> float HWC (with optional RB swap and /255 scaling)
//   2) float HWC -> float NCHW transpose
//   3) float NCHW normalize + cast to FP32/FP16
cudaError_t launch_unfused_preprocess_fp32(
    const uint8_t* src_hwc_dev,
    float* scratch_hwc_fp32_dev,
    float* scratch_nchw_fp32_dev,
    float* dst_nchw_dev,
    const PreprocessConfig& cfg,
    cudaStream_t stream,
    int block_size = 256);

cudaError_t launch_unfused_preprocess_fp16(
    const uint8_t* src_hwc_dev,
    float* scratch_hwc_fp32_dev,
    float* scratch_nchw_fp32_dev,
    __half* dst_nchw_dev,
    const PreprocessConfig& cfg,
    cudaStream_t stream,
    int block_size = 256);

}  // namespace convnext_trt

#endif  // CONVNEXT_TRT_FUSED_PREPROCESS_CUH_
