#ifndef CONVNEXT_TRT_LAYERNORM2D_KERNELS_CUH_
#define CONVNEXT_TRT_LAYERNORM2D_KERNELS_CUH_

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace convnext_trt {

enum class LayerNormVariant {
    kNaiveBlockPerPixelNchw = 0,   // Kernel A: 1 block per pixel, strided C reduction
    kCoalescedThreadPerPixelNchw,  // Kernel B: 1 thread per pixel, coalesced p, register Welford
    kTiledSmemNchw,                // Kernel C: 2D SMEM padded tile + Warp-Shuffle Parallel Welford
    kAutoNchw,                     // Adaptive router selecting A/B/C from (B*HW, C, SMs)
    kVec4NhwcRef,                  // Kernel D: NHWC float4/half4 vectorized reference baseline
};

// Launches for FP32 inputs/outputs (internal math strictly in FP32).
cudaError_t launch_layernorm2d_fp32(
    LayerNormVariant variant,
    const float* x_dev,
    const float* gamma_dev,
    const float* beta_dev,
    float* y_dev,
    int batch,
    int channels,
    int height,
    int width,
    float eps,
    cudaStream_t stream,
    LayerNormVariant* out_chosen_variant = nullptr);

// Launches for FP16 inputs/outputs (gamma/beta FP16, internal accumulation strictly in FP32).
cudaError_t launch_layernorm2d_fp16(
    LayerNormVariant variant,
    const __half* x_dev,
    const __half* gamma_dev,
    const __half* beta_dev,
    __half* y_dev,
    int batch,
    int channels,
    int height,
    int width,
    float eps,
    cudaStream_t stream,
    LayerNormVariant* out_chosen_variant = nullptr);

// Query theoretical SM warp occupancy percentage via cudaOccupancyMaxActiveBlocksPerMultiprocessor.
double query_layernorm_occupancy_pct(LayerNormVariant variant, bool is_fp16, int channels);

// Human-readable name helper.
const char* layernorm_variant_name(LayerNormVariant variant) noexcept;

}  // namespace convnext_trt

#endif  // CONVNEXT_TRT_LAYERNORM2D_KERNELS_CUH_
