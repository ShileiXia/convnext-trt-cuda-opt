#include "cpu_preprocess_ref.hpp"
#include "fused_preprocess.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <iostream>
#include <vector>

namespace {

bool test_resolution(int width, int height, bool swap_rb) {
    const size_t hw = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t numel = hw * 3u;
    std::vector<uint8_t> h_src(numel);
    uint32_t state = static_cast<uint32_t>(width * 31 + height * 17 + (swap_rb ? 1 : 0));
    for (size_t i = 0; i < numel; ++i) {
        state = state * 1664525u + 1013904223u;
        h_src[i] = static_cast<uint8_t>((state >> 24) & 0xFFu);
    }

    convnext_trt::CpuPreprocessParams cpu_cfg;
    cpu_cfg.height = height;
    cpu_cfg.width = width;
    cpu_cfg.swap_rb = swap_rb;

    std::vector<float> ref_f32(numel);
    std::vector<uint16_t> ref_f16_bits(numel);
    convnext_trt::cpu_preprocess_nhwc_u8_to_nchw_fp32(h_src.data(), ref_f32.data(), cpu_cfg);
    convnext_trt::cpu_preprocess_nhwc_u8_to_nchw_fp16(h_src.data(), ref_f16_bits.data(), cpu_cfg);

    uint8_t* d_src = nullptr;
    float* d_f32_fused = nullptr;
    float* d_f32_unfused = nullptr;
    __half* d_f16_fused = nullptr;
    float* d_scratch_hwc = nullptr;
    float* d_scratch_nchw = nullptr;

    if (cudaMalloc(&d_src, numel) != cudaSuccess ||
        cudaMalloc(&d_f32_fused, numel * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_f32_unfused, numel * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_f16_fused, numel * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_scratch_hwc, numel * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_scratch_nchw, numel * sizeof(float)) != cudaSuccess) {
        std::cerr << "[FAIL] cudaMalloc failed.\n";
        return false;
    }

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    cudaMemcpyAsync(d_src, h_src.data(), numel, cudaMemcpyHostToDevice, stream);

    const auto cfg = convnext_trt::make_imagenet_config(height, width, swap_rb);
    cudaError_t err = convnext_trt::launch_fused_preprocess_fp32(d_src, d_f32_fused, cfg, stream);
    err = (err == cudaSuccess)
              ? convnext_trt::launch_unfused_preprocess_fp32(
                    d_src, d_scratch_hwc, d_scratch_nchw, d_f32_unfused, cfg, stream)
              : err;
    err = (err == cudaSuccess)
              ? convnext_trt::launch_fused_preprocess_fp16(d_src, d_f16_fused, cfg, stream)
              : err;
    if (err != cudaSuccess) {
        std::cerr << "[FAIL] Kernel launch failed: " << cudaGetErrorString(err) << "\n";
        return false;
    }

    std::vector<float> h_f32_fused(numel);
    std::vector<float> h_f32_unfused(numel);
    std::vector<__half> h_f16_fused(numel);
    cudaMemcpyAsync(h_f32_fused.data(), d_f32_fused, numel * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_f32_unfused.data(), d_f32_unfused, numel * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_f16_fused.data(), d_f16_fused, numel * sizeof(__half), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    const auto m_fused = convnext_trt::compute_error_metrics(ref_f32.data(), h_f32_fused.data(), numel);
    const auto m_unfused = convnext_trt::compute_error_metrics(ref_f32.data(), h_f32_unfused.data(), numel);

    std::vector<float> ref_f16_dec(numel);
    std::vector<float> gpu_f16_dec(numel);
    for (size_t i = 0; i < numel; ++i) {
        ref_f16_dec[i] = convnext_trt::fp16_bits_to_float(ref_f16_bits[i]);
        gpu_f16_dec[i] = __half2float(h_f16_fused[i]);
    }
    const auto m_f16_vs_ref = convnext_trt::compute_error_metrics(ref_f16_dec.data(), gpu_f16_dec.data(), numel);

    cudaStreamDestroy(stream);
    cudaFree(d_scratch_nchw);
    cudaFree(d_scratch_hwc);
    cudaFree(d_f16_fused);
    cudaFree(d_f32_unfused);
    cudaFree(d_f32_fused);
    cudaFree(d_src);

    std::cout << "[CASE] " << width << "x" << height << " swap_rb=" << swap_rb
              << " | fused_fp32_max=" << m_fused.max_abs_err
              << " | unfused_fp32_max=" << m_unfused.max_abs_err
              << " | fused_fp16_vs_cpu_fp16_max=" << m_f16_vs_ref.max_abs_err << "\n";

    return (m_fused.max_abs_err < 1e-3 && m_unfused.max_abs_err < 1e-3 &&
            m_f16_vs_ref.max_abs_err < 1e-3);
}

bool test_resize_fused(int src_w, int src_h, int dst_w, int dst_h) {
    const size_t src_n = static_cast<size_t>(src_w) * src_h * 3u;
    const size_t dst_n = static_cast<size_t>(dst_w) * dst_h * 3u;
    std::vector<uint8_t> h_src(src_n);
    uint32_t s = 98765u;
    for (size_t i = 0; i < src_n; ++i) {
        s = s * 1664525u + 1013904223u;
        h_src[i] = static_cast<uint8_t>((s >> 24) & 0xFFu);
    }

    convnext_trt::CpuPreprocessParams cpu_cfg;
    cpu_cfg.width = dst_w;
    cpu_cfg.height = dst_h;
    cpu_cfg.swap_rb = true;
    std::vector<float> ref(dst_n);
    convnext_trt::cpu_resize_preprocess_nhwc_u8_to_nchw_fp32(h_src.data(), src_w, src_h, ref.data(), cpu_cfg);

    uint8_t* d_src = nullptr;
    float* d_dst = nullptr;
    if (cudaMalloc(&d_src, src_n) != cudaSuccess || cudaMalloc(&d_dst, dst_n * sizeof(float)) != cudaSuccess) {
        std::cerr << "[FAIL] cudaMalloc failed in resize test.\n";
        return false;
    }
    cudaMemcpy(d_src, h_src.data(), src_n, cudaMemcpyHostToDevice);
    const auto cfg = convnext_trt::make_imagenet_config(dst_h, dst_w, true);
    cudaError_t err = convnext_trt::launch_fused_resize_preprocess_fp32(d_src, src_w, src_h, d_dst, cfg, nullptr);
    cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_dst);
        cudaFree(d_src);
        std::cerr << "[FAIL] resize launch failed: " << cudaGetErrorString(err) << "\n";
        return false;
    }
    std::vector<float> out(dst_n);
    cudaMemcpy(out.data(), d_dst, dst_n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_dst);
    cudaFree(d_src);

    const auto m = convnext_trt::compute_error_metrics(ref.data(), out.data(), dst_n);
    std::cout << "[CASE] resize " << src_w << "x" << src_h << " -> " << dst_w << "x" << dst_h
              << " | max_abs_err=" << m.max_abs_err << " | mean_abs_err=" << m.mean_abs_err << "\n";
    // Bilinear coordinate rounding under FMA can shift boundary weights by ~1e-4 at 1080p scale.
    return m.max_abs_err < 1e-3 && m.mean_abs_err < 1e-5;
}

}  // namespace

int main() {
    if (!test_resolution(224, 224, true)) return 1;
    if (!test_resolution(223, 191, false)) return 1;  // Odd tail-guard check.
    if (!test_resolution(1920, 1080, true)) return 1;
    if (!test_resize_fused(1920, 1080, 224, 224)) return 1;
    std::cout << "[PASS] test_cuda_preprocess\n";
    return 0;
}
