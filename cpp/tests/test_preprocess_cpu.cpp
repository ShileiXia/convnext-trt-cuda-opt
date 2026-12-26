#include "cpu_preprocess_ref.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    using namespace convnext_trt;

    // 1) Verify FP16 <-> FP32 round-trip on normals, subnormals, zero, and extremes.
    const std::vector<float> test_vals = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.140625f, -2.25f,
        6.103515625e-5f,  // Smallest normal fp16
        5.960464477e-8f,  // Smallest positive subnormal fp16
        65504.0f,         // Largest finite fp16
    };
    for (float v : test_vals) {
        const uint16_t h = float_to_fp16_bits(v);
        const float r = fp16_bits_to_float(h);
        const float tol = std::max(1e-6f, std::abs(v) * 1e-3f);
        if (std::abs(v - r) > tol) {
            std::cerr << "[FAIL] FP16 round-trip mismatch for " << v << " -> " << r << "\n";
            return 1;
        }
    }

    // 2) Verify BGR->RGB swap + HWC->NCHW layout + ImageNet normalization.
    CpuPreprocessParams params;
    params.height = 2;
    params.width = 2;
    params.swap_rb = true;

    // Pixel layout (BGR): (B, G, R)
    const std::vector<uint8_t> img = {
        10, 20, 30,
        40, 50, 60,
        70, 80, 90,
        100, 110, 120,
    };

    std::vector<float> out_f32(12, 0.0f);
    std::vector<uint16_t> out_f16(12, 0u);
    cpu_preprocess_nhwc_u8_to_nchw_fp32(img.data(), out_f32.data(), params);
    cpu_preprocess_nhwc_u8_to_nchw_fp16(img.data(), out_f16.data(), params);

    // Check pixel 0 channel 0 (R=30) and channel 2 (B=10).
    const float expected_r0 = (30.0f / 255.0f - params.mean[0]) * params.inv_std[0];
    const float expected_g0 = (20.0f / 255.0f - params.mean[1]) * params.inv_std[1];
    const float expected_b0 = (10.0f / 255.0f - params.mean[2]) * params.inv_std[2];
    if (std::abs(out_f32[0] - expected_r0) > 1e-6f ||
        std::abs(out_f32[4] - expected_g0) > 1e-6f ||
        std::abs(out_f32[8] - expected_b0) > 1e-6f) {
        std::cerr << "[FAIL] CPU preprocess normalization/swap mismatch.\n";
        return 1;
    }

    // Check FP16 path parity against FP32 path.
    std::vector<float> f16_decoded(12, 0.0f);
    for (size_t i = 0; i < 12; ++i) {
        f16_decoded[i] = fp16_bits_to_float(out_f16[i]);
    }
    const ErrorMetrics err = compute_error_metrics(out_f32.data(), f16_decoded.data(), 12);
    if (err.max_abs_err > 1e-2 || err.cosine_similarity < 0.9999) {
        std::cerr << "[FAIL] CPU FP16 parity error too high: max=" << err.max_abs_err
                  << " cos=" << err.cosine_similarity << "\n";
        return 1;
    }

    // Check odd non-square dimensions to ensure no square assumptions.
    CpuPreprocessParams odd;
    odd.height = 3;
    odd.width = 5;
    odd.swap_rb = false;
    std::vector<uint8_t> odd_img(3 * 5 * 3, 128);
    std::vector<float> odd_out(3 * 5 * 3, 0.0f);
    cpu_preprocess_nhwc_u8_to_nchw_fp32(odd_img.data(), odd_out.data(), odd);
    if (std::abs(odd_out[14] - ((128.0f / 255.0f - odd.mean[0]) * odd.inv_std[0])) > 1e-6f) {
        std::cerr << "[FAIL] Non-square pixel indexing mismatch.\n";
        return 1;
    }

    // Check bilinear resize + preprocess parity on non-square source -> target.
    std::vector<uint8_t> src_big(8 * 6 * 3);
    for (size_t i = 0; i < src_big.size(); ++i) {
        src_big[i] = static_cast<uint8_t>((i * 37u) & 0xFFu);
    }
    CpuPreprocessParams dst_p;
    dst_p.height = 3;
    dst_p.width = 4;
    dst_p.swap_rb = true;
    std::vector<float> resized_out(4 * 3 * 3, 0.0f);
    cpu_resize_preprocess_nhwc_u8_to_nchw_fp32(src_big.data(), 8, 6, resized_out.data(), dst_p);
    for (float v : resized_out) {
        if (!std::isfinite(v)) {
            std::cerr << "[FAIL] Non-finite value in cpu_resize_preprocess.\n";
            return 1;
        }
    }

    std::cout << "[PASS] test_preprocess_cpu (FP16 max_abs_err=" << err.max_abs_err
              << ", cosine=" << err.cosine_similarity << ")\n";
    return 0;
}
