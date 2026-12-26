#include "cpu_layernorm_ref.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    using namespace convnext_trt;

    // 1) Check analytical constant & symmetric distribution behavior.
    const int B = 2, C = 8, H = 2, W = 3;
    const size_t numel = static_cast<size_t>(B) * C * H * W;
    std::vector<float> x(numel), gamma(C), beta(C), y_nchw(numel), x_nhwc(numel), y_nhwc(numel), y_back(numel);

    uint32_t state = 1337u;
    for (size_t i = 0; i < numel; ++i) {
        state = state * 1664525u + 1013904223u;
        x[i] = (static_cast<float>((state >> 8) & 0x00FFFFFFu) / static_cast<float>(0x01000000u)) * 6.0f - 3.0f;
    }
    for (int c = 0; c < C; ++c) {
        gamma[c] = 0.5f + 0.15f * static_cast<float>(c);
        beta[c] = -0.25f + 0.05f * static_cast<float>(c);
    }

    cpu_layernorm2d_nchw_fp32(x.data(), gamma.data(), beta.data(), y_nchw.data(), B, C, H, W, 1e-6f);
    nchw_to_nhwc_fp32(x.data(), x_nhwc.data(), B, C, H, W);
    cpu_layernorm2d_nhwc_fp32(x_nhwc.data(), gamma.data(), beta.data(), y_nhwc.data(), B, C, H, W, 1e-6f);
    nhwc_to_nchw_fp32(y_nhwc.data(), y_back.data(), B, C, H, W);

    const ErrorMetrics err = compute_error_metrics(y_nchw.data(), y_back.data(), numel);
    if (err.max_abs_err > 1e-6) {
        std::cerr << "[FAIL] NCHW vs NHWC CPU reference mismatch: " << err.max_abs_err << "\n";
        return 1;
    }

    // 2) Check per-pixel mean=0, std=1 when gamma=1, beta=0.
    std::vector<float> g1(C, 1.0f), b0(C, 0.0f), y_norm(numel);
    cpu_layernorm2d_nchw_fp32(x.data(), g1.data(), b0.data(), y_norm.data(), B, C, H, W, 1e-6f);
    const size_t hw = static_cast<size_t>(H) * W;
    double mean_p0 = 0.0, var_p0 = 0.0;
    for (int c = 0; c < C; ++c) {
        mean_p0 += y_norm[static_cast<size_t>(c) * hw];
    }
    mean_p0 /= C;
    for (int c = 0; c < C; ++c) {
        const double d = y_norm[static_cast<size_t>(c) * hw] - mean_p0;
        var_p0 += d * d;
    }
    var_p0 /= C;
    if (std::abs(mean_p0) > 1e-6 || std::abs(var_p0 - 1.0) > 1e-4) {
        std::cerr << "[FAIL] Normalized pixel moments mismatch: mean=" << mean_p0 << " var=" << var_p0 << "\n";
        return 1;
    }

    // 3) Check degenerate constant input yields beta without NaN.
    std::vector<float> x_const(numel, 42.0f), y_const(numel);
    cpu_layernorm2d_nchw_fp32(x_const.data(), gamma.data(), beta.data(), y_const.data(), B, C, H, W, 1e-6f);
    for (int c = 0; c < C; ++c) {
        const float v = y_const[static_cast<size_t>(c) * hw];
        if (!std::isfinite(v) || std::abs(v - beta[c]) > 1e-5f) {
            std::cerr << "[FAIL] Constant input test failed at c=" << c << " val=" << v << "\n";
            return 1;
        }
    }

    std::cout << "[PASS] test_layernorm_cpu (nchw_vs_nhwc_max=" << err.max_abs_err
              << ", mean=" << mean_p0 << ", var=" << var_p0 << ")\n";
    return 0;
}
