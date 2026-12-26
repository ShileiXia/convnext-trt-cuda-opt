#ifndef CONVNEXT_TRT_CPU_LAYERNORM_REF_HPP_
#define CONVNEXT_TRT_CPU_LAYERNORM_REF_HPP_

#include "cpu_preprocess_ref.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace convnext_trt {

// Pure C++17 double-accumulated reference LayerNorm2d over channel axis C in NCHW layout.
inline void cpu_layernorm2d_nchw_fp32(
    const float* x,
    const float* gamma,
    const float* beta,
    float* y,
    int batch,
    int channels,
    int height,
    int width,
    float eps = 1e-6f) {
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t chw = static_cast<size_t>(channels) * hw;

    for (int b = 0; b < batch; ++b) {
        const size_t b_off = static_cast<size_t>(b) * chw;
        for (size_t p = 0; p < hw; ++p) {
            double sum = 0.0;
            for (int c = 0; c < channels; ++c) {
                sum += static_cast<double>(x[b_off + static_cast<size_t>(c) * hw + p]);
            }
            const double mean = sum / static_cast<double>(channels);
            double var_sum = 0.0;
            for (int c = 0; c < channels; ++c) {
                const double d = static_cast<double>(x[b_off + static_cast<size_t>(c) * hw + p]) - mean;
                var_sum += d * d;
            }
            const double inv_std = 1.0 / std::sqrt(var_sum / static_cast<double>(channels) + static_cast<double>(eps));
            for (int c = 0; c < channels; ++c) {
                const size_t idx = b_off + static_cast<size_t>(c) * hw + p;
                const double val = (static_cast<double>(x[idx]) - mean) * inv_std;
                y[idx] = static_cast<float>(val * static_cast<double>(gamma[c]) + static_cast<double>(beta[c]));
            }
        }
    }
}

// Pure C++17 reference LayerNorm2d over channel axis C in NHWC layout.
inline void cpu_layernorm2d_nhwc_fp32(
    const float* x,
    const float* gamma,
    const float* beta,
    float* y,
    int batch,
    int channels,
    int height,
    int width,
    float eps = 1e-6f) {
    const size_t pixels = static_cast<size_t>(batch) * static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t cs = static_cast<size_t>(channels);

    for (size_t p = 0; p < pixels; ++p) {
        const size_t off = p * cs;
        double sum = 0.0;
        for (int c = 0; c < channels; ++c) {
            sum += static_cast<double>(x[off + static_cast<size_t>(c)]);
        }
        const double mean = sum / static_cast<double>(channels);
        double var_sum = 0.0;
        for (int c = 0; c < channels; ++c) {
            const double d = static_cast<double>(x[off + static_cast<size_t>(c)]) - mean;
            var_sum += d * d;
        }
        const double inv_std = 1.0 / std::sqrt(var_sum / static_cast<double>(channels) + static_cast<double>(eps));
        for (int c = 0; c < channels; ++c) {
            const double val = (static_cast<double>(x[off + static_cast<size_t>(c)]) - mean) * inv_std;
            y[off + static_cast<size_t>(c)] =
                static_cast<float>(val * static_cast<double>(gamma[c]) + static_cast<double>(beta[c]));
        }
    }
}

inline void nchw_to_nhwc_fp32(const float* src, float* dst, int batch, int channels, int height, int width) {
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t cs = static_cast<size_t>(channels);
    for (int b = 0; b < batch; ++b) {
        const size_t b_off = static_cast<size_t>(b) * cs * hw;
        for (size_t p = 0; p < hw; ++p) {
            const size_t dst_off = (static_cast<size_t>(b) * hw + p) * cs;
            for (int c = 0; c < channels; ++c) {
                dst[dst_off + static_cast<size_t>(c)] = src[b_off + static_cast<size_t>(c) * hw + p];
            }
        }
    }
}

inline void nhwc_to_nchw_fp32(const float* src, float* dst, int batch, int channels, int height, int width) {
    const size_t hw = static_cast<size_t>(height) * static_cast<size_t>(width);
    const size_t cs = static_cast<size_t>(channels);
    for (int b = 0; b < batch; ++b) {
        const size_t b_off = static_cast<size_t>(b) * cs * hw;
        for (size_t p = 0; p < hw; ++p) {
            const size_t src_off = (static_cast<size_t>(b) * hw + p) * cs;
            for (int c = 0; c < channels; ++c) {
                dst[b_off + static_cast<size_t>(c) * hw + p] = src[src_off + static_cast<size_t>(c)];
            }
        }
    }
}

}  // namespace convnext_trt

#endif  // CONVNEXT_TRT_CPU_LAYERNORM_REF_HPP_
