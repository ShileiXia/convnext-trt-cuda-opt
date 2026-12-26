#ifndef CONVNEXT_TRT_CPU_PREPROCESS_REF_HPP_
#define CONVNEXT_TRT_CPU_PREPROCESS_REF_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace convnext_trt {

struct CpuPreprocessParams {
    int height = 224;
    int width = 224;
    float mean[3] = {0.485f, 0.456f, 0.406f};
    float inv_std[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};
    bool swap_rb = false;
};

struct ErrorMetrics {
    double max_abs_err = 0.0;
    double mean_abs_err = 0.0;
    double cosine_similarity = 1.0;
};

// Pure C++17 IEEE-754 float32 -> float16 (round-to-nearest-even) without UB.
inline uint16_t float_to_fp16_bits(float value) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u);  // Quiet NaN.
        }
        return static_cast<uint16_t>(sign | 0x7C00u);  // Infinity.
    }

    const int32_t half_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (half_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // Overflow to Inf.
    }

    if (half_exp <= 0) {
        if (half_exp < -10) {
            return static_cast<uint16_t>(sign);  // Underflow to signed zero.
        }
        const uint32_t shifted = mant | 0x00800000u;
        const int shift = 14 - half_exp;
        const uint32_t half_mant = shifted >> shift;
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = shifted & rem_mask;
        const uint32_t halfway = 1u << (shift - 1);
        const bool round_up = (rem > halfway) || (rem == halfway && (half_mant & 1u) != 0u);
        return static_cast<uint16_t>(sign | (half_mant + (round_up ? 1u : 0u)));
    }

    const uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    const bool round_up = (rem > 0x1000u) || (rem == 0x1000u && (half_mant & 1u) != 0u);
    uint32_t out = sign | (static_cast<uint32_t>(half_exp) << 10) | half_mant;
    if (round_up) {
        ++out;
    }
    return static_cast<uint16_t>(out);
}

// Pure C++17 IEEE-754 float16 -> float32 using signed exponent math to avoid unsigned underflow.
inline float fp16_bits_to_float(uint16_t half) {
    const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
    const uint32_t exp = (half >> 10) & 0x1Fu;
    uint32_t mant = half & 0x03FFu;
    uint32_t out_bits = 0u;

    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            int32_t sub_exp = 1;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --sub_exp;
            }
            mant &= 0x03FFu;
            const uint32_t biased_exp = static_cast<uint32_t>(sub_exp + (127 - 15));
            out_bits = sign | (biased_exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t biased_exp = exp + (127u - 15u);
        out_bits = sign | (biased_exp << 23) | (mant << 13);
    }

    float result = 0.0f;
    std::memcpy(&result, &out_bits, sizeof(result));
    return result;
}

inline void cpu_preprocess_nhwc_u8_to_nchw_fp32(
    const uint8_t* src_hwc,
    float* dst_nchw,
    const CpuPreprocessParams& params) {
    const size_t hw = static_cast<size_t>(params.height) * static_cast<size_t>(params.width);
    constexpr float kInv255 = 1.0f / 255.0f;
    for (size_t idx = 0; idx < hw; ++idx) {
        const size_t base = idx * 3u;
        const uint8_t raw0 = src_hwc[base + 0u];
        const uint8_t raw1 = src_hwc[base + 1u];
        const uint8_t raw2 = src_hwc[base + 2u];

        const float c0 = static_cast<float>(params.swap_rb ? raw2 : raw0) * kInv255;
        const float c1 = static_cast<float>(raw1) * kInv255;
        const float c2 = static_cast<float>(params.swap_rb ? raw0 : raw2) * kInv255;

        dst_nchw[idx] = (c0 - params.mean[0]) * params.inv_std[0];
        dst_nchw[hw + idx] = (c1 - params.mean[1]) * params.inv_std[1];
        dst_nchw[2u * hw + idx] = (c2 - params.mean[2]) * params.inv_std[2];
    }
}

inline void cpu_preprocess_nhwc_u8_to_nchw_fp16(
    const uint8_t* src_hwc,
    uint16_t* dst_nchw_bits,
    const CpuPreprocessParams& params) {
    const size_t hw = static_cast<size_t>(params.height) * static_cast<size_t>(params.width);
    constexpr float kInv255 = 1.0f / 255.0f;
    for (size_t idx = 0; idx < hw; ++idx) {
        const size_t base = idx * 3u;
        const uint8_t raw0 = src_hwc[base + 0u];
        const uint8_t raw1 = src_hwc[base + 1u];
        const uint8_t raw2 = src_hwc[base + 2u];

        const float c0 = static_cast<float>(params.swap_rb ? raw2 : raw0) * kInv255;
        const float c1 = static_cast<float>(raw1) * kInv255;
        const float c2 = static_cast<float>(params.swap_rb ? raw0 : raw2) * kInv255;

        dst_nchw_bits[idx] = float_to_fp16_bits((c0 - params.mean[0]) * params.inv_std[0]);
        dst_nchw_bits[hw + idx] = float_to_fp16_bits((c1 - params.mean[1]) * params.inv_std[1]);
        dst_nchw_bits[2u * hw + idx] = float_to_fp16_bits((c2 - params.mean[2]) * params.inv_std[2]);
    }
}

inline void cpu_resize_preprocess_nhwc_u8_to_nchw_fp32(
    const uint8_t* src_hwc,
    int src_width,
    int src_height,
    float* dst_nchw,
    const CpuPreprocessParams& dst_params) {
    if (src_width == dst_params.width && src_height == dst_params.height) {
        cpu_preprocess_nhwc_u8_to_nchw_fp32(src_hwc, dst_nchw, dst_params);
        return;
    }
    const int dst_w = dst_params.width;
    const int dst_h = dst_params.height;
    const size_t dst_hw = static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
    const float scale_x = static_cast<float>(src_width) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(src_height) / static_cast<float>(dst_h);
    const int ch0 = dst_params.swap_rb ? 2 : 0;
    const int ch2 = dst_params.swap_rb ? 0 : 2;
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int dy = 0; dy < dst_h; ++dy) {
        float sy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        sy = std::min(std::max(sy, 0.0f), static_cast<float>(src_height - 1));
        const int y0 = static_cast<int>(std::floor(sy));
        const int y1 = std::min(y0 + 1, src_height - 1);
        const float fy = sy - static_cast<float>(y0);

        for (int dx = 0; dx < dst_w; ++dx) {
            float sx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
            sx = std::min(std::max(sx, 0.0f), static_cast<float>(src_width - 1));
            const int x0 = static_cast<int>(std::floor(sx));
            const int x1 = std::min(x0 + 1, src_width - 1);
            const float fx = sx - static_cast<float>(x0);

            const float w00 = (1.0f - fx) * (1.0f - fy);
            const float w10 = fx * (1.0f - fy);
            const float w01 = (1.0f - fx) * fy;
            const float w11 = fx * fy;

            const size_t p00 = (static_cast<size_t>(y0) * static_cast<size_t>(src_width) + static_cast<size_t>(x0)) * 3u;
            const size_t p10 = (static_cast<size_t>(y0) * static_cast<size_t>(src_width) + static_cast<size_t>(x1)) * 3u;
            const size_t p01 = (static_cast<size_t>(y1) * static_cast<size_t>(src_width) + static_cast<size_t>(x0)) * 3u;
            const size_t p11 = (static_cast<size_t>(y1) * static_cast<size_t>(src_width) + static_cast<size_t>(x1)) * 3u;

            const float v0 = (w00 * src_hwc[p00 + ch0] + w10 * src_hwc[p10 + ch0] +
                              w01 * src_hwc[p01 + ch0] + w11 * src_hwc[p11 + ch0]) * kInv255;
            const float v1 = (w00 * src_hwc[p00 + 1] + w10 * src_hwc[p10 + 1] +
                              w01 * src_hwc[p01 + 1] + w11 * src_hwc[p11 + 1]) * kInv255;
            const float v2 = (w00 * src_hwc[p00 + ch2] + w10 * src_hwc[p10 + ch2] +
                              w01 * src_hwc[p01 + ch2] + w11 * src_hwc[p11 + ch2]) * kInv255;

            const size_t idx = static_cast<size_t>(dy) * static_cast<size_t>(dst_w) + static_cast<size_t>(dx);
            dst_nchw[idx] = (v0 - dst_params.mean[0]) * dst_params.inv_std[0];
            dst_nchw[dst_hw + idx] = (v1 - dst_params.mean[1]) * dst_params.inv_std[1];
            dst_nchw[2u * dst_hw + idx] = (v2 - dst_params.mean[2]) * dst_params.inv_std[2];
        }
    }
}

inline ErrorMetrics compute_error_metrics(const float* ref, const float* actual, size_t count) {
    ErrorMetrics m;
    if (count == 0u) {
        return m;
    }
    double sum_abs = 0.0;
    double dot = 0.0;
    double norm_ref = 0.0;
    double norm_act = 0.0;

    for (size_t i = 0; i < count; ++i) {
        const double r = static_cast<double>(ref[i]);
        const double a = static_cast<double>(actual[i]);
        const double diff = std::abs(r - a);
        if (diff > m.max_abs_err) {
            m.max_abs_err = diff;
        }
        sum_abs += diff;
        dot += r * a;
        norm_ref += r * r;
        norm_act += a * a;
    }
    m.mean_abs_err = sum_abs / static_cast<double>(count);
    const double denom = std::sqrt(norm_ref) * std::sqrt(norm_act);
    m.cosine_similarity = (denom > 0.0) ? (dot / denom) : 1.0;
    return m;
}

}  // namespace convnext_trt

#endif  // CONVNEXT_TRT_CPU_PREPROCESS_REF_HPP_
