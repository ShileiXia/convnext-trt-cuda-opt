#include "cpu_layernorm_ref.hpp"
#include "cuda_raii.hpp"
#include "layernorm2d_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

struct StageShape {
    const char* name;
    int b;
    int c;
    int h;
    int w;
};

void fill_rand(std::vector<float>& buf, uint32_t seed, float lo = -3.0f, float hi = 3.0f) {
    uint32_t s = seed;
    const float span = hi - lo;
    for (size_t i = 0; i < buf.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = static_cast<float>((s >> 8) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        buf[i] = lo + u * span;
    }
}

bool test_stage(const StageShape& st) {
    using namespace convnext_trt;
    const size_t numel = static_cast<size_t>(st.b) * st.c * st.h * st.w;
    constexpr float kEps = 1e-6f;

    std::vector<float> h_x(numel), h_gamma(st.c), h_beta(st.c);
    fill_rand(h_x, static_cast<uint32_t>(st.c * 13 + st.h * 7 + st.b), -3.0f, 3.0f);
    // Realistic LayerNorm affine parameters so FP16 outputs stay within typical activation dynamic range.
    fill_rand(h_gamma, static_cast<uint32_t>(st.c + 101), 0.5f, 1.5f);
    fill_rand(h_beta, static_cast<uint32_t>(st.c + 202), -0.5f, 0.5f);

    std::vector<float> h_x_nhwc(numel), ref_nchw(numel), ref_nhwc(numel);
    nchw_to_nhwc_fp32(h_x.data(), h_x_nhwc.data(), st.b, st.c, st.h, st.w);
    cpu_layernorm2d_nchw_fp32(h_x.data(), h_gamma.data(), h_beta.data(), ref_nchw.data(), st.b, st.c, st.h, st.w, kEps);
    cpu_layernorm2d_nhwc_fp32(h_x_nhwc.data(), h_gamma.data(), h_beta.data(), ref_nhwc.data(), st.b, st.c, st.h, st.w, kEps);

    // FP16 host inputs (rounded from FP32)
    std::vector<__half> h_x16(numel), h_x16_nhwc(numel), h_g16(st.c), h_b16(st.c);
    for (size_t i = 0; i < numel; ++i) {
        h_x16[i] = __float2half_rn(h_x[i]);
        h_x16_nhwc[i] = __float2half_rn(h_x_nhwc[i]);
    }
    for (int c = 0; c < st.c; ++c) {
        h_g16[c] = __float2half_rn(h_gamma[c]);
        h_b16[c] = __float2half_rn(h_beta[c]);
    }

    CudaDeviceBuffer<float> d_x, d_x_nhwc, d_g, d_b, d_y;
    CudaDeviceBuffer<__half> d_x16, d_x16_nhwc, d_g16, d_b16, d_y16;
    if (d_x.allocate(numel) != cudaSuccess || d_x_nhwc.allocate(numel) != cudaSuccess ||
        d_g.allocate(st.c) != cudaSuccess || d_b.allocate(st.c) != cudaSuccess || d_y.allocate(numel) != cudaSuccess ||
        d_x16.allocate(numel) != cudaSuccess || d_x16_nhwc.allocate(numel) != cudaSuccess ||
        d_g16.allocate(st.c) != cudaSuccess || d_b16.allocate(st.c) != cudaSuccess || d_y16.allocate(numel) != cudaSuccess) {
        std::cerr << "[FAIL] cudaMalloc failed for stage " << st.name << "\n";
        return false;
    }

    cudaMemcpy(d_x.get(), h_x.data(), numel * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x_nhwc.get(), h_x_nhwc.data(), numel * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g.get(), h_gamma.data(), static_cast<size_t>(st.c) * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b.get(), h_beta.data(), static_cast<size_t>(st.c) * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x16.get(), h_x16.data(), numel * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x16_nhwc.get(), h_x16_nhwc.data(), numel * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g16.get(), h_g16.data(), static_cast<size_t>(st.c) * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b16.get(), h_b16.data(), static_cast<size_t>(st.c) * sizeof(__half), cudaMemcpyHostToDevice);

    const std::vector<LayerNormVariant> variants = {
        LayerNormVariant::kNaiveBlockPerPixelNchw,
        LayerNormVariant::kCoalescedThreadPerPixelNchw,
        LayerNormVariant::kTiledSmemNchw,
        LayerNormVariant::kAutoNchw,
        LayerNormVariant::kVec4NhwcRef,
    };

    std::vector<float> h_out(numel);
    std::vector<__half> h_out16(numel);
    std::vector<float> h_out16_f32(numel);

    // Note: FP16 kernel receives FP16 inputs, so compare against CPU reference evaluated on FP16-rounded values.
    // To verify exact FP16 kernel behavior against FP32 ref (which includes input rounding error up to ~2e-3),
    // compute FP16-input CPU reference for strict parity checking.
    std::vector<float> h_x16_cpu(numel), h_x16_nhwc_cpu(numel), h_g16_cpu(st.c), h_b16_cpu(st.c);
    for (size_t i = 0; i < numel; ++i) {
        h_x16_cpu[i] = __half2float(h_x16[i]);
        h_x16_nhwc_cpu[i] = __half2float(h_x16_nhwc[i]);
    }
    for (int c = 0; c < st.c; ++c) {
        h_g16_cpu[c] = __half2float(h_g16[c]);
        h_b16_cpu[c] = __half2float(h_b16[c]);
    }
    std::vector<float> ref16_nchw(numel), ref16_nhwc(numel);
    cpu_layernorm2d_nchw_fp32(h_x16_cpu.data(), h_g16_cpu.data(), h_b16_cpu.data(), ref16_nchw.data(), st.b, st.c, st.h, st.w, kEps);
    cpu_layernorm2d_nhwc_fp32(h_x16_nhwc_cpu.data(), h_g16_cpu.data(), h_b16_cpu.data(), ref16_nhwc.data(), st.b, st.c, st.h, st.w, kEps);

    for (auto v : variants) {
        const bool is_nhwc = (v == LayerNormVariant::kVec4NhwcRef);
        cudaError_t e32 = launch_layernorm2d_fp32(
            v, is_nhwc ? d_x_nhwc.get() : d_x.get(), d_g.get(), d_b.get(), d_y.get(),
            st.b, st.c, st.h, st.w, kEps, nullptr);
        if (e32 != cudaSuccess) {
            std::cerr << "[FAIL] FP32 launch " << layernorm_variant_name(v) << ": " << cudaGetErrorString(e32) << "\n";
            return false;
        }
        cudaDeviceSynchronize();
        cudaMemcpy(h_out.data(), d_y.get(), numel * sizeof(float), cudaMemcpyDeviceToHost);
        const auto m32 = compute_error_metrics(is_nhwc ? ref_nhwc.data() : ref_nchw.data(), h_out.data(), numel);

        cudaError_t e16 = launch_layernorm2d_fp16(
            v, is_nhwc ? d_x16_nhwc.get() : d_x16.get(), d_g16.get(), d_b16.get(), d_y16.get(),
            st.b, st.c, st.h, st.w, kEps, nullptr);
        if (e16 != cudaSuccess) {
            std::cerr << "[FAIL] FP16 launch " << layernorm_variant_name(v) << ": " << cudaGetErrorString(e16) << "\n";
            return false;
        }
        cudaDeviceSynchronize();
        cudaMemcpy(h_out16.data(), d_y16.get(), numel * sizeof(__half), cudaMemcpyDeviceToHost);
        std::vector<float> ref16_q(numel);
        const auto& ref16_src = is_nhwc ? ref16_nhwc : ref16_nchw;
        for (size_t i = 0; i < numel; ++i) {
            h_out16_f32[i] = __half2float(h_out16[i]);
            ref16_q[i] = __half2float(__float2half_rn(ref16_src[i]));
        }
        // Strict FP16 parity vs. FP16-quantized CPU reference (threshold < 2e-3).
        const auto m16 = compute_error_metrics(ref16_q.data(), h_out16_f32.data(), numel);
        const auto m16_raw = compute_error_metrics(ref16_src.data(), h_out16_f32.data(), numel);

        if (m32.max_abs_err >= 1e-5 || m16.max_abs_err >= 2e-3 || m16_raw.max_abs_err >= 8e-3) {
            std::cerr << "[FAIL] " << st.name << " " << layernorm_variant_name(v)
                      << " fp32_max=" << m32.max_abs_err
                      << " fp16_q_max=" << m16.max_abs_err
                      << " fp16_raw_max=" << m16_raw.max_abs_err << "\n";
            return false;
        }
        std::cout << "[OK] " << st.name << " | " << layernorm_variant_name(v)
                  << " | fp32_max=" << m32.max_abs_err
                  << " | fp16_q_max=" << m16.max_abs_err
                  << " | fp16_vs_fp32_out_max=" << m16_raw.max_abs_err << "\n";
    }
    return true;
}

}  // namespace

int main() {
    const std::vector<StageShape> stages = {
        {"S1_B1_96x56x56", 1, 96, 56, 56},
        {"S2_B1_192x28x28", 1, 192, 28, 28},
        {"S3_B1_384x14x14", 1, 384, 14, 14},
        {"S4_B1_768x7x7", 1, 768, 7, 7},
        {"S4_B2_768x7x7", 2, 768, 7, 7},
    };
    for (const auto& s : stages) {
        if (!test_stage(s)) return 1;
    }
    std::cout << "[PASS] test_cuda_layernorm\n";
    return 0;
}
