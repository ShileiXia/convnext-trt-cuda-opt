#include "cpu_preprocess_ref.hpp"
#include "fused_preprocess.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

bool check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::cerr << "[CUDA ERROR] " << what << ": " << cudaGetErrorString(err) << "\n";
        return false;
    }
    return true;
}

double median_value(std::vector<double> vals) {
    if (vals.empty()) {
        return 0.0;
    }
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    return (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

void fill_synthetic_rgb(std::vector<uint8_t>& buf) {
    uint32_t state = 0x12345678u;
    for (size_t i = 0; i < buf.size(); ++i) {
        state = state * 1664525u + 1013904223u;
        buf[i] = static_cast<uint8_t>((state >> 24) & 0xFFu);
    }
}

struct CaseStats {
    int width = 0;
    int height = 0;
    std::string dtype;
    double cpu_us = 0.0;
    double unfused_gpu_us = 0.0;
    double fused_gpu_us = 0.0;
    double unfused_h2d_us = 0.0;
    double fused_h2d_us = 0.0;
    double unfused_bw_gbs = 0.0;
    double fused_bw_gbs = 0.0;
    double max_abs_err = 0.0;
    double mean_abs_err = 0.0;
};

template <typename OutT>
bool run_case(int width, int height, int warmup, int iters, bool is_fp16, CaseStats& stats) {
    stats.width = width;
    stats.height = height;
    stats.dtype = is_fp16 ? "FP16" : "FP32";

    const size_t hw = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t src_bytes = hw * 3u * sizeof(uint8_t);
    const size_t dst_numel = hw * 3u;
    const size_t dst_bytes = dst_numel * sizeof(OutT);
    const size_t scratch_bytes = hw * 3u * sizeof(float);

    // Effective DRAM traffic for ideal single-pass fused kernel (read uint8 + write OutT).
    const double fused_traffic_bytes = static_cast<double>(src_bytes + dst_bytes);
    // Effective DRAM traffic for 3-kernel baseline (u8->f32 + f32->f32 transpose + f32->OutT).
    const double unfused_traffic_bytes =
        static_cast<double>(src_bytes + scratch_bytes + scratch_bytes + scratch_bytes +
                              scratch_bytes + dst_bytes);

    auto cfg = convnext_trt::make_imagenet_config(height, width, true);
    convnext_trt::CpuPreprocessParams cpu_cfg;
    cpu_cfg.height = height;
    cpu_cfg.width = width;
    cpu_cfg.swap_rb = true;

    uint8_t* h_src_pinned = nullptr;
    OutT* h_dst_pinned = nullptr;
    if (!check_cuda(cudaMallocHost(&h_src_pinned, src_bytes), "cudaMallocHost(src)")) return false;
    if (!check_cuda(cudaMallocHost(&h_dst_pinned, dst_bytes), "cudaMallocHost(dst)")) return false;

    std::vector<uint8_t> tmp_src(src_bytes);
    fill_synthetic_rgb(tmp_src);
    std::copy(tmp_src.begin(), tmp_src.end(), h_src_pinned);

    uint8_t* d_src = nullptr;
    OutT* d_dst_fused = nullptr;
    OutT* d_dst_unfused = nullptr;
    float* d_scratch_hwc = nullptr;
    float* d_scratch_nchw = nullptr;
    if (!check_cuda(cudaMalloc(&d_src, src_bytes), "cudaMalloc(d_src)")) return false;
    if (!check_cuda(cudaMalloc(&d_dst_fused, dst_bytes), "cudaMalloc(d_dst_fused)")) return false;
    if (!check_cuda(cudaMalloc(&d_dst_unfused, dst_bytes), "cudaMalloc(d_dst_unfused)")) return false;
    if (!check_cuda(cudaMalloc(&d_scratch_hwc, scratch_bytes), "cudaMalloc(d_scratch_hwc)")) return false;
    if (!check_cuda(cudaMalloc(&d_scratch_nchw, scratch_bytes), "cudaMalloc(d_scratch_nchw)")) return false;

    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
    check_cuda(cudaEventCreate(&ev_start), "ev_start");
    check_cuda(cudaEventCreate(&ev_stop), "ev_stop");

    // 1) CPU reference timing.
    std::vector<float> cpu_ref_f32(dst_numel);
    std::vector<uint16_t> cpu_ref_f16(dst_numel);
    const int cpu_iters = std::max(10, std::min(50, iters));
    std::vector<double> cpu_times_us;
    cpu_times_us.reserve(static_cast<size_t>(cpu_iters));
    for (int i = 0; i < 3; ++i) {
        if constexpr (std::is_same_v<OutT, float>) {
            convnext_trt::cpu_preprocess_nhwc_u8_to_nchw_fp32(h_src_pinned, cpu_ref_f32.data(), cpu_cfg);
        } else {
            convnext_trt::cpu_preprocess_nhwc_u8_to_nchw_fp16(h_src_pinned, cpu_ref_f16.data(), cpu_cfg);
        }
    }
    for (int i = 0; i < cpu_iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if constexpr (std::is_same_v<OutT, float>) {
            convnext_trt::cpu_preprocess_nhwc_u8_to_nchw_fp32(h_src_pinned, cpu_ref_f32.data(), cpu_cfg);
        } else {
            convnext_trt::cpu_preprocess_nhwc_u8_to_nchw_fp16(h_src_pinned, cpu_ref_f16.data(), cpu_cfg);
        }
        const auto t1 = std::chrono::steady_clock::now();
        cpu_times_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    stats.cpu_us = median_value(cpu_times_us);

    auto launch_fused = [&]() -> cudaError_t {
        if constexpr (std::is_same_v<OutT, float>) {
            return convnext_trt::launch_fused_preprocess_fp32(d_src, d_dst_fused, cfg, stream);
        } else {
            return convnext_trt::launch_fused_preprocess_fp16(d_src, d_dst_fused, cfg, stream);
        }
    };
    auto launch_unfused = [&]() -> cudaError_t {
        if constexpr (std::is_same_v<OutT, float>) {
            return convnext_trt::launch_unfused_preprocess_fp32(
                d_src, d_scratch_hwc, d_scratch_nchw, d_dst_unfused, cfg, stream);
        } else {
            return convnext_trt::launch_unfused_preprocess_fp16(
                d_src, d_scratch_hwc, d_scratch_nchw, d_dst_unfused, cfg, stream);
        }
    };

    // Upload input once for kernel-only timing.
    check_cuda(cudaMemcpyAsync(d_src, h_src_pinned, src_bytes, cudaMemcpyHostToDevice, stream), "upload");
    for (int i = 0; i < warmup; ++i) {
        check_cuda(launch_unfused(), "warmup unfused");
        check_cuda(launch_fused(), "warmup fused");
    }
    check_cuda(cudaStreamSynchronize(stream), "warmup sync");

    // 2) Kernel-only timing (batch 20 launches per event interval to avoid sub-microsecond jitter).
    const int kBatch = 20;
    std::vector<double> unfused_us_list;
    std::vector<double> fused_us_list;
    for (int i = 0; i < iters; ++i) {
        float ms = 0.0f;
        cudaEventRecord(ev_start, stream);
        for (int b = 0; b < kBatch; ++b) {
            launch_unfused();
        }
        cudaEventRecord(ev_stop, stream);
        cudaEventSynchronize(ev_stop);
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        unfused_us_list.push_back(static_cast<double>(ms) * 1000.0 / kBatch);

        cudaEventRecord(ev_start, stream);
        for (int b = 0; b < kBatch; ++b) {
            launch_fused();
        }
        cudaEventRecord(ev_stop, stream);
        cudaEventSynchronize(ev_stop);
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        fused_us_list.push_back(static_cast<double>(ms) * 1000.0 / kBatch);
    }
    stats.unfused_gpu_us = median_value(unfused_us_list);
    stats.fused_gpu_us = median_value(fused_us_list);
    stats.unfused_bw_gbs = (unfused_traffic_bytes / (stats.unfused_gpu_us * 1e-6)) / 1e9;
    stats.fused_bw_gbs = (fused_traffic_bytes / (stats.fused_gpu_us * 1e-6)) / 1e9;

    // 3) Async H2D + Kernel end-to-end timing (pinned memory + non-default stream).
    std::vector<double> unfused_h2d_list;
    std::vector<double> fused_h2d_list;
    for (int i = 0; i < iters; ++i) {
        float ms = 0.0f;
        cudaEventRecord(ev_start, stream);
        cudaMemcpyAsync(d_src, h_src_pinned, src_bytes, cudaMemcpyHostToDevice, stream);
        launch_unfused();
        cudaEventRecord(ev_stop, stream);
        cudaEventSynchronize(ev_stop);
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        unfused_h2d_list.push_back(static_cast<double>(ms) * 1000.0);

        cudaEventRecord(ev_start, stream);
        cudaMemcpyAsync(d_src, h_src_pinned, src_bytes, cudaMemcpyHostToDevice, stream);
        launch_fused();
        cudaEventRecord(ev_stop, stream);
        cudaEventSynchronize(ev_stop);
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        fused_h2d_list.push_back(static_cast<double>(ms) * 1000.0);
    }
    stats.unfused_h2d_us = median_value(unfused_h2d_list);
    stats.fused_h2d_us = median_value(fused_h2d_list);

    // 4) Numerical parity check vs CPU reference.
    check_cuda(cudaMemcpyAsync(h_dst_pinned, d_dst_fused, dst_bytes, cudaMemcpyDeviceToHost, stream), "download");
    check_cuda(cudaStreamSynchronize(stream), "sync");

    std::vector<float> gpu_f32(dst_numel);
    if constexpr (std::is_same_v<OutT, float>) {
        std::copy(h_dst_pinned, h_dst_pinned + dst_numel, gpu_f32.begin());
    } else {
        cpu_ref_f32.resize(dst_numel);
        for (size_t i = 0; i < dst_numel; ++i) {
            cpu_ref_f32[i] = convnext_trt::fp16_bits_to_float(cpu_ref_f16[i]);
            gpu_f32[i] = __half2float(h_dst_pinned[i]);
        }
    }
    const auto err = convnext_trt::compute_error_metrics(cpu_ref_f32.data(), gpu_f32.data(), dst_numel);
    stats.max_abs_err = err.max_abs_err;
    stats.mean_abs_err = err.mean_abs_err;

    cudaEventDestroy(ev_stop);
    cudaEventDestroy(ev_start);
    cudaStreamDestroy(stream);
    cudaFree(d_scratch_nchw);
    cudaFree(d_scratch_hwc);
    cudaFree(d_dst_unfused);
    cudaFree(d_dst_fused);
    cudaFree(d_src);
    cudaFreeHost(h_dst_pinned);
    cudaFreeHost(h_src_pinned);
    return true;
}

void print_json(const std::vector<CaseStats>& all_stats) {
    std::cout << "[\n";
    for (size_t i = 0; i < all_stats.size(); ++i) {
        const auto& s = all_stats[i];
        std::cout << std::fixed << std::setprecision(4)
                  << "  {\n"
                  << "    \"resolution\": \"" << s.width << "x" << s.height << "\",\n"
                  << "    \"dtype\": \"" << s.dtype << "\",\n"
                  << "    \"cpu_us\": " << s.cpu_us << ",\n"
                  << "    \"unfused_gpu_us\": " << s.unfused_gpu_us << ",\n"
                  << "    \"fused_gpu_us\": " << s.fused_gpu_us << ",\n"
                  << "    \"speedup_vs_cpu\": " << (s.cpu_us / s.fused_gpu_us) << ",\n"
                  << "    \"speedup_vs_unfused\": " << (s.unfused_gpu_us / s.fused_gpu_us) << ",\n"
                  << "    \"unfused_h2d_us\": " << s.unfused_h2d_us << ",\n"
                  << "    \"fused_h2d_us\": " << s.fused_h2d_us << ",\n"
                  << "    \"unfused_bw_gbs\": " << s.unfused_bw_gbs << ",\n"
                  << "    \"fused_bw_gbs\": " << s.fused_bw_gbs << ",\n"
                  << "    \"max_abs_err\": " << std::scientific << std::setprecision(3) << s.max_abs_err << ",\n"
                  << "    \"mean_abs_err\": " << s.mean_abs_err << "\n"
                  << "  }" << (i + 1 < all_stats.size() ? "," : "") << "\n";
    }
    std::cout << "]\n";
}

}  // namespace

int main(int argc, char** argv) {
    int warmup = 50;
    int iters = 100;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--warmup" && i + 1 < argc) {
            warmup = std::atoi(argv[++i]);
        } else if (arg == "--iters" && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        }
    }

    std::vector<CaseStats> results;
    const std::vector<std::pair<int, int>> shapes = {
        {224, 224},
        {1920, 1080},
    };
    for (const auto& [w, h] : shapes) {
        CaseStats s_fp32;
        if (!run_case<float>(w, h, warmup, iters, false, s_fp32)) return 1;
        results.push_back(s_fp32);

        CaseStats s_fp16;
        if (!run_case<__half>(w, h, warmup, iters, true, s_fp16)) return 1;
        results.push_back(s_fp16);
    }

    print_json(results);
    return 0;
}
