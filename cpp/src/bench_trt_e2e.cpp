#include "cpu_preprocess_ref.hpp"
#include "trt_engine.hpp"

#include <cuda_runtime.h>

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define CONVNEXT_HAS_NVTX 1
#elif __has_include(<nvToolsExt.h>)
#include <nvToolsExt.h>
#define CONVNEXT_HAS_NVTX 1
#else
#define CONVNEXT_HAS_NVTX 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

void nvtx_push(const char* name) {
#if CONVNEXT_HAS_NVTX
    nvtxRangePushA(name);
#else
    (void)name;
#endif
}

void nvtx_pop() {
#if CONVNEXT_HAS_NVTX
    nvtxRangePop();
#endif
}

struct Options {
    std::string onnx_path;
    std::string engine_path;
    std::string save_engine_path;
    std::string precision = "fp16";  // fp32 | fp16 | int8_qdq
    std::string mode = "eager";      // eager | graph
    std::string dump_output;
    std::string ref_output;
    int warmup = 50;
    int iters = 300;
};

bool parse_args(int argc, char** argv, Options& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            return (i + 1 < argc) ? argv[++i] : "";
        };
        if (a == "--onnx") opts.onnx_path = next();
        else if (a == "--engine") opts.engine_path = next();
        else if (a == "--save-engine") opts.save_engine_path = next();
        else if (a == "--precision") opts.precision = next();
        else if (a == "--mode") opts.mode = next();
        else if (a == "--dump-output") opts.dump_output = next();
        else if (a == "--ref-output") opts.ref_output = next();
        else if (a == "--warmup") opts.warmup = std::atoi(next().c_str());
        else if (a == "--iters") opts.iters = std::atoi(next().c_str());
        else if (a == "--help" || a == "-h") {
            std::cout << "Usage: bench_trt_e2e (--onnx path | --engine path) [--save-engine path]\n"
                         "  [--precision fp32|fp16|int8_qdq] [--mode eager|graph]\n"
                         "  [--warmup N] [--iters N] [--dump-output bin] [--ref-output bin]\n";
            return false;
        }
    }
    if (opts.warmup < 0) opts.warmup = 0;
    if (opts.iters < 1) {
        std::cerr << "Invalid --iters: must be >= 1\n";
        return 1;
    }
    return (!opts.onnx_path.empty() || !opts.engine_path.empty());
}

double percentile(std::vector<double> sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

void fill_deterministic_input(std::vector<float>& buf) {
    uint32_t state = 20261226u;
    for (size_t i = 0; i < buf.size(); ++i) {
        state = state * 1664525u + 1013904223u;
        const float u = static_cast<float>((state >> 8) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        buf[i] = u * 4.0f - 2.0f;  // Normalized image range [-2, 2].
    }
}

bool write_f32_bin(const std::string& path, const std::vector<float>& data) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(float)));
    return static_cast<bool>(ofs);
}

bool read_f32_bin(const std::string& path, std::vector<float>& data) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz % static_cast<std::streamsize>(sizeof(float)) != 0) return false;
    ifs.seekg(0, std::ios::beg);
    data.resize(static_cast<size_t>(sz) / sizeof(float));
    return static_cast<bool>(ifs.read(reinterpret_cast<char*>(data.data()), sz));
}

}  // namespace

int main(int argc, char** argv) {
    Options opts;
    if (!parse_args(argc, argv, opts)) {
        return 1;
    }

    convnext_trt::PrecisionMode pmode = convnext_trt::PrecisionMode::kFP16;
    if (opts.precision == "fp32") {
        pmode = convnext_trt::PrecisionMode::kFP32Strict;
    } else if (opts.precision == "fp16") {
        pmode = convnext_trt::PrecisionMode::kFP16;
    } else if (opts.precision == "int8_qdq") {
        pmode = convnext_trt::PrecisionMode::kINT8_QDQ;
    } else {
        std::cerr << "Invalid --precision: " << opts.precision << "\n";
        return 1;
    }

    const bool use_graph = (opts.mode == "graph");
    if (!use_graph && opts.mode != "eager") {
        std::cerr << "Invalid --mode: " << opts.mode << "\n";
        return 1;
    }

    convnext_trt::TrtEngine engine;
    std::string err;
    double build_seconds = 0.0;

    if (!opts.engine_path.empty()) {
        if (!engine.load_engine(opts.engine_path, &err)) {
            std::cerr << "[ERROR] " << err << "\n";
            return 2;
        }
    } else {
        convnext_trt::EngineBuildOptions bopts;
        bopts.onnx_path = opts.onnx_path;
        bopts.precision = pmode;
        if (!engine.build_from_onnx(bopts, opts.save_engine_path, &build_seconds, &err)) {
            std::cerr << "[ERROR] " << err << "\n";
            return 2;
        }
    }

    if (!engine.allocate_io_and_bind(&err)) {
        std::cerr << "[ERROR] " << err << "\n";
        return 2;
    }

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::cerr << "[ERROR] cudaStreamCreateWithFlags failed.\n";
        return 2;
    }

    std::vector<float> h_input(engine.input_numel());
    std::vector<float> h_output(engine.output_numel(), 0.0f);
    fill_deterministic_input(h_input);

    if (!engine.copy_input_async(h_input.data(), stream, &err)) {
        std::cerr << "[ERROR] " << err << "\n";
        cudaStreamDestroy(stream);
        return 2;
    }

    if (use_graph) {
        nvtx_push("cuda_graph_capture");
        const bool ok = engine.capture_cuda_graph(stream, &err);
        nvtx_pop();
        if (!ok) {
            std::cerr << "[ERROR] " << err << "\n";
            cudaStreamDestroy(stream);
            return 2;
        }
    }

    // Warmup loop.
    nvtx_push("warmup");
    for (int i = 0; i < opts.warmup; ++i) {
        const bool ok = use_graph ? engine.enqueue_graph(stream, &err) : engine.enqueue_eager(stream, &err);
        if (!ok) {
            std::cerr << "[ERROR] Warmup failed: " << err << "\n";
            nvtx_pop();
            cudaStreamDestroy(stream);
            return 2;
        }
    }
    cudaStreamSynchronize(stream);
    nvtx_pop();

    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    std::vector<double> gpu_ms;
    std::vector<double> host_ms;
    gpu_ms.reserve(static_cast<size_t>(opts.iters));
    host_ms.reserve(static_cast<size_t>(opts.iters));

    const auto wall_t0 = std::chrono::steady_clock::now();
    nvtx_push(use_graph ? "bench_graph" : "bench_eager");
    for (int i = 0; i < opts.iters; ++i) {
        const auto h0 = std::chrono::steady_clock::now();
        cudaEventRecord(ev_start, stream);
        const bool ok = use_graph ? engine.enqueue_graph(stream, &err) : engine.enqueue_eager(stream, &err);
        const auto h1 = std::chrono::steady_clock::now();
        cudaEventRecord(ev_stop, stream);
        if (!ok) {
            std::cerr << "[ERROR] Iteration " << i << " failed: " << err << "\n";
            nvtx_pop();
            cudaEventDestroy(ev_stop);
            cudaEventDestroy(ev_start);
            cudaStreamDestroy(stream);
            return 2;
        }
        cudaEventSynchronize(ev_stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        gpu_ms.push_back(static_cast<double>(ms));
        host_ms.push_back(std::chrono::duration<double, std::milli>(h1 - h0).count());
    }
    nvtx_pop();
    const auto wall_t1 = std::chrono::steady_clock::now();
    const double total_wall_s = std::chrono::duration<double>(wall_t1 - wall_t0).count();

    // Pure pipelined throughput (no per-iteration sync).
    cudaEventRecord(ev_start, stream);
    for (int i = 0; i < opts.iters; ++i) {
        if (use_graph) engine.enqueue_graph(stream, &err);
        else engine.enqueue_eager(stream, &err);
    }
    cudaEventRecord(ev_stop, stream);
    cudaEventSynchronize(ev_stop);
    float piped_ms = 0.0f;
    cudaEventElapsedTime(&piped_ms, ev_start, ev_stop);
    const double throughput_qps = static_cast<double>(opts.iters) / (static_cast<double>(piped_ms) * 1e-3);

    if (!engine.copy_output_async(h_output.data(), stream, &err)) {
        std::cerr << "[ERROR] " << err << "\n";
        return 2;
    }
    cudaStreamSynchronize(stream);

    if (!opts.dump_output.empty()) {
        write_f32_bin(opts.dump_output, h_output);
    }

    bool has_ref = false;
    convnext_trt::ErrorMetrics metrics;
    if (!opts.ref_output.empty()) {
        std::vector<float> ref;
        if (read_f32_bin(opts.ref_output, ref) && ref.size() == h_output.size()) {
            metrics = convnext_trt::compute_error_metrics(ref.data(), h_output.data(), h_output.size());
            has_ref = true;
        }
    }

    std::vector<double> gpu_sorted = gpu_ms;
    std::vector<double> host_sorted = host_ms;
    std::sort(gpu_sorted.begin(), gpu_sorted.end());
    std::sort(host_sorted.begin(), host_sorted.end());

    const double gpu_mean =
        std::accumulate(gpu_ms.begin(), gpu_ms.end(), 0.0) / static_cast<double>(gpu_ms.size());
    const double host_mean =
        std::accumulate(host_ms.begin(), host_ms.end(), 0.0) / static_cast<double>(host_ms.size());

    std::cout << std::fixed << std::setprecision(4)
              << "{\n"
              << "  \"precision\": \"" << opts.precision << "\",\n"
              << "  \"mode\": \"" << opts.mode << "\",\n"
              << "  \"input_name\": \"" << engine.input_name() << "\",\n"
              << "  \"output_name\": \"" << engine.output_name() << "\",\n"
              << "  \"engine_size_mib\": " << (static_cast<double>(engine.engine_size_bytes()) / (1024.0 * 1024.0)) << ",\n"
              << "  \"build_seconds\": " << build_seconds << ",\n"
              << "  \"warmup\": " << opts.warmup << ",\n"
              << "  \"iters\": " << opts.iters << ",\n"
              << "  \"gpu_p50_ms\": " << percentile(gpu_sorted, 0.50) << ",\n"
              << "  \"gpu_p95_ms\": " << percentile(gpu_sorted, 0.95) << ",\n"
              << "  \"gpu_p99_ms\": " << percentile(gpu_sorted, 0.99) << ",\n"
              << "  \"gpu_mean_ms\": " << gpu_mean << ",\n"
              << "  \"host_enqueue_p50_ms\": " << percentile(host_sorted, 0.50) << ",\n"
              << "  \"host_enqueue_mean_ms\": " << host_mean << ",\n"
              << "  \"throughput_qps\": " << throughput_qps << ",\n"
              << "  \"synced_wall_seconds\": " << total_wall_s << ",\n"
              << "  \"nvtx_enabled\": " << (CONVNEXT_HAS_NVTX ? "true" : "false");

    if (has_ref) {
        std::cout << ",\n"
                  << "  \"max_abs_err\": " << std::scientific << std::setprecision(4) << metrics.max_abs_err << ",\n"
                  << "  \"mean_abs_err\": " << metrics.mean_abs_err << ",\n"
                  << "  \"cosine_similarity\": " << std::fixed << std::setprecision(7) << metrics.cosine_similarity << "\n";
    } else {
        std::cout << "\n";
    }
    std::cout << "}\n";

    cudaEventDestroy(ev_stop);
    cudaEventDestroy(ev_start);
    cudaStreamDestroy(stream);
    return 0;
}
