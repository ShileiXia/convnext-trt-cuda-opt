#include "cpu_preprocess_ref.hpp"
#include "cuda_raii.hpp"
#include "trt_engine.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

void fill_deterministic_input(float* buf, size_t n) {
    uint32_t state = 20261226u;
    for (size_t i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        const float u = static_cast<float>((state >> 8) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        buf[i] = u * 4.0f - 2.0f;
    }
}

double percentile(std::vector<double> sorted, double p) {
    if (sorted.empty()) return 0.0;
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

struct ScaleRow {
    int batch = 1;
    std::string precision;
    std::string mode;
    double engine_mib = 0.0;
    double build_s = 0.0;
    double gpu_p50_ms = 0.0;
    double gpu_p95_ms = 0.0;
    double throughput_img_s = 0.0;
    double cosine_sim = 1.0;
    double max_abs_err = 0.0;
};

bool load_or_build(
    convnext_trt::TrtEngine& eng,
    const std::string& onnx_path,
    const std::string& engine_path,
    convnext_trt::PrecisionMode pm,
    int max_batch,
    double& out_build_s,
    std::string& err) {
    out_build_s = 0.0;
    if (!engine_path.empty() && eng.load_engine(engine_path, &err)) {
        return true;
    }
    convnext_trt::EngineBuildOptions bopts;
    bopts.onnx_path = onnx_path;
    bopts.precision = pm;
    bopts.dynamic_batch = true;
    bopts.min_batch = 1;
    bopts.opt_batch = std::min(8, max_batch);
    bopts.max_batch = max_batch;
    return eng.build_from_onnx(bopts, engine_path, &out_build_s, &err);
}

}  // namespace

int main(int argc, char** argv) {
    std::string fp_onnx;
    std::string int8_onnx;
    std::string engine_dir = "/tmp/convnext_trt_v2/engines";
    int max_batch = 32;
    int warmup = 20;
    int iters = 80;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--onnx") fp_onnx = next();
        else if (a == "--int8-onnx") int8_onnx = next();
        else if (a == "--engine-dir") engine_dir = next();
        else if (a == "--max-batch") max_batch = std::max(1, std::atoi(next().c_str()));
        else if (a == "--warmup") warmup = std::max(1, std::atoi(next().c_str()));
        else if (a == "--iters") iters = std::max(1, std::atoi(next().c_str()));
    }
    if (fp_onnx.empty() || int8_onnx.empty()) {
        std::cerr << "Usage: bench_batch_scaling --onnx <dyn_fp32.onnx> --int8-onnx <dyn_qdq.onnx> "
                     "[--engine-dir dir] [--max-batch 32] [--warmup 20] [--iters 80]\n";
        return 1;
    }

    const std::vector<int> all_batches = {1, 2, 4, 8, 16, 32};
    std::vector<int> batches;
    for (int b : all_batches) {
        if (b <= max_batch) batches.push_back(b);
    }

    convnext_trt::CudaStream stream;
    convnext_trt::CudaEvent ev0, ev1;
    if (stream.create() != cudaSuccess || ev0.create() != cudaSuccess || ev1.create() != cudaSuccess) {
        std::cerr << "[ERROR] Failed to create CUDA stream/events.\n";
        return 1;
    }

    struct ModeCfg {
        std::string name;
        std::string onnx;
        std::string eng_file;
        convnext_trt::PrecisionMode pm;
        bool use_graph;
    };
    const std::vector<ModeCfg> modes = {
        {"fp32", fp_onnx, engine_dir + "/dyn_fp32.engine", convnext_trt::PrecisionMode::kFP32Strict, false},
        {"fp16_graph", fp_onnx, engine_dir + "/dyn_fp16.engine", convnext_trt::PrecisionMode::kFP16, true},
        {"int8_qdq_graph", int8_onnx, engine_dir + "/dyn_int8_qdq.engine", convnext_trt::PrecisionMode::kINT8_QDQ, true},
    };

    std::vector<std::vector<float>> fp32_refs(batches.size());
    std::vector<ScaleRow> results;

    for (const auto& m : modes) {
        convnext_trt::TrtEngine eng;
        double build_s = 0.0;
        std::string err;
        std::cerr << "[INFO] Preparing dynamic engine: " << m.name << "\n";
        if (!load_or_build(eng, m.onnx, m.eng_file, m.pm, max_batch, build_s, err)) {
            std::cerr << "[ERROR] " << m.name << " failed: " << err << "\n";
            return 2;
        }
        if (!eng.allocate_io_and_bind(max_batch, &err)) {
            std::cerr << "[ERROR] allocate_io failed: " << err << "\n";
            return 2;
        }

        const size_t max_in = static_cast<size_t>(max_batch) * 3u * eng.spatial_h() * eng.spatial_w();
        const size_t max_out = static_cast<size_t>(max_batch) * eng.output_per_sample();
        convnext_trt::CudaPinnedBuffer<float> h_in, h_out;
        if (h_in.allocate(max_in) != cudaSuccess || h_out.allocate(max_out) != cudaSuccess) {
            std::cerr << "[ERROR] Pinned buffer allocation failed.\n";
            return 2;
        }
        fill_deterministic_input(h_in.get(), max_in);

        for (size_t bi = 0; bi < batches.size(); ++bi) {
            const int b = batches[bi];
            if (!eng.set_batch_size(b, &err)) {
                std::cerr << "[ERROR] set_batch_size(" << b << ") failed: " << err << "\n";
                return 2;
            }
            if (!eng.copy_input_async(h_in.get(), stream.get(), &err)) {
                std::cerr << "[ERROR] H2D failed: " << err << "\n";
                return 2;
            }
            if (m.use_graph) {
                if (!eng.capture_cuda_graph(stream.get(), &err)) {
                    std::cerr << "[ERROR] Graph capture failed for " << m.name << " B=" << b << ": " << err << "\n";
                    return 2;
                }
            }

            const int cur_iters = (b >= 16) ? std::max(30, iters / 2) : iters;
            for (int i = 0; i < warmup; ++i) {
                const bool ok = m.use_graph ? eng.enqueue_graph(stream.get(), &err)
                                            : eng.enqueue_eager(stream.get(), &err);
                if (!ok) {
                    std::cerr << "[ERROR] warmup failed: " << err << "\n";
                    return 2;
                }
            }
            cudaStreamSynchronize(stream.get());

            std::vector<double> gpu_ms;
            gpu_ms.reserve(static_cast<size_t>(cur_iters));
            for (int i = 0; i < cur_iters; ++i) {
                cudaEventRecord(ev0.get(), stream.get());
                const bool ok = m.use_graph ? eng.enqueue_graph(stream.get(), &err)
                                            : eng.enqueue_eager(stream.get(), &err);
                cudaEventRecord(ev1.get(), stream.get());
                if (!ok) {
                    std::cerr << "[ERROR] iter failed: " << err << "\n";
                    return 2;
                }
                cudaEventSynchronize(ev1.get());
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0.get(), ev1.get());
                gpu_ms.push_back(static_cast<double>(ms));
            }

            // Pure pipelined throughput (no per-iter sync).
            cudaEventRecord(ev0.get(), stream.get());
            for (int i = 0; i < cur_iters; ++i) {
                if (m.use_graph) eng.enqueue_graph(stream.get(), &err);
                else eng.enqueue_eager(stream.get(), &err);
            }
            cudaEventRecord(ev1.get(), stream.get());
            cudaEventSynchronize(ev1.get());
            float piped_ms = 0.0f;
            cudaEventElapsedTime(&piped_ms, ev0.get(), ev1.get());
            const double img_s = (static_cast<double>(cur_iters) * b) / (static_cast<double>(piped_ms) * 1e-3);

            eng.copy_output_async(h_out.get(), stream.get(), &err);
            cudaStreamSynchronize(stream.get());

            ScaleRow row;
            row.batch = b;
            row.precision = m.name;
            row.mode = m.use_graph ? "graph" : "eager";
            row.engine_mib = static_cast<double>(eng.engine_size_bytes()) / (1024.0 * 1024.0);
            row.build_s = build_s;
            std::sort(gpu_ms.begin(), gpu_ms.end());
            row.gpu_p50_ms = percentile(gpu_ms, 0.50);
            row.gpu_p95_ms = percentile(gpu_ms, 0.95);
            row.throughput_img_s = img_s;

            if (m.name == "fp32") {
                fp32_refs[bi].assign(h_out.get(), h_out.get() + eng.output_numel());
            } else {
                const auto em = convnext_trt::compute_error_metrics(
                    fp32_refs[bi].data(), h_out.get(), eng.output_numel());
                row.cosine_sim = em.cosine_similarity;
                row.max_abs_err = em.max_abs_err;
            }
            results.push_back(row);
        }
    }

    std::cout << "{\n  \"batches\": [";
    for (size_t i = 0; i < batches.size(); ++i) {
        std::cout << batches[i] << (i + 1 < batches.size() ? ", " : "");
    }
    std::cout << "],\n  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        std::cout << std::fixed << std::setprecision(4)
                  << "    {\"batch\": " << r.batch
                  << ", \"precision\": \"" << r.precision
                  << "\", \"mode\": \"" << r.mode
                  << "\", \"engine_mib\": " << r.engine_mib
                  << ", \"build_s\": " << r.build_s
                  << ", \"gpu_p50_ms\": " << r.gpu_p50_ms
                  << ", \"gpu_p95_ms\": " << r.gpu_p95_ms
                  << ", \"throughput_img_s\": " << r.throughput_img_s
                  << ", \"cosine_sim\": " << std::setprecision(7) << r.cosine_sim
                  << ", \"max_abs_err\": " << std::scientific << std::setprecision(3) << r.max_abs_err
                  << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
    return 0;
}
