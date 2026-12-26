#include "cpu_preprocess_ref.hpp"
#include "cuda_raii.hpp"
#include "fused_preprocess.cuh"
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
#include <iomanip>
#include <iostream>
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

void fill_u8_rgb(uint8_t* buf, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        buf[i] = static_cast<uint8_t>((s >> 24) & 0xFFu);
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

struct PipelineSlot {
    convnext_trt::TrtUniquePtr<nvinfer1::IExecutionContext> ctx;
    convnext_trt::CudaStream stream;
    convnext_trt::CudaEvent done_ev;
    convnext_trt::CudaPinnedBuffer<uint8_t> h_u8;
    convnext_trt::CudaPinnedBuffer<float> h_f32_in;
    convnext_trt::CudaPinnedBuffer<float> h_out;
    convnext_trt::CudaDeviceBuffer<uint8_t> d_u8;
    convnext_trt::CudaDeviceBuffer<float> d_in;
    convnext_trt::CudaDeviceBuffer<float> d_out;
    convnext_trt::CudaGraphExec full_graph;
};

bool init_slot(
    PipelineSlot& slot,
    const convnext_trt::TrtEngine& engine,
    size_t src_u8_bytes,
    uint32_t seed,
    std::string& err) {
    slot.ctx = engine.create_execution_context(&err);
    if (!slot.ctx) return false;
    if (slot.stream.create() != cudaSuccess || slot.done_ev.create() != cudaSuccess) {
        err = "Failed to create slot stream/event.";
        return false;
    }
    const size_t in_numel = static_cast<size_t>(engine.input_c()) * engine.spatial_h() * engine.spatial_w();
    const size_t out_numel = engine.output_per_sample();

    if (slot.h_u8.allocate(src_u8_bytes) != cudaSuccess ||
        slot.h_f32_in.allocate(in_numel) != cudaSuccess ||
        slot.h_out.allocate(out_numel) != cudaSuccess ||
        slot.d_u8.allocate(src_u8_bytes) != cudaSuccess ||
        slot.d_in.allocate(in_numel) != cudaSuccess ||
        slot.d_out.allocate(out_numel) != cudaSuccess) {
        err = "Failed to allocate slot buffers.";
        return false;
    }
    fill_u8_rgb(slot.h_u8.get(), src_u8_bytes, seed);

    if (engine.is_dynamic_batch()) {
        const nvinfer1::Dims4 dims{1, engine.input_c(), engine.spatial_h(), engine.spatial_w()};
        if (!slot.ctx->setInputShape(engine.input_name().c_str(), dims)) {
            err = "slot setInputShape failed.";
            return false;
        }
    }
    if (!slot.ctx->setTensorAddress(engine.input_name().c_str(), slot.d_in.get()) ||
        !slot.ctx->setTensorAddress(engine.output_name().c_str(), slot.d_out.get())) {
        err = "slot setTensorAddress failed.";
        return false;
    }
    return true;
}

bool enqueue_zero_copy_steps(
    PipelineSlot& slot,
    int src_w,
    int src_h,
    const convnext_trt::PreprocessConfig& pre_cfg,
    std::string& err) {
    cudaError_t ce = cudaMemcpyAsync(
        slot.d_u8.get(), slot.h_u8.get(), slot.d_u8.bytes(),
        cudaMemcpyHostToDevice, slot.stream.get());
    if (ce != cudaSuccess) {
        err = std::string("H2D u8 failed: ") + cudaGetErrorString(ce);
        return false;
    }
    ce = convnext_trt::launch_fused_resize_preprocess_fp32(
        slot.d_u8.get(), src_w, src_h, slot.d_in.get(), pre_cfg, slot.stream.get());
    if (ce != cudaSuccess) {
        err = std::string("Fused resize+preprocess failed: ") + cudaGetErrorString(ce);
        return false;
    }
    if (!slot.ctx->enqueueV3(slot.stream.get())) {
        err = "TRT enqueueV3 failed.";
        return false;
    }
    ce = cudaMemcpyAsync(
        slot.h_out.get(), slot.d_out.get(), slot.d_out.bytes(),
        cudaMemcpyDeviceToHost, slot.stream.get());
    if (ce != cudaSuccess) {
        err = std::string("D2H failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool capture_full_e2e_graph(
    PipelineSlot& slot,
    int src_w,
    int src_h,
    const convnext_trt::PreprocessConfig& pre_cfg,
    std::string& err) {
    // Prime once before capture so lazy context buffers exist.
    if (!enqueue_zero_copy_steps(slot, src_w, src_h, pre_cfg, err)) return false;
    cudaStreamSynchronize(slot.stream.get());

    cudaError_t ce = cudaStreamBeginCapture(slot.stream.get(), cudaStreamCaptureModeThreadLocal);
    if (ce != cudaSuccess) {
        err = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool ok = enqueue_zero_copy_steps(slot, src_w, src_h, pre_cfg, err);
    cudaGraph_t raw_g = nullptr;
    const cudaError_t end_ce = cudaStreamEndCapture(slot.stream.get(), &raw_g);
    if (!ok || end_ce != cudaSuccess || raw_g == nullptr) {
        if (raw_g != nullptr) cudaGraphDestroy(raw_g);
        err = std::string("Full E2E graph capture failed: ") + cudaGetErrorString(end_ce);
        return false;
    }
    cudaGraphExec_t raw_exec = nullptr;
    ce = cudaGraphInstantiate(&raw_exec, raw_g, 0);
    if (ce != cudaSuccess || raw_exec == nullptr) {
        cudaGraphDestroy(raw_g);
        err = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(ce);
        return false;
    }
    slot.full_graph.set(raw_g, raw_exec);
    return true;
}

struct ModeResult {
    std::string name;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double throughput_fps = 0.0;
    double wall_ms = 0.0;
    double cosine_vs_cpu_eager = 1.0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string engine_path;
    int src_w = 224;
    int src_h = 224;
    int warmup = 30;
    int iters = 200;
    std::string only_mode;  // Optional: zero_copy_single_graph | dual_stream_dual_ctx_graph (for nsys)

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--engine") engine_path = next();
        else if (a == "--src-w") src_w = std::max(1, std::atoi(next().c_str()));
        else if (a == "--src-h") src_h = std::max(1, std::atoi(next().c_str()));
        else if (a == "--warmup") warmup = std::max(1, std::atoi(next().c_str()));
        else if (a == "--iters") iters = std::max(1, std::atoi(next().c_str()));
        else if (a == "--mode") only_mode = next();
    }
    if (engine_path.empty()) {
        std::cerr << "Usage: bench_e2e_pipeline --engine <fp16.engine> [--src-w 1920 --src-h 1080] "
                     "[--warmup 30] [--iters 200] [--mode name]\n";
        return 1;
    }

    convnext_trt::TrtEngine engine;
    std::string err;
    if (!engine.load_engine(engine_path, &err)) {
        std::cerr << "[ERROR] " << err << "\n";
        return 2;
    }

    const int dst_w = engine.spatial_w();
    const int dst_h = engine.spatial_h();
    const size_t src_u8_bytes = static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3u;
    const auto pre_cfg = convnext_trt::make_imagenet_config(dst_h, dst_w, true);
    convnext_trt::CpuPreprocessParams cpu_cfg;
    cpu_cfg.height = dst_h;
    cpu_cfg.width = dst_w;
    cpu_cfg.swap_rb = true;

    PipelineSlot s0, s1;
    if (!init_slot(s0, engine, src_u8_bytes, 101u, err) ||
        !init_slot(s1, engine, src_u8_bytes, 101u, err)) {
        std::cerr << "[ERROR] " << err << "\n";
        return 2;
    }

    if (!capture_full_e2e_graph(s0, src_w, src_h, pre_cfg, err) ||
        !capture_full_e2e_graph(s1, src_w, src_h, pre_cfg, err)) {
        std::cerr << "[ERROR] " << err << "\n";
        return 2;
    }

    std::vector<float> ref_out(engine.output_per_sample(), 0.0f);
    bool have_ref = false;
    std::vector<ModeResult> results;

    auto should_run = [&](const std::string& name) {
        return only_mode.empty() || only_mode == name;
    };

    // 1) CPU preprocess + H2D FP32 + TRT Eager + D2H
    if (should_run("cpu_preproc_eager")) {
        auto step_cpu = [&]() -> bool {
            convnext_trt::cpu_resize_preprocess_nhwc_u8_to_nchw_fp32(
                s0.h_u8.get(), src_w, src_h, s0.h_f32_in.get(), cpu_cfg);
            cudaMemcpyAsync(s0.d_in.get(), s0.h_f32_in.get(), s0.d_in.bytes(),
                            cudaMemcpyHostToDevice, s0.stream.get());
            if (!s0.ctx->enqueueV3(s0.stream.get())) return false;
            cudaMemcpyAsync(s0.h_out.get(), s0.d_out.get(), s0.d_out.bytes(),
                            cudaMemcpyDeviceToHost, s0.stream.get());
            return cudaStreamSynchronize(s0.stream.get()) == cudaSuccess;
        };
        const int cpu_w = std::min(5, warmup);
        const int cpu_i = std::min(60, iters);
        for (int i = 0; i < cpu_w; ++i) step_cpu();
        std::vector<double> lat;
        lat.reserve(static_cast<size_t>(cpu_i));
        const auto wt0 = std::chrono::steady_clock::now();
        for (int i = 0; i < cpu_i; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            step_cpu();
            const auto t1 = std::chrono::steady_clock::now();
            lat.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wt0).count();
        std::copy(s0.h_out.get(), s0.h_out.get() + ref_out.size(), ref_out.begin());
        have_ref = true;
        std::sort(lat.begin(), lat.end());
        results.push_back({"cpu_preproc_eager", percentile(lat, 0.50), percentile(lat, 0.95),
                           static_cast<double>(cpu_i) / (wall_ms * 1e-3), wall_ms, 1.0});
    }

    // 2) Zero-copy uint8 H2D + Fused GPU preprocess/resize + TRT Eager + D2H
    if (should_run("zero_copy_gpu_eager")) {
        for (int i = 0; i < warmup; ++i) {
            enqueue_zero_copy_steps(s0, src_w, src_h, pre_cfg, err);
            cudaStreamSynchronize(s0.stream.get());
        }
        std::vector<double> lat;
        lat.reserve(static_cast<size_t>(iters));
        const auto wt0 = std::chrono::steady_clock::now();
        nvtx_push("zero_copy_gpu_eager");
        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            enqueue_zero_copy_steps(s0, src_w, src_h, pre_cfg, err);
            cudaStreamSynchronize(s0.stream.get());
            const auto t1 = std::chrono::steady_clock::now();
            lat.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        nvtx_pop();
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wt0).count();
        double cos_sim = 1.0;
        if (have_ref) {
            cos_sim = convnext_trt::compute_error_metrics(ref_out.data(), s0.h_out.get(), ref_out.size()).cosine_similarity;
        }
        std::sort(lat.begin(), lat.end());
        results.push_back({"zero_copy_gpu_eager", percentile(lat, 0.50), percentile(lat, 0.95),
                           static_cast<double>(iters) / (wall_ms * 1e-3), wall_ms, cos_sim});
    }

    // 3) Zero-copy full E2E captured in ONE single CUDA Graph
    if (should_run("zero_copy_single_graph")) {
        for (int i = 0; i < warmup; ++i) {
            cudaGraphLaunch(s0.full_graph.get(), s0.stream.get());
            cudaStreamSynchronize(s0.stream.get());
        }
        std::vector<double> lat;
        lat.reserve(static_cast<size_t>(iters));
        const auto wt0 = std::chrono::steady_clock::now();
        nvtx_push("zero_copy_single_graph");
        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            cudaGraphLaunch(s0.full_graph.get(), s0.stream.get());
            cudaStreamSynchronize(s0.stream.get());
            const auto t1 = std::chrono::steady_clock::now();
            lat.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        nvtx_pop();
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wt0).count();
        double cos_sim = 1.0;
        if (have_ref) {
            cos_sim = convnext_trt::compute_error_metrics(ref_out.data(), s0.h_out.get(), ref_out.size()).cosine_similarity;
        }
        std::sort(lat.begin(), lat.end());
        results.push_back({"zero_copy_single_graph", percentile(lat, 0.50), percentile(lat, 0.95),
                           static_cast<double>(iters) / (wall_ms * 1e-3), wall_ms, cos_sim});
    }

    // 4) Dual-Stream + Dual-Context + Dual-Graph Ping-Pong asynchronous overlap
    if (should_run("dual_stream_dual_ctx_graph")) {
        PipelineSlot* slots[2] = {&s0, &s1};
        for (int i = 0; i < warmup; ++i) {
            auto* sl = slots[i & 1];
            cudaEventSynchronize(sl->done_ev.get());
            cudaGraphLaunch(sl->full_graph.get(), sl->stream.get());
            cudaEventRecord(sl->done_ev.get(), sl->stream.get());
        }
        cudaStreamSynchronize(s0.stream.get());
        cudaStreamSynchronize(s1.stream.get());

        // Pipelined throughput (2 frames in flight, H2D/preprocess overlaps compute).
        const auto wt0 = std::chrono::steady_clock::now();
        nvtx_push("dual_stream_dual_ctx_graph");
        for (int i = 0; i < iters; ++i) {
            auto* sl = slots[i & 1];
            cudaEventSynchronize(sl->done_ev.get());
            cudaGraphLaunch(sl->full_graph.get(), sl->stream.get());
            cudaEventRecord(sl->done_ev.get(), sl->stream.get());
        }
        cudaStreamSynchronize(s0.stream.get());
        cudaStreamSynchronize(s1.stream.get());
        nvtx_pop();
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - wt0).count();
        const double fps = static_cast<double>(iters) / (wall_ms * 1e-3);
        const double avg_per_frame_ms = wall_ms / static_cast<double>(iters);
        double cos_sim = 1.0;
        if (have_ref) {
            cos_sim = convnext_trt::compute_error_metrics(ref_out.data(), s0.h_out.get(), ref_out.size()).cosine_similarity;
        }
        results.push_back({"dual_stream_dual_ctx_graph", avg_per_frame_ms, avg_per_frame_ms,
                           fps, wall_ms, cos_sim});
    }

    std::cout << std::fixed << std::setprecision(4)
              << "{\n"
              << "  \"src_resolution\": \"" << src_w << "x" << src_h << "\",\n"
              << "  \"dst_resolution\": \"" << dst_w << "x" << dst_h << "\",\n"
              << "  \"h2d_u8_kib\": " << (static_cast<double>(src_u8_bytes) / 1024.0) << ",\n"
              << "  \"h2d_fp32_kib\": " << (static_cast<double>(s0.d_in.bytes()) / 1024.0) << ",\n"
              << "  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        std::cout << "    {\"mode\": \"" << r.name
                  << "\", \"p50_ms\": " << r.p50_ms
                  << ", \"p95_ms\": " << r.p95_ms
                  << ", \"throughput_fps\": " << r.throughput_fps
                  << ", \"wall_ms\": " << r.wall_ms
                  << ", \"cosine_vs_cpu_eager\": " << std::setprecision(7) << r.cosine_vs_cpu_eager
                  << std::setprecision(4) << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
    return 0;
}
