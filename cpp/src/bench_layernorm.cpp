#include "cuda_raii.hpp"
#include "layernorm2d_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct StageSpec {
    const char* stage_name;
    int batch;
    int c;
    int h;
    int w;
};

double median_val(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    return (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

struct Row {
    std::string stage;
    int batch = 1;
    int c = 0;
    int h = 0;
    int w = 0;
    std::string dtype;
    std::string variant;
    std::string chosen_variant;
    double latency_us = 0.0;
    double eff_bw_gbs = 0.0;
    double occupancy_pct = 0.0;
    double working_set_mib = 0.0;
};

template <typename T>
bool bench_one(
    const StageSpec& st,
    convnext_trt::LayerNormVariant v,
    bool is_fp16,
    int warmup,
    int iters,
    cudaStream_t stream,
    Row& out_row) {
    using namespace convnext_trt;
    const size_t numel = static_cast<size_t>(st.batch) * st.c * st.h * st.w;
    const size_t bytes = numel * sizeof(T);
    const size_t param_bytes = static_cast<size_t>(st.c) * sizeof(T);
    // Ideal minimum traffic: read X + write Y + read gamma/beta.
    const double traffic_bytes = static_cast<double>(bytes * 2u + param_bytes * 2u);

    CudaDeviceBuffer<T> d_x, d_g, d_b, d_y;
    if (d_x.allocate(numel) != cudaSuccess || d_g.allocate(st.c) != cudaSuccess ||
        d_b.allocate(st.c) != cudaSuccess || d_y.allocate(numel) != cudaSuccess) {
        return false;
    }
    cudaMemsetAsync(d_x.get(), 0, bytes, stream);
    cudaMemsetAsync(d_g.get(), 0, param_bytes, stream);
    cudaMemsetAsync(d_b.get(), 0, param_bytes, stream);

    LayerNormVariant chosen = v;
    auto launch = [&]() -> cudaError_t {
        if constexpr (std::is_same_v<T, float>) {
            return launch_layernorm2d_fp32(
                v, d_x.get(), d_g.get(), d_b.get(), d_y.get(),
                st.batch, st.c, st.h, st.w, 1e-6f, stream, &chosen);
        } else {
            return launch_layernorm2d_fp16(
                v, d_x.get(), d_g.get(), d_b.get(), d_y.get(),
                st.batch, st.c, st.h, st.w, 1e-6f, stream, &chosen);
        }
    };

    for (int i = 0; i < warmup; ++i) {
        if (launch() != cudaSuccess) return false;
    }
    cudaStreamSynchronize(stream);

    CudaEvent ev0, ev1;
    ev0.create();
    ev1.create();
    const int kBatch = 10;
    std::vector<double> us_list;
    us_list.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(ev0.get(), stream);
        for (int b = 0; b < kBatch; ++b) {
            launch();
        }
        cudaEventRecord(ev1.get(), stream);
        cudaEventSynchronize(ev1.get());
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0.get(), ev1.get());
        us_list.push_back(static_cast<double>(ms) * 1000.0 / kBatch);
    }

    out_row.stage = st.stage_name;
    out_row.batch = st.batch;
    out_row.c = st.c;
    out_row.h = st.h;
    out_row.w = st.w;
    out_row.dtype = is_fp16 ? "FP16" : "FP32";
    out_row.variant = layernorm_variant_name(v);
    out_row.chosen_variant = layernorm_variant_name(chosen);
    out_row.latency_us = median_val(us_list);
    out_row.eff_bw_gbs = (traffic_bytes / (out_row.latency_us * 1e-6)) / 1e9;
    out_row.occupancy_pct = query_layernorm_occupancy_pct(chosen, is_fp16, st.c);
    out_row.working_set_mib = (traffic_bytes / (1024.0 * 1024.0));
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    int warmup = 30;
    int iters = 80;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--warmup" && i + 1 < argc) warmup = std::max(1, std::atoi(argv[++i]));
        else if (a == "--iters" && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
    }

    cudaDeviceProp prop{};
    int dev = 0;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(&prop, dev);
    int mem_clk_khz = 0;
    int bus_width = 0;
    cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, dev);
    const double peak_dram_gbs = 2.0 * static_cast<double>(mem_clk_khz) * 1e3 *
                                 (static_cast<double>(bus_width) / 8.0) / 1e9;

    convnext_trt::CudaStream stream;
    if (stream.create() != cudaSuccess) {
        std::cerr << "[ERROR] Stream creation failed.\n";
        return 1;
    }

    const std::vector<StageSpec> stages = {
        {"Stage1", 1, 96, 56, 56},
        {"Stage2", 1, 192, 28, 28},
        {"Stage3", 1, 384, 14, 14},
        {"Stage4", 1, 768, 7, 7},
        {"Stage1", 8, 96, 56, 56},
        {"Stage2", 8, 192, 28, 28},
        {"Stage3", 8, 384, 14, 14},
        {"Stage4", 8, 768, 7, 7},
    };
    const std::vector<convnext_trt::LayerNormVariant> variants = {
        convnext_trt::LayerNormVariant::kNaiveBlockPerPixelNchw,
        convnext_trt::LayerNormVariant::kCoalescedThreadPerPixelNchw,
        convnext_trt::LayerNormVariant::kTiledSmemNchw,
        convnext_trt::LayerNormVariant::kAutoNchw,
        convnext_trt::LayerNormVariant::kVec4NhwcRef,
    };

    std::vector<Row> rows;
    for (const auto& st : stages) {
        for (auto v : variants) {
            Row r32, r16;
            if (!bench_one<float>(st, v, false, warmup, iters, stream.get(), r32)) return 1;
            rows.push_back(r32);
            if (!bench_one<__half>(st, v, true, warmup, iters, stream.get(), r16)) return 1;
            rows.push_back(r16);
        }
    }

    std::cout << std::fixed << std::setprecision(3)
              << "{\n"
              << "  \"device\": {\n"
              << "    \"name\": \"" << prop.name << "\",\n"
              << "    \"sm_count\": " << prop.multiProcessorCount << ",\n"
              << "    \"l2_cache_mib\": " << (static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0)) << ",\n"
              << "    \"mem_bus_width_bits\": " << bus_width << ",\n"
              << "    \"mem_clock_khz\": " << mem_clk_khz << ",\n"
              << "    \"theoretical_dram_gbs\": " << peak_dram_gbs << "\n"
              << "  },\n"
              << "  \"results\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        std::cout << "    {\"stage\": \"" << r.stage << "\", \"batch\": " << r.batch
                  << ", \"c\": " << r.c << ", \"h\": " << r.h << ", \"w\": " << r.w
                  << ", \"dtype\": \"" << r.dtype << "\", \"variant\": \"" << r.variant
                  << "\", \"chosen\": \"" << r.chosen_variant
                  << "\", \"latency_us\": " << r.latency_us
                  << ", \"eff_bw_gbs\": " << r.eff_bw_gbs
                  << ", \"occupancy_pct\": " << r.occupancy_pct
                  << ", \"working_set_mib\": " << r.working_set_mib
                  << "}" << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
    return 0;
}
