#include "layernorm2d_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace convnext_trt {
namespace {

template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ float from_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half_rn(v);
}

// Online Welford accumulator kept in FP32 for numerical stability across large C.
struct WelfordData {
    float mean;
    float m2;
    int count;
};

__device__ __forceinline__ WelfordData welford_update(WelfordData acc, float val) {
    acc.count += 1;
    const float delta = val - acc.mean;
    acc.mean += delta / static_cast<float>(acc.count);
    const float delta2 = val - acc.mean;
    acc.m2 += delta * delta2;
    return acc;
}

__device__ __forceinline__ WelfordData welford_combine(WelfordData a, WelfordData b) {
    if (b.count == 0) {
        return a;
    }
    if (a.count == 0) {
        return b;
    }
    const int total = a.count + b.count;
    const float delta = b.mean - a.mean;
    const float ratio = static_cast<float>(b.count) / static_cast<float>(total);
    WelfordData out;
    out.mean = a.mean + delta * ratio;
    out.m2 = a.m2 + b.m2 + delta * delta * (static_cast<float>(a.count) * ratio);
    out.count = total;
    return out;
}

__device__ __forceinline__ WelfordData warp_reduce_welford(WelfordData val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        WelfordData other;
        other.mean = __shfl_down_sync(0xFFFFFFFFu, val.mean, offset);
        other.m2 = __shfl_down_sync(0xFFFFFFFFu, val.m2, offset);
        other.count = __shfl_down_sync(0xFFFFFFFFu, val.count, offset);
        val = welford_combine(val, other);
    }
    return val;
}

// -----------------------------------------------------------------------------
// Kernel A: Naive Block-per-Pixel NCHW (demonstrates strided global access cost)
// One block handles one (b, p) pixel; threads stride across C with step HW.
// Uses warp-shuffle + shared memory parallel Welford reduction.
// -----------------------------------------------------------------------------
template <typename T, int kBlockThreads>
__global__ void layernorm_naive_block_per_pixel_nchw_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gamma,
    const T* __restrict__ beta,
    T* __restrict__ y,
    int channels,
    int hw,
    float eps) {
    const int bp = static_cast<int>(blockIdx.x);
    const int b = bp / hw;
    const int p = bp - b * hw;
    const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(channels)) * static_cast<size_t>(hw) +
                        static_cast<size_t>(p);

    const int tid = static_cast<int>(threadIdx.x);
    WelfordData local{0.0f, 0.0f, 0};
    for (int c = tid; c < channels; c += kBlockThreads) {
        const float v = to_float<T>(x[base + static_cast<size_t>(c) * static_cast<size_t>(hw)]);
        local = welford_update(local, v);
    }

    local = warp_reduce_welford(local);

    constexpr int kWarps = kBlockThreads / 32;
    __shared__ float s_mean[kWarps];
    __shared__ float s_m2[kWarps];
    __shared__ int s_cnt[kWarps];
    __shared__ float s_final_mean;
    __shared__ float s_final_rstd;

    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (lane == 0) {
        s_mean[warp_id] = local.mean;
        s_m2[warp_id] = local.m2;
        s_cnt[warp_id] = local.count;
    }
    __syncthreads();

    if (warp_id == 0) {
        WelfordData w_acc{0.0f, 0.0f, 0};
        if (lane < kWarps) {
            w_acc.mean = s_mean[lane];
            w_acc.m2 = s_m2[lane];
            w_acc.count = s_cnt[lane];
        }
        w_acc = warp_reduce_welford(w_acc);
        if (lane == 0) {
            s_final_mean = w_acc.mean;
            const float var = w_acc.m2 / static_cast<float>(channels);
            s_final_rstd = rsqrtf(var + eps);
        }
    }
    __syncthreads();

    const float mean = s_final_mean;
    const float rstd = s_final_rstd;
    for (int c = tid; c < channels; c += kBlockThreads) {
        const size_t idx = base + static_cast<size_t>(c) * static_cast<size_t>(hw);
        const float v = to_float<T>(x[idx]);
        const float g = to_float<T>(gamma[c]);
        const float bt = to_float<T>(beta[c]);
        y[idx] = from_float<T>((v - mean) * rstd * g + bt);
    }
}

// -----------------------------------------------------------------------------
// Kernel B: Coalesced Thread-per-Pixel NCHW (register Welford)
// Adjacent threads handle adjacent spatial positions p -> 100% coalesced DRAM.
// High efficiency at large HW (Stage 1/2), but under-occupies SMs at small HW.
// -----------------------------------------------------------------------------
template <typename T>
__global__ void layernorm_coalesced_thread_per_pixel_nchw_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gamma,
    const T* __restrict__ beta,
    T* __restrict__ y,
    int channels,
    int hw,
    int total_pixels,
    float eps) {
    const int bp = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (bp >= total_pixels) {
        return;
    }
    const int b = bp / hw;
    const int p = bp - b * hw;
    const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(channels)) * static_cast<size_t>(hw) +
                        static_cast<size_t>(p);

    WelfordData acc{0.0f, 0.0f, 0};
    for (int c = 0; c < channels; ++c) {
        const float v = to_float<T>(x[base + static_cast<size_t>(c) * static_cast<size_t>(hw)]);
        acc = welford_update(acc, v);
    }
    const float mean = acc.mean;
    const float rstd = rsqrtf(acc.m2 / static_cast<float>(channels) + eps);

    for (int c = 0; c < channels; ++c) {
        const size_t idx = base + static_cast<size_t>(c) * static_cast<size_t>(hw);
        const float v = to_float<T>(x[idx]);
        const float g = to_float<T>(gamma[c]);
        const float bt = to_float<T>(beta[c]);
        y[idx] = from_float<T>((v - mean) * rstd * g + bt);
    }
}

// -----------------------------------------------------------------------------
// Kernel C: 2D Shared Memory Tiled + Bank-Conflict-Free Padding + Warp Shuffle
// Each block owns TILE_P = 32 contiguous spatial pixels (1 full warp width) and
// deploys TILE_ROWS = 8 warps cooperating along channels C:
//   - All global loads/stores along tx=0..31 are 100% coalesced.
//   - Partial Welford stats land in padded smem[32][TILE_ROWS + 1] (no bank conflict).
//   - Warp 0 transposes into lane-local reduction and runs __shfl_down_sync across
//     the 8-thread channel group for each pixel.
//   - When C <= 128, a single-pass shared-memory cache [C][33] avoids re-reading x.
// -----------------------------------------------------------------------------
template <typename T, int kTileP, int kTileRows, bool kCacheInSmem>
__global__ void layernorm_tiled_smem_nchw_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gamma,
    const T* __restrict__ beta,
    T* __restrict__ y,
    int channels,
    int hw,
    int total_pixels,
    float eps) {
    const int tx = static_cast<int>(threadIdx.x);  // 0..31 (pixel within tile)
    const int ty = static_cast<int>(threadIdx.y);  // 0..kTileRows-1 (channel group)
    const int bp = static_cast<int>(blockIdx.x) * kTileP + tx;
    const bool valid = (bp < total_pixels);
    const int b = valid ? (bp / hw) : 0;
    const int p = valid ? (bp - b * hw) : 0;
    const size_t base = (static_cast<size_t>(b) * static_cast<size_t>(channels)) * static_cast<size_t>(hw) +
                        static_cast<size_t>(p);

    // Optional single-pass cache for small C (Stage 1: C=96 -> 96*33*4 = 12.7 KB).
    __shared__ float s_x[kCacheInSmem ? 128 : 1][kCacheInSmem ? (kTileP + 1) : 1];

    WelfordData local{0.0f, 0.0f, 0};
    if (valid) {
        for (int c = ty; c < channels; c += kTileRows) {
            const float v = to_float<T>(x[base + static_cast<size_t>(c) * static_cast<size_t>(hw)]);
            if constexpr (kCacheInSmem) {
                s_x[c][tx] = v;
            }
            local = welford_update(local, v);
        }
    }

    // +1 padding along inner dimension eliminates 32-way bank conflicts during transpose.
    __shared__ float s_mean[kTileP][kTileRows + 1];
    __shared__ float s_m2[kTileP][kTileRows + 1];
    __shared__ int s_cnt[kTileP][kTileRows + 1];
    __shared__ float s_out_mean[kTileP];
    __shared__ float s_out_rstd[kTileP];

    s_mean[tx][ty] = local.mean;
    s_m2[tx][ty] = local.m2;
    s_cnt[tx][ty] = local.count;
    __syncthreads();

    // Parallel Welford warp-shuffle reduction: each warp handles (32 / kTileRows) pixels.
    // With kTileRows == 8, 4 pixels reduce concurrently inside one 32-lane warp.
    const int flat_tid = ty * kTileP + tx;
    if (flat_tid < kTileP * kTileRows) {
        const int pix = flat_tid / kTileRows;
        const int grp = flat_tid % kTileRows;
        WelfordData acc;
        acc.mean = s_mean[pix][grp];
        acc.m2 = s_m2[pix][grp];
        acc.count = s_cnt[pix][grp];

        // Tree reduction inside each kTileRows-wide subgroup via __shfl_down_sync.
        for (int offset = kTileRows / 2; offset > 0; offset >>= 1) {
            WelfordData other;
            other.mean = __shfl_down_sync(0xFFFFFFFFu, acc.mean, offset);
            other.m2 = __shfl_down_sync(0xFFFFFFFFu, acc.m2, offset);
            other.count = __shfl_down_sync(0xFFFFFFFFu, acc.count, offset);
            acc = welford_combine(acc, other);
        }
        if (grp == 0) {
            s_out_mean[pix] = acc.mean;
            s_out_rstd[pix] = rsqrtf(acc.m2 / static_cast<float>(channels) + eps);
        }
    }
    __syncthreads();

    if (valid) {
        const float mean = s_out_mean[tx];
        const float rstd = s_out_rstd[tx];
        for (int c = ty; c < channels; c += kTileRows) {
            const size_t idx = base + static_cast<size_t>(c) * static_cast<size_t>(hw);
            const float v = kCacheInSmem ? s_x[c][tx] : to_float<T>(x[idx]);
            const float g = to_float<T>(gamma[c]);
            const float bt = to_float<T>(beta[c]);
            y[idx] = from_float<T>((v - mean) * rstd * g + bt);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel D: Vectorized NHWC Reference (float4 for FP32, uint2/4xhalf for FP16)
// Quantifies the hardware roofline advantage of NHWC contiguous channel layout.
// -----------------------------------------------------------------------------
template <typename T, int kBlockThreads>
__global__ void layernorm_vec4_nhwc_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gamma,
    const T* __restrict__ beta,
    T* __restrict__ y,
    int channels,
    float eps) {
    const int pixel = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int vec_c = channels >> 2;
    const size_t pix_off = static_cast<size_t>(pixel) * static_cast<size_t>(channels);

    WelfordData local{0.0f, 0.0f, 0};
    if constexpr (std::is_same_v<T, float>) {
        const float4* xv = reinterpret_cast<const float4*>(x + pix_off);
        for (int i = tid; i < vec_c; i += kBlockThreads) {
            const float4 v = xv[i];
            local = welford_update(local, v.x);
            local = welford_update(local, v.y);
            local = welford_update(local, v.z);
            local = welford_update(local, v.w);
        }
    } else {
        const uint2* xv = reinterpret_cast<const uint2*>(x + pix_off);
        for (int i = tid; i < vec_c; i += kBlockThreads) {
            const uint2 raw = xv[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            const float2 f0 = __half22float2(h2[0]);
            const float2 f1 = __half22float2(h2[1]);
            local = welford_update(local, f0.x);
            local = welford_update(local, f0.y);
            local = welford_update(local, f1.x);
            local = welford_update(local, f1.y);
        }
    }

    local = warp_reduce_welford(local);

    constexpr int kWarps = kBlockThreads / 32;
    __shared__ float s_mean[kWarps];
    __shared__ float s_m2[kWarps];
    __shared__ int s_cnt[kWarps];
    __shared__ float s_final_mean;
    __shared__ float s_final_rstd;

    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    if (lane == 0) {
        s_mean[warp_id] = local.mean;
        s_m2[warp_id] = local.m2;
        s_cnt[warp_id] = local.count;
    }
    __syncthreads();

    if (warp_id == 0) {
        WelfordData acc{0.0f, 0.0f, 0};
        if (lane < kWarps) {
            acc.mean = s_mean[lane];
            acc.m2 = s_m2[lane];
            acc.count = s_cnt[lane];
        }
        acc = warp_reduce_welford(acc);
        if (lane == 0) {
            s_final_mean = acc.mean;
            s_final_rstd = rsqrtf(acc.m2 / static_cast<float>(channels) + eps);
        }
    }
    __syncthreads();

    const float mean = s_final_mean;
    const float rstd = s_final_rstd;

    if constexpr (std::is_same_v<T, float>) {
        const float4* xv = reinterpret_cast<const float4*>(x + pix_off);
        const float4* gv = reinterpret_cast<const float4*>(gamma);
        const float4* bv = reinterpret_cast<const float4*>(beta);
        float4* yv = reinterpret_cast<float4*>(y + pix_off);
        for (int i = tid; i < vec_c; i += kBlockThreads) {
            const float4 v = xv[i];
            const float4 g = gv[i];
            const float4 b = bv[i];
            float4 out;
            out.x = (v.x - mean) * rstd * g.x + b.x;
            out.y = (v.y - mean) * rstd * g.y + b.y;
            out.z = (v.z - mean) * rstd * g.z + b.z;
            out.w = (v.w - mean) * rstd * g.w + b.w;
            yv[i] = out;
        }
    } else {
        const uint2* xv = reinterpret_cast<const uint2*>(x + pix_off);
        const uint2* gv = reinterpret_cast<const uint2*>(gamma);
        const uint2* bv = reinterpret_cast<const uint2*>(beta);
        uint2* yv = reinterpret_cast<uint2*>(y + pix_off);
        for (int i = tid; i < vec_c; i += kBlockThreads) {
            const uint2 xr = xv[i];
            const uint2 gr = gv[i];
            const uint2 br = bv[i];
            const __half2* xh = reinterpret_cast<const __half2*>(&xr);
            const __half2* gh = reinterpret_cast<const __half2*>(&gr);
            const __half2* bh = reinterpret_cast<const __half2*>(&br);
            const float2 xf0 = __half22float2(xh[0]);
            const float2 xf1 = __half22float2(xh[1]);
            const float2 gf0 = __half22float2(gh[0]);
            const float2 gf1 = __half22float2(gh[1]);
            const float2 bf0 = __half22float2(bh[0]);
            const float2 bf1 = __half22float2(bh[1]);
            uint2 out;
            __half2* oh = reinterpret_cast<__half2*>(&out);
            oh[0] = __floats2half2_rn((xf0.x - mean) * rstd * gf0.x + bf0.x,
                                      (xf0.y - mean) * rstd * gf0.y + bf0.y);
            oh[1] = __floats2half2_rn((xf1.x - mean) * rstd * gf1.x + bf1.x,
                                      (xf1.y - mean) * rstd * gf1.y + bf1.y);
            yv[i] = out;
        }
    }
}

LayerNormVariant select_auto_nchw_variant(int total_pixels, int channels, int sm_count) {
    // At very small spatial counts with wide channels (e.g., B=1 Stage 4: 49x768),
    // 1-block-per-pixel exposes full SM parallelism across all SMs.
    if (total_pixels < sm_count * 4 && channels >= 256) {
        return LayerNormVariant::kNaiveBlockPerPixelNchw;
    }
    // Use 2D padded shared-memory tiled kernel whenever blocks saturate SMs.
    return LayerNormVariant::kTiledSmemNchw;
}

template <typename T>
cudaError_t launch_impl(
    LayerNormVariant variant,
    const T* x_dev,
    const T* gamma_dev,
    const T* beta_dev,
    T* y_dev,
    int batch,
    int channels,
    int height,
    int width,
    float eps,
    cudaStream_t stream,
    LayerNormVariant* out_chosen_variant) {
    if (!x_dev || !gamma_dev || !beta_dev || !y_dev || batch <= 0 || channels <= 0 ||
        height <= 0 || width <= 0) {
        return cudaErrorInvalidValue;
    }
    const int hw = height * width;
    const int total_pixels = batch * hw;

    LayerNormVariant chosen = variant;
    if (variant == LayerNormVariant::kAutoNchw) {
        static int cached_sm_count = 0;
        if (cached_sm_count == 0) {
            int dev = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&cached_sm_count, cudaDevAttrMultiProcessorCount, dev);
            if (cached_sm_count <= 0) {
                cached_sm_count = 24;
            }
        }
        chosen = select_auto_nchw_variant(total_pixels, channels, cached_sm_count);
    }
    if (out_chosen_variant != nullptr) {
        *out_chosen_variant = chosen;
    }

    switch (chosen) {
        case LayerNormVariant::kNaiveBlockPerPixelNchw: {
            constexpr int kThreads = 128;
            layernorm_naive_block_per_pixel_nchw_kernel<T, kThreads>
                <<<total_pixels, kThreads, 0, stream>>>(x_dev, gamma_dev, beta_dev, y_dev, channels, hw, eps);
            return cudaGetLastError();
        }
        case LayerNormVariant::kCoalescedThreadPerPixelNchw: {
            constexpr int kThreads = 128;
            const int grid = (total_pixels + kThreads - 1) / kThreads;
            layernorm_coalesced_thread_per_pixel_nchw_kernel<T>
                <<<grid, kThreads, 0, stream>>>(x_dev, gamma_dev, beta_dev, y_dev, channels, hw, total_pixels, eps);
            return cudaGetLastError();
        }
        case LayerNormVariant::kTiledSmemNchw: {
            constexpr int kTileP = 32;
            constexpr int kTileRows = 8;
            const int grid = (total_pixels + kTileP - 1) / kTileP;
            const dim3 block(kTileP, kTileRows, 1);
            if (channels <= 128) {
                layernorm_tiled_smem_nchw_kernel<T, kTileP, kTileRows, true>
                    <<<grid, block, 0, stream>>>(x_dev, gamma_dev, beta_dev, y_dev, channels, hw, total_pixels, eps);
            } else {
                layernorm_tiled_smem_nchw_kernel<T, kTileP, kTileRows, false>
                    <<<grid, block, 0, stream>>>(x_dev, gamma_dev, beta_dev, y_dev, channels, hw, total_pixels, eps);
            }
            return cudaGetLastError();
        }
        case LayerNormVariant::kVec4NhwcRef: {
            if ((channels % 4) != 0) {
                return cudaErrorInvalidValue;
            }
            constexpr int kThreads = 128;
            layernorm_vec4_nhwc_kernel<T, kThreads>
                <<<total_pixels, kThreads, 0, stream>>>(x_dev, gamma_dev, beta_dev, y_dev, channels, eps);
            return cudaGetLastError();
        }
        default:
            return cudaErrorInvalidValue;
    }
}

template <typename T>
double query_occ_impl(LayerNormVariant variant, int channels) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.maxThreadsPerMultiProcessor <= 0) {
        return 0.0;
    }
    int blocks_per_sm = 0;
    int block_threads = 128;
    switch (variant) {
        case LayerNormVariant::kNaiveBlockPerPixelNchw:
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks_per_sm, layernorm_naive_block_per_pixel_nchw_kernel<T, 128>, 128, 0);
            block_threads = 128;
            break;
        case LayerNormVariant::kCoalescedThreadPerPixelNchw:
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks_per_sm, layernorm_coalesced_thread_per_pixel_nchw_kernel<T>, 128, 0);
            block_threads = 128;
            break;
        case LayerNormVariant::kTiledSmemNchw:
            block_threads = 32 * 8;
            if (channels <= 128) {
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &blocks_per_sm, layernorm_tiled_smem_nchw_kernel<T, 32, 8, true>, block_threads, 0);
            } else {
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &blocks_per_sm, layernorm_tiled_smem_nchw_kernel<T, 32, 8, false>, block_threads, 0);
            }
            break;
        case LayerNormVariant::kVec4NhwcRef:
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks_per_sm, layernorm_vec4_nhwc_kernel<T, 128>, 128, 0);
            block_threads = 128;
            break;
        default:
            return 0.0;
    }
    const int active_threads = blocks_per_sm * block_threads;
    return 100.0 * static_cast<double>(active_threads) /
           static_cast<double>(prop.maxThreadsPerMultiProcessor);
}

}  // namespace

cudaError_t launch_layernorm2d_fp32(
    LayerNormVariant variant,
    const float* x_dev,
    const float* gamma_dev,
    const float* beta_dev,
    float* y_dev,
    int batch,
    int channels,
    int height,
    int width,
    float eps,
    cudaStream_t stream,
    LayerNormVariant* out_chosen_variant) {
    return launch_impl<float>(
        variant, x_dev, gamma_dev, beta_dev, y_dev, batch, channels, height, width, eps, stream, out_chosen_variant);
}

cudaError_t launch_layernorm2d_fp16(
    LayerNormVariant variant,
    const __half* x_dev,
    const __half* gamma_dev,
    const __half* beta_dev,
    __half* y_dev,
    int batch,
    int channels,
    int height,
    int width,
    float eps,
    cudaStream_t stream,
    LayerNormVariant* out_chosen_variant) {
    return launch_impl<__half>(
        variant, x_dev, gamma_dev, beta_dev, y_dev, batch, channels, height, width, eps, stream, out_chosen_variant);
}

double query_layernorm_occupancy_pct(LayerNormVariant variant, bool is_fp16, int channels) {
    return is_fp16 ? query_occ_impl<__half>(variant, channels) : query_occ_impl<float>(variant, channels);
}

const char* layernorm_variant_name(LayerNormVariant variant) noexcept {
    switch (variant) {
        case LayerNormVariant::kNaiveBlockPerPixelNchw:
            return "naive_block_per_pixel_nchw";
        case LayerNormVariant::kCoalescedThreadPerPixelNchw:
            return "coalesced_thread_per_pixel_nchw";
        case LayerNormVariant::kTiledSmemNchw:
            return "tiled_smem_nchw";
        case LayerNormVariant::kAutoNchw:
            return "auto_nchw";
        case LayerNormVariant::kVec4NhwcRef:
            return "vec4_nhwc_ref";
        default:
            return "unknown";
    }
}

}  // namespace convnext_trt
