#ifndef CONVNEXT_TRT_ENGINE_HPP_
#define CONVNEXT_TRT_ENGINE_HPP_

#include "cuda_raii.hpp"

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace convnext_trt {

enum class PrecisionMode {
    kFP32Strict,  // Strict FP32 with TF32 disabled.
    kFP16,
    kINT8_QDQ,    // Explicit Quantization Q/DQ graph (with FP16 fallback).
};

struct EngineBuildOptions {
    std::string onnx_path;
    PrecisionMode precision = PrecisionMode::kFP16;
    size_t workspace_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    bool detailed_profiling = false;

    // Optional Dynamic Batch Optimization Profile (min <= opt <= max).
    bool dynamic_batch = false;
    int min_batch = 1;
    int opt_batch = 8;
    int max_batch = 32;
    int spatial_h = 224;
    int spatial_w = 224;
};

struct TrtDeleter {
    template <typename T>
    void operator()(T* ptr) const noexcept {
        delete ptr;
    }
};

template <typename T>
using TrtUniquePtr = std::unique_ptr<T, TrtDeleter>;

class TrtEngine {
public:
    TrtEngine() = default;
    ~TrtEngine() = default;

    TrtEngine(const TrtEngine&) = delete;
    TrtEngine& operator=(const TrtEngine&) = delete;
    TrtEngine(TrtEngine&&) = delete;
    TrtEngine& operator=(TrtEngine&&) = delete;

    // Build engine from ONNX using modern TensorRT 10 APIs and save serialized plan if requested.
    bool build_from_onnx(
        const EngineBuildOptions& opts,
        const std::string& save_engine_path,
        double* out_build_seconds,
        std::string* out_error);

    // Deserialize a previously saved TensorRT plan file.
    bool load_engine(const std::string& engine_path, std::string* out_error);

    // Allocate device I/O buffers (sized for max_batch) and bind via setTensorAddress().
    bool allocate_io_and_bind(int max_batch, std::string* out_error);
    bool allocate_io_and_bind(std::string* out_error) { return allocate_io_and_bind(0, out_error); }

    // Set dynamic batch dimension on the default execution context (calls setInputShape).
    bool set_batch_size(int batch, std::string* out_error);

    // Copy host input buffer asynchronously (fp32, current batch size) to bound device input buffer.
    bool copy_input_async(const float* host_input, cudaStream_t stream, std::string* out_error);

    // Enqueue inference via modern TensorRT 10 enqueueV3().
    bool enqueue_eager(cudaStream_t stream, std::string* out_error);

    // Capture a single enqueueV3() launch into a CUDA Graph (ThreadLocal capture mode).
    bool capture_cuda_graph(cudaStream_t stream, std::string* out_error);

    // Replay the captured CUDA Graph on the specified stream.
    bool enqueue_graph(cudaStream_t stream, std::string* out_error);

    // Copy device output asynchronously to host buffer (float32, current batch size).
    bool copy_output_async(float* host_output, cudaStream_t stream, std::string* out_error);

    void destroy_cuda_graph() noexcept { graph_.reset(); }

    // Create an additional execution context sharing this engine's weights for multi-stream concurrency.
    TrtUniquePtr<nvinfer1::IExecutionContext> create_execution_context(std::string* out_error) const;

    nvinfer1::ICudaEngine* raw_engine() const noexcept { return engine_.get(); }
    bool is_dynamic_batch() const noexcept { return is_dynamic_batch_; }
    int current_batch() const noexcept { return current_batch_; }
    int spatial_h() const noexcept { return input_h_; }
    int spatial_w() const noexcept { return input_w_; }
    int input_c() const noexcept { return input_c_; }
    size_t output_per_sample() const noexcept { return output_per_sample_; }

    size_t engine_size_bytes() const noexcept { return engine_size_bytes_; }
    size_t input_numel() const noexcept { return input_numel_; }
    size_t output_numel() const noexcept { return output_numel_; }
    size_t input_bytes() const noexcept { return input_bytes_; }
    size_t output_bytes() const noexcept { return output_bytes_; }
    const std::string& input_name() const noexcept { return input_name_; }
    const std::string& output_name() const noexcept { return output_name_; }
    void* device_input() const noexcept { return dev_input_.get(); }
    void* device_output() const noexcept { return dev_output_.get(); }
    bool has_cuda_graph() const noexcept { return static_cast<bool>(graph_); }

private:
    bool inspect_io_tensors(std::string* out_error);
    bool create_context_and_bind(std::string* out_error);

    TrtUniquePtr<nvinfer1::IRuntime> runtime_;
    TrtUniquePtr<nvinfer1::ICudaEngine> engine_;
    TrtUniquePtr<nvinfer1::IExecutionContext> context_;

    std::string input_name_;
    std::string output_name_;
    nvinfer1::DataType input_dtype_ = nvinfer1::DataType::kFLOAT;
    nvinfer1::DataType output_dtype_ = nvinfer1::DataType::kFLOAT;

    bool is_dynamic_batch_ = false;
    int current_batch_ = 1;
    int allocated_max_batch_ = 1;
    int input_c_ = 3;
    int input_h_ = 224;
    int input_w_ = 224;
    size_t input_per_sample_ = 0;
    size_t output_per_sample_ = 0;

    size_t input_numel_ = 0;
    size_t output_numel_ = 0;
    size_t input_bytes_ = 0;
    size_t output_bytes_ = 0;
    size_t engine_size_bytes_ = 0;

    CudaDeviceBuffer<float> dev_input_;
    CudaDeviceBuffer<float> dev_output_;
    CudaGraphExec graph_;
};

}  // namespace convnext_trt

#endif  // CONVNEXT_TRT_ENGINE_HPP_
