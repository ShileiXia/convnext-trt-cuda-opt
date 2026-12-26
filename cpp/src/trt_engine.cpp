#include "trt_engine.hpp"

#include <NvOnnxParser.h>

#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

namespace convnext_trt {
namespace {

class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TRT] " << msg << "\n";
        }
    }
};

TrtLogger& get_logger() {
    static TrtLogger logger;
    return logger;
}

bool write_binary_file(const std::string& path, const void* data, size_t bytes, std::string* err) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "Failed to open engine output file: " + path;
        return false;
    }
    ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!ofs) {
        if (err) *err = "Failed to write serialized engine bytes to: " + path;
        return false;
    }
    return true;
}

bool read_binary_file(const std::string& path, std::vector<uint8_t>& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open engine file: " + path;
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        if (err) *err = "Engine file is empty: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        if (err) *err = "Failed to read engine file: " + path;
        return false;
    }
    return true;
}

size_t compute_per_sample_numel(const nvinfer1::Dims& dims) noexcept {
    if (dims.nbDims <= 1) {
        return 0;
    }
    size_t n = 1;
    for (int i = 1; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) {
            return 0;
        }
        n *= static_cast<size_t>(dims.d[i]);
    }
    return n;
}

}  // namespace

bool TrtEngine::build_from_onnx(
    const EngineBuildOptions& opts,
    const std::string& save_engine_path,
    double* out_build_seconds,
    std::string* out_error) {
    graph_.reset();
    dev_input_.reset();
    dev_output_.reset();
    context_.reset();
    engine_.reset();
    runtime_.reset();

    const auto t0 = std::chrono::steady_clock::now();

    TrtUniquePtr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(get_logger()));
    if (!builder) {
        if (out_error) *out_error = "createInferBuilder failed.";
        return false;
    }

    // TensorRT 10 defaults to explicit-batch networks (flag value 0).
    TrtUniquePtr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
    if (!network) {
        if (out_error) *out_error = "createNetworkV2 failed.";
        return false;
    }

    TrtUniquePtr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, get_logger()));
    if (!parser) {
        if (out_error) *out_error = "createParser failed.";
        return false;
    }

    if (!parser->parseFromFile(opts.onnx_path.c_str(),
                               static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        if (out_error) {
            std::ostringstream oss;
            oss << "ONNX parse failed for " << opts.onnx_path;
            for (int i = 0; i < parser->getNbErrors(); ++i) {
                oss << " | " << parser->getError(i)->desc();
            }
            *out_error = oss.str();
        }
        return false;
    }

    TrtUniquePtr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    if (!config) {
        if (out_error) *out_error = "createBuilderConfig failed.";
        return false;
    }

    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, opts.workspace_bytes);
    if (opts.detailed_profiling) {
        config->setProfilingVerbosity(nvinfer1::ProfilingVerbosity::kDETAILED);
    }

    // Configure dynamic batch optimization profile if requested or if input dim 0 is dynamic.
    nvinfer1::ITensor* in_tensor = network->getInput(0);
    if (in_tensor != nullptr) {
        const nvinfer1::Dims in_dims = in_tensor->getDimensions();
        if (opts.dynamic_batch || (in_dims.nbDims == 4 && in_dims.d[0] == -1)) {
            nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
            if (!profile) {
                if (out_error) *out_error = "createOptimizationProfile failed.";
                return false;
            }
            const int c = (in_dims.nbDims == 4 && in_dims.d[1] > 0) ? static_cast<int>(in_dims.d[1]) : 3;
            const int h = (in_dims.nbDims == 4 && in_dims.d[2] > 0) ? static_cast<int>(in_dims.d[2]) : opts.spatial_h;
            const int w = (in_dims.nbDims == 4 && in_dims.d[3] > 0) ? static_cast<int>(in_dims.d[3]) : opts.spatial_w;

            profile->setDimensions(in_tensor->getName(), nvinfer1::OptProfileSelector::kMIN,
                                   nvinfer1::Dims4{opts.min_batch, c, h, w});
            profile->setDimensions(in_tensor->getName(), nvinfer1::OptProfileSelector::kOPT,
                                   nvinfer1::Dims4{opts.opt_batch, c, h, w});
            profile->setDimensions(in_tensor->getName(), nvinfer1::OptProfileSelector::kMAX,
                                   nvinfer1::Dims4{opts.max_batch, c, h, w});
            config->addOptimizationProfile(profile);
        }
    }

    switch (opts.precision) {
        case PrecisionMode::kFP32Strict:
            config->clearFlag(nvinfer1::BuilderFlag::kTF32);
            break;
        case PrecisionMode::kFP16:
            config->setFlag(nvinfer1::BuilderFlag::kFP16);
            break;
        case PrecisionMode::kINT8_QDQ:
            config->setFlag(nvinfer1::BuilderFlag::kINT8);
            config->setFlag(nvinfer1::BuilderFlag::kFP16);
            break;
    }

    TrtUniquePtr<nvinfer1::IHostMemory> serialized(builder->buildSerializedNetwork(*network, *config));
    if (!serialized || serialized->size() == 0) {
        if (out_error) *out_error = "buildSerializedNetwork returned empty plan.";
        return false;
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (out_build_seconds != nullptr) {
        *out_build_seconds = std::chrono::duration<double>(t1 - t0).count();
    }

    engine_size_bytes_ = serialized->size();
    if (!save_engine_path.empty()) {
        if (!write_binary_file(save_engine_path, serialized->data(), serialized->size(), out_error)) {
            return false;
        }
    }

    runtime_.reset(nvinfer1::createInferRuntime(get_logger()));
    if (!runtime_) {
        if (out_error) *out_error = "createInferRuntime failed.";
        return false;
    }

    engine_.reset(runtime_->deserializeCudaEngine(serialized->data(), serialized->size()));
    if (!engine_) {
        if (out_error) *out_error = "deserializeCudaEngine failed after build.";
        return false;
    }

    return create_context_and_bind(out_error);
}

bool TrtEngine::load_engine(const std::string& engine_path, std::string* out_error) {
    graph_.reset();
    dev_input_.reset();
    dev_output_.reset();
    context_.reset();
    engine_.reset();
    runtime_.reset();

    std::vector<uint8_t> bytes;
    if (!read_binary_file(engine_path, bytes, out_error)) {
        return false;
    }
    engine_size_bytes_ = bytes.size();

    runtime_.reset(nvinfer1::createInferRuntime(get_logger()));
    if (!runtime_) {
        if (out_error) *out_error = "createInferRuntime failed.";
        return false;
    }

    engine_.reset(runtime_->deserializeCudaEngine(bytes.data(), bytes.size()));
    if (!engine_) {
        if (out_error) *out_error = "deserializeCudaEngine failed for: " + engine_path;
        return false;
    }

    return create_context_and_bind(out_error);
}

bool TrtEngine::inspect_io_tensors(std::string* out_error) {
    input_name_.clear();
    output_name_.clear();
    is_dynamic_batch_ = false;

    const int32_t nb = engine_->getNbIOTensors();
    for (int32_t i = 0; i < nb; ++i) {
        const char* name = engine_->getIOTensorName(i);
        const nvinfer1::TensorIOMode mode = engine_->getTensorIOMode(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT && input_name_.empty()) {
            input_name_ = name;
            input_dtype_ = engine_->getTensorDataType(name);
            const nvinfer1::Dims dims = engine_->getTensorShape(name);
            if (dims.nbDims == 4) {
                is_dynamic_batch_ = (dims.d[0] == -1);
                current_batch_ = is_dynamic_batch_ ? 1 : static_cast<int>(dims.d[0]);
                input_c_ = static_cast<int>(dims.d[1]);
                input_h_ = static_cast<int>(dims.d[2]);
                input_w_ = static_cast<int>(dims.d[3]);
            }
            input_per_sample_ = compute_per_sample_numel(dims);
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT && output_name_.empty()) {
            output_name_ = name;
            output_dtype_ = engine_->getTensorDataType(name);
            const nvinfer1::Dims dims = engine_->getTensorShape(name);
            output_per_sample_ = compute_per_sample_numel(dims);
        }
    }

    if (input_name_.empty() || output_name_.empty() ||
        input_per_sample_ == 0 || output_per_sample_ == 0) {
        if (out_error) *out_error = "Engine must expose valid static spatial input/output tensors.";
        return false;
    }
    if (input_dtype_ != nvinfer1::DataType::kFLOAT || output_dtype_ != nvinfer1::DataType::kFLOAT) {
        if (out_error) *out_error = "Expected FP32 I/O bindings for parity benchmarking.";
        return false;
    }

    input_numel_ = static_cast<size_t>(current_batch_) * input_per_sample_;
    output_numel_ = static_cast<size_t>(current_batch_) * output_per_sample_;
    input_bytes_ = input_numel_ * sizeof(float);
    output_bytes_ = output_numel_ * sizeof(float);
    return true;
}

bool TrtEngine::create_context_and_bind(std::string* out_error) {
    if (!inspect_io_tensors(out_error)) {
        return false;
    }
    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        if (out_error) *out_error = "createExecutionContext failed.";
        return false;
    }
    if (is_dynamic_batch_) {
        const nvinfer1::Dims4 d{current_batch_, input_c_, input_h_, input_w_};
        if (!context_->setInputShape(input_name_.c_str(), d)) {
            if (out_error) *out_error = "Initial setInputShape failed for dynamic batch engine.";
            return false;
        }
    }
    return true;
}

bool TrtEngine::allocate_io_and_bind(int max_batch, std::string* out_error) {
    if (!context_) {
        if (out_error) *out_error = "Engine context not initialized.";
        return false;
    }
    const int alloc_b = (max_batch > 0) ? max_batch : current_batch_;
    if (!is_dynamic_batch_ && alloc_b != current_batch_) {
        if (out_error) *out_error = "Requested max_batch does not match static engine batch.";
        return false;
    }
    allocated_max_batch_ = alloc_b;

    const size_t max_in = static_cast<size_t>(alloc_b) * input_per_sample_;
    const size_t max_out = static_cast<size_t>(alloc_b) * output_per_sample_;

    cudaError_t err = dev_input_.allocate(max_in);
    if (err != cudaSuccess) {
        if (out_error) *out_error = std::string("cudaMalloc(input) failed: ") + cudaGetErrorString(err);
        return false;
    }
    err = dev_output_.allocate(max_out);
    if (err != cudaSuccess) {
        dev_input_.reset();
        if (out_error) *out_error = std::string("cudaMalloc(output) failed: ") + cudaGetErrorString(err);
        return false;
    }

    if (!context_->setTensorAddress(input_name_.c_str(), dev_input_.get()) ||
        !context_->setTensorAddress(output_name_.c_str(), dev_output_.get())) {
        if (out_error) *out_error = "setTensorAddress failed.";
        return false;
    }
    return true;
}

bool TrtEngine::set_batch_size(int batch, std::string* out_error) {
    if (!context_ || batch <= 0) {
        if (out_error) *out_error = "Invalid batch size or uninitialized context.";
        return false;
    }
    if (batch > allocated_max_batch_) {
        if (out_error) *out_error = "Batch size exceeds allocated device I/O buffer capacity.";
        return false;
    }
    if (!is_dynamic_batch_ && batch != current_batch_) {
        if (out_error) *out_error = "Cannot change batch size on a static TensorRT engine.";
        return false;
    }
    if (is_dynamic_batch_) {
        const nvinfer1::Dims4 dims{batch, input_c_, input_h_, input_w_};
        if (!context_->setInputShape(input_name_.c_str(), dims)) {
            if (out_error) *out_error = "context_->setInputShape failed.";
            return false;
        }
    }
    current_batch_ = batch;
    input_numel_ = static_cast<size_t>(batch) * input_per_sample_;
    output_numel_ = static_cast<size_t>(batch) * output_per_sample_;
    input_bytes_ = input_numel_ * sizeof(float);
    output_bytes_ = output_numel_ * sizeof(float);
    graph_.reset();  // Existing graph is bound to previous batch dimensions.
    return true;
}

bool TrtEngine::copy_input_async(const float* host_input, cudaStream_t stream, std::string* out_error) {
    const cudaError_t err =
        cudaMemcpyAsync(dev_input_.get(), host_input, input_bytes_, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        if (out_error) *out_error = std::string("cudaMemcpyAsync H2D failed: ") + cudaGetErrorString(err);
        return false;
    }
    return true;
}

bool TrtEngine::enqueue_eager(cudaStream_t stream, std::string* out_error) {
    if (!context_->enqueueV3(stream)) {
        if (out_error) *out_error = "TensorRT 10 enqueueV3 failed.";
        return false;
    }
    return true;
}

bool TrtEngine::capture_cuda_graph(cudaStream_t stream, std::string* out_error) {
    graph_.reset();

    // Prime execution context once before graph capture so deferred allocations complete.
    if (!enqueue_eager(stream, out_error)) {
        return false;
    }
    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        if (out_error) *out_error = std::string("Warmup sync before capture failed: ") + cudaGetErrorString(err);
        return false;
    }

    // Use ThreadLocal capture mode for multi-stream / multi-threaded safety.
    err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        if (out_error) *out_error = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(err);
        return false;
    }

    const bool ok = context_->enqueueV3(stream);
    cudaGraph_t raw_graph = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(stream, &raw_graph);
    if (!ok || end_err != cudaSuccess || raw_graph == nullptr) {
        if (raw_graph != nullptr) cudaGraphDestroy(raw_graph);
        if (out_error) *out_error = std::string("CUDA Graph capture failed: ") + cudaGetErrorString(end_err);
        return false;
    }

    cudaGraphExec_t raw_exec = nullptr;
    // Modern CUDA 12 three-argument cudaGraphInstantiate signature.
    err = cudaGraphInstantiate(&raw_exec, raw_graph, 0);
    if (err != cudaSuccess || raw_exec == nullptr) {
        cudaGraphDestroy(raw_graph);
        if (out_error) *out_error = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(err);
        return false;
    }
    graph_.set(raw_graph, raw_exec);
    return true;
}

bool TrtEngine::enqueue_graph(cudaStream_t stream, std::string* out_error) {
    if (!graph_) {
        if (out_error) *out_error = "CUDA Graph has not been captured.";
        return false;
    }
    const cudaError_t err = cudaGraphLaunch(graph_.get(), stream);
    if (err != cudaSuccess) {
        if (out_error) *out_error = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(err);
        return false;
    }
    return true;
}

bool TrtEngine::copy_output_async(float* host_output, cudaStream_t stream, std::string* out_error) {
    const cudaError_t err =
        cudaMemcpyAsync(host_output, dev_output_.get(), output_bytes_, cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) {
        if (out_error) *out_error = std::string("cudaMemcpyAsync D2H failed: ") + cudaGetErrorString(err);
        return false;
    }
    return true;
}

TrtUniquePtr<nvinfer1::IExecutionContext> TrtEngine::create_execution_context(std::string* out_error) const {
    if (!engine_) {
        if (out_error) *out_error = "Engine not loaded.";
        return nullptr;
    }
    TrtUniquePtr<nvinfer1::IExecutionContext> ctx(engine_->createExecutionContext());
    if (!ctx && out_error) {
        *out_error = "createExecutionContext failed.";
    }
    return ctx;
}

}  // namespace convnext_trt
