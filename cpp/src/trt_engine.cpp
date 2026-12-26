#include "trt_engine.hpp"

#include <NvOnnxParser.h>

#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>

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

size_t dtype_size(nvinfer1::DataType dt) noexcept {
    switch (dt) {
        case nvinfer1::DataType::kFLOAT:
            return 4;
        case nvinfer1::DataType::kHALF:
        case nvinfer1::DataType::kBF16:
            return 2;
        case nvinfer1::DataType::kINT8:
        case nvinfer1::DataType::kUINT8:
        case nvinfer1::DataType::kFP8:
        case nvinfer1::DataType::kBOOL:
            return 1;
        case nvinfer1::DataType::kINT32:
            return 4;
        case nvinfer1::DataType::kINT64:
            return 8;
        default:
            return 0;
    }
}

size_t compute_numel(const nvinfer1::Dims& dims) noexcept {
    if (dims.nbDims <= 0) {
        return 0;
    }
    size_t n = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) {
            return 0;
        }
        n *= static_cast<size_t>(dims.d[i]);
    }
    return n;
}

bool write_binary_file(const std::string& path, const void* data, size_t bytes, std::string* err) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) {
            *err = "Failed to open engine output file: " + path;
        }
        return false;
    }
    ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!ofs) {
        if (err) {
            *err = "Failed to write serialized engine bytes to: " + path;
        }
        return false;
    }
    return true;
}

bool read_binary_file(const std::string& path, std::vector<uint8_t>& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) {
            *err = "Failed to open engine file: " + path;
        }
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        if (err) {
            *err = "Engine file is empty: " + path;
        }
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        if (err) {
            *err = "Failed to read engine file: " + path;
        }
        return false;
    }
    return true;
}

}  // namespace

TrtEngine::~TrtEngine() {
    destroy_cuda_graph();
    release_device_buffers();
}

void TrtEngine::destroy_cuda_graph() noexcept {
    if (graph_exec_ != nullptr) {
        cudaGraphExecDestroy(graph_exec_);
        graph_exec_ = nullptr;
    }
    if (graph_ != nullptr) {
        cudaGraphDestroy(graph_);
        graph_ = nullptr;
    }
}

void TrtEngine::release_device_buffers() noexcept {
    if (dev_input_ != nullptr) {
        cudaFree(dev_input_);
        dev_input_ = nullptr;
    }
    if (dev_output_ != nullptr) {
        cudaFree(dev_output_);
        dev_output_ = nullptr;
    }
}

bool TrtEngine::build_from_onnx(
    const EngineBuildOptions& opts,
    const std::string& save_engine_path,
    double* out_build_seconds,
    std::string* out_error) {
    destroy_cuda_graph();
    release_device_buffers();
    context_.reset();
    engine_.reset();
    runtime_.reset();

    const auto t0 = std::chrono::steady_clock::now();

    TrtUniquePtr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(get_logger()));
    if (!builder) {
        if (out_error) {
            *out_error = "createInferBuilder failed.";
        }
        return false;
    }

    // TensorRT 10 defaults to explicit-batch networks (flag value 0).
    TrtUniquePtr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
    if (!network) {
        if (out_error) {
            *out_error = "createNetworkV2 failed.";
        }
        return false;
    }

    TrtUniquePtr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, get_logger()));
    if (!parser) {
        if (out_error) {
            *out_error = "createParser failed.";
        }
        return false;
    }

    if (!parser->parseFromFile(opts.onnx_path.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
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
        if (out_error) {
            *out_error = "createBuilderConfig failed.";
        }
        return false;
    }

    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, opts.workspace_bytes);
    if (opts.detailed_profiling) {
        config->setProfilingVerbosity(nvinfer1::ProfilingVerbosity::kDETAILED);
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
        if (out_error) {
            *out_error = "buildSerializedNetwork returned empty plan.";
        }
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
        if (out_error) {
            *out_error = "createInferRuntime failed.";
        }
        return false;
    }

    engine_.reset(runtime_->deserializeCudaEngine(serialized->data(), serialized->size()));
    if (!engine_) {
        if (out_error) {
            *out_error = "deserializeCudaEngine failed after build.";
        }
        return false;
    }

    return create_context_and_bind(out_error);
}

bool TrtEngine::load_engine(const std::string& engine_path, std::string* out_error) {
    destroy_cuda_graph();
    release_device_buffers();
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
        if (out_error) {
            *out_error = "createInferRuntime failed.";
        }
        return false;
    }

    engine_.reset(runtime_->deserializeCudaEngine(bytes.data(), bytes.size()));
    if (!engine_) {
        if (out_error) {
            *out_error = "deserializeCudaEngine failed for: " + engine_path;
        }
        return false;
    }

    return create_context_and_bind(out_error);
}

bool TrtEngine::inspect_io_tensors(std::string* out_error) {
    input_name_.clear();
    output_name_.clear();

    const int32_t nb = engine_->getNbIOTensors();
    for (int32_t i = 0; i < nb; ++i) {
        const char* name = engine_->getIOTensorName(i);
        const nvinfer1::TensorIOMode mode = engine_->getTensorIOMode(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT && input_name_.empty()) {
            input_name_ = name;
            input_dtype_ = engine_->getTensorDataType(name);
            input_numel_ = compute_numel(engine_->getTensorShape(name));
            input_bytes_ = input_numel_ * dtype_size(input_dtype_);
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT && output_name_.empty()) {
            output_name_ = name;
            output_dtype_ = engine_->getTensorDataType(name);
            output_numel_ = compute_numel(engine_->getTensorShape(name));
            output_bytes_ = output_numel_ * dtype_size(output_dtype_);
        }
    }

    if (input_name_.empty() || output_name_.empty() || input_bytes_ == 0 || output_bytes_ == 0) {
        if (out_error) {
            *out_error = "Engine must expose static non-empty input and output tensors.";
        }
        return false;
    }
    if (input_dtype_ != nvinfer1::DataType::kFLOAT || output_dtype_ != nvinfer1::DataType::kFLOAT) {
        if (out_error) {
            *out_error = "Expected FP32 I/O bindings for parity benchmarking.";
        }
        return false;
    }
    return true;
}

bool TrtEngine::create_context_and_bind(std::string* out_error) {
    if (!inspect_io_tensors(out_error)) {
        return false;
    }
    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        if (out_error) {
            *out_error = "createExecutionContext failed.";
        }
        return false;
    }
    return true;
}

bool TrtEngine::allocate_io_and_bind(std::string* out_error) {
    if (!context_) {
        if (out_error) {
            *out_error = "Engine context not initialized.";
        }
        return false;
    }
    release_device_buffers();

    cudaError_t err = cudaMalloc(&dev_input_, input_bytes_);
    if (err != cudaSuccess) {
        if (out_error) {
            *out_error = std::string("cudaMalloc(input) failed: ") + cudaGetErrorString(err);
        }
        return false;
    }
    err = cudaMalloc(&dev_output_, output_bytes_);
    if (err != cudaSuccess) {
        release_device_buffers();
        if (out_error) {
            *out_error = std::string("cudaMalloc(output) failed: ") + cudaGetErrorString(err);
        }
        return false;
    }

    if (!context_->setTensorAddress(input_name_.c_str(), dev_input_) ||
        !context_->setTensorAddress(output_name_.c_str(), dev_output_)) {
        if (out_error) {
            *out_error = "setTensorAddress failed.";
        }
        return false;
    }
    return true;
}

bool TrtEngine::copy_input_async(const float* host_input, cudaStream_t stream, std::string* out_error) {
    const cudaError_t err =
        cudaMemcpyAsync(dev_input_, host_input, input_bytes_, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        if (out_error) {
            *out_error = std::string("cudaMemcpyAsync H2D failed: ") + cudaGetErrorString(err);
        }
        return false;
    }
    return true;
}

bool TrtEngine::enqueue_eager(cudaStream_t stream, std::string* out_error) {
    if (!context_->enqueueV3(stream)) {
        if (out_error) {
            *out_error = "TensorRT 10 enqueueV3 failed.";
        }
        return false;
    }
    return true;
}

bool TrtEngine::capture_cuda_graph(cudaStream_t stream, std::string* out_error) {
    destroy_cuda_graph();

    // Prime execution context once before graph capture so deferred allocations complete.
    if (!enqueue_eager(stream, out_error)) {
        return false;
    }
    cudaError_t err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        if (out_error) {
            *out_error = std::string("Warmup sync before capture failed: ") + cudaGetErrorString(err);
        }
        return false;
    }

    err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) {
        if (out_error) {
            *out_error = std::string("cudaStreamBeginCapture failed: ") + cudaGetErrorString(err);
        }
        return false;
    }

    const bool ok = context_->enqueueV3(stream);
    const cudaError_t end_err = cudaStreamEndCapture(stream, &graph_);
    if (!ok || end_err != cudaSuccess || graph_ == nullptr) {
        destroy_cuda_graph();
        if (out_error) {
            *out_error = std::string("CUDA Graph capture failed: ") + cudaGetErrorString(end_err);
        }
        return false;
    }

    err = cudaGraphInstantiate(&graph_exec_, graph_, nullptr, nullptr, 0);
    if (err != cudaSuccess || graph_exec_ == nullptr) {
        destroy_cuda_graph();
        if (out_error) {
            *out_error = std::string("cudaGraphInstantiate failed: ") + cudaGetErrorString(err);
        }
        return false;
    }
    return true;
}

bool TrtEngine::enqueue_graph(cudaStream_t stream, std::string* out_error) {
    if (graph_exec_ == nullptr) {
        if (out_error) {
            *out_error = "CUDA Graph has not been captured.";
        }
        return false;
    }
    const cudaError_t err = cudaGraphLaunch(graph_exec_, stream);
    if (err != cudaSuccess) {
        if (out_error) {
            *out_error = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(err);
        }
        return false;
    }
    return true;
}

bool TrtEngine::copy_output_async(float* host_output, cudaStream_t stream, std::string* out_error) {
    const cudaError_t err =
        cudaMemcpyAsync(host_output, dev_output_, output_bytes_, cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) {
        if (out_error) {
            *out_error = std::string("cudaMemcpyAsync D2H failed: ") + cudaGetErrorString(err);
        }
        return false;
    }
    return true;
}

}  // namespace convnext_trt
