#ifndef CONVNEXT_TRT_CUDA_RAII_HPP_
#define CONVNEXT_TRT_CUDA_RAII_HPP_

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>

namespace convnext_trt {

class CudaStream {
public:
    CudaStream() = default;
    ~CudaStream() { reset(); }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    CudaStream(CudaStream&& other) noexcept : stream_(other.stream_) { other.stream_ = nullptr; }
    CudaStream& operator=(CudaStream&& other) noexcept {
        if (this != &other) {
            reset();
            stream_ = other.stream_;
            other.stream_ = nullptr;
        }
        return *this;
    }

    cudaError_t create(unsigned int flags = cudaStreamNonBlocking) noexcept {
        reset();
        return cudaStreamCreateWithFlags(&stream_, flags);
    }

    void reset() noexcept {
        if (stream_ != nullptr) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    cudaStream_t get() const noexcept { return stream_; }
    explicit operator bool() const noexcept { return stream_ != nullptr; }

private:
    cudaStream_t stream_ = nullptr;
};

class CudaEvent {
public:
    CudaEvent() = default;
    ~CudaEvent() { reset(); }

    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    CudaEvent(CudaEvent&& other) noexcept : event_(other.event_) { other.event_ = nullptr; }
    CudaEvent& operator=(CudaEvent&& other) noexcept {
        if (this != &other) {
            reset();
            event_ = other.event_;
            other.event_ = nullptr;
        }
        return *this;
    }

    cudaError_t create(unsigned int flags = cudaEventDefault) noexcept {
        reset();
        return cudaEventCreateWithFlags(&event_, flags);
    }

    void reset() noexcept {
        if (event_ != nullptr) {
            cudaEventDestroy(event_);
            event_ = nullptr;
        }
    }

    cudaEvent_t get() const noexcept { return event_; }
    explicit operator bool() const noexcept { return event_ != nullptr; }

private:
    cudaEvent_t event_ = nullptr;
};

template <typename T>
class CudaDeviceBuffer {
public:
    CudaDeviceBuffer() = default;
    ~CudaDeviceBuffer() { reset(); }

    CudaDeviceBuffer(const CudaDeviceBuffer&) = delete;
    CudaDeviceBuffer& operator=(const CudaDeviceBuffer&) = delete;
    CudaDeviceBuffer(CudaDeviceBuffer&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }
    CudaDeviceBuffer& operator=(CudaDeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    cudaError_t allocate(size_t count) noexcept {
        reset();
        if (count == 0) {
            return cudaSuccess;
        }
        void* raw = nullptr;
        const cudaError_t err = cudaMalloc(&raw, count * sizeof(T));
        if (err == cudaSuccess) {
            ptr_ = static_cast<T*>(raw);
            count_ = count;
        }
        return err;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    T* get() const noexcept { return ptr_; }
    size_t size() const noexcept { return count_; }
    size_t bytes() const noexcept { return count_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

template <typename T>
class CudaPinnedBuffer {
public:
    CudaPinnedBuffer() = default;
    ~CudaPinnedBuffer() { reset(); }

    CudaPinnedBuffer(const CudaPinnedBuffer&) = delete;
    CudaPinnedBuffer& operator=(const CudaPinnedBuffer&) = delete;
    CudaPinnedBuffer(CudaPinnedBuffer&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }
    CudaPinnedBuffer& operator=(CudaPinnedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    cudaError_t allocate(size_t count) noexcept {
        reset();
        if (count == 0) {
            return cudaSuccess;
        }
        void* raw = nullptr;
        const cudaError_t err = cudaMallocHost(&raw, count * sizeof(T));
        if (err == cudaSuccess) {
            ptr_ = static_cast<T*>(raw);
            count_ = count;
        }
        return err;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    T* get() const noexcept { return ptr_; }
    size_t size() const noexcept { return count_; }
    size_t bytes() const noexcept { return count_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

class CudaGraphExec {
public:
    CudaGraphExec() = default;
    ~CudaGraphExec() { reset(); }

    CudaGraphExec(const CudaGraphExec&) = delete;
    CudaGraphExec& operator=(const CudaGraphExec&) = delete;
    CudaGraphExec(CudaGraphExec&& other) noexcept : graph_(other.graph_), exec_(other.exec_) {
        other.graph_ = nullptr;
        other.exec_ = nullptr;
    }
    CudaGraphExec& operator=(CudaGraphExec&& other) noexcept {
        if (this != &other) {
            reset();
            graph_ = other.graph_;
            exec_ = other.exec_;
            other.graph_ = nullptr;
            other.exec_ = nullptr;
        }
        return *this;
    }

    void set(cudaGraph_t graph, cudaGraphExec_t exec) noexcept {
        reset();
        graph_ = graph;
        exec_ = exec;
    }

    void reset() noexcept {
        if (exec_ != nullptr) {
            cudaGraphExecDestroy(exec_);
            exec_ = nullptr;
        }
        if (graph_ != nullptr) {
            cudaGraphDestroy(graph_);
            graph_ = nullptr;
        }
    }

    cudaGraphExec_t get() const noexcept { return exec_; }
    explicit operator bool() const noexcept { return exec_ != nullptr; }

private:
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
};

}  // namespace convnext_trt

#endif  // CONVNEXT_TRT_CUDA_RAII_HPP_
