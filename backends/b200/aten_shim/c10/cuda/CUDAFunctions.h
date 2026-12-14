#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <functional>

namespace c10 {

enum class DeviceType : int8_t {
    CPU = 0,
    CUDA = 1
};

inline constexpr DeviceType kCPU = DeviceType::CPU;
inline constexpr DeviceType kCUDA = DeviceType::CUDA;

struct Device {
    DeviceType type_ = DeviceType::CUDA;
    int16_t index_ = 0;

    Device() = default;
    Device(DeviceType t, int16_t idx = 0) : type_(t), index_(idx) {}

    DeviceType type() const { return type_; }
    int16_t index() const { return index_; }
    bool is_cuda() const { return type_ == DeviceType::CUDA; }
    bool is_cpu() const { return type_ == DeviceType::CPU; }

    bool operator==(const Device& o) const {
        return type_ == o.type_ && index_ == o.index_;
    }
    bool operator!=(const Device& o) const { return !(*this == o); }
};

namespace cuda {

inline int current_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return dev;
}

inline void set_device(int dev) {
    cudaSetDevice(dev);
}

inline cudaStream_t& tl_current_stream() {
    static thread_local cudaStream_t s = nullptr;
    return s;
}

inline int& tl_current_device() {
    static thread_local int d = 0;
    return d;
}

class CUDAStream {
public:
    CUDAStream() : stream_(nullptr), device_index_(0) {}
    CUDAStream(cudaStream_t s, int dev) : stream_(s), device_index_(dev) {}

    cudaStream_t stream() const { return stream_; }
    operator cudaStream_t() const { return stream_; }
    int device_index() const { return device_index_; }
    Device device() const { return Device(DeviceType::CUDA, static_cast<int16_t>(device_index_)); }
    int64_t id() const { return reinterpret_cast<int64_t>(stream_); }

    void synchronize() const {
        cudaStreamSynchronize(stream_);
    }

    bool operator==(const CUDAStream& o) const {
        return stream_ == o.stream_ && device_index_ == o.device_index_;
    }
    bool operator!=(const CUDAStream& o) const { return !(*this == o); }

private:
    cudaStream_t stream_;
    int device_index_;
};

inline CUDAStream getCurrentCUDAStream(int device_index = -1) {
    int dev = device_index >= 0 ? device_index : tl_current_device();
    return CUDAStream(tl_current_stream(), dev);
}

inline CUDAStream getStreamFromExternal(cudaStream_t ext_stream, int device_index) {
    return CUDAStream(ext_stream, device_index);
}

inline void setCurrentCUDAStream(const CUDAStream& s) {
    tl_current_stream() = s.stream();
    tl_current_device() = s.device_index();
}

struct CUDAStreamGuard {
    CUDAStream prev_;
    explicit CUDAStreamGuard(const CUDAStream& s)
        : prev_(getCurrentCUDAStream()) {
        setCurrentCUDAStream(s);
    }
    CUDAStreamGuard(const CUDAStreamGuard&) = delete;
    CUDAStreamGuard& operator=(const CUDAStreamGuard&) = delete;
    ~CUDAStreamGuard() {
        setCurrentCUDAStream(prev_);
    }
};

}  // namespace cuda
}  // namespace c10

namespace std {
template <>
struct hash<c10::cuda::CUDAStream> {
    size_t operator()(const c10::cuda::CUDAStream& s) const noexcept {
        return hash<uintptr_t>()(reinterpret_cast<uintptr_t>(s.stream())) ^
               (hash<int>()(s.device_index()) << 1);
    }
};
}  // namespace std
