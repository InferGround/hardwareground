#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDADataType.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/util/ArrayRef.h>
#include <c10/util/accumulate.h>
#include <c10/util/strides.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace c10 {

struct TensorOptions {
    ScalarType dtype_ = ScalarType::Float;
    Device device_ = Device(kCUDA, 0);

    TensorOptions() = default;
    TensorOptions(ScalarType st) : dtype_(st) {}
    TensorOptions(Device dev) : device_(dev) {}
    TensorOptions(DeviceType dt) : device_(dt, 0) {}

    TensorOptions dtype(ScalarType st) const {
        TensorOptions o = *this;
        o.dtype_ = st;
        return o;
    }
    TensorOptions dtype(std::optional<ScalarType> st) const {
        TensorOptions o = *this;
        if (st.has_value()) o.dtype_ = *st;
        return o;
    }
    TensorOptions device(Device dev) const {
        TensorOptions o = *this;
        o.device_ = dev;
        return o;
    }
    TensorOptions device(DeviceType dt) const {
        TensorOptions o = *this;
        o.device_ = Device(dt, 0);
        return o;
    }
    TensorOptions requires_grad(bool) const { return *this; }

    ScalarType dtype() const { return dtype_; }
    Device device() const { return device_; }
};

inline TensorOptions dtype(ScalarType st) { return TensorOptions(st); }
inline TensorOptions device(Device dev) { return TensorOptions(dev); }

}  // namespace c10

namespace at {

using ScalarType = c10::ScalarType;
using Device = c10::Device;
using c10::kCPU;
using c10::kCUDA;
using c10::TensorOptions;
using c10::dtype;
using c10::device;

inline constexpr ScalarType kByte = ScalarType::Byte;
inline constexpr ScalarType kUInt8 = ScalarType::Byte;
inline constexpr ScalarType kChar = ScalarType::Char;
inline constexpr ScalarType kInt8 = ScalarType::Char;
inline constexpr ScalarType kShort = ScalarType::Short;
inline constexpr ScalarType kInt = ScalarType::Int;
inline constexpr ScalarType kInt32 = ScalarType::Int;
inline constexpr ScalarType kLong = ScalarType::Long;
inline constexpr ScalarType kInt64 = ScalarType::Long;
inline constexpr ScalarType kHalf = ScalarType::Half;
inline constexpr ScalarType kFloat16 = ScalarType::Half;
inline constexpr ScalarType kFloat = ScalarType::Float;
inline constexpr ScalarType kFloat32 = ScalarType::Float;
inline constexpr ScalarType kDouble = ScalarType::Double;
inline constexpr ScalarType kBool = ScalarType::Bool;
inline constexpr ScalarType kBFloat16 = ScalarType::BFloat16;
inline constexpr ScalarType kFloat8_e4m3fn = ScalarType::Float8_e4m3fn;
inline constexpr ScalarType kFloat8_e5m2 = ScalarType::Float8_e5m2;
inline constexpr ScalarType kFloat4_e2m1fn_x2 = ScalarType::Float4_e2m1fn_x2;
inline constexpr ScalarType kUInt32 = ScalarType::UInt32;

namespace indexing {
struct Slice {
    std::optional<int64_t> start;
    std::optional<int64_t> stop;
    int64_t step = 1;
    Slice() = default;
    Slice(std::optional<int64_t> a, std::optional<int64_t> b = std::nullopt, int64_t s = 1)
        : start(a), stop(b), step(s) {}
};
inline constexpr struct NoneType {} None{};
}  // namespace indexing

class Tensor {
public:
    static constexpr size_t kMaxDims = 8;

    Tensor() = default;

    static Tensor wrap_view(void* ptr, IntArrayRef sizes, IntArrayRef strides,
                            const TensorOptions& opts, std::shared_ptr<void> owner = nullptr) {
        Tensor t;
        t.data_ = ptr;
        t.ndim_ = std::min(sizes.size(), kMaxDims);
        for (size_t i = 0; i < t.ndim_; ++i) {
            t.sizes_[i] = sizes[i];
            t.strides_[i] = strides[i];
        }
        t.dtype_ = opts.dtype();
        t.device_ = opts.device();
        t.owner_ = std::move(owner);
        return t;
    }

    static Tensor empty_owned(IntArrayRef sizes, IntArrayRef strides, const TensorOptions& opts);

    bool defined() const { return data_ != nullptr; }
    bool is_cuda() const { return device_.is_cuda(); }
    bool is_cpu() const { return device_.is_cpu(); }
    Device device() const { return device_; }
    int64_t get_device() const { return device_.index(); }
    int64_t dim() const { return static_cast<int64_t>(ndim_); }
    int64_t ndimension() const { return static_cast<int64_t>(ndim_); }
    ScalarType scalar_type() const { return dtype_; }
    ScalarType dtype() const { return dtype_; }
    size_t element_size() const { return c10::elementSize(dtype_); }

    int64_t numel() const {
        if (ndim_ == 0) return 0;
        int64_t p = 1;
        for (size_t i = 0; i < ndim_; ++i) p *= sizes_[i];
        return p;
    }

    size_t nbytes() const { return static_cast<size_t>(numel()) * element_size(); }

    IntArrayRef sizes() const { return IntArrayRef(sizes_.data(), ndim_); }
    IntArrayRef strides() const { return IntArrayRef(strides_.data(), ndim_); }

    int64_t size(int64_t axis) const { return sizes_[norm_axis(axis)]; }
    int64_t stride(int64_t axis) const { return strides_[norm_axis(axis)]; }

    bool is_contiguous() const {
        if (ndim_ == 0) return true;
        int64_t expected = 1;
        for (size_t i = ndim_; i > 0; --i) {
            if (sizes_[i - 1] != 1 && strides_[i - 1] != expected) return false;
            expected *= sizes_[i - 1];
        }
        return true;
    }

    void* data_ptr() const { return data_; }
    template <typename T>
    T* data_ptr() const {
        return reinterpret_cast<T*>(data_);
    }

    TensorOptions options() const { return TensorOptions().dtype(dtype_).device(device_); }

    Tensor transpose(int64_t d0, int64_t d1) const {
        Tensor out = *this;
        size_t a = norm_axis(d0);
        size_t b = norm_axis(d1);
        std::swap(out.sizes_[a], out.sizes_[b]);
        std::swap(out.strides_[a], out.strides_[b]);
        return out;
    }

    Tensor unsqueeze(int64_t d) const {
        size_t pos = (d < 0) ? static_cast<size_t>(static_cast<int64_t>(ndim_) + 1 + d) : static_cast<size_t>(d);
        if (ndim_ >= kMaxDims || pos > ndim_) throw std::runtime_error("unsqueeze: invalid dim");
        Tensor out = *this;
        out.ndim_ = ndim_ + 1;
        for (size_t i = out.ndim_ - 1; i > pos; --i) {
            out.sizes_[i] = out.sizes_[i - 1];
            out.strides_[i] = out.strides_[i - 1];
        }
        out.sizes_[pos] = 1;
        out.strides_[pos] = (pos < ndim_) ? (sizes_[pos] * strides_[pos]) : 1;
        return out;
    }

    Tensor squeeze(int64_t d) const {
        size_t pos = norm_axis(d);
        if (sizes_[pos] != 1) return *this;
        Tensor out = *this;
        for (size_t i = pos; i + 1 < ndim_; ++i) {
            out.sizes_[i] = out.sizes_[i + 1];
            out.strides_[i] = out.strides_[i + 1];
        }
        out.ndim_ = ndim_ - 1;
        return out;
    }

    Tensor slice(int64_t d, std::optional<int64_t> start_opt = std::nullopt,
                 std::optional<int64_t> end_opt = std::nullopt, int64_t step = 1) const {
        size_t ax = norm_axis(d);
        int64_t len = sizes_[ax];
        int64_t start = start_opt.value_or(0);
        int64_t end = end_opt.value_or(len);
        if (start < 0) start += len;
        if (end < 0) end += len;
        start = std::max<int64_t>(0, std::min(start, len));
        end = std::max<int64_t>(start, std::min(end, len));
        Tensor out = *this;
        out.data_ = static_cast<uint8_t*>(data_) + static_cast<size_t>(start * strides_[ax]) * element_size();
        out.sizes_[ax] = (end - start + step - 1) / step;
        out.strides_[ax] *= step;
        return out;
    }

    Tensor view(IntArrayRef new_sizes) const {
        if (!is_contiguous()) {
            throw std::runtime_error("aten_shim Tensor::view requires contiguous tensor");
        }
        std::array<int64_t, kMaxDims> resolved{};
        size_t nd = new_sizes.size();
        int64_t neg_idx = -1;
        int64_t known_prod = 1;
        for (size_t i = 0; i < nd; ++i) {
            if (new_sizes[i] == -1) {
                neg_idx = static_cast<int64_t>(i);
            } else {
                resolved[i] = new_sizes[i];
                known_prod *= new_sizes[i];
            }
        }
        if (neg_idx >= 0) {
            resolved[static_cast<size_t>(neg_idx)] = numel() / (known_prod > 0 ? known_prod : 1);
        }
        std::array<int64_t, kMaxDims> new_strides{};
        int64_t acc = 1;
        for (size_t i = nd; i > 0; --i) {
            new_strides[i - 1] = acc;
            acc *= resolved[i - 1];
        }
        return wrap_view(data_, IntArrayRef(resolved.data(), nd),
                         IntArrayRef(new_strides.data(), nd), options(), owner_);
    }

    Tensor reshape(IntArrayRef new_sizes) const { return view(new_sizes); }

    Tensor view(ScalarType target_dtype) const {
        size_t old_es = element_size();
        size_t new_es = c10::elementSize(target_dtype);
        if (ndim_ == 0 || (sizes_[ndim_ - 1] * old_es) % new_es != 0) {
            throw std::runtime_error("aten_shim Tensor::view(ScalarType): incompatible inner dim");
        }
        Tensor out = *this;
        out.dtype_ = target_dtype;
        out.sizes_[ndim_ - 1] = (sizes_[ndim_ - 1] * static_cast<int64_t>(old_es)) / static_cast<int64_t>(new_es);
        for (size_t i = 0; i + 1 < ndim_; ++i) {
            out.strides_[i] = (strides_[i] * static_cast<int64_t>(old_es)) / static_cast<int64_t>(new_es);
        }
        return out;
    }

    Tensor& zero_() {
        if (data_ && is_cuda()) {
            cudaMemsetAsync(data_, 0, nbytes(), c10::cuda::getCurrentCUDAStream().stream());
        } else if (data_) {
            std::memset(data_, 0, nbytes());
        }
        return *this;
    }

    Tensor& copy_(const Tensor& src) {
        if (data_ && src.data_) {
            cudaStream_t s = c10::cuda::getCurrentCUDAStream().stream();
            cudaMemcpyKind kind = (is_cuda() && src.is_cuda()) ? cudaMemcpyDeviceToDevice
                                : (is_cuda() && !src.is_cuda()) ? cudaMemcpyHostToDevice
                                : (!is_cuda() && src.is_cuda()) ? cudaMemcpyDeviceToHost
                                : cudaMemcpyHostToHost;
            cudaMemcpyAsync(data_, src.data_, std::min(nbytes(), src.nbytes()), kind, s);
        }
        return *this;
    }

    /* Compatibility helpers only needed by unused headers such as smxx_layout.hpp. */
    Tensor empty(IntArrayRef) const { throw std::runtime_error("Tensor::empty not supported in aten_shim"); }
    Tensor to(ScalarType) const { throw std::runtime_error("Tensor::to(ScalarType) not supported in aten_shim"); }
    Tensor to(const TensorOptions&) const { throw std::runtime_error("Tensor::to(options) not supported in aten_shim"); }
    Tensor bitwise_right_shift(int) const { throw std::runtime_error("Tensor::bitwise_right_shift not supported in aten_shim"); }
    Tensor& floor_divide_(int64_t) { throw std::runtime_error("Tensor::floor_divide_ not supported in aten_shim"); }
    Tensor index_select(int64_t, const Tensor&) const { throw std::runtime_error("Tensor::index_select not supported in aten_shim"); }

private:
    size_t norm_axis(int64_t axis) const {
        int64_t a = axis < 0 ? (static_cast<int64_t>(ndim_) + axis) : axis;
        if (a < 0 || static_cast<size_t>(a) >= ndim_) {
            throw std::out_of_range("Tensor axis out of range");
        }
        return static_cast<size_t>(a);
    }

    void* data_ = nullptr;
    std::array<int64_t, kMaxDims> sizes_{};
    std::array<int64_t, kMaxDims> strides_{};
    size_t ndim_ = 0;
    ScalarType dtype_ = ScalarType::Float;
    Device device_ = Device(kCUDA, 0);
    std::shared_ptr<void> owner_{};
};

inline Tensor Tensor::empty_owned(IntArrayRef sizes, IntArrayRef strides, const TensorOptions& opts) {
    int64_t span = 1;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] <= 0) {
            span = 0;
            break;
        }
        span += (sizes[i] - 1) * strides[i];
    }
    size_t bytes = static_cast<size_t>(std::max<int64_t>(1, span)) * c10::elementSize(opts.dtype());
    void* raw = nullptr;
    if (opts.device().is_cuda()) {
        if (cudaMalloc(&raw, bytes) != cudaSuccess) {
            throw std::runtime_error("aten_shim cudaMalloc failed in empty_owned");
        }
        return Tensor::wrap_view(raw, sizes, strides, opts,
                                 std::shared_ptr<void>(raw, [](void* p) { if (p) cudaFree(p); }));
    }
    raw = std::malloc(bytes);
    return Tensor::wrap_view(raw, sizes, strides, opts,
                             std::shared_ptr<void>(raw, [](void* p) { std::free(p); }));
}

inline Tensor from_blob(void* data, IntArrayRef sizes, IntArrayRef strides, const TensorOptions& opts = {}) {
    return Tensor::wrap_view(data, sizes, strides, opts);
}

inline Tensor from_blob(void* data, IntArrayRef sizes, const TensorOptions& opts = {}) {
    auto strides = c10::contiguous_strides(sizes);
    return Tensor::wrap_view(data, sizes, IntArrayRef(strides), opts);
}

inline Tensor empty(IntArrayRef sizes, const TensorOptions& opts = {}) {
    auto strides = c10::contiguous_strides(sizes);
    return Tensor::empty_owned(sizes, IntArrayRef(strides), opts);
}

inline Tensor empty_strided(IntArrayRef sizes, IntArrayRef strides, const TensorOptions& opts = {}) {
    return Tensor::empty_owned(sizes, strides, opts);
}

inline Tensor zeros(IntArrayRef sizes, const TensorOptions& opts = {}) {
    Tensor t = empty(sizes, opts);
    t.zero_();
    return t;
}

inline Tensor arange(int64_t end, const TensorOptions& opts = {}) {
    std::array<int64_t, 1> sz{end};
    return empty(IntArrayRef(sz.data(), 1), opts);
}

}  // namespace at

namespace torch {
using namespace at;
}  // namespace torch
