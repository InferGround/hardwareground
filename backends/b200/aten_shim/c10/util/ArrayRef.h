#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace c10 {

template <typename T>
class ArrayRef {
public:
    static constexpr size_t kMaxInline = 8;

    ArrayRef() : len_(0) {}

    ArrayRef(const T& one) : len_(1) {
        buf_[0] = one;
    }

    ArrayRef(const T* data, size_t len) : len_(std::min(len, kMaxInline)) {
        for (size_t i = 0; i < len_; ++i) {
            buf_[i] = data[i];
        }
    }

    ArrayRef(std::initializer_list<T> list) : len_(std::min(list.size(), kMaxInline)) {
        size_t i = 0;
        for (const auto& v : list) {
            if (i >= kMaxInline) break;
            buf_[i++] = v;
        }
    }

    ArrayRef(const std::vector<T>& vec) : len_(std::min(vec.size(), kMaxInline)) {
        for (size_t i = 0; i < len_; ++i) {
            buf_[i] = vec[i];
        }
    }

    template <size_t N>
    ArrayRef(const std::array<T, N>& arr) : len_(std::min(N, kMaxInline)) {
        for (size_t i = 0; i < len_; ++i) {
            buf_[i] = arr[i];
        }
    }

    const T* data() const { return buf_.data(); }
    size_t size() const { return len_; }
    bool empty() const { return len_ == 0; }
    const T* begin() const { return buf_.data(); }
    const T* end() const { return buf_.data() + len_; }
    const T& front() const { return buf_[0]; }
    const T& back() const { return buf_[len_ - 1]; }
    const T& operator[](size_t i) const { return buf_[i]; }
    const T& at(size_t i) const {
        if (i >= len_) throw std::out_of_range("ArrayRef index out of range");
        return buf_[i];
    }

    std::vector<T> vec() const { return std::vector<T>(buf_.begin(), buf_.begin() + len_); }

    ArrayRef<T> slice(size_t n, size_t m) const {
        if (n >= len_) return ArrayRef<T>();
        return ArrayRef<T>(buf_.data() + n, std::min(m, len_ - n));
    }

    ArrayRef<T> slice(size_t n) const {
        if (n >= len_) return ArrayRef<T>();
        return ArrayRef<T>(buf_.data() + n, len_ - n);
    }

    bool equals(ArrayRef<T> other) const {
        if (len_ != other.len_) return false;
        for (size_t i = 0; i < len_; ++i) {
            if (buf_[i] != other.buf_[i]) return false;
        }
        return true;
    }

private:
    std::array<T, kMaxInline> buf_{};
    size_t len_ = 0;
};

template <typename T>
inline bool operator==(ArrayRef<T> a, ArrayRef<T> b) {
    return a.equals(b);
}

template <typename T>
inline bool operator!=(ArrayRef<T> a, ArrayRef<T> b) {
    return !a.equals(b);
}

using IntArrayRef = ArrayRef<int64_t>;

}  // namespace c10

namespace at {
using c10::ArrayRef;
using c10::IntArrayRef;
}  // namespace at
