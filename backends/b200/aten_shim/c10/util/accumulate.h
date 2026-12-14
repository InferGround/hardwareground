#pragma once

#include "ArrayRef.h"
#include <cstdint>

namespace c10 {

template <typename Container>
inline int64_t multiply_integers(const Container& nums) {
    int64_t prod = 1;
    for (const auto& v : nums) {
        prod *= static_cast<int64_t>(v);
    }
    return prod;
}

inline int64_t multiply_integers(IntArrayRef nums) {
    int64_t prod = 1;
    for (size_t i = 0; i < nums.size(); ++i) {
        prod *= nums[i];
    }
    return prod;
}

}  // namespace c10
