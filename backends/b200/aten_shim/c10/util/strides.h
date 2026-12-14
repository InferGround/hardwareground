#pragma once

#include "ArrayRef.h"
#include <vector>

namespace c10 {

inline std::vector<int64_t> contiguous_strides(IntArrayRef sizes) {
    std::vector<int64_t> strides(sizes.size(), 1);
    int64_t acc = 1;
    for (size_t i = sizes.size(); i > 0; --i) {
        strides[i - 1] = acc;
        acc *= sizes[i - 1];
    }
    return strides;
}

}  // namespace c10
