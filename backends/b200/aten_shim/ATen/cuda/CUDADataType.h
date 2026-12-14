#pragma once

#include <c10/core/ScalarType.h>
#include <library_types.h>
#include <stdexcept>

namespace at::cuda {

inline cudaDataType_t ScalarTypeToCudaDataType(c10::ScalarType st) {
    switch (st) {
        case c10::ScalarType::Float: return CUDA_R_32F;
        case c10::ScalarType::Half: return CUDA_R_16F;
        case c10::ScalarType::BFloat16: return CUDA_R_16BF;
        case c10::ScalarType::Byte: return CUDA_R_8U;
        case c10::ScalarType::Char: return CUDA_R_8I;
        case c10::ScalarType::Int: return CUDA_R_32I;
        case c10::ScalarType::UInt32: return CUDA_R_32U;
        case c10::ScalarType::Float8_e4m3fn: return CUDA_R_8F_E4M3;
        case c10::ScalarType::Float8_e5m2: return CUDA_R_8F_E5M2;
        default: throw std::runtime_error("ScalarTypeToCudaDataType: unsupported ScalarType");
    }
}

}  // namespace at::cuda
