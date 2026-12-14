#pragma once

#include <c10/cuda/CUDAFunctions.h>
#include <cublasLt.h>

namespace at::cuda {

using c10::cuda::CUDAStream;
using c10::cuda::CUDAStreamGuard;
using c10::cuda::getCurrentCUDAStream;
using c10::cuda::getStreamFromExternal;
using c10::cuda::setCurrentCUDAStream;

inline cublasLtHandle_t getCurrentCUDABlasLtHandle() {
    return reinterpret_cast<cublasLtHandle_t>(static_cast<uintptr_t>(0x1));
}

}  // namespace at::cuda
