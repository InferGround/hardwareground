#pragma once

#include "CUDAFunctions.h"
#include <cuda_runtime.h>

namespace c10::cuda {

enum class CaptureStatus {
    None = 0,
    Active = 1
};

inline CaptureStatus currentStreamCaptureStatusMayInitCtx() {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    cudaError_t err = cudaStreamIsCapturing(getCurrentCUDAStream().stream(), &st);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return CaptureStatus::None;
    }
    return st == cudaStreamCaptureStatusActive ? CaptureStatus::Active : CaptureStatus::None;
}

}  // namespace c10::cuda
