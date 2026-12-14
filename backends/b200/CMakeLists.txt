cmake_minimum_required(VERSION 3.20)
project(hg_b200 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(HG_INFERGROUND_ROOT "/data/agy/inferground" CACHE PATH "Path to InferGround repository")
set(HG_CUTLASS_DIR "/home/codex/dsv41f-deps/cutlass/include" CACHE PATH "Path to CUTLASS include directory")
set(CUDA_HOME "/usr/local/cuda" CACHE PATH "Path to CUDA toolkit")

set(DEEPGEMM_ROOT "${HG_INFERGROUND_ROOT}/models/dsv41f/b200x8/vendor/DeepGEMM/deep_gemm")
set(DEEPGEMM_INC  "${DEEPGEMM_ROOT}/include")
set(DEEPGEMM_CSRC "${HG_INFERGROUND_ROOT}/models/dsv41f/b200x8/vendor/DeepGEMM/csrc")
set(DEEPJIT_INC   "${HG_INFERGROUND_ROOT}/models/dsv41f/b200x8/vendor/DeepJIT/include")

add_library(hg_b200 SHARED
    src/hg_b200_rt.cu
    src/hg_b200_kernels.cu
    src/hg_b200_ops.cpp
)
set_target_properties(hg_b200 PROPERTIES CUDA_ARCHITECTURES "100a")
target_include_directories(hg_b200 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/aten_shim")
target_include_directories(hg_b200 SYSTEM PRIVATE
    "${DEEPGEMM_INC}"
    "${DEEPGEMM_CSRC}"
    "${DEEPJIT_INC}"
    "${HG_CUTLASS_DIR}"
    "${CUDA_HOME}/include"
    "${CUDA_HOME}/include/cccl"
)
target_compile_definitions(hg_b200 PRIVATE
    _GLIBCXX_USE_CXX11_ABI=1
    D41F_NO_PYBIND
    HG_DEFAULT_DEEPGEMM_ROOT="${DEEPGEMM_ROOT}"
    HG_DEFAULT_CUTLASS_DIR="${HG_CUTLASS_DIR}"
    HG_DEFAULT_CUDA_HOME="${CUDA_HOME}"
)
target_compile_options(hg_b200 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -fconcepts -Wall -Wextra -Wno-psabi -Wno-deprecated-declarations>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
)
target_link_options(hg_b200 PRIVATE -Wl,-z,nodelete)
target_link_libraries(hg_b200 PRIVATE cudart dl pthread m)
