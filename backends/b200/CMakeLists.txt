cmake_minimum_required(VERSION 3.20)
project(hg_b200 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(HG_INFERGROUND_ROOT "/data/agy/inferground" CACHE PATH "Path to InferGround repository (fallback if local vendor/ absent)")
set(HG_CUTLASS_DIR "/home/codex/dsv41f-deps/cutlass/include" CACHE PATH "Path to CUTLASS include directory")
set(CUDA_HOME "/usr/local/cuda" CACHE PATH "Path to CUDA toolkit")
option(USE_INFERGROUND_VENDOR "Force vendor lookup from HG_INFERGROUND_ROOT instead of local vendor/" OFF)

if(NOT USE_INFERGROUND_VENDOR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/vendor/DeepGEMM/deep_gemm/include")
    set(VENDOR_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/vendor")
else()
    set(VENDOR_ROOT "${HG_INFERGROUND_ROOT}/models/dsv41f/b200x8/vendor")
endif()
set(DEEPGEMM_ROOT "${VENDOR_ROOT}/DeepGEMM/deep_gemm")
set(DEEPGEMM_INC  "${DEEPGEMM_ROOT}/include")
set(DEEPGEMM_CSRC "${VENDOR_ROOT}/DeepGEMM/csrc")
set(DEEPJIT_INC   "${VENDOR_ROOT}/DeepJIT/include")
set(FLASHMLA_CSRC "${VENDOR_ROOT}/FlashMLA/csrc")
set(FLASHMLA_KU   "${FLASHMLA_CSRC}/3rdparty/kerutils/include")
set(DEEPSEL_CSRC  "${VENDOR_ROOT}/DeepSelect/csrc")
set(DEEPSEL_KU    "${DEEPSEL_CSRC}/3rdparty/kerutils/include")

set(FLASHMLA_CU "${FLASHMLA_CSRC}/cuda_kernels/sm100/prefill/sparse/fwd/head64/instantiations/phase1_h64_k512.cu")
set(DEEPSEL_CU  "${DEEPSEL_CSRC}/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv0_maxtopk_512_numthreads_256_occupancy_2_b_4096_b2_4096_tma_4.cu")

add_library(hg_b200 SHARED
    src/hg_b200_rt.cu
    src/hg_b200_kernels.cu
    src/hg_b200_kernels_b.cu
    src/hg_b200_kernels_a.cu
    src/hg_b200_mla.cu
    src/hg_b200_indexer.cu
    src/hg_b200_ep.cu
    ${FLASHMLA_CU}
    ${DEEPSEL_CU}
    src/hg_b200_ops.cpp
)
set_target_properties(hg_b200 PROPERTIES CUDA_ARCHITECTURES "100a")
target_include_directories(hg_b200 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/aten_shim"
    "${FLASHMLA_CSRC}"
    "${DEEPSEL_CSRC}"
)
target_include_directories(hg_b200 SYSTEM PRIVATE
    "${DEEPGEMM_INC}"
    "${DEEPGEMM_CSRC}"
    "${DEEPJIT_INC}"
    "${FLASHMLA_KU}"
    "${DEEPSEL_KU}"
    "${HG_CUTLASS_DIR}"
    "${CUDA_HOME}/include"
    "${CUDA_HOME}/include/cccl"
)
target_compile_definitions(hg_b200 PRIVATE
    _GLIBCXX_USE_CXX11_ABI=1
    D41F_NO_PYBIND
    FLASH_MLA_IS_BUILD_ON_CUDA
    DEEP_SELECT_IS_BUILD_ON_CUDA
    CUTLASS_ENABLE_GDC_FOR_SM100=1
    HG_DEFAULT_DEEPGEMM_ROOT="${DEEPGEMM_ROOT}"
    HG_DEFAULT_CUTLASS_DIR="${HG_CUTLASS_DIR}"
    HG_DEFAULT_CUDA_HOME="${CUDA_HOME}"
)
target_compile_options(hg_b200 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -fconcepts -Wall -Wextra -Wno-psabi -Wno-deprecated-declarations>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr --expt-extended-lambda>
)
target_link_options(hg_b200 PRIVATE -Wl,-z,nodelete)
target_link_libraries(hg_b200 PRIVATE cudart cuda dl pthread m)
