HG_INFERGROUND_ROOT ?= /data/agy/inferground
CUDA_HOME ?= /usr/local/cuda
HG_CUTLASS_DIR ?= /home/codex/dsv41f-deps/cutlass/include
USE_INFERGROUND_VENDOR ?= 0

LOCAL_VENDOR  := $(CURDIR)/vendor
ifeq ($(USE_INFERGROUND_VENDOR),1)
VENDOR_ROOT   := $(HG_INFERGROUND_ROOT)/models/dsv41f/b200x8/vendor
else ifneq ($(wildcard $(LOCAL_VENDOR)/DeepGEMM/deep_gemm/include/deep_gemm),)
VENDOR_ROOT   := $(LOCAL_VENDOR)
else
VENDOR_ROOT   := $(HG_INFERGROUND_ROOT)/models/dsv41f/b200x8/vendor
endif
DEEPGEMM_ROOT := $(VENDOR_ROOT)/DeepGEMM/deep_gemm
DEEPGEMM_INC  := $(DEEPGEMM_ROOT)/include
DEEPGEMM_CSRC := $(VENDOR_ROOT)/DeepGEMM/csrc
DEEPJIT_INC   := $(VENDOR_ROOT)/DeepJIT/include
FLASHMLA_CSRC := $(VENDOR_ROOT)/FlashMLA/csrc
FLASHMLA_KU   := $(FLASHMLA_CSRC)/3rdparty/kerutils/include
DEEPSEL_CSRC  := $(VENDOR_ROOT)/DeepSelect/csrc
DEEPSEL_KU    := $(DEEPSEL_CSRC)/3rdparty/kerutils/include

FLASHMLA_CU   := $(FLASHMLA_CSRC)/cuda_kernels/sm100/prefill/sparse/fwd/head64/instantiations/phase1_h64_k512.cu
DEEPSEL_CU    := $(DEEPSEL_CSRC)/cuda_kernels/v3/instantiations/value_bf16_outidx_i32_sv0_si1_rv0_maxtopk_512_numthreads_256_occupancy_2_b_4096_b2_4096_tma_4.cu

CXX := g++
NVCC := $(CUDA_HOME)/bin/nvcc

CXXFLAGS := -std=c++20 -O3 -fPIC -fconcepts -D_GLIBCXX_USE_CXX11_ABI=1 -DD41F_NO_PYBIND \
	-Wall -Wextra -Wno-psabi -Wno-deprecated-declarations \
	-DHG_DEFAULT_DEEPGEMM_ROOT=\"$(DEEPGEMM_ROOT)\" \
	-DHG_DEFAULT_CUTLASS_DIR=\"$(HG_CUTLASS_DIR)\" \
	-DHG_DEFAULT_CUDA_HOME=\"$(CUDA_HOME)\" \
	-I$(CURDIR)/aten_shim \
	-isystem $(DEEPGEMM_INC) \
	-isystem $(DEEPGEMM_CSRC) \
	-isystem $(DEEPJIT_INC) \
	-isystem $(HG_CUTLASS_DIR) \
	-isystem $(CUDA_HOME)/include \
	-isystem $(CUDA_HOME)/include/cccl

NVCCFLAGS := -std=c++20 -O3 -Xcompiler -fPIC,-Wall,-Wextra \
	-gencode arch=compute_100a,code=sm_100a \
	--expt-relaxed-constexpr \
	-I$(CUDA_HOME)/include

FLASHMLA_NVCCFLAGS := -std=c++20 -O3 -Xcompiler -fPIC,-Wno-deprecated-declarations,-Wno-unused-parameter \
	-gencode arch=compute_100a,code=sm_100a \
	--expt-relaxed-constexpr --expt-extended-lambda \
	-DFLASH_MLA_IS_BUILD_ON_CUDA -DCUTLASS_ENABLE_GDC_FOR_SM100=1 \
	-I$(FLASHMLA_CSRC) -isystem $(FLASHMLA_KU) -isystem $(HG_CUTLASS_DIR) \
	-isystem $(CUDA_HOME)/include -isystem $(CUDA_HOME)/include/cccl

DEEPSEL_NVCCFLAGS := -std=c++20 -O3 -Xcompiler -fPIC,-Wno-deprecated-declarations,-Wno-unused-parameter \
	-gencode arch=compute_100a,code=sm_100a \
	--expt-relaxed-constexpr --expt-extended-lambda \
	-DDEEP_SELECT_IS_BUILD_ON_CUDA \
	-I$(DEEPSEL_CSRC) -isystem $(DEEPSEL_KU) -isystem $(HG_CUTLASS_DIR) \
	-isystem $(CUDA_HOME)/include -isystem $(CUDA_HOME)/include/cccl

LDFLAGS := -Wl,-z,nodelete -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -lcuda -ldl -lpthread -lm

TARGET := build/libhg_b200.so
OBJS := \
	build/hg_b200_rt.o \
	build/hg_b200_kernels.o \
	build/hg_b200_kernels_b.o \
	build/hg_b200_kernels_a.o \
	build/hg_b200_kernels_c.o \
	build/hg_b200_kernels_video.o \
	build/hg_b200_mla.o \
	build/hg_b200_indexer.o \
	build/hg_b200_ep.o \
	build/vendor_flashmla_h64.o \
	build/vendor_deepselect_bf16.o \
	build/hg_b200_ops.o

.PHONY: all clean

all: $(TARGET)

build:
	@mkdir -p build

build/hg_b200_rt.o: src/hg_b200_rt.cu src/hg_b200_common.hpp ../../spec/dsv41f/v1/hg_abi.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/hg_b200_kernels.o: src/hg_b200_kernels.cu src/hg_b200_common.hpp ../../spec/dsv41f/v1/hg_abi.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/hg_b200_kernels_b.o: src/hg_b200_kernels_b.cu src/hg_b200_common.hpp ../../spec/dsv41f/v1/hg_abi.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/hg_b200_kernels_a.o: src/hg_b200_kernels_a.cu src/hg_b200_common.hpp ../../spec/dsv41f/v1/hg_abi.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/hg_b200_kernels_c.o: src/hg_b200_kernels_c.cu src/hg_b200_common.hpp ../../spec/dsv41f/v1/hg_abi.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/hg_b200_kernels_video.o: src/hg_b200_kernels_video.cu src/hg_b200_common.hpp ../../spec/dsv41f/v1/hg_abi.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/hg_b200_ep.o: src/hg_b200_ep.cu src/hg_b200_common.hpp ../../spec/dsv41f/v1/hg_abi.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/hg_b200_mla.o: src/hg_b200_mla.cu src/hg_b200_common.hpp ../../spec/dsv41f/v1/hg_abi.h | build
	$(NVCC) $(FLASHMLA_NVCCFLAGS) -c $< -o $@

build/hg_b200_indexer.o: src/hg_b200_indexer.cu src/hg_b200_common.hpp ../../spec/dsv41f/v1/hg_abi.h | build
	$(NVCC) $(DEEPSEL_NVCCFLAGS) -c $< -o $@

build/vendor_flashmla_h64.o: $(FLASHMLA_CU) | build
	$(NVCC) $(FLASHMLA_NVCCFLAGS) -c $< -o $@

build/vendor_deepselect_bf16.o: $(DEEPSEL_CU) | build
	$(NVCC) $(DEEPSEL_NVCCFLAGS) -c $< -o $@

build/hg_b200_ops.o: src/hg_b200_ops.cpp src/hg_b200_common.hpp ../../spec/dsv41f/v1/hg_abi.h | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(CXX) -shared -o $@ $(OBJS) $(LDFLAGS)

clean:
	rm -rf build
