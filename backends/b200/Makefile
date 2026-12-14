HG_INFERGROUND_ROOT ?= /data/agy/inferground
CUDA_HOME ?= /usr/local/cuda
HG_CUTLASS_DIR ?= /home/codex/dsv41f-deps/cutlass/include

DEEPGEMM_ROOT := $(HG_INFERGROUND_ROOT)/models/dsv41f/b200x8/vendor/DeepGEMM/deep_gemm
DEEPGEMM_INC  := $(DEEPGEMM_ROOT)/include
DEEPGEMM_CSRC := $(HG_INFERGROUND_ROOT)/models/dsv41f/b200x8/vendor/DeepGEMM/csrc
DEEPJIT_INC   := $(HG_INFERGROUND_ROOT)/models/dsv41f/b200x8/vendor/DeepJIT/include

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

LDFLAGS := -Wl,-z,nodelete -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -ldl -lpthread -lm

TARGET := build/libhg_b200.so
OBJS := build/hg_b200_rt.o build/hg_b200_kernels.o build/hg_b200_ops.o

.PHONY: all clean

all: $(TARGET)

build:
	@mkdir -p build

build/hg_b200_rt.o: src/hg_b200_rt.cu src/hg_b200_common.hpp ../../spec/dsv41f/v1/hg_abi.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/hg_b200_kernels.o: src/hg_b200_kernels.cu src/hg_b200_common.hpp ../../spec/dsv41f/v1/hg_abi.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/hg_b200_ops.o: src/hg_b200_ops.cpp src/hg_b200_common.hpp ../../spec/dsv41f/v1/hg_abi.h | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(CXX) -shared -o $@ $(OBJS) $(LDFLAGS)

clean:
	rm -rf build
