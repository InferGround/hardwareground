CXX ?= g++
CXXFLAGS := -std=c++20 -O3 -ffp-contract=off -fPIC -Wall -Wextra -Werror
TARGET := build/libhg_cpu_ref.so
SRCS := src/hg_cpu_rt.cpp src/hg_cpu_ops_a.cpp src/hg_cpu_ops_b.cpp src/hg_cpu_ops_c.cpp src/hg_cpu_ops_video.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS) src/hg_cpu_common.hpp ../../spec/dsv41f/v1/hg_abi.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -shared -o $@ $(SRCS) -lm -lpthread

clean:
	rm -rf build
