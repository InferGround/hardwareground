CXX ?= g++
CXXFLAGS := -std=c++17 -O2 -fPIC -Wall -Wextra -Werror
TARGET := build/libhg_template_vendor.so

.PHONY: all clean

all: $(TARGET)

$(TARGET): src/hg_vendor_template.cpp ../../spec/dsv41f/v1/hg_abi.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -shared -o $@ src/hg_vendor_template.cpp -lpthread

clean:
	rm -rf build
