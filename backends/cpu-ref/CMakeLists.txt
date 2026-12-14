cmake_minimum_required(VERSION 3.20)
project(hg_cpu_ref LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(hg_cpu_ref SHARED
    src/hg_cpu_rt.cpp
    src/hg_cpu_ops_a.cpp
    src/hg_cpu_ops_b.cpp
)
target_include_directories(hg_cpu_ref PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../spec/dsv41f/v1")
target_compile_options(hg_cpu_ref PRIVATE -O3 -ffp-contract=off -Wall -Wextra -Werror)
target_link_libraries(hg_cpu_ref PRIVATE m pthread)
