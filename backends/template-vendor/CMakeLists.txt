cmake_minimum_required(VERSION 3.16)
project(hg_template_vendor LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(hg_template_vendor SHARED src/hg_vendor_template.cpp)
target_include_directories(hg_template_vendor PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../spec/dsv41f/v1")
target_link_libraries(hg_template_vendor PRIVATE pthread)
