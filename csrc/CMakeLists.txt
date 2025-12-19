cmake_minimum_required(VERSION 3.15)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find pybind11
find_package(pybind11 REQUIRED)

# Include our headers
include_directories(
    include
    ${CMAKE_CURRENT_SOURCE_DIR}/../external/bart/src  # BART headers
)

# Add module
pybind11_add_module(_mrlang
    core/linop.cpp
    core/tensor.cpp
    python/bindings.cpp
    python/numpy.cpp   # include numpy helpers for template instantiation
)

# Optional compiler flags
target_compile_options(_mrlang PRIVATE -O3 -march=native)
