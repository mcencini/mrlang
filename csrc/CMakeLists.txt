cmake_minimum_required(VERSION 3.15)
project(_mrlang LANGUAGES CXX)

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
    python/bindings.cpp
    core/linop.cpp
    python/numpy.cpp   # include numpy helpers for template instantiation
)

# Optional compiler flags
target_compile_options(_mrlang PRIVATE -O3 -march=native)
