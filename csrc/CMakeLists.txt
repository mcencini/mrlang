cmake_minimum_required(VERSION 3.15)
project(_mrlang LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 REQUIRED)

include_directories(include)

pybind11_add_module(_mrlang
    python/bindings.cpp
    core/linop.cpp
)
target_compile_options(_mrlang PRIVATE -O3 -march=native)