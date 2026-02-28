cmake_minimum_required(VERSION 3.18)
project(mrlang LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- libtorch ----
find_package(Torch REQUIRED)

# ---- pybind11 (for Python bindings) ----
find_package(pybind11 QUIET)

# ---- Core library (libtorch-based) ----
add_subdirectory(csrc)
