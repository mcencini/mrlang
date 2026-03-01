cmake_minimum_required(VERSION 3.18)
project(mrlang LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# ---- libtorch ----
# Auto-detect libtorch from the installed torch package.
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
        "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE _TORCH_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _TORCH_PREFIX_RESULT
)
if(_TORCH_PREFIX_RESULT EQUAL 0 AND _TORCH_PREFIX)
    list(APPEND CMAKE_PREFIX_PATH "${_TORCH_PREFIX}")
endif()

find_package(Torch REQUIRED)

# ---- pybind11 (for Python bindings) ----
find_package(pybind11 CONFIG REQUIRED)

# ---- Core library (libtorch-based) ----
add_subdirectory(csrc)
