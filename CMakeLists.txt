cmake_minimum_required(VERSION 3.18)
project(mrlang LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- libtorch ----
# scikit-build-core passes CMAKE_PREFIX_PATH from pyproject.toml;
# fall back to torch.utils.cmake_prefix_path at configure time.
if(NOT DEFINED CMAKE_PREFIX_PATH OR CMAKE_PREFIX_PATH STREQUAL "")
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
            "import torch; print(torch.utils.cmake_prefix_path)"
        OUTPUT_VARIABLE _TORCH_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_TORCH_PREFIX)
        list(APPEND CMAKE_PREFIX_PATH "${_TORCH_PREFIX}")
    endif()
endif()

find_package(Torch REQUIRED)

# ---- pybind11 (for Python bindings) ----
find_package(pybind11 CONFIG REQUIRED)

# ---- Core library (libtorch-based) ----
add_subdirectory(csrc)
