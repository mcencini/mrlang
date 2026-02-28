cmake_minimum_required(VERSION 3.18)
project(mrlang LANGUAGES CXX)

# ---- C++ standard ----
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ---- Python ----
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)

# ---- libtorch (must come from active Python env) ----
# We intentionally require torch to already be installed.
# This avoids ABI/version mismatch caused by build isolation.

execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
            "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE _TORCH_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _TORCH_PREFIX_RESULT
)

if(NOT _TORCH_PREFIX_RESULT EQUAL 0 OR NOT _TORCH_PREFIX)
    message(FATAL_ERROR
        "\n"
        "Torch was not found in the active Python environment.\n"
        "mrlang must be built against an existing PyTorch installation.\n\n"
        "Fix:\n"
        "  pip install torch\n"
        "  pip install --no-build-isolation mrlang\n"
        "\n"
    )
endif()

list(APPEND CMAKE_PREFIX_PATH "${_TORCH_PREFIX}")

find_package(Torch REQUIRED)

# ---- pybind11 ----
find_package(pybind11 CONFIG REQUIRED)

# ---- Core C++ library ----
add_subdirectory(csrc)
