## mrlang C++ core — built on libtorch

add_library(mrlang_core
    core/linop.cpp
    core/basic_ops.cpp
    core/prox.cpp
    core/solvers.cpp
)
set_target_properties(mrlang_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(mrlang_core PUBLIC include)
target_link_libraries(mrlang_core PUBLIC "${TORCH_LIBRARIES}")

if(pybind11_FOUND)
    pybind11_add_module(_mrlang_C python/bindings.cpp)
    target_link_libraries(_mrlang_C PRIVATE mrlang_core)
    # torch_python provides the pybind11 type_caster for at::Tensor
    find_library(TORCH_PYTHON_LIB torch_python
        PATHS "${TORCH_INSTALL_PREFIX}/lib"
        NO_DEFAULT_PATH)
    if(TORCH_PYTHON_LIB)
        target_link_libraries(_mrlang_C PRIVATE "${TORCH_PYTHON_LIB}")
    endif()
    # Install to the python package directory
    install(TARGETS _mrlang_C DESTINATION mrlang COMPONENT python)
endif()
