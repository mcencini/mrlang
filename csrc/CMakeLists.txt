## mrlang C++ core — built on libtorch

add_library(mrlang_core
    core/linop.cpp
    core/basic_ops.cpp
    core/prox.cpp
    core/solvers.cpp
)
target_include_directories(mrlang_core PUBLIC include)
target_link_libraries(mrlang_core PUBLIC "${TORCH_LIBRARIES}")

if(pybind11_FOUND)
    pybind11_add_module(_mrlang_C python/bindings.cpp)
    target_link_libraries(_mrlang_C PRIVATE mrlang_core)
    # Install to the python package directory
    install(TARGETS _mrlang_C DESTINATION mrlang)
endif()
