# mrlang compiler: the `mri` MLIR dialect, its passes and the mrlang-opt driver.
#
# Builds against an installed LLVM/MLIR (developed with 18.1):
#   cmake -G Ninja -S compiler -B build/compiler -DMLIR_DIR=/usr/lib/llvm-18/lib/cmake/mlir
#   cmake --build build/compiler
cmake_minimum_required(VERSION 3.20)
project(mrlang-compiler LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)

include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/include ${PROJECT_BINARY_DIR}/include)
# Formulas that the kernels share with the run time.
include_directories(${PROJECT_SOURCE_DIR}/../runtime)
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})
if(NOT LLVM_ENABLE_RTTI)
  add_compile_options(-fno-rtti)
endif()

add_subdirectory(include/mrlang/Dialect/MRI)

# The library that rewrites products on a user's machine (lib/Rewriter) alone:
# what tools/build_rewriter.py builds for the wheels.
option(MRLANG_REWRITER_ONLY "Build rewrite_cpu alone, not the compiler" OFF)
if(MRLANG_REWRITER_ONLY)
  add_subdirectory(lib/Rewriter)
  return()
endif()

add_library(mrlang_mri STATIC
  lib/Dialect/MRI/MRIDialect.cpp
  lib/Dialect/MRI/LowerToLinalg.cpp
  lib/Dialect/MRI/LowerToRuntime.cpp
  lib/Dialect/MRI/LowerEPG.cpp
  lib/Dialect/MRI/LowerMatrix.cpp
  lib/Dialect/MRI/LowerEchoes.cpp
  lib/Dialect/MRI/LowerTrains.cpp
  lib/Dialect/MRI/LowerWavelet.cpp
  lib/Dialect/MRI/WalkStencils.cpp
  lib/Dialect/MRI/ReuseBuffers.cpp
  lib/Dialect/MRI/SharePlaces.cpp
  lib/Dialect/MRI/EmitSpokes.cpp
  lib/Dialect/MRI/PrintScalars.cpp
  lib/Dialect/MRI/ShareReads.cpp
  lib/Dialect/MRI/DevicePasses.cpp
  lib/Dialect/MRI/EmitLines.cpp
  lib/Dialect/MRI/NormalRules.cpp
  lib/Dialect/MRI/SimplifyProducts.cpp)
add_dependencies(mrlang_mri MLIRMRIOpsIncGen)

# Distribution builds of LLVM ship one libMLIR; a development build ships
# component libraries.  Link whichever exists.
if(TARGET MLIR)
  set(MRLANG_MLIR_LIBS MLIR LLVM)
else()
  get_property(_dialects GLOBAL PROPERTY MLIR_DIALECT_LIBS)
  get_property(_conversions GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
  set(MRLANG_MLIR_LIBS ${_dialects} ${_conversions} MLIROptLib)
endif()
target_link_libraries(mrlang_mri PUBLIC ${MRLANG_MLIR_LIBS})

add_executable(mrlang-opt tools/mrlang-opt/mrlang-opt.cpp)
target_link_libraries(mrlang-opt PRIVATE mrlang_mri)

add_subdirectory(lib/Rewriter)
