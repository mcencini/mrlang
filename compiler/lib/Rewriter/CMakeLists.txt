# mrlang_rewrite: the rules of lib/Dialect/MRI/NormalRules.cpp for the products
# a user writes, on a machine without a compiler.  MLIR's IR and its greedy
# rewriter are linked in; what makes kernels is not there.  The operators are
# generated a second time without the ops that need it (MRLANG_OPERATORS_ONLY).
if(NOT TARGET MLIRTransformUtils)
  message(STATUS "mrlang_rewrite: needs MLIR's static libraries, not built")
  return()
endif()

set(LLVM_TARGET_DEFINITIONS
    ${PROJECT_SOURCE_DIR}/include/mrlang/Dialect/MRI/MRIOps.td)
set(_out mrlang/Dialect/MRI)
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${_out})
# In quotes of its own: the command goes through a shell, or cmd.exe.
set(_only "\"--op-exclude-regex=mri.(epg|decays|series|accumulate|fft_kernel|dwt_kernel|echoes_kernel|dual_ramp|lines)\"")
mlir_tablegen(${_out}/MRIOps.h.inc -gen-op-decls ${_only})
mlir_tablegen(${_out}/MRIOps.cpp.inc -gen-op-defs ${_only})
mlir_tablegen(${_out}/MRIOpsTypes.h.inc -gen-typedef-decls
              -typedefs-dialect=mri)
mlir_tablegen(${_out}/MRIOpsTypes.cpp.inc -gen-typedef-defs
              -typedefs-dialect=mri)
mlir_tablegen(${_out}/MRIOpsDialect.h.inc -gen-dialect-decls -dialect=mri)
mlir_tablegen(${_out}/MRIOpsDialect.cpp.inc -gen-dialect-defs -dialect=mri)
add_public_tablegen_target(MLIRMRIOperatorsIncGen)

add_library(mrlang_rewrite SHARED Rewriter.cpp
  ${PROJECT_SOURCE_DIR}/lib/Dialect/MRI/MRIDialect.cpp
  ${PROJECT_SOURCE_DIR}/lib/Dialect/MRI/NormalRules.cpp)
add_dependencies(mrlang_rewrite MLIRMRIOperatorsIncGen)
target_include_directories(mrlang_rewrite BEFORE
  PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(mrlang_rewrite PRIVATE MRLANG_OPERATORS_ONLY)
set_target_properties(mrlang_rewrite PROPERTIES
  PREFIX "" OUTPUT_NAME rewrite_cpu
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(MSVC)
  target_compile_options(mrlang_rewrite PRIVATE /EHsc /Zc:preprocessor /bigobj)
else()
  target_compile_options(mrlang_rewrite PRIVATE -ffunction-sections
    -fdata-sections)
endif()
# By file, not by target: a distribution's targets ask for its libLLVM.so.
set(_archives "")
foreach(_lib MLIRTransformUtils MLIRRewrite MLIRRewritePDL MLIRPDLToPDLInterp
        MLIRPDLInterpDialect MLIRPDLDialect MLIRPass MLIRAnalysis
        MLIRInferTypeOpInterface MLIRSideEffectInterfaces
        MLIRControlFlowInterfaces MLIRCallInterfaces MLIRFunctionInterfaces
        MLIRLoopLikeInterface MLIRBytecodeOpInterface MLIRIR MLIRSupport
        LLVMSupport LLVMDemangle)
  if(TARGET ${_lib})
    list(APPEND _archives $<TARGET_FILE:${_lib}>)
  endif()
endforeach()
get_target_property(_system LLVMSupport INTERFACE_LINK_LIBRARIES)
list(FILTER _system EXCLUDE REGEX "LLVM|NOTFOUND|zstd")
if(LLVM_ENABLE_ZSTD) # its target is not found without zstd's own headers
  find_library(MRLANG_ZSTD NAMES zstd libzstd.so.1 REQUIRED)
  list(APPEND _system ${MRLANG_ZSTD})
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_libraries(mrlang_rewrite PRIVATE -Wl,--start-group ${_archives}
    -Wl,--end-group)
  target_link_options(mrlang_rewrite PRIVATE -static-libstdc++ -static-libgcc
    -Wl,--gc-sections,--exclude-libs,ALL,--as-needed,-z,defs,-s)
else()
  target_link_libraries(mrlang_rewrite PRIVATE ${_archives})
  if(APPLE)
    target_link_options(mrlang_rewrite PRIVATE -Wl,-dead_strip
      -Wl,-dead_strip_dylibs -Wl,-x
      -Wl,-exported_symbol,_mrlang_cpu_rewrite
      -Wl,-exported_symbol,_mrlang_cpu_slabs)
  endif()
endif()
# After the archives that call them; what LLVM was built with decides which.
target_link_libraries(mrlang_rewrite PRIVATE ${_system})
