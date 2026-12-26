#ifndef MRLANG_DIALECT_MRI_MRIOPS_H
#define MRLANG_DIALECT_MRI_MRIOPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
// The library that only rewrites (lib/Rewriter) has the operators and none of
// the ops that are for making kernels.
#ifndef MRLANG_OPERATORS_ONLY
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#endif
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mrlang::mri {
/// True if a tensor of type `a` can stand where one of type `b` is expected:
/// same element type and rank, and every size equal unless one is dynamic.
bool compatible(mlir::RankedTensorType a, mlir::RankedTensorType b);
} // namespace mrlang::mri

#define GET_TYPEDEF_CLASSES
#include "mrlang/Dialect/MRI/MRIOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "mrlang/Dialect/MRI/MRIOps.h.inc"

#endif
