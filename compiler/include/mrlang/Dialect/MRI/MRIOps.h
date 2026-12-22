#ifndef MRLANG_DIALECT_MRI_MRIOPS_H
#define MRLANG_DIALECT_MRI_MRIOPS_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_TYPEDEF_CLASSES
#include "mrlang/Dialect/MRI/MRIOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "mrlang/Dialect/MRI/MRIOps.h.inc"

#endif
