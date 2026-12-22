//===- MRIOps.td - the mri dialect -------------------------*- tablegen -*-===//
//
// Operator-level IR for MR computation.  A value of type !mri.linop is a
// linear map, not data: composing and taking adjoints builds a description,
// and only mri.apply computes anything.  Lowering decides how.
//
//===----------------------------------------------------------------------===//

#ifndef MRLANG_MRI_OPS
#define MRLANG_MRI_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def MRI_Dialect : Dialect {
  let name = "mri";
  let summary = "Linear operators for magnetic resonance computation.";
  let cppNamespace = "::mrlang::mri";
  let useDefaultTypePrinterParser = 1;
}

class MRI_Op<string mnemonic, list<Trait> traits = []>
    : Op<MRI_Dialect, mnemonic, traits>;

def MRI_LinopType : TypeDef<MRI_Dialect, "Linop"> {
  let mnemonic = "linop";
  let summary = "A linear operator (a map, not data).";
}

def MRI_DiagonalOp : MRI_Op<"diagonal", [Pure]> {
  let summary = "Element-wise multiplication by a tensor of weights.";
  let arguments = (ins AnyRankedTensor:$weights);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$weights attr-dict `:` type($weights)";
}

def MRI_ComposeOp : MRI_Op<"compose", [Pure]> {
  let summary = "Product of operators; the last factor is applied first.";
  let arguments = (ins Variadic<MRI_LinopType>:$factors);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$factors attr-dict";
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def MRI_AdjointOp : MRI_Op<"adjoint", [Pure]> {
  let summary = "Adjoint (conjugate transpose) of an operator.";
  let arguments = (ins MRI_LinopType:$input);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$input attr-dict";
  let hasCanonicalizer = 1;
}

def MRI_ApplyOp : MRI_Op<"apply", [Pure, AllTypesMatch<["input", "result"]>]> {
  let summary = "Apply an operator to a tensor.";
  let description = [{
    The only op of the dialect that computes data.  The spike supports
    operators that preserve the tensor type; shape-changing operators need
    typed linops (domain and codomain), which is the next step.
  }];
  let arguments = (ins MRI_LinopType:$op, AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$op `,` $input attr-dict `:` type($input)";
}

#endif // MRLANG_MRI_OPS
