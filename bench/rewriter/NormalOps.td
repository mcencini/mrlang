// The operators of the compiler's dialect (compiler/include/mrlang/Dialect/
// MRI/MRIOps.td), and what the normal-operator rules need beside them: the
// non-uniform transform, sums, and weights that are made before the solve.
include "mrlang/Dialect/MRI/MRIOps.td"

def MRI_NufftOp : MRI_Op<"nufft", [Pure]> {
  let summary = "A non-uniform FFT, with a basis along the frames if given.";
  // `sets`: how its normal runs, 0 for one zero-filled convolution, else the
  // number of frequency sets.  The planner chooses; the rule only obeys.
  let arguments = (ins AnyRankedTensor:$traj, Optional<AnyRankedTensor>:$basis,
                       I64Attr:$ndim, I64Attr:$sets, UnitAttr:$real);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$traj (`basis` $basis^ `:` type($basis))? attr-dict `:` type($traj) `as` type($result)";
}

def MRI_SumOp : MRI_Op<"sum", [Pure]> {
  let summary = "Sum of operators between the same spaces.";
  let arguments = (ins Variadic<MRI_LinopType>:$terms);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$terms attr-dict `:` type($terms) `as` type($result)";
}

// Weights made once, before the first application: what the run time has to
// compute, not how.
def MRI_EnergyOp : MRI_Op<"energy", [Pure]> {
  let summary = "|w|^2, summed over the leading axes the result lacks.";
  let arguments = (ins AnyRankedTensor:$weights);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$weights attr-dict `:` type($weights) `->` type($result)";
}
def MRI_GramOp : MRI_Op<"gram", [Pure]> {
  let summary = "B^H |m|^2 B at every sample, upper triangle.";
  let arguments = (ins AnyRankedTensor:$mask, AnyRankedTensor:$basis);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$mask `,` $basis attr-dict `:` type($mask) `,` type($basis) `->` type($result)";
}
def MRI_TransferOp : MRI_Op<"transfer", [Pure]> {
  let summary = "The function of samples: of all lags, or of one frequency set.";
  let arguments = (ins AnyRankedTensor:$traj, Optional<AnyRankedTensor>:$basis, I64Attr:$set);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$traj (`basis` $basis^ `:` type($basis))? attr-dict `:` type($traj) `->` type($result)";
}
def MRI_RampOp : MRI_Op<"ramp", [Pure]> {
  let summary = "The linear phase of one frequency set.";
  let arguments = (ins I64Attr:$set);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}
