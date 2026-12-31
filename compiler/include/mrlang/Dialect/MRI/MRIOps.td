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
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.td"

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
  let summary = "A linear operator (a map, not data) between two tensor types.";
  let description = [{
    `!mri.linop<tensor<256x256xcomplex<f32>> -> tensor<8x256x256xcomplex<f32>>>`
    maps the first tensor type (the domain) to the second (the codomain).
    Sizes may be dynamic; whatever is static is checked when operators are
    composed or applied.
  }];
  let parameters = (ins "::mlir::RankedTensorType":$domain,
                        "::mlir::RankedTensorType":$codomain);
  let assemblyFormat = "`<` $domain `->` $codomain `>`";
}

//===----------------------------------------------------------------------===//
// Operators
//===----------------------------------------------------------------------===//

def MRI_MultiplyOp : MRI_Op<"multiply", [Pure]> {
  let summary = "Multiplication by a tensor of weights, with broadcasting.";
  let description = [{
    Shapes are aligned on the right, as in NumPy.  The codomain may have more
    leading dimensions than the domain: the forward map then replicates the
    input along them (one image times a stack of coil maps gives a stack of
    coil images) and the adjoint sums over them after multiplying by the
    conjugate weights.  With equal domain and codomain this is a diagonal
    operator; real weights on complex data are allowed (a sampling mask).

    The weights' element type is how they are *stored*; the linop type says
    what is *computed*.  Real weights may be narrower than the data's real
    type (`bf16`, `f16`) and are widened inside the pass that uses them.
    With `pairs`, complex weights are stored in a real type as (re, im) along
    a trailing dimension of size two, which is how complex weights are kept
    in a narrow type that has no complex form of its own.

    With `rounded` a kernel may round complex weights to 32 bits a number
    where it copies them anyway (runtime/cuda/lines/columns.cuh): 2e-4 of the
    product, for less memory traffic.

    With `each`, the weights may be shorter than the codomain along its second
    axis: every entry then serves as many neighbours, such as the coil maps of a
    slice all its coefficients.
  }];
  let arguments = (ins AnyRankedTensor:$weights, UnitAttr:$pairs, UnitAttr:$rounded,
                       UnitAttr:$each);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$weights attr-dict `:` type($weights) `as` type($result)";
  let hasVerifier = 1;
}

def MRI_ExpandOp : MRI_Op<"expand", [Pure]> {
  let summary = "An array made of a small one by a matrix along each of its last axes.";
  let description = [{
    `out[.., i, j, k] = sum_{a, b, c} by_0[i, a] by_1[j, b] by_2[k, c] core[.., a, b, c]`

    Not an operator but its weights: `mri.multiply` by the result.  Coil maps
    kept as k-space kernels are that, with the transform of a few samples
    about the centre as the matrices.  They have to be such a transform, of
    this length or of a longer grid: a card's kernel goes from one sample to
    the next by a power of one root (half_made.cuh).  A kernel that takes the product a
    piece at a time makes the weights a piece at a time
    (runtime/cuda/lines/made.cuh); a plain one makes all of them.
  }];
  let arguments = (ins AnyRankedTensor:$core, Variadic<AnyRankedTensor>:$by);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat =
      "$core `by` $by attr-dict `:` type($core) `,` type($by) `->` type($result)";
  let hasVerifier = 1;
}

def MRI_FFTOp : MRI_Op<"fft", [Pure]> {
  let summary = "Unitary discrete Fourier transform over the given axes.";
  let description = [{
    `centered` puts the zero frequency and the image origin at index n/2
    along every transformed axis.  The transform is scaled by 1/sqrt(N), so
    the adjoint is the inverse.
  }];
  let arguments = (ins DenseI64ArrayAttr:$axes, UnitAttr:$centered,
                       UnitAttr:$inverse);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def MRI_RampOp : MRI_Op<"ramp", [Pure]> {
  let summary = "Multiplication by the phase that moves the lines along an axis.";
  let description = [{
    On an array that a plain transform along `axis` made, `n` long there:

    `out[i] = exp(-2 pi i f (moved + lo c_lo + hi c_hi)) x[i]`

    with `f` the frequency of `i[axis]` in cycles a place, negative from
    `n / 2` on, and `c` the places along the two others of the last three
    axes, counted from `size / 2`, `lo` along the inner one of them.  Between
    the transform and its adjoint that is a shift of every line by its own
    number of places: a shear, or a move of all of them.

    `(lo, hi, moved)` are `numbers`, in double precision, or `numbers[s]` for
    the `s`-th array along the axis in front of the last three: a pose for
    every shot, say.  The weights follow from them and are an array nowhere.  The operator is
    unitary; its adjoint is the ramp of the negative numbers.
  }];
  let arguments = (ins AnyRankedTensor:$numbers, I64Attr:$axis);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$numbers attr-dict `:` type($numbers) `as` type($result)";
  let hasVerifier = 1;
}

def MRI_PadOp : MRI_Op<"pad", [Pure]> {
  let summary = "Centered zero-padding; the adjoint is centered cropping.";
  let description = [{
    The input lands in the middle of a zero tensor: along each dimension its
    index n/2 goes to index N/2, which keeps the origin of a centered FFT in
    place.  The operands are the sizes of the domain followed by the sizes of
    the codomain, as run-time values, since neither can be read off the other.
    Every codomain size must be at least the domain size; the caller checks.

    With `corner` the input keeps its place at the start of every dimension
    and the zeros follow it: the zero-fill of a convolution taken on a longer
    grid, where no origin has to stay centred.

    With `wraps`, along the last three axes, the image's, its index n/2 goes to index 0
    and those before it to the end of the axis: a transform of the grid is then centred
    about the image's middle without being a centred one (the fine grid of `mri.grid`).
    The axes in front, coils and coefficients, keep their size and their order.
  }];
  let arguments = (ins Variadic<Index>:$sizes, UnitAttr:$corner, UnitAttr:$wraps);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$sizes attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def MRI_FoldOp : MRI_Op<"fold", [Pure]> {
  let summary = "Sums of equidistant places onto a short grid; the adjoint repeats.";
  let description = [{
    What regular undersampling does to an image: places a whole number of
    sample spacings apart fall on each other, each with a phase.  The `k`
    grid axes from `axis` on, `k` being 1 or 2, become `k` shorter ones:

    `out[.., q, i..] = sum_a phases[to[a, q]] * x[.., to[a, q], i..]`

    where `to[a, q]` are the `k` indices on the long grid of the `a`-th place
    that falls on `q`.  The adjoint is one read for every place `r`,
    `out[.., r, i..] = conj(phases[r]) * x[.., from[r], i..]`, zero where the
    first of `from[r]` is negative (a place that nothing falls from).  With
    one place for every `q` the operator picks the samples of a pattern, and
    its adjoint puts them back among zeros.  `partial`: on some `q` no place
    falls, the first of its `to` being negative, and the sum there is zero.

    The tables are data, 32-bit, `to` of `(places, short grid.., k)` and
    `from` of `(long grid.., k)`, so one kernel serves every pattern.  A
    pointwise pass before the operator is computed where its values are
    read: the long array between them, one for each coil, is never made.

    Where a fold over two axes keeps the size of one of them, as the second
    fold of lines that were transformed in between does, a place keeps its
    index along that axis, and the places that fall together are the same all
    along it; only the phases differ.  The one-pass kernels for a card
    (EmitLines.cpp, `emitFolded`) build on that.
  }];
  let arguments = (ins AnyRankedTensor:$to, AnyRankedTensor:$from,
                       AnyRankedTensor:$phases, I64Attr:$axis,
                       UnitAttr:$partial);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$to `,` $from `,` $phases attr-dict `:` type($to) `,` type($from) `,` type($phases) `as` type($result)";
  let hasVerifier = 1;
}

def MRI_StencilOp : MRI_Op<"stencil", [Pure]> {
  let summary = "Weighted finite offsets on a fixed grid.";
  let description = [{
    A field on a static grid. Each successive spatial-rank-sized slice of
    offsets is one signed displacement d[t]. The periodic flags choose
    wrap (true) or zero exterior (false) independently on each axis.
    An optional clamp flag per axis changes zero exterior to extension
    by the nearest endpoint. Periodic axes cannot also be clamped.
    Sum w[t,p] x[p + d[t]] at p in term order, including repeated offsets.
    The weight tensor has shape (terms) or (terms, grid). The adjoint
    gathers with the conjugated weight at each source point. Include
    every preimage of a clamped endpoint, including at corners.

    Optional positive strides s decimate the output. The output extent
    on each axis is ceil(input extent / s). Offsets are measured on
    the input grid from the anchor s*p. Sitewise coefficients are on
    the output grid and the transpose gathers only from retained sites.

    With routes, fields have a leading channel dimension. One triple
    (output channel, input channel, weight slot) per term specifies the
    sum at each output channel. Weights have shape (slots) or (slots,
    grid) and slots may repeat. Offsets and boundaries remain spatial.

    Each fixed factor z[j] multiplies the term by z[j][s*p + e[j,t]]
    with the same grid extension. Store factor_offsets in factor, term,
    axis order. Optional factor_channels selects one input channel per
    factor and term, defaulting to the primary field channel. A -1 entry
    omits the factor entirely, even at a zero boundary. A scalar field
    has channel 0. Optional active_terms drops whole terms, preserving
    weight slots when differentiating w.r.t. an omitted factor.
    For fixed weights and factors the map stays linear in x. Exchanging
    an active factor, its channels and its offsets with x and those of x
    gives the derivative in that factor.

    With by_weights the given operand is the fixed field x. The domain
    is now the weight tensor. The forward map is the same sum applied
    to weight tangents. Its adjoint sums conj(x[s*p + d[t]]) y[p] over
    uses of each weight, including each conjugated factor if present,
    taking the real part for real weights.
  }];
  let arguments = (ins AnyRankedTensor:$given, Variadic<AnyRankedTensor>:$factor,
                       DenseI64ArrayAttr:$offsets,
                       OptionalAttr<DenseI64ArrayAttr>:$strides,
                       OptionalAttr<DenseI64ArrayAttr>:$factor_offsets,
                       OptionalAttr<DenseI64ArrayAttr>:$factor_channels,
                       OptionalAttr<DenseBoolArrayAttr>:$active_terms,
                       DenseBoolArrayAttr:$periodic,
                       OptionalAttr<DenseBoolArrayAttr>:$clamp,
                       OptionalAttr<DenseI64ArrayAttr>:$routes, UnitAttr:$by_weights);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$given (`factor` $factor^ `:` type($factor))? attr-dict `:` type($given) `as` type($result)";
  let hasVerifier = 1;
}

def MRI_GradOp : MRI_Op<"grad", [Pure]> {
  let summary = "Periodic forward differences along the given axes, stacked.";
  let description = [{
    The codomain has one more leading dimension, of size `axes.size()`:
    `out[a, i] = x[i + e(axes[a])] - x[i]`, indices wrapping around.  The
    adjoint is minus the periodic divergence, `out[i] = sum_a x[a, i -
    e(axes[a])] - x[a, i]`.  Each direction is one pass over the data.
  }];
  let arguments = (ins DenseI64ArrayAttr:$axes);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def MRI_MixOp : MRI_Op<"mix", [Pure]> {
  let summary = "A matrix applied along one axis, optionally varying per voxel.";
  let description = [{
    `out[.., k, i..] = sum_j w[k, j, i..] * x[.., j, i..]`, with `k` and `j`
    indexing dimension `axis` of the codomain and of the domain.  The weights
    have the two matrix dimensions first; their remaining dimensions align
    with the trailing dimensions of the data and may be absent (one matrix
    for all voxels: a temporal basis) or present (a matrix per k-space
    sample: the normal operator of a basis under a sampling pattern).  The
    adjoint applies the conjugate transpose.  One pass in each direction.

    With `over = n` the matrix varies over the `n` axes before `axis` too, and the
    weights have them first: `w[h.., k, j, i..]`.  This is off-resonance in
    echo-planar imaging, where every partition has a matrix from phase encodes to
    lines for each place along the readout.

    With `packed`, the matrix is Hermitian and only its upper triangle is
    given, as one leading dimension of `n (n + 1) / 2` entries in BART's
    order (`upper_triag_idx` in src/num/triagmat.c: entry `(i, j)` with
    `i <= j` at `i + j (j + 1) / 2`); the lower triangle is read as the
    conjugate.  This is how bartorch keeps the normal operator of a
    subspace basis (`upper_triag` in src/csrc/substitute/nufft_finufft.c).

    A packed matrix may be kept only at some places of the trailing
    dimensions: `places` holds, for each of them, where its entries lie in
    the weights' second dimension, or a negative number where the matrix is
    zero.  The weights are then `(n (n + 1) / 2, kept)`.  This is bartorch's
    function kept only where the samples reach (`compress_psf`, same file).

    With `runs`, what is kept of every line along the last dimension is one
    run, and `places` has two numbers a line, `(lines.., 2)`: where the run
    lies in the weights' second dimension, and the entry it starts at with
    its length 16 bits up.  It may go past the end of the line and on from
    its beginning.

    With `mirrored`, a real matrix `(K, J)` is its own mirror image, so that a kernel
    may take half the products: bit 1 is set, bit 2 where row `k` belongs to `K - k`
    and not to `K - 1 - k`, and bit 4 likewise for the columns.  Row 0 is without a
    partner then.  This is ramp resampling between symmetric readouts.
  }];
  let arguments = (ins AnyRankedTensor:$weights, Optional<AnyRankedTensor>:$places,
                       I64Attr:$axis,
                       DefaultValuedAttr<BoolAttr, "false">:$packed,
                       DefaultValuedAttr<I64Attr, "0">:$over,
                       DefaultValuedAttr<BoolAttr, "false">:$runs,
                       DefaultValuedAttr<I64Attr, "0">:$mirrored);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$weights (`at` $places^)? attr-dict `:` type($weights) (`,` type($places)^)? `as` type($result)";
  let hasVerifier = 1;
}

def MRI_EchoesOp : MRI_Op<"echoes", [Pure]> {
  let summary = "The lines of an echo train from a place along the readout, field map and all.";
  let description = [{
    `out[.., r, k, l, x] = w[k, l] sum_{q, y} x[.., z, y, x] exp(2 pi i (field[z, y, x] t -
    (y - ny / 2) ky / ny - (z - nz / 2) kz / nz))` with `z = q nz / folds + r`: the sum of
    the partitions that fall on each other, before a transform along the others.

    In echo-planar imaging every line has a time of its own, and off-resonance is exact
    so.  From an echo of a shot to its next the time, `ky` and `kz` grow by the same
    steps.  So the lines come in runs of a few, `runs[k]` has the time, twice `ky` and
    twice `kz` in the middle of one, and `steps` half the time, `ky` and `kz` from line
    to line.  On a card the number of lines in a run is static and even: the kernel is
    written for it (LowerEchoes.cpp).  On a processor a run is a whole shot, of any
    number of lines, and is transformed (LowerTrains.cpp).
  }];
  let arguments = (ins AnyRankedTensor:$field, AnyRankedTensor:$runs,
                       AnyRankedTensor:$weights, AnyRankedTensor:$steps, Index:$folds);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = [{
    $field `,` $runs `,` $weights `,` $steps `,` $folds attr-dict `:` type($field) `,`
    type($runs) `,` type($weights) `,` type($steps) `as` type($result)
  }];
  let hasVerifier = 1;
}

def MRI_RealPartOp : MRI_Op<"real_part", [Pure]> {
  let summary = "Drop the imaginary part of the first entries of the leading axis.";
  let description = [{
    `out[k, i..] = re(x[k, i..])` for `k < count`, and `x[k, i..]` beyond.
    This is how the Jacobian of a signal model is written as a product of
    linear operators on complex data: real tissue parameters come first,
    the complex amplitude last.  It is linear over the real numbers, and its
    own adjoint for the real inner product.  One pass, which fuses.

    With `scale`, over the trailing dimensions, the first entries are then
    multiplied by it: `out[k, i..] = scale[i..] re(x[k, i..])`, and the
    adjoint takes `re(conj(scale[i..]) y[k, i..])`.  The derivative of
    `amplitude * signal(tissue)` by the tissue is the amplitude times a real
    matrix, so the matrix behind it needs a third or less of the memory.
  }];
  let arguments = (ins Index:$count, Optional<AnyRankedTensor>:$scale);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$count (`scale` $scale^ `:` type($scale))? attr-dict `as` type($result)";
}

def MRI_PairsOp : MRI_Op<"pairs", [Pure]> {
  let summary = "A real image, kept as half as many complex numbers.";
  let description = [{
    `out[.., i] = scale[.., i] r[.., i]` for the real image `r` whose neighbours `2 i`
    and `2 i + 1` along the last axis are the parts of `x[.., i]`.  The adjoint, for the
    inner product `Re <a, b>`, keeps `re(conj(scale) y)` in the same way.  Solvers that
    know an image to be real, but for a phase, hold half as much for it.
  }];
  let arguments = (ins Optional<AnyRankedTensor>:$scale);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "(`scale` $scale^ `:` type($scale))? attr-dict `as` type($result)";
}

def MRI_JointOp : MRI_Op<"joint", [Pure]> {
  let summary = "The derivative of coil images whose coil maps are unknown too.";
  let description = [{
    The images of a series are `maps[c] * images[t]`, where the images come
    from a signal model of `P` parameters and the `C` coil maps are unknowns
    of the same solve (BART's `moba`, `nlinv`).  By the product rule, a step
    `x` of `(P + C, i..)`, the parameters first and then the maps, moves
    them by

    `out[c, t, i..] = maps[c, i..] sum_p jac[t, p, i..] x[p, i..]
                      + images[t, i..] x[P + c, i..]`

    The adjoint gives `sum_t conj(jac[t, p]) sum_c conj(maps[c]) y[c, t]`
    and, for the maps, `sum_t conj(images[t]) y[c, t]`.
  }];
  let arguments = (ins AnyRankedTensor:$jac, AnyRankedTensor:$images,
                       AnyRankedTensor:$maps);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$jac `,` $images `,` $maps attr-dict `:` type($jac) `,` type($images) `,` type($maps) `as` type($result)";
  let hasVerifier = 1;
}

def MRI_DecaysOp : MRI_Op<"decays", [Pure]> {
  let summary = "A model's derivative made of its formula, a decay at every place.";
  let description = [{
    `out[t, p, i..] = a[t, p] + b[t, p] exp(-after[t] rates[i..])`

    Like `mri.expand` not an operator but the weights of one, for `mri.joint`:
    a kernel that takes them a place at a time never holds them.

    With `slots`, a tissue for each `p`, the rates have an axis of the tissues in
    front: `rates[slots[p], i..]`.
  }];
  let arguments = (ins AnyRankedTensor:$a, AnyRankedTensor:$b,
                       AnyRankedTensor:$after, AnyRankedTensor:$rates,
                       OptionalAttr<DenseI64ArrayAttr>:$slots);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$a `,` $b `,` $after `,` $rates attr-dict `:` type($a) `,` type($b) `,` type($after) `,` type($rates) `->` type($result)";
}

def MRI_SeriesOp : MRI_Op<"series", [Pure]> {
  let summary = "The images of a model that is linear in its last maps.";
  let description = [{
    `out[t, i..] = sum_j jac[t, P - K + j, i..] maps[j, i..]`, with the `K` maps
    that the model is linear in: by its derivative its images need not be held.
    `P` and `K` are known.
  }];
  let arguments = (ins AnyRankedTensor:$jac, AnyRankedTensor:$maps);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$jac `,` $maps attr-dict `:` type($jac) `,` type($maps) `->` type($result)";
}

def MRI_EchoSignalsOp : MRI_Op<"echo_signals", [Pure]> {
  let summary = "What is left of a signal at some times: a decay and a phase.";
  let description = [{
    `out[t, i..] = exp(-times[t] rates[i..])` with complex rates, as `mri.decays`
    never held.
  }];
  let arguments = (ins AnyRankedTensor:$times, AnyRankedTensor:$rates);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$times `,` $rates attr-dict `:` type($times) `,` type($rates) `->` type($result)";
}

def MRI_WeighOp : MRI_Op<"weigh", [Pure]> {
  let summary = "A series times numbers of its images and maps.";
  let description = [{
    `out[t, p, i..] = by[t, p, i..] series[t, i..]`, where `by` may be the same at
    every place, `by[t, p]`.
  }];
  let arguments = (ins AnyRankedTensor:$by, AnyRankedTensor:$series);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$by `,` $series attr-dict `:` type($by) `,` type($series) `->` type($result)";
}

def MRI_AccumulateOp : MRI_Op<"accumulate", [Pure, AllTypesMatch<["input", "given", "result"]>]> {
  let summary = "given + factor * input";
  let arguments = (ins AnyRankedTensor:$input, AnyFloat:$factor, AnyRankedTensor:$given);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input `,` $factor `,` $given attr-dict `:` type($input) `,` type($factor)";
}

def MRI_DwtOp : MRI_Op<"dwt", [Pure]> {
  let summary = "One periodic two-channel wavelet step along an axis, on a block.";
  let description = [{
    Inside the block `[0, extents)` the entries along `axis` are replaced by
    their low-pass half followed by their high-pass half:
    `out[c * n/2 + k] = sum_j f[c, j] * x[(2k + j) mod n]` with `n` the
    block's extent along the axis and `f` the `2 x L` real filter bank.
    Entries outside the block pass through, which is what lets the levels of
    a transform be steps on shrinking blocks of one tensor.  The adjoint is
    the transpose (the inverse, for an orthogonal bank).  One pass each way.
  }];
  let arguments = (ins AnyRankedTensor:$filters, Variadic<Index>:$extents,
                       I64Attr:$axis);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$filters `,` $extents attr-dict `:` type($filters) `as` type($result)";
  let hasVerifier = 1;
}

def MRI_ComposeOp : MRI_Op<"compose",
    [Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Product of operators; the last factor is applied first.";
  let arguments = (ins Variadic<MRI_LinopType>:$factors);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$factors attr-dict `:` type($factors)";
  let hasCanonicalizer = 1;
  let hasVerifier = 1;
}

def MRI_AdjointOp : MRI_Op<"adjoint",
    [Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Adjoint (conjugate transpose) of an operator.";
  let arguments = (ins MRI_LinopType:$input);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$input attr-dict `:` type($input)";
  let hasCanonicalizer = 1;
}

def MRI_ApplyOp : MRI_Op<"apply",
    [Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let summary = "Apply an operator to a tensor.";
  let description = [{
    The only operator-level op that computes data.  The input must have the
    operator's domain type and the result has its codomain type.
  }];
  let arguments = (ins MRI_LinopType:$op, AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$op `,` $input attr-dict `:` type($op) `,` type($input)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// What rewriting a product needs beside its operators (NormalRules.cpp).  No
// kernel is made of these.
//===----------------------------------------------------------------------===//

def MRI_ScaleOp : MRI_Op<"scale", [Pure]> {
  let summary = "Multiplication by a number.";
  let arguments = (ins F64Attr:$re, F64Attr:$im);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$re `,` $im attr-dict `as` type($result)";
}

def MRI_ZeroOp : MRI_Op<"zero", [Pure]> {
  let summary = "The operator whose output is zero.";
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "attr-dict `as` type($result)";
}

def MRI_SumOp : MRI_Op<"sum", [Pure]> {
  let summary = "Operators times numbers, added up.";
  let description = [{
    `y = sum_i (re_i + i im_i) term_i x`.  With `apart` the terms are blocks,
    each between its own parts of the input and the output: they have numbers
    as well, but are not added to each other.
  }];
  let arguments = (ins Variadic<MRI_LinopType>:$terms, DenseF64ArrayAttr:$re,
                       DenseF64ArrayAttr:$im, UnitAttr:$apart);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = [{
    $terms `times` $re $im attr-dict `:` type($terms) `as` type($result)
  }];
  let hasVerifier = 1;
}

def MRI_OpaqueOp : MRI_Op<"opaque", [Pure]> {
  let summary = "A linear operator this dialect does not know.";
  let description = [{
    A library's transform, a rearrangement, a PyTorch function: `id` says
    which.  Rules may use what is stated and nothing else: with `isometry`
    the adjoint after it is the identity, with `coisometry` the adjoint
    before it is, and a rearrangement or a unitary transform has both.  With
    `hermitian` it is its own adjoint, as half a turn of an axis is.  With
    `along` names the only axes of its output it works along.  With
    `normal` there is something cheaper than the adjoint after it, a matrix a
    place for samples on the grid, and with `conormal` than the adjoint before
    it: `mri.normal`.
  }];
  let arguments = (ins I64Attr:$id, UnitAttr:$isometry, UnitAttr:$coisometry,
                       UnitAttr:$hermitian, UnitAttr:$normal,
                       UnitAttr:$conormal,
                       OptionalAttr<DenseI64ArrayAttr>:$along);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$id attr-dict `as` type($result)";
}

def MRI_NormalOp : MRI_Op<"normal", [Pure]> {
  let summary = "`A^H A` as whoever made `A` writes it.";
  let arguments = (ins MRI_LinopType:$of);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$of attr-dict `:` type($of) `as` type($result)";
}

def MRI_CarriedOp : MRI_Op<"carried", [Pure]> {
  let summary = "`R^H W R` with pointwise weights `W`, as `R` writes it.";
  let description = [{
    Behind a rearrangement they are weights before it; behind samples that are read off
    a grid, a function on the grid.
  }];
  let arguments = (ins MRI_LinopType:$by, MRI_LinopType:$weights);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$weights `by` $by attr-dict `:` type($weights) `,` type($by) `as` type($result)";
}

def MRI_FlatOp : MRI_Op<"flat", [Pure, AttrSizedOperandSegments]> {
  let summary = "A normal operator on volumes as one on planes, one a place.";
  let description = [{
    `C^H Z^H F^H W F Z C`, where `W` (the product of `weights`) is alike along
    `axis` of the volume: the transform along it cancels, and every place along
    it is a problem of its own.  `F` is left with the other two axes, and the
    axes of the image are free to lie in another order.  `also`: the other axes it
    is alike along, whose transforms cancel as well: with two in all, a volume
    undersampled along one phase encode only, one transform is left.
  }];
  let arguments = (ins MRI_LinopType:$maps, MRI_LinopType:$transform,
                       Optional<MRI_LinopType>:$fill,
                       Variadic<MRI_LinopType>:$weights, I64Attr:$axis,
                       OptionalAttr<DenseI64ArrayAttr>:$also);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = [{
    $maps `,` $transform (`fill` $fill^)? `weights` $weights `along` $axis
    attr-dict `:` type(operands) `as` type($result)
  }];
}

def MRI_ItemsOp : MRI_Op<"items", [Pure]> {
  let summary = "A product that never joins the entries along an axis.";
  let description = [{
    The composition of `factors`, none of which reads one entry along `axis` of
    the image for another: frames, phases or contrasts, each with weights of its
    own where they have that axis.  Every one of them is an operator by itself.
    The factors in between may have axes in front of the image's, so that `axis`
    is found counting from the last.
  }];
  let arguments = (ins Variadic<MRI_LinopType>:$factors, I64Attr:$axis);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = [{
    $factors `along` $axis attr-dict `:` type($factors) `as` type($result)
  }];
}

def MRI_EnergyOp : MRI_Op<"energy", [Pure]> {
  let summary = "Weights made once: |w|^2 summed over the leading axes.";
  let description = [{
    The weights of `C^H C` for `C` an `mri.multiply` that makes leading axes
    (coil maps): real, over the domain of `C`.
  }];
  let arguments = (ins AnyRankedTensor:$weights, UnitAttr:$pairs);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$weights attr-dict `:` type($weights) `->` type($result)";
}

def MRI_TimesOp : MRI_Op<"times", [Pure]> {
  let summary = "Weights made once: the product of weights that stand side by side.";
  let description = [{
    Each as it is, or its conjugate where `adjoint` says so.
  }];
  let arguments = (ins Variadic<AnyRankedTensor>:$weights, DenseBoolArrayAttr:$adjoint);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$weights attr-dict `:` type($weights) `->` type($result)";
}

def MRI_GramOp : MRI_Op<"gram", [Pure]> {
  let summary = "Weights made once: B^H |m|^2 B at every sample.";
  let description = [{
    The weights of a packed `mri.mix`: `sum_t conj(B[t, a]) |m[t, i..]|^2
    B[t, b]` for `a <= b`, bartorch's `upper_triag` for a basis `B` of
    (frames, coefficients) under a sampling mask `m` of (frames, samples).  With
    `once` real weights `m` stand there themselves, not their squares.
  }];
  let arguments = (ins AnyRankedTensor:$mask, AnyRankedTensor:$basis,
                       UnitAttr:$once);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$mask `,` $basis attr-dict `:` type($mask) `,` type($basis) `->` type($result)";
}

def MRI_NufftOp : MRI_Op<"nufft", [Pure, AttrSizedOperandSegments]> {
  let summary = "From an image to samples off the grid.";
  let description = [{
    The transform over `axes`, the last of the domain, to the places that
    `samples` stands for: with it their weights and, with `basis`, the
    matrix from the coefficients along the axis before to the frames.

    What the planner chose for the convolution that `A^H A` is comes as
    attributes, and `sizes` are then those of the domain followed by those of
    the grid it is taken on.  Along the axes in `parity` the grid of twice the
    size is taken in two halves, its even and its odd frequencies; those in
    `periodic` have every sample on the image's own grid.  `centered` says
    where the origins are.  Without sizes nothing was planned, and no rule
    touches it.

    `along`: weights of the samples for each term of an `mri.batch`, or their
    adjoints.  It then reads the axis of the terms and adds them up,
    `sum_l along_l A x_l`: a basis with a coefficient for each term.
  }];
  let arguments = (ins AnyRankedTensor:$samples, Variadic<Index>:$sizes,
                       Variadic<MRI_LinopType>:$along,
                       DenseI64ArrayAttr:$axes, DenseI64ArrayAttr:$parity,
                       DenseI64ArrayAttr:$periodic, UnitAttr:$basis,
                       UnitAttr:$centered);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = [{
    $samples `sizes` `(` $sizes `)` (`along` `(` $along^ `:` type($along) `)`)?
    attr-dict `:` type($samples) `as` type($result)
  }];
}

def MRI_TransferOp : MRI_Op<"transfer", [Pure]> {
  let summary = "Weights made once: the convolution of samples, by frequency.";
  let description = [{
    What `A^H A` of an `mri.nufft` multiplies the grid's frequencies by: real
    without a basis; with one the packed matrix across the coefficients.
    Inside `mri.units` it is the part of the unit it is in.
  }];
  let arguments = (ins AnyRankedTensor:$samples, UnitAttr:$basis);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$samples attr-dict `:` type($samples) `->` type($result)";
}

def MRI_PhaseOp : MRI_Op<"phase", [Pure]> {
  let summary = "A linear phase along `axis`: half a frequency for an odd unit.";
  let description = [{
    Inside `mri.units`: what turns the odd frequencies of the grid of twice
    the size into the frequencies of the image's own; ones in an even unit.
  }];
  let arguments = (ins I64Attr:$axis);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "attr-dict `as` type($result)";
}

def MRI_UnitsOp : MRI_Op<"units", [Pure]> {
  let summary = "A sum of one product over the parities of some axes.";
  let description = [{
    `sum_u body(u)`, `u` running over the even and odd frequencies along each
    axis in `parity`: 2^k units, taken one after the other, so that the
    function of one is on a card at a time.  What is on both sides of the sum
    may go into every term.  `maps` says that coil maps may, `matrix` that a
    matrix for every voxel may as well once maps are inside (`filled`): facts
    about the kernels there are.  `apart` says that the terms take the images
    along the first axis one by one: coil images, which such a matrix may make
    of several sets of maps in place of `maps`.
  }];
  let arguments = (ins MRI_LinopType:$body, DenseI64ArrayAttr:$parity,
                       UnitAttr:$maps, UnitAttr:$matrix, UnitAttr:$filled,
                       UnitAttr:$apart);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$body attr-dict `:` type($body)  `as` type($result)";
}

def MRI_BatchOp : MRI_Op<"batch", [Pure]> {
  let summary = "Operators side by side along an axis of their own.";
  let description = [{
    `y_l = term_l x_l`: frames or contrasts, each through its encoding.  With
    `repeat` every term reads the one input, with `sum` their outputs are
    added; with both it is a plain sum, as an encoding taken apart into
    segments is.  The types are those of one term, here and in `mri.each`.
  }];
  let arguments = (ins Variadic<MRI_LinopType>:$terms, UnitAttr:$repeat,
                       UnitAttr:$sum);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$terms attr-dict `:` type($terms) `as` type($result)";
}

def MRI_EachOp : MRI_Op<"each", [Pure, AttrSizedOperandSegments]> {
  let summary = "A factor over terms, or a product over slabs of its leading axis.";
  let description = [{
    With one operand every term has this same operator; else there is one for
    each term.  `repeat`: it reads the image once and has the axis in its
    output only.  `sum`: it has it in its input only, and adds the terms up,
    with `along` each times its own weights of the output, or their adjoint:
    a matrix that does both in one.

    With `slab = array<i64: count, first, last>`, `of` is the product
    inside one loop, in composition order, with full (unsliced) types.
    In application order, factors [first, last) act on the leading axis
    of count entries. Remaining factors run unchanged inside every slab.
    `repeat` broadcasts the input, otherwise slice it. `sum` adds partial
    results, otherwise concatenate them. Width and stream count are bound
    later by the memory planner. This form has no `along` terms.
  }];
  let arguments = (ins Variadic<MRI_LinopType>:$of,
                       Variadic<MRI_LinopType>:$along, UnitAttr:$repeat,
                       UnitAttr:$sum, OptionalAttr<DenseI64ArrayAttr>:$slab);
  let hasVerifier = 1;
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = [{
    $of (`along` `(` $along^ `:` type($along) `)`)? attr-dict `:` type($of) `as`
    type($result)
  }];
}

//===----------------------------------------------------------------------===//
// Signal models
//===----------------------------------------------------------------------===//

def MRI_KernelsOp : MRI_Op<"kernels", [Pure]> {
  let summary = "Missing samples of every coil from those of all coils (GRAPPA).";
  let description = [{
    Convolution kernels on the last `axes` axes of k-space, for samples on
    `lattice`; `wrap`: they run over the edges, as a transform does.  With
    `slices` the axis behind the coils becomes one: slice GRAPPA, which takes
    slices apart that were excited together.
  }];
  let arguments = (ins I64Attr:$id, AnyRankedTensor:$lattice, I64Attr:$axes,
                       UnitAttr:$wrap, UnitAttr:$slices);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = [{
    $id `,` $lattice `axes` $axes attr-dict `:` type($lattice) `as`
    type($result)
  }];
}

def MRI_MergedOp : MRI_Op<"merged", [Pure]> {
  let summary = "Kernels in k-space as part of the coil maps.";
  let description = [{
    `C^H F^H G` without a convolution: `G` is a product in the image, which the
    maps `C` take in.  With the factors the other way round, its adjoint.
  }];
  let arguments = (ins MRI_LinopType:$maps, MRI_LinopType:$transform,
                       MRI_LinopType:$kernels);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = [{
    $maps `,` $transform `,` $kernels attr-dict `:` type($maps) `,`
    type($transform) `,` type($kernels) `as` type($result)
  }];
}

def MRI_RegularOp : MRI_Op<"regular", [Pure]> {
  let summary = "Real weights that are zero but on a lattice, regular undersampling.";
  let description = [{
    A pointwise factor that varies along `lines`, and along `other` where that
    is no negative number: equidistant lines, on each of them equidistant
    samples.  `shifted`: the samples of the next line start elsewhere, and with
    `together` a line further on is a whole number of places aside.
    `other_varies` and `lines_vary` say along which of the two the weights on
    the lattice are not alike, and `negative` that some are below zero, so that
    they are no square of anything real.
  }];
  let arguments = (ins AnyRankedTensor:$weights, I64Attr:$other, I64Attr:$lines,
                       UnitAttr:$shifted, UnitAttr:$together,
                       UnitAttr:$other_varies, UnitAttr:$lines_vary,
                       UnitAttr:$negative);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = [{
    $weights `along` $other `,` $lines attr-dict `:` type($weights) `as`
    type($result)
  }];
}

def MRI_ReadoutOp : MRI_Op<"readout", [Pure]> {
  let summary = "A step along one axis of k-space that is a convolution of the image.";
  let description = [{
    A matrix `R` along `axis` for which `F^H R F`, `F` the centred transform along that
    axis, has one number for each distance: `E E^H` from samples off the grid along
    the axis back to it, as on the ramps of a readout, or the weights of a grid.  `id`
    says which.
  }];
  let arguments = (ins I64Attr:$id, I64Attr:$axis);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$id `along` $axis attr-dict `as` type($result)";
}

def MRI_ConvolveOp : MRI_Op<"convolve", [Pure]> {
  let summary = "A convolution of the image by transforms zero-filled along the readout.";
  let description = [{
    `F^H (prod weights) R F`, `F` the centred transform over `axes`, for an
    `mri.readout` `R` along one of them and weights that are alike along that one.
    It is done with transforms that are not centred, filled with zeros at the end
    along the axis of `R`, and one function between them:
    `F^H R F = Z^H G^H diag(d) G Z` (Fessler et al., IEEE Trans Signal Process, 2005,
    53, 3393).
  }];
  let arguments = (ins MRI_LinopType:$readout, Variadic<MRI_LinopType>:$weights,
                       DenseI64ArrayAttr:$axes);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = [{
    $readout (`weights` $weights^)? `over` $axes attr-dict `:` type(operands) `as`
    type($result)
  }];
}

def MRI_BandsOp : MRI_Op<"bands", [Pure]> {
  let summary = "Slices excited together, on equidistant lines.";
  let description = [{
    A matrix with one row that adds up what lies along `axis`, each slice with a
    phase for every line, the axis after it, and nothing on the lines between.
    `moved`: over the lines that are there the phase of each slice runs evenly and
    by whole places, which moves the slice; `even`: then the weights of all those
    lines have one size, too.
  }];
  let arguments = (ins AnyRankedTensor:$weights, I64Attr:$axis,
                       UnitAttr:$moved, UnitAttr:$even);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = [{
    $weights `along` $axis attr-dict `:` type($weights) `as` type($result)
  }];
}

def MRI_PlacesOp : MRI_Op<"places", [Pure]> {
  let summary = "The tables of an `mri.fold` that a lattice leads to.";
  let description = [{
    `of` says for which transform: "both" axes, the "lines", the "other"
    axis after the lines were transformed, or none: the "samples" out of the whole
    k-space, times their weights.  With `weighted` the root of the weights of
    each line is in the phases.  Of `mri.bands`: the "lines", the "bands" on each
    line, "both" at once, or the "samples", the lines out of all of them.
  }];
  let arguments = (ins AnyRankedTensor:$weights, StrAttr:$of,
                       UnitAttr:$weighted);
  let results = (outs AnyRankedTensor:$to, AnyRankedTensor:$from,
                      AnyRankedTensor:$phases);
  let assemblyFormat = [{
    $weights $of attr-dict `:` type($weights) `->` type($to) `,` type($from) `,`
    type($phases)
  }];
}

def MRI_HeldOp : MRI_Op<"held", [Pure]> {
  let summary = "The weights on a lattice, without the zeros between them.";
  let description = [{
    With `one` they are all the same, and it is that number.  Of `mri.bands`: the
    squared size on each line.
  }];
  let arguments = (ins AnyRankedTensor:$weights, UnitAttr:$one);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$weights attr-dict `:` type($weights) `->` type($result)";
}

def MRI_EPGOp : MRI_Op<"epg", [AttrSizedOperandSegments,
                               MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Extended-phase-graph simulation of a pulse train per voxel.";
  let description = [{
    Simulates one pulse train in every voxel and writes the signal and, for
    the tissue properties named by `wrt` (0: T1, 1: T2, 2: B1, 3: B0,
    4: inversion efficiency, 5: T2', 6: diffusion, 9: velocity), its
    derivatives, in one
    forward pass over the train.  The train is data: a
    table of pulses, each with what happens since the pulse before, and a
    table of samples.  What the attributes fix is the arithmetic only, so one
    compiled form serves every sequence of its class.

    For pulse `i`, `pulse_ints[i]` holds { flags, dephasing orders gained
    since the previous pulse (0 to 2), end of its samples, orders worth
    keeping, start of its samples } and `pulse_values[i]` holds { interval since the previous pulse
    in s, nominal flip in rad, cos, sin, (1 - cos) / 2, cos and sin of the
    change of pulse phase, time the states precess for before the pulse in
    s }.  `sample_ints[j]` holds { flags, orders gained since the pulse,
    output row } and `sample_times[j]` { time since the pulse, time the
    sample has gone unrefocused } in s.  `factors` multiplies each sample: one complex number per
    sample, or with `projected` one row per sample of a matrix that projects
    the train on a temporal basis while it is simulated, so that the samples
    themselves are never stored.  Such a train may have several parts, as
    playings of one sequence: where a sample's row would be, the first ones hold
    the pulse before which each part ends, and coefficient `r` of part `p` of `n` is
    row `r n + p`.

    Without `phased` every pulse turns about one axis and the states are one
    set of real numbers; with it they are two such sets (a complex state in
    the frame of the last pulse), which any pulse phase can mix.

    `field` adds off-resonance in Hz, the fraction of a perfect inversion and
    T2' in ms.  Where dephasing orders and time grow together the field acts
    on the samples alone, through their unrefocused time; elsewhere the
    states precess, which takes `phased` ones.  `diffusion` adds the rate
    k0^2 D in 1/s, which damps order l by l^2 while longitudinal and by
    l^2 + l + 1/3 while transverse; it needs a row per change of order.

    `flow` adds a velocity along the gradient.  Seen from where the spins are
    at the end of an interval, order l has turned with the field by
    `velocity (pulse_values[i, 9] - l pulse_values[i, 8])`: the first moment of
    the interval's gradients about its start, and the winding of one order
    times the interval's length, both over 2 pi.  The second part turns F+, F-
    (held conjugate) and Z alike, the first acts as off-resonance does.
    `sample_times[j, 2]` is the first moment up to the sample.  With `profile`
    the columns of `pulse_values` are one further on.

    Moving spins also leave the voxel: `|velocity| pulse_values[i, 10]` is the
    part that does within the interval (all from 1 on), and what replaces it is
    at rest, so relaxation gains a factor of 1 less that part.
    `sample_times[j, 3]` is the same up to the sample; zeros leave inflow out.
    `sample_times[j, 4]` is the time the sample has gone unrefocused, which T2'
    damps it by.

    `profile` makes pulses the rotations of shaped ones at one place across
    the slice: `profile[shape, knot]` holds the Cayley-Klein pair and its
    derivative by the flip angle on an even grid of flips.  `pulse_ints[i, 5]`
    is then the shape, `pulse_values[i, 8]` the knots per
    radian, and the states stay in one frame: the cos and sin of
    `pulse_values` are those of the pulse phase itself.  Where the orders are
    kept in registers it may be `profile[position, shape, knot]`: every
    position is then simulated in every voxel, all at once, and their mean is
    added to what the outputs hold.

    `shims` drives every pulse of a `profile` by a field of its own:
    `shims[3 * shim + (0:3), voxel]` is what the pulse's flip is multiplied by
    and the cos and sin of what its phase gains, for the shim in
    `pulse_ints[i, 6]`; with `pools` in column 7.
    A pulse flagged as one of an array, each channel of which plays a waveform, has a
    rotation of its own in every voxel.  Two rows of three hold it: the
    Cayley-Klein pair `(a, b)`, real before imaginary, at a phase of zero, and the
    root of the squared field's integral, which is what a semisolid pool absorbs
    of in the place of the flip.

    `pools` replaces T1 and T2 by what an interval does to several pools of
    one voxel that exchange magnetization: `pools` of them precess and are
    recorded, and with `semisolid` one more is longitudinal only.
    `exchange[row, entry, voxel]`, contiguous and padded to whole vectors,
    holds for `m` pools, `n` with the semisolid one, the `n x n` operator on
    the longitudinal states, the `n` magnetizations that grow back, and the
    `m x m` complex operator on the transverse ones; then the same again
    for each derivative listed as 7 and 8.  Row 0 is the state at rest, as
    regrowth.  `pulse_ints[i, 6]` and `sample_ints[j, 3]` are the rows of
    their intervals.  `absorption[2 * shape + (0:2), voxel]` is the semisolid pool's
    lineshape at the pulse and its derivative by B0, and
    `pulse_values[i, 9]` minus what a pulse deposits per squared radian.
    With `dipolar` the semisolid pool also holds dipolar order, one more
    longitudinal state of every order, which no pool exchanges with.  An interval
    only lets it decay, by an entry that follows the others of `exchange`.  A
    pulse takes from both orders by the exponential of a symmetric matrix:
    `absorption[6 * shape + (0:3), voxel]` holds its entries 00, 01 and 11 in the
    place of the lineshape, and the next three rows their derivatives by B0.
    Diffusion and flow act on all pools alike, after the operators; what flows
    in is at rest with every pool's share.  Flow's columns of `pulse_values`
    then start at 10.

    With `formed` the kernel forms the operators itself, where an interval
    differs from the one before, and `exchange[row, property, voxel]` holds
    the tissue instead, in the order of runtime/pools.h: row 0 the values,
    and a row per derivative listed as 7 and 8 the direction it is along.  At
    most one pool may precess beside the free water.  With a semisolid one as
    well, the squared distances of an interval's three eigenvalues from their
    mean may add up to 16.

    Outputs are interleaved complex: `signal[row, 2 v]` for a unit amplitude,
    and `jacobian[row, k, 2 v]`, multiplied by the voxel's amplitude and by
    `chain[k, v]` (the derivative of the property by the variable that is
    solved for).

    `fit` leaves neither behind.  For a least-squares fit without an encoding
    the kernel compares each sample with the voxel's data as it is made,
    `r = guess signal - data[row]`, and adds up the products of the columns
    `v = [signal, its derivatives, r]`: `signal[b (b + 1) / 2 + a, 2 v]` is then
    the sum of `conj(v_a) v_b` over the samples, for `a <= b`.  Derivatives are
    those of a unit amplitude by the properties themselves.

    `back` makes the kernel the adjoint of the simulation's derivative.
    `signal` is then read, a cotangent `v`, and with `wrt` `jacobian` as well, that
    of the derivatives for an amplitude and `chain` of one.  What is written is the
    gradient of the real part of `sum(conj(v) signal)`: `totals[group, entry]`, added up
    over the voxels of a group, by seven numbers per pulse (time, flip angle,
    phase, inversion efficiency, first moment, winding, loss by flow) and then four per
    sample (time, phase, first moment, loss), and `by_tissue[property, voxel]` by T1, T2, B1, B0, inversion
    efficiency, diffusion and velocity.  `kept[thread, ...]` has room for the
    states before every `stretch`th pulse and before each of one such stretch.
    The gradients by `shims` and `exchange` are added to `by_shims` and
    `by_exchange`, which are laid out as those; the last row of `exchange` then
    holds the rates that the operators are the exponentials of.  For a
    derivative by B0 a row per shape follows in `absorption`, the second
    derivative of its lineshape, or three with `dipolar`.

    `repeated(start, period, repeats)` says that the pulses `[start, start + period)`
    come `repeats` times in a row, with their samples, one to four a period: these
    differ in their factors and rows only.  The train is balanced and of one part.
    Its magnetization is then taken through one matrix for the whole
    period, made once per voxel, and not through each pulse.  Samples of one row
    come one after the other and are added up.

    `capacity` bounds the number of orders where they are kept in registers
    (GPU targets); 0 leaves it to run time.  With `spread` that many threads
    of a warp share one voxel, each with `capacity / spread` of its orders.
  }];
  let arguments = (ins AnyMemRef:$pulse_ints, AnyMemRef:$pulse_values,
                       AnyMemRef:$sample_ints, AnyMemRef:$sample_times,
                       AnyMemRef:$factors,
                       AnyMemRef:$t1, AnyMemRef:$t2, Optional<AnyMemRef>:$b1,
                       Optional<AnyMemRef>:$b0,
                       Optional<AnyMemRef>:$efficiency,
                       Optional<AnyMemRef>:$t2_prime,
                       Optional<AnyMemRef>:$diffusion,
                       Optional<AnyMemRef>:$velocity,
                       Optional<AnyMemRef>:$profile,
                       Optional<AnyMemRef>:$shims,
                       Optional<AnyMemRef>:$exchange,
                       Optional<AnyMemRef>:$absorption,
                       Index:$states, AnyMemRef:$signal,
                       Optional<AnyMemRef>:$amplitude_re,
                       Optional<AnyMemRef>:$amplitude_im,
                       Optional<AnyMemRef>:$chain,
                       Optional<AnyMemRef>:$jacobian,
                       Optional<AnyMemRef>:$data_re,
                       Optional<AnyMemRef>:$data_im,
                       Optional<AnyMemRef>:$guess_re,
                       Optional<AnyMemRef>:$guess_im,
                       Optional<AnyMemRef>:$totals,
                       Optional<AnyMemRef>:$by_tissue,
                       Optional<AnyMemRef>:$kept,
                       Optional<Index>:$stretch,
                       Optional<AnyMemRef>:$by_shims,
                       Optional<AnyMemRef>:$by_exchange,
                       Optional<Index>:$start, Optional<Index>:$period,
                       Optional<Index>:$repeats,
                       DenseI64ArrayAttr:$wrt, UnitAttr:$phased,
                       UnitAttr:$projected, I64Attr:$capacity,
                       DefaultValuedAttr<I64Attr, "0">:$spread,
                       DefaultValuedAttr<I64Attr, "1">:$pools,
                       UnitAttr:$semisolid, UnitAttr:$dipolar, UnitAttr:$formed);
  let assemblyFormat = [{
    `pulses` `(` $pulse_ints `,` $pulse_values `)`
    `samples` `(` $sample_ints `,` $sample_times `,` $factors `)`
    `tissue` `(` $t1 `,` $t2 (`,` $b1^)? `)`
    (`field` `(` $b0^ `,` $efficiency `,` $t2_prime `)`)?
    (`diffusion` `(` $diffusion^ `)`)?
    (`flow` `(` $velocity^ `)`)?
    (`profile` `(` $profile^ `)`)?
    (`shims` `(` $shims^ `)`)?
    (`pools` `(` $exchange^ `,` $absorption `)`)? `states` `(` $states `)`
    `signal` `(` $signal `)`
    (`jacobian` `(` $amplitude_re^ `,` $amplitude_im `,` $chain `,` $jacobian `)`)?
    (`fit` `(` $data_re^ `,` $data_im `,` $guess_re `,` $guess_im `)`)?
    (`back` `(` $totals^ `,` $by_tissue `,` $kept `,` $stretch `)`)?
    (`by_shims` `(` $by_shims^ `)`)?
    (`by_exchange` `(` $by_exchange^ `)`)?
    (`repeated` `(` $start^ `,` $period `,` $repeats `)`)?
    attr-dict `:` type(operands)
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Kernels: what the operators are lowered to when linalg cannot express them.
//===----------------------------------------------------------------------===//

def MRI_FFTKernelOp : MRI_Op<"fft_kernel", [
    AllTypesMatch<["input", "result"]>,
    DeclareOpInterfaceMethods<BufferizableOpInterface, [
        "bufferizesToMemoryRead", "bufferizesToMemoryWrite",
        "getAliasingValues", "bufferize"]>]> {
  let summary = "Plain FFT of a tensor, computed in place when possible.";
  let description = [{
    The result takes over the buffer of the input whenever the input is not
    needed afterwards.  `centered` and `normalized` ask the runtime to do the
    centering and the 1/sqrt(N) scaling; lowering from mri.fft leaves them
    unset whenever it could fold that work into neighbouring passes.
  }];
  let arguments = (ins AnyRankedTensor:$input, DenseI64ArrayAttr:$axes,
                       UnitAttr:$inverse, UnitAttr:$centered,
                       UnitAttr:$normalized);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input)";
}

def MRI_FFTKernelBufferOp : MRI_Op<"fft_kernel_buffer"> {
  let summary = "In-place FFT of a buffer (fft_kernel after bufferization).";
  let arguments = (ins Arg<AnyStridedMemRef, "the data, transformed in place",
                           [MemRead, MemWrite]>:$buffer,
                       DenseI64ArrayAttr:$axes,
                       UnitAttr:$inverse, UnitAttr:$centered,
                       UnitAttr:$normalized);
  let assemblyFormat = "$buffer attr-dict `:` type($buffer)";
}

def MRI_DwtKernelOp : MRI_Op<"dwt_kernel", [
    AllTypesMatch<["input", "result"]>,
    DeclareOpInterfaceMethods<BufferizableOpInterface, [
        "bufferizesToMemoryRead", "bufferizesToMemoryWrite",
        "getAliasingValues", "bufferize"]>]> {
  let summary = "One wavelet step on a tensor (mri.dwt), in place when possible.";
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$filters,
                       Variadic<Index>:$extents, I64Attr:$axis,
                       UnitAttr:$transpose);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input `,` $filters `,` $extents attr-dict `:` type($input) `,` type($filters)";
}

def MRI_DwtKernelBufferOp : MRI_Op<"dwt_kernel_buffer"> {
  let summary = "In-place wavelet step on a buffer (dwt_kernel after bufferization).";
  let arguments = (ins Arg<AnyStridedMemRef, "the data, transformed in place",
                           [MemRead, MemWrite]>:$buffer,
                       Arg<AnyStridedMemRef, "the filter bank", [MemRead]>:$filters,
                       Variadic<Index>:$extents, I64Attr:$axis,
                       UnitAttr:$transpose);
  let assemblyFormat = "$buffer `,` $filters `,` $extents attr-dict `:` type($buffer) `,` type($filters)";
}

def MRI_EchoesKernelOp : MRI_Op<"echoes_kernel", [
    AllTypesMatch<["into", "result"]>,
    DeclareOpInterfaceMethods<BufferizableOpInterface, [
        "bufferizesToMemoryRead", "bufferizesToMemoryWrite",
        "getAliasingValues", "bufferize"]>]> {
  let summary = "`C^H E^H E C` for coil maps `C` and `mri.echoes` `E`, in one pass.";
  let description = [{
    Images are `(z, y, x)`, samples `(coil, r, k, l, x)`.  Which of the two come in and
    go out says what is computed: `C^H E^H E C`, `E C` or `C^H E^H`.  With `pairs` both
    images are real and kept as `mri.pairs` has them, with its `scale`.
  }];
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$maps,
                       AnyRankedTensor:$field, AnyRankedTensor:$runs,
                       AnyRankedTensor:$weights, AnyRankedTensor:$steps,
                       AnyRankedTensor:$into, Index:$folds,
                       Optional<AnyRankedTensor>:$scale, UnitAttr:$pairs);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    $input `,` $maps `,` $field `,` $runs `,` $weights `,` $steps `into` $into `,`
    $folds (`scale` $scale^ `:` type($scale))? attr-dict `:` type($input) `,` type($maps) `,` type($field) `,` type($runs)
    `,` type($weights) `,` type($steps) `,` type($into)
  }];
}

def MRI_EchoesKernelBufferOp : MRI_Op<"echoes_kernel_buffer"> {
  let summary = "echoes_kernel after bufferization.";
  let arguments = (ins Arg<AnyStridedMemRef, "image or samples", [MemRead]>:$input,
                       Arg<AnyStridedMemRef, "the coil maps", [MemRead]>:$maps,
                       Arg<AnyStridedMemRef, "Hz", [MemRead]>:$field,
                       Arg<AnyStridedMemRef, "the runs", [MemRead]>:$runs,
                       Arg<AnyStridedMemRef, "of the lines", [MemRead]>:$weights,
                       Arg<AnyStridedMemRef, "from line to line", [MemRead]>:$steps,
                       Arg<AnyStridedMemRef, "the result", [MemWrite]>:$into,
                       Index:$folds,
                       Arg<Optional<AnyStridedMemRef>, "of real images", [MemRead]>:$scale,
                       UnitAttr:$pairs);
  let assemblyFormat = [{
    $input `,` $maps `,` $field `,` $runs `,` $weights `,` $steps `into` $into `,`
    $folds (`scale` $scale^ `:` type($scale))? attr-dict `:` type($input) `,` type($maps) `,` type($field) `,` type($runs)
    `,` type($weights) `,` type($steps) `,` type($into)
  }];
}

def MRI_GridOp : MRI_Op<"grid", [Pure]> {
  let summary = "Samples read off a fine grid about them; the adjoint spreads.";
  let description = [{
    `(coils, z, y, x)` to `(coils, samples)`: every sample is the sum of the grid
    about its place, frequency 0 first, times the values of a short kernel there, and
    times its weight.  A weight that is stored once for all samples (a stride of
    zero) stands for one.

    With `rows`, `(coefficients, parts)`, the domain is `(coils, coefficients, z, y,
    x)` and the samples are the sum over the coefficients, each times its row, which
    has one value for so many consecutive samples as there are samples to a part:
    a temporal basis, or the time segments of a field map.

    With the transform of a zero-filled image before it (`mri.pad` with `wraps`), and
    the image divided by the kernel's transform before that, it is a non-uniform
    Fourier transform.  Where the samples lie is not in the operator: the sums are
    no code of the compiler's, and a kernel that has this factor calls them
    (runtime/cuda/lines/samples.h).
  }];
  let arguments = (ins AnyRankedTensor:$weights, Optional<AnyRankedTensor>:$rows);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat = "$weights (`rows` $rows^)? attr-dict `:` type($weights) (`,` type($rows)^)? `to` type($result)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Derivatives of a product by the numbers of its ramps
//===----------------------------------------------------------------------===//

def MRI_DualRampOp : MRI_Op<"dual_ramp", [Pure]> {
  let summary = "A ramp on an array and its change, or on two whose product is differentiated.";
  let description = [{
    `mri.ramp` for pairs `(a, b)`, along the axis in front of the last three.  With
    `w` its weights and `d w` their change when `numbers` change by `by`,

    `(a, b) -> (w a, w b + d w a)`,

    so that a product of transforms and such ramps takes an image and its change to
    the moved image and the change of that, by the image and by the pose.

    With `gathers` it is `(a, b) -> (w a, w b)`, and `Re <d a, b>` is added to `by`,
    `d` the derivative of a ramp by each of its numbers at one:

    `by += Re sum conj(b) (-2 pi i f) a (c_lo, c_hi, 1)`.

    Ramps commute, so in a product that goes back from the moved image and what is
    asked for against it, `(T x, v) -> (x, T^H v)`, these are the derivatives of
    `Re <T x, v>` by the numbers of the way there.  Nothing of the way there is kept:
    every step is unitary.

    Written by `mri-emit-lines` alone.  The adjoint has no kernel.
  }];
  let arguments = (ins AnyRankedTensor:$numbers, AnyRankedTensor:$by, I64Attr:$axis,
                       UnitAttr:$gathers);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat =
      "$numbers `,` $by attr-dict `:` type($numbers) `,` type($by) `as` type($result)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// The lines that were acquired
//===----------------------------------------------------------------------===//

def MRI_LinesOp : MRI_Op<"lines", [Pure]> {
  let summary = "Lines of k-space along its last axis, at places of the two axes before.";
  let description = [{
    `out[.., l, x] = weights[l] * in[.., at[l] / ny, at[l] % ny, x]` for an input
    `(.., partitions, ny, x)`; zero where `at[l]` is negative, which is padding.  The
    adjoint adds up what lines of one place have.

    What is alike along the readout, maps and transforms along the other axes, is
    computed a few places of it at a time and only where there are lines, through all
    coils: no coil's image is an array.  A transform along the readout commutes with
    this operator and is taken on the lines.

    Written by `mri-emit-lines` alone (runtime/cuda/lines/lined.cuh).
  }];
  let arguments = (ins AnyRankedTensor:$at, AnyRankedTensor:$weights);
  let results = (outs MRI_LinopType:$result);
  let assemblyFormat =
      "$at `,` $weights attr-dict `:` type($at) `,` type($weights) `as` type($result)";
  let hasVerifier = 1;
}

#endif // MRLANG_MRI_OPS
