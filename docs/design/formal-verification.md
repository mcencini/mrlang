# Formal verification of compiler rules

Part of #151; tracker #173. This is independent of the current line-pass
composition and NUFFT implementation work. The initial proof sources live in
`verification/`; nothing imports Lean or Mathlib from the compiler, wheel,
or runtime. This is not a verified compiler or generated CUDA kernel yet.

## A semantic boundary

The dialect in `compiler/include/mrlang/Dialect/MRI/MRIOps.td` describes
operators, not materialized data: compositions apply the last factor first
and adjoints are conjugate transposes. `mri.mix` is a matrix along one axis,
possibly per voxel, with two leading weight axes (output then input) and
the remaining axes broadcast over data. `mri.fft` is unitary with scale
and centering defined by its attributes.

Model an image as a finite complex tensor of n spatial places and i input
coefficients. The leading output-channel count is o, and the transformed
spatial count k. Spatial multi-indices are represented by a logical
bijection to `Fin n` or `Fin k`. Map weights are a function W(v,a,b) of
voxel, output channel and input coefficient, in logical order; they need
not be stored in this order. A spatial transform is a complex matrix
T(q,v), the *same* for every output channel. Its entries include every
normalization and centering convention. For a centred unitary DFT, for
example, the entries on an axis of length n are
`exp(-2πi(q-floor(n/2))(v-floor(n/2))/n)/sqrt(n)`; uncentred uses unshifted
coordinates. A product along several axes can be represented by one T.
The proof does not recognize or verify a particular FFT, NUFFT, gridding,
permutation, centering or scaling implementation. The compiler must show
that the transform really has the specified logical T, and has the same
T for every channel.

The separate forward operator first computes
`u(v,a) = sum_b W(v,a,b) x(v,b)`, then
`z(q,a) = sum_v T(q,v) u(v,a)`. The fused denotation defines
`z(q,a) = sum_v sum_b T(q,v) W(v,a,b) x(v,b)`, without naming
a full intermediate channel image. The reverse goes from
`r(v,a) = sum_q conj(T(q,v)) y(q,a)` to
`x'(v,b) = sum_a conj(W(v,a,b)) r(v,a)`; the fused denotation
is the corresponding double sum.

These are semantic equalities, not a proposed dense Fourier implementation:
the real implementation should keep its fast transforms and apply the map
contraction on load and the conjugate reduction on store. The exact-algebra
proof places no performance or memory claim on that implementation.

In `MapBoundary.lean`, the proofs use distributivity and associativity of
complex multiplication to establish forward and backward equality for
**all** dimensions and weights. Independent inner-product identities
prove that the two fused forms are adjoints, using the inner product
conjugate-linear in its first argument. Interchanging finite sums
is justified by their commutativity, not by a floating-point
reassociation assumption.

## Shapes and strides

The types `Fin n`, `Fin k`, `Fin o` and `Fin i` make logical dimension
compatibility explicit; there are no out-of-range logical indices.
`StridedMaps.lean` models a read-only affine map bank at a nonnegative
element offset, with nonnegative voxel, output-channel and input-coefficient
strides. Zero strides permit broadcasts.

The caller supplies actual storage size and the bound

    offset + (n-1)*voxel_stride + (o-1)*out_stride + (i-1)*in_stride < size

(natural subtraction). From this bound the Lean function `MapLayout.address`
returns a `Fin size` for every logical entry; its range proof is checked
even though the proof itself has no runtime representation.
`strided_fusion` applies the equivalences to the resulting view.
For empty domains there are no corresponding logical reads; the stated
bound is conservative. This does not establish a bound for the input
image, transform buffers, stores, or arbitrary negative strides.

### BF16 map storage

`BFloatPairs.lean` models the pair branch of
`runtime/common/nufft_maps.h::mrlang_nufft_maps::at`. The voxel stride
is one, the coil and set strides count complex entries, and the byte
start includes the selected coefficient. For nonnegative strides and
in-range indices, `map_load` takes the existing `View.fits` check with
the allocation capacity and remaining 64-bit address space. It bounds
each signed 64-bit intermediate through the doubled index and both
bytes of each lane. This includes read-only broadcasts.

`fields` preserves the sign, exponent and seven stored fraction bits
and zeroes the low 16 bits. `decode_eq` proves that the shift and mask
in `runtime/cuda/lines/lines.cuh::pair_of` give those same bits for all
pairs when the low half holds the real part. The host probe compares
both CPU readers against integer bit patterns on padded rows, plus a
broadcast for the map reader. Run from the repository root with

```sh
c++ -std=c++17 -O3 -fopenmp-simd -I runtime verification/diagnostics/check_bfloat_pairs.cpp -o /tmp/check_bfloat_pairs
/tmp/check_bfloat_pairs
```

The caller still has to establish a live, suitably aligned allocation,
representable native arguments, the stated layout and the view check.
The bit proof assumes the stated word order. It does not cover rounding
on storage, subsequent arithmetic, or the compiled device load.
All of these checks run outside reconstruction.

### Line transforms

`compiler/lib/Dialect/MRI/EmitLines.cpp` describes a matrix
loaded through on the forward side and its conjugate transpose at the
reverse store. `runtime/common/rules.h::Lines` admits surrounding Mix
operations according to schedule guards. Both are correspondence
candidates, not verified lowering in this PR. No edits to these sources.

## Trusted components and remaining obligations

The exact semantics uses ordinary Mathlib complex numbers and finite sums;
Lean's logical kernel checks the proof terms using Mathlib's standard
axioms. There are no new axioms or admitted proofs. CI checks each main
theorem's axiom dependencies against its expected standard list (and prints
them), and treats proof-file warnings as errors.
This mathematical layer has no reconstruction-time theorem-proving cost.

Before applying verification to a real compiler rewrite, independently
establish and test:

- The IR shape, matrix axis, spatial coordinate bijection and same-transform
  preconditions. Include identical scale, centering, direction, padding
  and cropping where relevant. Do not silently flatten a noncontiguous
  view or a channel-dependent trajectory. Packed/compressed matrices,
  gather/scatter and real-part operators are not modeled here.
- The finite-layout bound in *checked* C++ machine arithmetic, actual
  allocated capacity, element byte strides, signedness and overflow of
  every computed address. Read-only storage may overlap; store aliasing,
  ownership, lifetimes, scratch allowances and concurrency need their
  own proof obligations.
- The emitted load/transform/store code has the denotation asserted in the
  theorem, under the stated guards. Tie a stable theorem identifier
  to the specific compiler rewrite, make guards independently testable,
  and fail the verification gate if a change breaks their correspondence.
  This stage follows stabilization of the current composable passes.
- IEEE float32/bfloat16 rounding/order, scaling, reduction precision,
  exact decoding, FFT library semantics, NUFFT approximation and error
  bounds are separate numerical obligations. Keep current written-double
  reference, fresh random seeds, host card simulation and A40 validation
  at exact-head provenance. Never loosen numerical tolerances or infer
  peak memory or latency from a proof.

The first slice adds a checkable semantic model and theorems. The
following section adds a tested correspondence at the MRI rewrite level;
#173 remains open for executable and numerical correspondence. MLIR/SMT buffer obligations and any LLVM-level Alive2
checks should complement, not replace, these domain identities.

## A first correspondence to an existing MRI rewrite

`NormalRules.cpp::SubspaceGram`, registered only in the normal simplifier,
replaces `B^H M^H M B`, and the separately guarded `B^H W B`, with
`mri.gram` followed by a packed `mri.mix`. Its target denotation is
documented in `MRIOps.td` (GramOp and MixOp). At each sample p and output
coefficient i, the source first evaluates a basis B shared across places,
weights the frame values, and reduces by the conjugate transpose of B.
The target stores a matrix of coefficients instead of introducing a
frame-sized intermediate:

    G[p,i,j] = sum_t conj(B[t,i]) w[p,t] B[t,j]

For the paired mask, w[p,t] = conj(M[p,t]) M[p,t]. For the once form w is
the real weight itself, which can be negative and must not be squared.

`SubspaceGram.lean` checks the following universal statements over
independent finite sample, frame and coefficient counts:

- `weighted_normal`: the nested source sum equals the action of G,
  for arbitrary complex weights as well as arbitrary complex B.
- `gram_hermitian`, `unpack_gram`: self-conjugate weights imply
  Hermitian G; selecting its upper triangle and reading the conjugate
  of reflected entries reconstructs every logical entry.
- `gram_paired_rewrite` and `gram_once_rewrite`: these establish
  both exact source-to-packed-target equalities, with no supplied
  Hermitian assumption on the basis or paired mask.
- `upper_offset_bound` and `upper_offset_injective`: the BART/MRI
  packing index i + j(j+1)/2 is less than n(n+1)/2 for
  i <= j < n, and distinct upper-triangular entries cannot have the
  same offset. These are natural-number (not machine arithmetic) facts.

The offset formula is the one in `MRIOps.td` and `_linop.py::_gram`,
from BART/bartorch's upper-triangle representation. The Lean upper triangle
is itself logical; checked machine arithmetic, pointer layout and the
actual storage access still require a correspondence argument.

`compiler/test/test_formal_subspace_gram.py` invokes the real
`mrlang-opt --mri-simplify-products` on MRI IR rather than reimplementing
the matcher. It checks operand order (mask, basis), axis, packed mix,
the `once` attribute and the absence of the old intermediate for admitted
forms. Its negative cases check that the rewrite is not performed for
non-normal simplification, a single complex weight, an unmarked single
weight, a spatially varying or packed basis, a mask that may vary along an
axis preceding the frame axis, pair-encoded weights, and a different
left basis. Positive cases include complex and real paired masks and
real once weights, including a non-leading frame axis. These are
regression checks on the actual compiler rule, not a proof of the C++
matcher. Runtime shape compatibility and the logical source interpretation
remain obligations of the caller.

The compiler's existing CI runs these tests alongside its real compiler
build, and the proof-only workflow audits the seven new theorems without
new dependencies. In particular this does **not** prove the C++
serialization (`compiler/lib/Rewriter/Rewriter.cpp`), its interpreter
(`src/mrlang/_rewrite.py`), the current materialization of the Gram
(`src/mrlang/_linop.py::_gram`), generated packed-matrix load/store code,
or floating-point execution. Those are the next correspondence layers.
The checked identity does not settle whether the packed Gram is smaller
or faster than a factorized execution, which remains a planner/cost
decision.

## Every rule for products, against what the operators mean

`compiler/test/denotation.py` writes out in plain sums what the operators of
the dialect mean, after their descriptions in `MRIOps.td`, in double precision.
`compiler/test/test_denotation.py` makes random products, lets the real
`mrlang-opt` rewrite them, and compares the two functions of the image. It is a
check of each result (translation validation), so it covers the C++ matcher, its
guards and the order in which rules meet, which a proof of the identity does not.
An operator the dialect does not know is a random matrix that has what its
attributes promise and nothing more. Weights come with axes of size one, known or
not, as complex numbers, real ones and pairs.

The identities behind the rules are proved for all sizes in
`verification/MriVerification/`:

| Rule | Theorem | Random products |
| --- | --- | --- |
| `CancelInverses` | `cancel_inverses` | yes |
| `GatherNumbers` | `real_number_moves`, `complex_number_does_not_move` | yes |
| `OpenSums`, `GatherTerms` | `open_sums`, `gather_terms` | yes |
| `ShareEnds` | `share_ends` | yes |
| `IntoUnits` | `into_units` | yes |
| `AlikeAlongAxes` | `alike_along_axes` | yes |
| `VolumeIntoPlanes` | `alike_along_axes` for the transforms | yes |
| `CoilEnergy` | `coil_energy`, `shared_coil_energy` | yes |
| `WeightsAround` | `weights_around`, `weights_around_real` | yes |
| `SubspaceGram` | `gram_paired_rewrite`, `gram_once_rewrite`, `gram_of_a_sample` | yes, also a basis that varies along the samples |
| `SideBySide` | `mask_leaves_the_sum` | yes, the forward direction |
| `CarryWeights`, `OwnNormal`, `ZeroProduct`, `ProductIntoItems` | by definition of what they write | yes |
| `ShortTransforms` | `fold_places`, `fold_both`, `phase_between_goes`, `rooted` | yes |
| `ReadoutConvolution`, `ConvolveFolded`, `OneConvolution` | `readout_convolution`, `fold_and_convolution`, `one_convolution`; `weights_that_change_stay` for the guard | yes |
| `SlicesTogether` | `fold_places` with a shift for each slice | yes |
| `NufftNormal` | `zero_filled`, `on_the_grid`, `by_parity`, `half_a_frequency` | yes |
| `KernelsIntoMaps` | `kernels_into_maps`, `lattice_changes_nothing` | yes |
| `SumIntoSamples` | `terms_into_the_basis` | yes |

Operators are linear over the real numbers only in these proofs, as the
derivative of a model with real parameters is no more than that.
`complex_number_does_not_move` shows that a rule may not move a complex number
through one.

The rules for regular undersampling write folds whose tables the dialect only
names (`mri.places`). `denotation.py` makes these tables from the lattice, by the
sums; `compiler/test/test_lattice_tables.py` compares those of
`src/mrlang/_lattice.py`, which are what runs, with them, and what the frontend says
of a lattice with what is true of it. In `ShortTransforms.lean` the entries of a
transform are `e(k r / n)`, where of `e` only is used that sums become products
and whole turns are none (`turn_exp`: `exp(-2πi x)` is so). Places are integers,
so every centring is covered.

For `NufftNormal` samples lie at random places with random weights, with and
without a basis, and each axis is zero-filled, taken by parity or on the grid
already. What the grid's frequencies are multiplied by (`mri.transfer`) is the exact
sum over the samples; the frontend computes it by gridding, to its tolerance. For
`KernelsIntoMaps` the kernels are random ones on a pattern, with and without slices.
For `SumIntoSamples` the terms have weights of their own on the samples, or on both sides,
beside weights they share. `mri.nufft` and `mri.each` take the weights of the terms as an
operand, and the sum over them is what is compared. The matrices `src/mrlang/_beside.py`
makes for it are compared with the sums of the terms too.

The check found six wrong cases, all repaired with it. The first five were not
reached by the defaults of the frontend:

- `AlikeAlongAxes` counted the axis that holds the two parts of a number stored
  as `pairs` as one of the image, and so left out a transform along an axis the
  weights vary along. `VolumeIntoPlanes` and `ProductIntoItems` counted in the
  same way.
- `AlikeAlongAxes` wrote a forward transform for one marked `inverse`.
- `WeightsAround` multiplied weights stored as `pairs` with `mri.times`, which
  has no form for them.
- `CoilEnergy` lost the number of coils for maps known to be alike along them.
- `KernelsIntoMaps` took an inverse transform for a forward one.
- `ShortTransforms` put the root of the weights into the phases of a fold where
  the lines are shifted by parts of a place. For weights below zero that is not a
  number (`no_root_below_zero`), as `F^H W F` with such a `W` showed. They now stay
  beside the transform along the lines.

A new rule belongs into this check: give the operator it writes a meaning in
`denotation.py`, and let a family of `test_denotation.py` make products it
applies to. `MRLANG_SEEDS=100000:142000` takes other products than the fixed
ones; take fresh ones after each change of a rule. What is checked there is the
rewritten product, not the kernel it is compiled to, nor rounding.

## From a product to its loops

`compiler/test/test_lowering.py` takes random products of the operators the
frontend writes through all passes of a processor's kernels (`_compile.py`) and
clang, at every level this machine has, and compares what the code makes of random
arrays with the same plain sums: to 2e-3 in single precision (the window of an echo
train and weights kept in bfloat16 are the coarsest) and 1e-11 in double. The code
runs under AddressSanitizer with each array and each buffer a block of its own, so
reading or writing outside of one, or after it was given back, ends the run.
Buffers come filled with numbers that are none, so one read before it is written
shows; inputs have to stay as they were, and every buffer has to be given back.
Products have up to nine factors, or are echo trains with a field map
(`LowerTrains.cpp`).

`compiler/test/test_card_lowering.py` does the same with the kernels for a card, run by
the processor: thread and block numbers are variables, the threads of a block take
turns from barrier to barrier, and shared memory starts with numbers that are none in
every block. A barrier that not all threads come to ends the run. The runtime's cuFFT
is a plain sum there.

The check found one wrong case. The factor and the signs of a transform go into a sum in
front of it, onto its terms (`termOf`, `LowerToLinalg.cpp`), but a sum may start at
something other than zero: that of `mri.joint` starts at the images of moving coil
maps, which stayed without them. Of 2,892 forms of the shipped libraries four were
wrong, `J^H F^H K F J` for centred transforms of even sizes, on a processor and a
card alike. `mr.JointCoils` puts its steps together otherwise and was right.

`compiler/test/test_line_units.py` takes the kernels of lines (`EmitLines.cpp`), which
are written from a product as a whole. `line_units.py` reads from the text of each form
that `tools/build_lines.py` has a kernel for which sizes have to be the same, and
chooses sizes and numbers. The processor runs the kernel (`src/tests/card_on_host`), and
its answer has to be the product's to 3e-5 (2e-3 where maps are rounded), unless it says that a size is not for it.
The units of a processor's library run as `tools/build_lines.py` builds them, and also
add to their output or write where the input lies if they say that they can, as solvers
ask of them. A fixed sample of 24 kernels runs with the tests,
`MRLANG_LINE_UNITS=0:1400` takes all. What this found:

- A kernel of a zero-filled product took its sizes from the first pad and did not look
  at the last, so with other sizes after than before it wrote outside of its output. It
  now leaves such a product to the plain kernel.
- A card's kernel that makes coil maps from their k-space kernels (`half_made.cuh`) goes
  from one sample to the next by a power of one root, so the matrices of `mri.expand`
  have to be those of a transform; the operator's definition did not say so. Where a
  volume has fewer slices than the kernels have samples the first columns were zero,
  no root could be read, and the image came out as zero. `Made` (`_coils.py`) now leaves
  those samples out.
- A processor's kernel for regular undersampling that makes the maps (`made.cuh`) left out
  the convolution along the readout that samples on ramps add, so the normal operator of
  such a scan was another one. It now makes the maps of a few coils in full and goes the
  way of given maps.

Kernels with samples off the grid (`mri.grid`) call the spreading and the reading off,
which are written by hand.  Where the samples lie is not in the product, so the check
gives them a random matrix for it, of a random part of the grid.  The transforms, the
maps, the weights and the rows of a basis around it are held to 3e-5 that way, which the
approximation of a non-uniform transform would hide.

Signal models (`mri.epg`) have the same kind of check: `test_random_trains_are_the_textbook_ones`
in `src/tests/test_models.py` plays random trains (pulses, waits, gradients that may take
no time, samples, spoilers and inversions in any order) to random tissue and compares the
signal and its derivatives by T1, T2, B1, off-resonance, inversion efficiency and diffusion
with a textbook simulation in double precision.  A second one has up to four pools that
exchange with free water, a bound pool, spins that move along the gradient, and pulses
with a shape; half of its trains have those.  `compiler/test/test_epg.py` does the same for
the card's version of the kernel.  `MRLANG_TRAINS=first:last` takes others.  4,000 trains found
one fault: the field was read off the samples, which holds only where order and time
grow together, although some gradients took no time.  10,000 with pools, motion and shaped
pulses found none.

Not checked: the spreading itself (`test_nufft_on_host.py` compares it with direct sums),
models with fresh spins that flow in, slices of several positions and transmit arrays on
random trains (fixed ones are compared with BlochSim), what NVIDIA's compiler makes of a
card's kernels, and that threads do not write to the same place where the result happens
to be right.

## Uncertainty of a reconstruction

`Uncertainty.lean` proves what the propagation of uncertainty (issue #230) rests on, for
any finite sizes. Everything is in real coordinates: a complex number is its real part
and its imaginary part, a variance is that of one quadrature, and the transpose is the
one of the real inner product. A source has one identity, so branches that read it share
its draw. Expectations are integrals over a probability space, and what they need
is asked for: second moments that exist, and nothing of the distribution.

| Statement | Theorem | Needs |
|---|---|---|
| the covariance behind an affine program is `J C J^T` | `covariance_pushforward`, `first_order_is_exact` | second moments |
| a joint covariance is symmetric and has no negative variance | `covariance_symmetric`, `covariance_positive` | second moments |
| `C = L L^T` need not be formed | `factor_pushforward` | |
| outputs of one source have blocks between them; branches joined again have two cross terms | `fork`, `join`, `branches` | |
| parts may be added only for sources without a covariance between them | `independent_sources`, `a_shared_source_is_not_two` (0, and not 2) | |
| complex programs on complex covariances, whitening | `circular_noise`, `quadrature_variance`, `coil_factor`, `complex_second_moment`, `whitening` | noise whose quadratures are alike and uncorrelated within each coil |
| stages one after the other pass on the whole covariance | `stages` | derivatives at the point |
| the variance of a region takes one product with `J^T` | `forward_is_backward`, `task_variance`, `task_variance_of_a_factor` | |
| the gradient of `w -> <J^T w, v>` is `J v` at every `w`: a backward pass gives the forward one | `transpose_of_a_transpose`, `chain_backward` | |
| chosen outputs or pairs of them give those entries of the whole, and a block of them is a covariance | `chosen_outputs`, `chosen_pairs`, `chosen_block_positive` | |
| the mean of `v v^T` over probes, not centred, has no bias | `probe`, `probes_unbiased` | probes with second moments of one |
| that estimate has no negative variance, whatever the probes were | `estimate_positive` | |
| sums and centred moments of parts merge exactly | `parts_add`, `one_more`, `merge_means`, `merge_comoments` | parts that are not empty |
| centred moments of repeats over `K - 1` have no bias, for nonlinear programs too | `repeats_unbiased` | repeats that are uncorrelated |

`Sensitivities.lean` has the derivatives of a converged solution. That the result solves
the equation for all inputs nearby, that it has a derivative and that the system can be
solved are assumptions; no solver is proved to converge.

| Statement | Theorem |
|---|---|
| a solution of `G(x, z) = 0`: `A x' + B = 0` | `tangent_equation` |
| a proximal step that changes nothing any more: `x' = P_x x' + P_z` | `fixed_point_equation` |
| forward takes one solve a direction, backward one with the transpose | `tangent_solve`, `adjoint_solve`, `symmetric_solve` |
| the error of a sensitivity is at most its residual over the least curvature | `residual_bound` |
| what Gauss-Newton leaves out: a solve with the residual's curvature | `without_curvature` |
| the covariance of a regularized fit is `H - H Q H`, and not the inverse Hessian `H` | `regularized_covariance` |

`Calibration.lean` has coil maps found in the same data as the image (M4), maps `s z` and an
image `R(s z, z)`, to first order at a point where both have a derivative:

| Statement | Theorem |
|---|---|
| the derivative is the sum over both ways, through the maps and past them | `two_ways` |
| the covariance has two terms that belong to both ways | `same_data` |
| for a calibration scan of its own, and only then, the parts add up | `own_scan` |
| an output that does not change with the maps has the covariance of known maps | `maps_cancel` |
| a chosen number, as a best atom, gives zero to first order, which says nothing of its noise | `a_choice`, `a_zero_is_not_certainty` |
| the image's derivative with maps by Gauss-Newton is off by the curvature left out, and by nothing where the maps explain the data | `without_curvature`, `exact_where_it_fits` |

These are statements on numbers without rounding, for the covariance that is given and
the derivative at one point. They do not say that a scanner's noise is so, how far a few
probes are from their mean, how good first order is, or that a derivative the frontend
computes is the one of the program: the last is a comparison with the compiled code,
which `src/tests/test_uncertainty.py` and `src/tests/test_random_steps.py` are for.
`src/tests/test_random_calibrations.py` compares small reconstructions, whose coil maps come
from the data or from a scan of their own, with matrices written out in double precision:
covariances and derivatives agree to 2e-5. `MRLANG_CALIBRATIONS=100:160` takes others.

## Products put together from passes

`runtime/common/compose.h` plans the passes of a product that has no kernel (#215, #225).
What it relies on is proved in `Passes.lean`, for all sizes:

| In `compose.h` | Theorem |
| --- | --- |
| `windows`: arrays kept only where they are not zero and are read | `only_the_window` |
| a zero-fill or crop is no pass | `weights_through_a_shift` |
| `sampled`: a transform changes places with samples picked along other axes | `axes_apart` |
| `parts`: images that never meet are done one part after the other | `parts_in_turn` |
| `terms`: terms with the same factors are more images of one product | `terms_are_images` |
| arrays that live at the same time do not meet | `placed_apart`, `others_stay` |
| `stays`: passes that write where they read | `in_place` |
| `groups`: a pass of several parts in one launch | `one_launch`; that each part has working memory of its own, and what the output's first write is, are its premises |
| samples and their adjoint, each place written once | `collect_is_the_adjoint` |
| a roll is up to eight copies | `roll_is_two_boxes` for one axis |
| centred transforms by signs, and the sign in their scale | `centred` |

A number goes to the last pass as in `real_number_moves`; a complex one stays a weight, as
it may not pass a real part (`complex_number_does_not_move`). The theorems do not read the C++:
that `parts` finds the images that hang together, and that no index goes wrong on the way,
is what the random products of `src/tests/test_composed.py` are for.

`src/tests/test_random_products.py` makes larger products, by the same meaning of each
factor, because some faults lie only there: `long` has matrices over 64 images on both
sides, `crowd` a matrix and up to twelve weights between a transform and its adjoint,
`volume` second axes that go in three trips, `few` lengths of which the tiles leave a rest.
`folded` has places that fall on each other, `around` any small product between a transform
and its adjoint, which may cancel, and `planes` many planes whose coils add up. A third of the
products have a weight several times, or weights that begin at one number and go on otherwise.
Weights lie with other strides, or end at a page that nobody may touch, and so does the
input: a read past the end stops the program. On the card's side a block's shared memory
begins as nan, and a write behind what its launch asked for stops the program too.
`MRLANG_PRODUCTS=20000:21000` takes fresh ones, `MRLANG_FAMILIES=long,volume` some of the
kinds. Run it after each change of `compose.h`, `any.cu(h)` or `lines.cuh`; the last also
needs `compiler/test/test_line_units.py`. With the repair of #274 undone the 16 fixed
products of `long` fail. The threads of a block take turns there, so races are not seen.

## A product taken slab by slab

A solve that does not fit takes a few coils (segments, sets) at a time:
`find` of `runtime/common/slabs.h` looks for the longest part of a product that may run in
such a loop, from what each factor says of its leading axis. `verification/MriVerification/Slabs.lean`
states these laws and what follows from them:

| In the code | Law or theorem |
| --- | --- |
| a factor with the axis on both sides, present to 1 | `Keeps`; `keeps_each` for one that takes each entry by itself |
| in its output only, absent to 1 | `Makes`; `makes_each`, coil maps |
| in its input only, present to 0 | `Drops`; `drops_each`, their adjoint |
| factors after one another | `Keeps.comp`, `Keeps.after`, `Drops.after_keeps` |
| the input sliced or repeated, the results joined or added up | `sliced_joined`, `repeated_joined`, `sliced_summed`, `repeated_summed` |
| what is ahead of the loop and behind it runs once | `into_slabs` |
| a linear factor may stay in a loop that adds up | `Drops.linear` |
| slabs of any size, in any order | every theorem; `any_order` |
| equal lengths alone are not enough | `mixes_is_not_restricted`, a transform along the axis |

That a factor obeys the law it declares is a premise. `src/tests/test_slab_laws.py` checks it:
each factor of random products and encodings is cut into uneven slabs by its own `_restrict`
and compared with the factor itself, and so is each product in the loop that `find` makes of
it. `MRLANG_SLABS=10000:16000` takes others than the fixed ones. Not covered: a card, the
transfer of slabs, and rounding, which changes with the order of a sum.

## Arrays that solvers share

A solver's step is a list of operations (`runtime/common/list.h`), which gives an array the
memory of one that is not needed any more, that of a linear solve's vectors, or that of the
step before. `src/tests/test_random_steps.py` draws lists of up to eleven operations, which
no solver may have, and runs them by the loops that solvers run: a step alone, a step in the
memory of the one before, and many steps in one loop. The answer, and the gradient by the
data and two learned settings, have to be those of each operation done by itself in PyTorch,
every array in memory of its own. Some outputs have no gradient, and some solves go on from
the one of the step before. What the caller gave has to stay as it was.
The derivative that maps of uncertainty take is compared with the same gradients, as
`<w, J v> = <Jᵀ w, v>` (`tangent_solve`, `adjoint_solve`).
`MRLANG_STEPS=1000:2000` takes other lists than the fixed ones.

`in_place` and `placed_apart` are the statements behind it. That the C++ finds when an
array is needed for the last time is not proved, only checked so. Broken on purpose, by
taking the memory of an array one operation too early or by writing where an operation still
reads, the lists fail. The same lists run once more with arrays that wait in host memory
while a linear solve runs, any number of those that may (`wait` in `list.h`); 16,000 lists
with memory filled as it is freed gave no wrong number. Not covered: the copies between a
card and its host, arrays in half precision, and a card.

## Reproducing proof checks

Use Lean 4.19.0 as pinned in `verification/lean-toolchain` and Mathlib
commit `c44e0c8ee63ca166450922a373c7409c5d26b00b` in the Lake files.
The proof-only CI workflow installs the pinned Lean release, fetches the
corresponding Mathlib dependency cache for the used imports, builds
the proofs and prints the trusted axioms. No toolchain or compiled proof
objects are committed.

From the repository root, with the specified Lean/Lake already on PATH:

```sh
cd verification
lake exe cache get Mathlib.Data.Complex.Module \
  Mathlib.Algebra.BigOperators.Ring.Finset \
  Mathlib.Algebra.BigOperators.Group.Finset.Sigma \
  Mathlib.Algebra.Star.BigOperators Mathlib.Data.Fintype.Basic \
  Mathlib.Data.Complex.BigOperators Mathlib.Tactic.LinearCombination \
  Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic \
  Mathlib.Algebra.BigOperators.Fin Mathlib.Algebra.GeomSum \
  Mathlib.Data.Matrix.Block \
  Mathlib.Analysis.SpecialFunctions.Complex.Log
lake build
lake env lean MriVerification.lean
```

## Stencil reads and the transpose (#173, #287)

For one clamped axis with extent `n`, forward evaluation at `j` reads
`min(n - 1, max(0, j + delta))`. The transpose at `i` must sum over
every `j` that reads `i`. For example, with extent five and displacement
two, output coordinate four of the transpose needs inputs two through
four. Reversing the displacement alone would miss two contributions.

[StencilClamp.lean](../../verification/MriVerification/StencilClamp.lean)
models `stencilStep`, `offsetIndex` and `clampPreimage` in
[LowerToLinalg.cpp](../../compiler/lib/Dialect/MRI/LowerToLinalg.cpp).
For positive extents with `2 * n < 2^wordSize` and arbitrary signed
displacements, the forward index equals the mathematical specification.
The half-open inverse range is ordered, lies in `[0, n]` and contains
exactly the forward preimage. This covers singleton axes, both endpoints
and empty preimages. The shift is clipped before negation. The unsigned
comparison uses the sum modulo the word size's modulus. Even when an
unselected speculative increment wraps, the selected upper bound fits.

[StencilShift.lean](../../verification/MriVerification/StencilShift.lean)
covers zero exterior and periodic axes under the same width condition.
In zero mode the lowering may extract a value before testing the mask.
The selected coordinate is always in range, even when the value will
be discarded. The mask admits precisely the original in-range shifts.
For periodic axes the C++ remainder truncates toward zero. Normalizing
its sign and subtracting the extent at most once computes Euclidean
wraparound. Reversing the reduced shift recovers the original coordinate.
Both modes preserve the transpose read relation. The proof uses
mathematical negation of the original displacement only in specifications.
Native code can negate the bounded step even for `INT64_MIN`.

The index result concerns one logical axis. The complex conjugation
and addition of duplicate contributions are separate obligations in
`LocalEdges.lean`. These proofs assume valid buffer extents and index
widths. They do not prove physical allocation, absence of races,
floating-point error bounds or the translation from C++ to machine code.

After `lake build` in `verification`, run
`lake env python3 diagnostics/check_stencil_clamp.py`. This compares
all three executable Lean boundary models with singleton reach from the actual
`LocalStencil.h` under UBSan, including offsets at both signed 64-bit
limits and extents up to the positive limit. It never allocates the
corresponding grid. The CPU lowering tests in
`compiler/test/test_stencil_lowering.py` separately check small grids
through the generated loops against the independent denotation.

### Exact routed stencil products from the compiler

[StencilEdges.lean](../../verification/MriVerification/StencilEdges.lean)
expands complex multiplication into four signed real bilinear terms.
Each term carries the destination, input and coefficient component.
Exchanging input and destination amounts to using the conjugate coefficient.
The checker requires a permutation of all forward terms from the boundary
models above and another permutation of their transposes. `multiplicity`
preserves the count of each transposed contribution. `exactSum` preserves
any evaluation whose accumulating additions commute. This includes exact
real summation regardless of the choice of signal and weights.

[The extractor](../../compiler/test/test_stencil_certificate.py) invokes
`mrlang-opt --mri-lower-to-linalg --canonicalize --cse` on six actual
`mri.stencil` products. For each output of the two channels, it follows
the printed identity-indexed parallel `linalg.generic`, selected branches
and loop-carried sums. It checks every executed extract, including
speculative reads behind masks. Index sums and unsigned comparisons use
64-bit values. It expands the executed real operations over independent
field and weight symbols, keeping signs and repetitions. This checks
zero, periodic and clamped boundaries, duplicate terms sharing a slot,
varying weights indexed by the forward row, both extreme displacements
and the inverse range at a clamped endpoint. It covers 192 signed terms
across the three forward and three adjoint products.

Compiler CI regenerates [StencilProducts.lean](../../verification/MriVerification/StencilProducts.lean)
and formal CI checks those concrete lists by kernel reduction. Mutations
of the conjugation, inverse range, source channel, zero mask, weight slot
and speculative read must fail correspondence or bounds. Reproduce with
`python -m pytest -q compiler/test/test_stencil_certificate.py` and
`cd verification && lake build MriVerification.StencilProducts`.

The trusted boundary includes parsing and symbolic execution of valid
printed MLIR, the declared tensor layout and ordinary integer semantics.
The instances use unit stride on one spatial axis and complex FP64
storage interpreted in exact arithmetic. General dimensions, factors,
decimation, differentiation in the weights, downstream transformations
and floating-point accuracy require separate checks.

### Parallel access to buffered stencil operands

[The access test](../../compiler/test/test_stencil_access_certificate.py)
lowers the same six routed stencils with caller-supplied memory through
the ordinary CPU bufferization pipeline and parallel loop conversion.
It requires the declared identity-layout buffers, exact parallel bounds
and a single store projecting both induction variables. Enumerating all
iterations gives a conservative set of input coordinates, including
speculative loads that the selected output does not depend on. Signed
terms must also match the certified tensor stage with multiplicity.

[StencilAccessProducts.lean](../../verification/MriVerification/StencilAccessProducts.lean)
checks these load sets and store projections against `ParallelAccess`.
The same load union is allowed at every iteration. The `in_range`,
`coverage`, `exclusive` and `read_separate` results therefore apply to
the 16-byte complex elements under the same ABI assumptions as the
pointwise products. The inputs have stable contents. Three distinct,
contiguous allocations have their declared capacity and appropriate
alignment, with zero base offsets, and each scheduled iteration runs once.
The checker rejects a store aliasing the input and two channels writing
the same row. Lowering to OpenMP, LLVM and machine instructions is outside
this stencil check.

Run `python -m pytest -q compiler/test/test_stencil_access_certificate.py`
and `cd verification && lake build MriVerification.StencilAccessProducts`.

## Sharing solver work buffers across steps (#173)

[SolverOverlay.lean](../../verification/MriVerification/SolverOverlay.lean)
models the time test in `Compiled::below` in
[runtime/common/list.h](../../runtime/common/list.h). The planner can let
an array use one or two of the CG work cells outside the solve. For each
cell it records whether any live interval lies before or after the solve.
An interval crossing the solve blocks sharing. The proof checks that
combining masks covers every interval and that accepting a candidate
precludes a simultaneous use of the borrower and lender.

There is an important premise. An interval consisting of the solve step
alone contributes no bits. This is expected for CG scratch. A borrower
must have no such interval. The native planner marks the cells written
by the solve and input and output cells as fixed. The Lean example shows
why the mask test alone is insufficient if this exclusion is dropped.
Correct detection of all accesses, physical capacity, the separate
placement of proximal scratch in `place` and ordering of asynchronous
kernels remain outside this theorem.

Run `python3 compiler/test/test_solver_liveness.py` from the repository
root. In addition to ordinary last-use tests, 128 plans vary the lengths
and widths of transform chains around a solve and retention of an earlier
value. The test reconstructs inclusive lifetimes from lowered events,
checks actual one-cell and two-cell sharing for simultaneous use and
rejects double lending. It exercises the native planner under ASan and
UBSan without executing a solver kernel.

### From work cells to storage

At the list boundary, `_tape._Cells` checks that each shared group
contains one or two consecutive work cells with identical shapes.
Distinct groups must use disjoint cells. Each borrower has one group
and cannot itself lend storage. Several borrowers may refer to exactly
the same group at different times. No view may replace a supplied input.

[OverlayCapacity.lean](../../verification/MriVerification/OverlayCapacity.lean)
proves that the minimum required number of elements is the maximum of
the lender prefix length and every borrower request. The j-th lender
occupies the half-open slice [jn, (j+1)n) for cells of length n. Each
borrower starts at offset zero. All these slices fit and distinct lenders
have disjoint elements. The byte bound assumes a successful allocation
with the common element width. Arithmetic is over natural numbers.
The tests in `src/tests/test_overlay_capacity.py` check tensor storage
sizes and offsets, including empty and oversized requests, and rejection
of invalid sharing descriptions. Determining when each view can be used
remains the planner's responsibility.

## Alternating-line projection

[AliasFold.lean](../../verification/MriVerification/AliasFold.lean)
checks the pair operation used by the CPU [compact SENSE
projection](sense-storage.md). Cut a length-2n axis into halves and pair
index i with n+i, keeping the other coordinates fixed. The spatial swap of
those halves multiplies the DFT at frequency k by (−1)ᵏ. Thus averaging
with the swap keeps the even lines and taking half the difference keeps
the odd lines. In the latter case the second site gets the negative of
the result at the first site. Parity is measured after shifting the mask
into ordinary FFT order.

* `projection` derives the pair operation from the half-period shift law,
  signed-average linearity, scalar identities and a left inverse. These
  are explicit hypotheses on the transform and arithmetic.
* `covers` and `unique` establish that the pairs partition the logical
  axis. `bounded` checks the exclusive end of each element in a strided
  allocation given sufficient capacity and an element width within the
  stride. The caller must establish these bounds in bytes and ensure
  different outer slices do not overlap.

The model assumes exact arithmetic. It does not check the FFT library,
floating-point rounding, machine code, or the runtime alias analysis.
Lean 4.19.0 can check the module directly with
`lean verification/MriVerification/AliasFold.lean`.

## Who keeps a cached launch's weights alive?

[PlanOwnership.lean](../../verification/MriVerification/PlanOwnership.lean)
models the ownership change in [#814](https://github.com/mcencini/mrlang/pull/814).
One storage ID denotes one live allocation. Slices can have different
byte offsets and the same ID. A reused address in a later lifetime must
receive a new ID.

| Runtime operation | Model and result |
|---|---|
| `Step.words` resolves tensors and scalar arguments | `packed` associates each weight location with a persistent owner or a call-local owner. |
| Combine steps into a launch | `planned` preserves coverage, including repeated uses. `persist` refuses a launch with temporary weights. |
| Retain a plan, copy a launch handle or evict entries | `retained` proves that every weight read has an owner in that handle, for every reachable sequence of those operations. |
| Trial cleanup in `_composed._leave` | `winner` keeps a plan whose owners are covered by the selected storage set. `swept` excludes reads of discarded storage from every surviving entry in the swept list. |
| Reclaim storage after cleanup | `pinned` and `collect` protect reads even for a handle outside the sweep. `replay` preserves their order and values when retained storage is unchanged. |

The distinction between sweep and reclamation matters. The sweep may
miss an external reference. That handle must still own its weights,
which can delay reclamation. The theorem makes no claim about peak bytes.

### Checking the runtime correspondence

With Lean 4.19.0 on PATH, select the Python sources of #814 (tested at
`a216192c`) or a descendant containing the repair, PyTorch and built CPU
libraries. From the checkout containing the proof run

```sh
PYTHONPATH="$runtime/src" MRLANG_KERNELS="$kernels" \
  python verification/diagnostics/check_plan_ownership.py
```

Set `runtime` to that runtime checkout and `kernels` to its CPU library
directory. The diagnostic decodes one-dimensional weight arguments,
observes strong references to a lazily created tensor and checks their
release after the last owner disappears. It compares six plan layouts
and eight choices of protected storage in overlapping groups with Lean
by compiling 28 equalities. It also checks the actual `ready` and
`again` owners of CPU diagonal and Cartesian SENSE launches.

The correspondence checks sample the Python implementation. The proofs
assume copies retain their owners, all live handles count as roots,
references keep stable storage, and the winner reports all required
storage. Inputs, outputs, byte bounds within each view, external writes,
asynchronous completion and device concurrency need separate arguments.

## Release, byte access and concurrency

Three independent questions govern a cached weight. Who keeps it alive?
Which bytes may a command access? When may another command change those
bytes? A strong reference answers only the first question.

### Reference counting and cycle collection

The [operator ownership rules](ownership.md) avoid a strong path back
from a cached plan to the wrapper that holds the cache.
[CacheRelease.lean](../../verification/MriVerification/CacheRelease.lean)
counts external references and incoming strong edges, including duplicates.
Weak references contribute zero. Once pending releases have finished:

- Every object reachable from a root still has a positive count.
- Given a rank increasing along each strong edge, every object with
  positive count is reachable. Removing all roots then leaves all counts
  zero, with no cycle collection required.
- A two-object cycle can keep both counts positive with no external roots.
  This explains why acyclicity is a premise.

This assumes accurate counts and no resurrection. The ranks are proof
obligations for the actual graph. The proof does not extract a graph
from Python or specify when the allocator returns unused pages.
The CPU tests in `src/tests/test_release.py` disable cyclic collection
during their checks and inspect retained operators, plans and tensors.

### Bounds and exclusive writes

[ViewBounds.lean](../../verification/MriVerification/ViewBounds.lean)
models nonempty tensors of arbitrary rank, including scalars, with
nonnegative element strides. Strides are multiplied by element width
before comparing byte addresses. The exclusive end is tight. Checking it
against both storage capacity and the remaining address space bounds
every byte of every logical element. For a retained launch, the storage
of every such weight byte is also pinned by the owner of the view.

The write check requires every nonsingleton axis to step beyond the entire
inner span. It proves that distinct logical indices cannot write the same
byte. Broadcast reads are legal. A transpose can fail the write check
despite having distinct elements. The pairwise check likewise treats
interleaved slices with overlapping bounding intervals conservatively.
These checks are specifications for a verifier. No dispatch rule changes.

[ConcurrentAccess.lean](../../verification/MriVerification/ConcurrentAccess.lean)
allows two operations when one precedes the other, both only read, or
their spans are disjoint. Given these checks and the stream ordering
below, a byte shared by two simultaneously active operations has two
readers. A write excludes overlap, even between differently typed views.
The argument assumes complete access descriptions and distinct operations.
It excludes atomic updates and reductions with their own synchronization.

### Completion before reuse

[StreamLifetime.lean](../../verification/MriVerification/StreamLifetime.lean)
models ordered streams and waits on specific completion events. It covers
two directions in `Walk` (`runtime/python/walk.h`). A reader waits for the slot
fill to finish. A later fill waits for the previous reader to finish.
The second wait matters even when the data has a live owner. The module
includes a counterexample with only the first wait. For cyclic placement
`slot = index % width`, adjacent reuse waits suffice for any positive
width. Retirement requires completion of every outstanding use of an
allocation, including users of other views.

The model assumes FIFO completion, successful waits on the right event
generation and complete reporting of users. One generation groups reads
on one compute stream. The next implementation checks must connect those
assumptions to actual emitted waits, including the native waits inside
`runtime/cuda/lines/support.cu`, and to allocator reuse. CPU tests cannot
establish GPU behavior or freedom from deadlock.

### Reproducing the checks

Use Lean 4.19.0, PyTorch and the CPU build as above. Run
`python verification/diagnostics/check_view_bounds.py` to compare
`_call.memref` with independently enumerated element addresses. The 2,185
Lean guards cover 74 views in seven dtypes, 363 span pairs and all four
read/write combinations. Capacities short by one byte are checked in
the model only. Machine arithmetic inside generated kernels, negative
strides, empty views and the native descriptor decoder remain outside
this proof.

With the #814 runtime, run
`python verification/diagnostics/check_slab_ownership.py` with CPU lines
enabled and disabled as described in that file. It checks cached slab
owners and compares Cartesian SENSE results and input pullbacks against
a complex128 Fourier reference. The CPU thread tests in
`src/tests/test_call.py` and `src/tests/test_composed.py` exercise shared
read-only plans with independent destinations. Concurrent mutation of
shared weights requires separate synchronization.

## CPU plan bindings

[PassBindings.lean](../../verification/MriVerification/PassBindings.lean)
checks an out-of-place call in a single absolute byte address space.
Given live allocation ranges, every declared weight read has a covering
owner, every input and output byte is in bounds, and output writes cannot
overlap any declared read. The output layout admits only one logical
index and lane per byte. Repeated and broadcast reads are allowed.
The check uses bounding intervals, so it can reject interleaved views
even when their individual elements are disjoint.

With Lean 4.19 on PATH and CPU lines built, run from the repository root

```sh
PYTHONPATH=src python verification/diagnostics/check_pass_bindings.py
```

The diagnostic copies the actual 44-word factors sent to the native
enumerator and gets allocation ranges separately from each returned
plan's retained tensors. It checks every handle shares the same owners
for that factor list. Lean checks the concrete bindings and rejects
missing owners, a one-byte-short destination and output aliases with
inputs or weights. Only the valid calls reach the native executor.
The diagnostic compares the outputs across schedules and checks that
the adjacent input stays unchanged.

This covers direct Cartesian SENSE weights, masks and transforms in
complex64 with FP32 or BF16 map components. The extraction of the
descriptor fields and the liveness of the reported owners are trusted.
Neither the native rewrite from factors to passes nor scratch accesses,
thread synchronization or device execution are proved here. The proof
and diagnostic add no checks to a production launch.

## Scratch ranges after pass lowering

[PassScratch.lean](../../verification/MriVerification/PassScratch.lean)
checks working arrays of an unstripped part with a full scratch allocation.
An array's lifetime includes both its first and last pass. Distinct arrays
touched by the same pass must occupy disjoint intervals, even when the pass
is the last reader of one and first writer of the other. The same array
may occur on both sides of an in-place operation.

For a checked side view, each declared byte belongs to its working array.
Given a sufficient allocation and a representable address range, those
bytes fit in the allocation. Workers using distinct indices and the same
`plan.work` stride have disjoint scratch even at different pass numbers.
The caller must supply valid worker indices and keep each worker's
sequential pass order. This does not establish race freedom among threads
inside a pass or correctness of an in-place algorithm.

The host diagnostic enumerates real plans from `runtime/common/compose.h`
for FP32 and BF16 weights alternating one and three images with 3D
transforms, with and without resizing. It reconstructs array lifetimes
from the final pass list, emits Lean examples for the offsets and for
each scratch side, and tests deliberately overlapping slots in Lean only.
From `verification/` after `lake build`, run

```sh
c++ -std=c++17 -O1 -I ../runtime diagnostics/check_pass_scratch.cpp -o /tmp/check_pass_scratch
/tmp/check_pass_scratch > /tmp/ScratchProbe.lean
lake env lean /tmp/ScratchProbe.lean
```

The correspondence assumes faithful extraction and the ordinary dense
addressing of `any.cu::sides`. It excludes borrowed input/output storage,
strips, indirect tables, matrix rows and auxiliary half transforms.
The check runs in verification only. It adds no allocation, lock or
per-element work to the generated code.

## Borrowing a boundary image

[PassBorrow.lean](../../verification/MriVerification/PassBorrow.lean)
models the placement of one working array in an input or output. An
output loan requires overwrite mode, an input loan requires explicit
permission to spend the input, and strips forbid both. When both are
eligible, the output takes priority. The proof bounds each byte within
the chosen capacity and orders the old value's reads before the new
value's writes. A tie requires an in-place boundary pass.

The host diagnostic calls the actual `Any::lent`, `lodged`, `held` and
`sides` methods on generated CPU plans with FP32 and BF16 weights.
It compares the guards with Lean and checks the returned pointers,
array extents in the reduced `plan.beside` workspace, and lifetime
boundaries. It exercises only the policy guard for strips. From
`verification/` after `lake build`, run

```sh
g++ -std=c++17 -O0 -DMRLANG_LINES_LIBRARY -ffunction-sections -fdata-sections -Wl,--gc-sections -I ../runtime diagnostics/check_pass_borrow.cpp -o /tmp/check_pass_borrow
/tmp/check_pass_borrow > /tmp/BorrowProbe.lean
lake env lean /tmp/BorrowProbe.lean
```

The correspondence covers a single part, dense disjoint input, output
and scratch allocations, and no indirect image tables. It assumes the
caller grants exclusive access for the duration of a loan and that an
eligible in-place pass reads each required old value before replacing
it. It does not establish those properties inside a kernel. No check
runs in the reconstruction path.

## Block synchronization in the final reduction

[PassSync.lean](../../verification/MriVerification/PassSync.lean) models
the nonempty, enabled block reduction in `mrlang_lines::Last::total`.
The first barrier retires previous tile accesses before the block reuses
that memory for one double per lane. Each later barrier separates two
rounds. For every snapshot respecting those barriers, simultaneous accesses
to the same slot must be in the same lane and phase. The slots are in
bounds, including at odd widths. Only lane zero can touch the room in the
final phase, so its subsequent read of the result needs no further block
barrier. A two-lane counterexample shows the conflict allowed by removing
the barrier between publication and the first pairwise sum.

From `verification/` after `lake build`, run

```sh
c++ -std=c++17 -O1 -pthread -I ../runtime -I ../src/tests diagnostics/check_pass_sync.cpp -o /tmp/check_pass_sync
timeout 60s /tmp/check_pass_sync > /tmp/SyncProbe.lean
lake env lean /tmp/SyncProbe.lean
```

The existing host lane harness supplies a rendezvous at every
`MRLANG_SYNC()` in the actual reduction. It checks the partial sums left
in all slots and the final accumulator. Lean checks the observed barrier
counts and rejects one fewer for each block size. The proof assumes
uniform participation, barrier visibility, enough shared storage and
representable index arithmetic. The probe samples these assumptions on
the CPU. It does not verify emitted device code, inter-block atomics or
other transform stages. The production kernel is unchanged.

## Indirect image tables

[PassIndirect.lean](../../verification/MriVerification/PassIndirect.lean)
checks externally supplied input, output and intermediate image pointers.
The descriptor list combines all three tables so a write cannot overlap a
read in another table or a second write. Two read-only images may share
storage. A null image is absent, distinct from an invalid table index.
For a present selected pointer, both indices must exist and each byte of
the selected complex64 entry is covered by a declared allocation that
remains live through the accessing pass. Ownership intervals include
the first pass and exclude retirement.

The host diagnostic calls `mrlang_lines_any_images` and `Any::sides` from
`any.cu`. It overwrites the original pointer list after binding and
compares the native side pointer and missing-member code with Lean. The
backing images stay live. The diagnostic checks the window extents and
pair stride in C++. Generated FP32 and BF16 plans exercise real sides.
Separate two-image descriptors exercise nonzero prefixes and missing
members. The test also checks reset and rejection of a short intermediate
table. From `verification/` after `lake build`, run

```sh
g++ -std=c++17 -O0 -DMRLANG_LINES_LIBRARY -ffunction-sections -fdata-sections -Wl,--gc-sections -I ../runtime diagnostics/check_pass_indirect.cpp -o /tmp/check_pass_indirect
/tmp/check_pass_indirect > /tmp/IndirectProbe.lean
lake env lean /tmp/IndirectProbe.lean
```

The caller still supplies accurate extents, access modes, ownership and
synchronization. Both pointers of a present pair in this probe are ordered
within one allocation. Arbitrary pointer subtraction, code dereferencing
a reconstructed side, and device execution are outside this result. The
host probe exercises descriptors only. It never enables indirect CPU
execution or adds checks to reconstruction.

## Publication between blocks

[PassBlocks.lean](../../verification/MriVerification/PassBlocks.lean)
checks one generation of the curvature sum used by CG. The first event
clears the accumulator, each block leader publishes its contribution
to slot `block % count`, and the consumer reads after all publications.
The checker takes the expected number of blocks separately from the
trace. It permits arbitrary publication order, including collisions.
Each checked slot fits the allocated prefix and contains exactly the
block IDs assigned to it, independently of previous contents. These are
identities of updates. The order can affect floating-point rounding.

From `verification/` after `lake build`, run

```sh
c++ -std=c++17 -O1 -I ../runtime diagnostics/check_pass_blocks.cpp -o /tmp/check_pass_blocks
/tmp/check_pass_blocks > /tmp/BlocksProbe.lean
lake env lean /tmp/BlocksProbe.lean
```

A recording backend exercises `Passes::asked`, `last_of`, `Last::total`
and `Passes::reduce`. It reuses the same accumulator for a second
generation, reverses publication order and checks every slot after each
update. The host path uses serial additions. Lean rejects missing clears,
early reads, duplicate publications and invalid slot counts.

The correspondence assumes a complete trace of a successful fused
product, including completion of the clear before publication, one
linearizable addition per block and visibility of all contributions
before consumption. These are obligations on stream ordering and device
atomics. Host submission alone does not establish them. The diagnostic
runs only on CPU and adds no synchronization to a production launch.

## Atomic publication by block leaders

[PassAtomic.lean](../../verification/MriVerification/PassAtomic.lean)
checks device publication in `Last::total`. For one
generation between completed clear and consumption, the device contract
gives a modification order per aligned double. A device-scope atomic RMW
observes its immediate predecessor in that order. From the launch width,
leader permutation, observed destinations and reads, Lean derives the
`PassBlocks` execution and exactly one contribution per eligible leader
in each slot. Independent slots can interleave arbitrarily. A plain
read/add/store can lose a contribution when two leaders read zero.
The checker rejects plain writes even in a lucky serial execution, stale
atomic reads and swapped destinations.

`diagnostics/check_pass_atomic.cpp` selects the device publication branch
with a CPU implementation of `atomicAdd(double*, double)` locked per slot.
Threads call the production reduction with one lane per block. Private
address windows route intrinsic calls to shared slots and make a plain
store regression fail without racing the host. Distinct powers of two
check each observed predecessor and final sum exactly. Lean checks 30
traces across 1–11 leaders and 1–8 slots. This assumes CUDA implements
the intrinsic contract and all accesses to a live slot are covered.
It proves neither GPU code generation nor stream ordering, floating-point
reproducibility or visibility of unrelated memory under relaxed atomics.

From `verification/` after `lake build`, run

```sh
c++ -std=c++17 -O1 -pthread -I ../runtime diagnostics/check_pass_atomic.cpp -o /tmp/check_pass_atomic
/tmp/check_pass_atomic > /tmp/AtomicProbe.lean
lake env lean /tmp/AtomicProbe.lean
```

## Stream ordering for the fused CG scalar

[PassOrdering.lean](../../verification/MriVerification/PassOrdering.lean)
uses stream FIFO or waits covering the relevant command positions.
The clear of PQ must finish before publication starts. Every block of
the publishing launch must finish before either reader begins. Combining
this order with the completed launch's `PassAtomic` contract gives each
active slot exactly its designated contributors. Reuse must wait through
`Turn`, the last reader of PQ. Lean rejects missing and stale waits,
including releasing after `Reduce` alone. By induction, checking each
handoff suffices to retire every earlier use of the same bank, even
when the stream changes repeatedly.

The CPU probe runs three iterations per path of the actual `cg` loop through
`apply`, LINES dispatch and both variants of `Turn`. A recording backend
and stand-in line kernel check slot identity, stream and `Ends` forwarding.
Lean checks the resulting submission positions and both reuse edges.
From `verification/` after `lake build`, run

```sh
c++ -std=c++17 -O1 -I ../runtime diagnostics/check_pass_ordering.cpp -o /tmp/check_pass_ordering
/tmp/check_pass_ordering > /tmp/OrderingProbe.lean
lake env lean /tmp/OrderingProbe.lean
```

The fused case covers the successful plain path with a single publishing
launch, a non-null solution buffer and exclusive access to PQ. The CUDA
backend passes its stream to `cudaMemsetAsync`, the line library via
`queue()` and `k_pass`. We assume successful submission, actual use of
the indicated stream, full visibility on completion and correct event
generations. The probe exercises no driver, device kernels
or parallel streams. Cross-stream examples are Lean checks only.

## CG curvature fallback and scalar replacement

[PassFallback.lean](../../verification/MriVerification/PassFallback.lean)
covers two ways that a line kernel can leave work for a curvature pass.
A kernel that declines fusion leaves the image product in `q`. An older
kernel can include the diagonal shift and publish PQ while omitting the
finite differences. In that case the solver clears PQ again. The proof
requires the first launch to finish before that second clear. In both
cases the replacement pass waits for `q` and the active clear. Reuse
waits for both readers, including the final `Turn`.

In `runtime/cuda/solvers.cu`, `k_near` and a non-adding `k_pass` use
`keep` to replace one scalar part per block. Given the completed block
log, the checker requires a permutation of all block indices and equal
producer and reader widths within capacity. The proof establishes that
the stores are distinct and in bounds. In any store order each reader's
active slot contains precisely its replacement value, independent of
the previous contents. Negative examples include a stale wait, missing
second clear, duplicate and missing writes and excess reader width.

The same CPU probe above exercises plain and stencil fallback, including
an older kernel's provisional sum. It runs the native `Curvature` and
`NearCurvature` bodies on a periodic 513-entry input and replays three
block stores in reverse order. Both readers check the expected scalar,
including the diagonal shift exactly once. The probe supplies the line
kernel and records reader submissions. The block layout models a
256-thread launch. The proof assumes successful completion, a correct
log of those stores, exclusive bank access and the same visibility and
stream contract as the fused path. It makes no claim about reduction
roundoff, generated device instructions or GPU runtime behavior.

## Certificates from bufferized CPU products

[ParallelAccess.lean](../../verification/MriVerification/ParallelAccess.lean)
checks a single zero-based, unit-step `scf.parallel` loop with static
bounds. A load index may select a loop variable or a constant, including
a broadcast position or one component of a complex pair. The store
must use the induction variables in order and the full output extents.
If each loop iteration runs once, every logical output byte has a producer.
With the declared bindings, every accessed lane has an address inside
its allocation and below the signed 64-bit relative byte limit. Distinct iterations cannot
store to the same byte, and no store overlaps any load. Repeated reads
are allowed.

[The compiler test](../../compiler/test/test_parallel_certificate.py)
runs `mrlang-opt` through the CPU parallel loop conversion. It consumes
the printed module, checking the signature and extracting the bounds
and every `memref.load` and `memref.store`. Unrecognized operations,
including copies and opaque calls, fail extraction. Compiler CI compares
the result with [ParallelProducts.lean](../../verification/MriVerification/ParallelProducts.lean),
which formal CI checks as part of the proof library. Five products cover
BF16 and FP16 component pairs, broadcast reads, coil expansion and a 3D
complex FP32 product. The checker rejects changing a pair lane to 2,
fixing a stored row to zero or shortening the loop by one row.
Further checks reject output aliasing and a one-byte-short destination.

From the repository root with the CPU compiler built, run

```sh
python -m pytest -q compiler/test/test_parallel_certificate.py
(cd verification && lake build MriVerification.ParallelProducts)
```

For intentional lowering changes, run the Python file directly and
review its printed Lean module against the checked-in certificates.
The extractor, the printed MLIR semantics and the static identity-layout
ABI are trusted. The three arguments must be backed by separate live
allocations with the stated capacities. The result ends before loop
serialization, OpenMP and LLVM lowering. It does not cover dynamic
views, external aliasing, numerical agreement or machine code. All
checking is offline.

## Addresses after CPU lowering

[This compiler test](../../compiler/test/test_lowered_certificate.py)
runs the same five static products through the last CPU MLIR pass,
`--reconcile-unrealized-casts`. It checks the expanded argument ABI,
descriptor field insertions and aligned pointer extractions. It recognizes
one zero-based OpenMP worksharing loop around one or two serial loops,
including signed comparisons, branch targets and unit increments.
It reads every scalar LLVM dialect load and store, checking its element
size against the corresponding `llvm.getelementptr`. Unknown operations
or changes to this control-flow pattern fail extraction.

The emitted indices are sums of induction variables or literals multiplied
by constant strides. For the BF16 example the second weight lane reads
element `6*i + 2*j + 1` at two bytes per element. The output writes
element `3*i + j` at eight bytes per element. The extractor retains
zero broadcast terms, storage identities and the order of the accesses.

[LoweredProducts.lean](../../verification/MriVerification/LoweredProducts.lean)
checks those extracted addresses against the earlier `ParallelProducts`
certificates. [LoweredAccess.certified](../../verification/MriVerification/LoweredAccess.lean)
proves that each lane of each accepted access computes its original
relative byte inside the allocation and below 2⁶³. The proof models
unflagged i64 multiplication and addition modulo 2⁶⁴. It uses the original
capacity bound to recover the exact natural-number byte offset.

Three edits to emitted text fail the Lean comparison. They change the
BF16 row stride from six to seven, redirect the store to the image input
and omit the last inner iteration. The Python extractor also rejects
an extra load, reversed branches, changed increments, extracting the
allocation pointer instead of the aligned pointer, and a wrong GEP width.
No edited code executes.

```sh
python -m pytest -q compiler/test/test_{parallel,lowered}_certificate.py
(cd verification && lake build MriVerification.LoweredProducts)
```

This offline comparison trusts valid printed MLIR, the extractor and
its interpretation of these loop patterns and modular sums. It assumes
the same disjoint, aligned, zero-offset allocations as the earlier check,
64-bit pointer indices, an eight-byte pair of f32 values, and execution
of each worksharing iteration once. It does not check absolute pointer
validity, the OpenMP implementation, numerical computations, translation
to LLVM IR, optimization or machine code.

## Addresses after LLVM IR translation

[The LLVM 18 test](../../compiler/test/test_translated_certificate.py)
sends all five CPU products above through `mlir-translate --mlir-to-llvmir`.
Outlining an OpenMP region moves the kernel body into a worker function.
A swapped capture can therefore redirect a load or store even if every
stride stays the same.

The test rebuilds each descriptor from the declared argument types.
It matches the [wrapper and worker](../../compiler/test/product-llvm.ll.in)
against the LLVM 18 form, including capture slots, descriptor reloads,
the static scheduler's inclusive upper bound, the adjustment from
worker-local to global iteration, serial loop edges and the barrier.
It then extracts the worker's scalar GEP indices, checking the descriptor
field, element type and alignment of each load and store. The check is
deliberately sensitive to changes in the LLVM printer and outlining
conventions. A new pattern requires review.

A broadcast index originally written as `0 * 14` in the FP16 product
becomes a literal zero. [LoweredAccess.translated](../../verification/MriVerification/LoweredAccess.lean)
proves that this folding preserves the relative byte of every lane,
including the wrapping arithmetic used in the index calculation.
[The checked examples](../../verification/MriVerification/TranslatedProducts.lean)
compare all five translations to the parallel access certificates.
Lean rejects a changed BF16 row stride and a store redirected to the
input. Ten further edits fail extraction, including a swapped capture,
an omitted barrier, an extra load and a stronger alignment claim.

```sh
python -m pytest -q compiler/test/test_translated_certificate.py
(cd verification && lake build MriVerification.TranslatedProducts)
```

This offline check trusts valid printed LLVM IR, the extractor, the
64-bit ABI and the allocation and worksharing assumptions above. The
Lean theorem covers scalar accesses to the user buffers. The wrapper's
stack objects and control flow are checked structurally. The scope ends
before runtime symbol substitution, optimization and machine code.
Runtime scheduling, absolute pointer validity and numerical results
remain separate obligations.

## Addresses after LLVM optimization

[The optimizer test](../../compiler/test/test_optimized_certificate.py)
runs LLVM 18 `opt -passes=early-cse,simplifycfg,dce -verify-each` on
the five translations above. The passes share address computations,
merge control flow blocks and remove dead instructions. In the BF16
pair, both weight loads now use a single extracted base pointer. The
output store reuses the input's element index with a different base.
Checking only the arithmetic would miss a write to the input.

The extractor checks the [simplified wrapper and worker](../../compiler/test/product-optimized.ll.in)
including captures, loop bounds, back edges and the barrier. It traces
each scalar memory instruction to a descriptor and expands the shared
integer expressions at that use. [LoweredAccess.optimized](../../verification/MriVerification/LoweredAccess.lean)
proves that removing zero terms preserves relative addresses under
wrapping i64 arithmetic and transfers the parallel byte bounds to
each accepted access. [Lean examples](../../verification/MriVerification/OptimizedProducts.lean)
reject a store using the weight index, a store using the input pointer
and a second weight load using the first lane. Eleven further edits
fail extraction. No mutated program executes.

```sh
python -m pytest -q compiler/test/test_{translated,optimized}_certificate.py
(cd verification && lake build MriVerification.OptimizedProducts)
```

This offline check uses the allocation, worksharing, extractor and
ABI assumptions of the translation check above. The theorem applies
to the extracted access records. It does not verify LLVM's passes in
general or cover the full production optimization pipeline, vectorized
loops, machine code, numerical results or device kernels.

## Vectorized pair products

[The vector test](../../compiler/test/test_vector_certificate.py)
lowers CPU products with interleaved complex weights, BF16
`3×N×2` and FP16 `7×N×2` for `N = 32, 33, 34, 35`.
To exercise a reproducible vector path
it runs LLVM 18 `opt -passes=default<O2> -verify-each -disable-loop-unrolling
-force-vector-width=4 -force-vector-interleave=1 -enable-interleaved-mem-accesses`
on the translation. These flags apply only to this test.

Each vector iteration loads eight floats and eight halfwords and
stores eight floats, processing four complex numbers. A scalar fallback
handles one complex number per iteration. The extractor checks the
[wrapper and worker](../../compiler/test/product-vector.ll.in) and the
format-specific instructions in both branches. It recovers the buffer
identities, row strides and inclusive row bound from the optimized IR.
For rows of 33–35 columns, the worker finishes the last one to three
columns in the scalar loop. Its phi node starts at zero on fallback and
at 32 after vector execution. The extractor reads this resume point,
the vector exit and the scalar exit independently.

The Ubuntu [job log](https://github.com/mcencini/mrlang/actions/runs/52981318704/job/164057736323)
showed four independent multiply pairs in the opposite issue order.
For example, the scalar workers computed the imaginary product before
the real product and still subtracted imaginary from real. The checker
accepts the complete original worker or a second exact template generated
by swapping these four pairs of definitions and remapping their sole
uses. The operands of each addition and subtraction still name exactly
the same expressions in the same order. No memory, branch, mask or
shuffle instructions are relaxed. The masked tests use the same check.

[VectorAccess](../../verification/MriVerification/VectorAccess.lean)
proves that the vector loop stops on a four-column boundary and the
scalar tail starts at the first unprocessed column. Each column has a
unique packet and lane on either path. The proof checks index ranges and
maps every byte of each load or store, including the last scalar store,
to a bounded access in the original parallel loop. For each format, the
[Lean examples](../../verification/MriVerification/VectorProducts.lean)
reject a changed weight stride, a larger upper bound, an extra vector
and a store redirected to the input. For each remainder they reject an
overlap, a skipped column, an extra vector and an extra scalar iteration. Nineteen further
mutations per format fail extraction.

```sh
python -m pytest -q compiler/test/test_vector_certificate.py
(cd verification && lake build MriVerification.VectorProducts)
```

This check assumes valid LLVM IR, the translation ABI, appropriate buffer
allocation and separation, correct extraction and OpenMP worksharing.
It covers contiguous rows with full packets and optional scalar tails.
Masked or partial vector operations, numerical equivalence, the production
optimization pipeline, machine code and device execution remain outside
the proof.

## Masked vector tails

[The masked test](../../compiler/test/test_masked_certificate.py) uses the same
parallel products for 33, 34 and 35 columns in both formats. It adds
`-enable-masked-interleaved-mem-accesses`,
`-prefer-predicate-over-epilogue=predicate-dont-vectorize`,
`-force-tail-folding-style=data-without-lane-mask`,
`-mtriple=x86_64-unknown-linux-gnu` and `-mcpu=skylake-avx512` to the
LLVM 18 test flags above. Only the IR is generated. The test runs on
hosts without AVX-512 and leaves production compilation unchanged.

The [worker](../../compiler/test/product-masked.ll.in) advances by four
complex columns and exits at 36. It compares four column indices with the
row width and duplicates each comparison bit for both components. The
extractor checks that both masked loads and the masked store use that same
eight-bit mask. For 33 columns only two physical lanes may access memory
in the last packet. The other six must stay inactive even when the next
row shares the same allocation.

[MaskedAccess](../../verification/MriVerification/MaskedAccess.lean)
proves that the packet start and lane index have disjoint bits, that the
rounded loop bound is reachable, and that each real and imaginary component
has exactly one active lane. It proves byte bounds for all enabled accesses
and for the scalar fallback. The [Lean examples](../../verification/MriVerification/MaskedProducts.lean)
reject 36 changes to the mask limit, vector exit, stride or destination.
Another 26 changes fail extraction, including a changed shuffle and
bypasses of each masked operand.

```sh
python -m pytest -q compiler/test/test_{vector,masked}_certificate.py
(cd verification && lake build MriVerification.MaskedProducts)
```

The same ABI, allocation, worksharing and extraction assumptions apply.
The proof relies on LLVM's masked intrinsic contract that an inactive
lane performs no memory access. It covers these contiguous interleaved
loads and stores. Gather/scatter operations, numerical results and
machine code remain outside the proof.

## Indirect gathers and scatters

[The indirect test](../../compiler/test/test_indirect_certificate.py) follows
two CPU paths through MLIR translation and LLVM 18
`opt -passes=instcombine,early-cse -verify-each`. It regenerates the
[Lean examples](../../verification/MriVerification/IndirectProducts.lean)
from optimized IR. No kernel runs.

The four-lane `mri.epg` profile worker performs 16 masked gathers per
interpolation, all lanes enabled. The extractor follows each gather's
pointer back through the signed extension, displacement, shift, capped
knot and [profile descriptor](../../compiler/test/indirect-profile.ll.in).
[IndirectAccess.profileIndex](../../verification/MriVerification/IndirectAccess.lean)
proves that the low-bit ORs are disjoint and each field offset fits a
nonnegative signed i32. `profileByte` bounds all four bytes within the
selected shape and allocation, including the far slope in the last bin.

Before each generated CPU launch, the [forward](../../src/mrlang/_epg.py)
and [reverse](../../src/mrlang/_adjoint.py) paths check the actual tensors
passed to the kernel, including cached tables. The guard checks dtype,
rank, four-byte alignment, storage span including the view offset, and a
contiguous profile of shape `[shapes, bins, 8]` with 2 through 2²⁸ bins
and at most 2⁶³ bytes. Pulse rows must agree and all shape indices must
lie in the profile. B1 may use a strided or broadcast view. Transmit
indices need three drive rows per shim or six per array, including power.
Host emulation of averaging also checks the position dimension.

The LLVM witness follows the tail-clamped B1 loads, flip and knots per
radian to both multiplies and the clamps. The capacity-zero CPU worker
sends unordered places to zero in its existing lower clamp. This prevents
NaN from producing a poison gather address without adding a comparison
or a branch. The host still rejects invalid products, including for
older compiled kernels. The guard requires a positive
scale and bounds the product of the maximum absolute inputs, including
any drive, with each maximum rounded up to at least one. The 2¹²⁷ limit
leaves room for intermediate FP32 rounding. It can conservatively refuse
extreme inputs whose maxima never coincide. At 2²⁸ bins the last endpoint
rounds up to 2²⁸ in FP32, still within signed i32. The subsequent integer
minimum with `bins - 2` keeps the last field within 2³¹ − 1.

[ProfileConversion](../../verification/MriVerification/ProfileConversion.lean)
models binary32 magnitudes in units of 2⁻¹⁴⁹. Given a nonnegative
nearest binary32 conversion of `bins - 1`, `endpoint` proves the upper
bound using 2²⁸ as a representable candidate. For every defined lane,
`conversion` shows that both the generated ordered ≥ 0 and native
ordered > 0 selects yield a nonnegative signed conversion in range.
This includes NaN, infinities and both signed zeros. `gather` connects
the generated i32 result to the field bounds. The extractor pins the
LLVM compares, selects and conversions. A Clang test executes the
four-lane LLVM slice up to the signed minimum for six bin counts,
including 2²⁸, without allocating a full table. This assumes ordinary
IEEE comparisons and truncation, no upstream poison or undef, and
faithful translation from the checked LLVM instructions. This result
does not establish interpolation accuracy or cover other lowerings.

[CPU tests](../../src/tests/test_epg_profile.py) exercise the first and
last knots, invalid descriptors, mutated inference tables and nonfinite
inputs. The checks run once per launch, outside the voxel-by-pulse loop.
On one CPU thread with 100 alternating warm pairs, median process time
without and with the guard was 126 and 181 µs for one pulse at 17 voxels,
and 16.56 and 16.90 ms for 100 pulses at 16,384 voxels. These local
measurements used a single state, hard-pulse profiles and spatially
varying B1. Outputs agreed bitwise. Short launches pay a visible fixed
cost. These checks assume valid PyTorch storage and no concurrent
mutation. The proof covers gather addresses for the four-lane fixture.
Other EPG accesses, device kernels and full host implementation
correspondence remain open.

The [synthetic backend test](../../compiler/test/indirect-move.mlir.in)
lowers MLIR `vector.gather` and `vector.scatter` together. The extractor
checks its [entire translated module](../../compiler/test/indirect-move.ll.in).
The mask compares four runtime i32 indices against eight as unsigned
values. Only enabled lanes read an eight-float source and write to
their own eight-float destination bands. `moveBounds` checks the index
load and all active data bytes. `scatterExclusive` proves that different
lanes cannot write the same byte, even with repeated source indices.
This test assumes distinct, aligned allocations, defined index words and
LLVM's inactive-lane contract. It exercises the CPU backend independently
of high-level operator selection. Arbitrary overlapping scatters and atomic
updates remain outside this result.

Six mutations fail Lean acceptance, including a knot cap one bin too high,
an overlapping destination band and an out-of-range destination band.
Twenty-three further mutations fail extraction.

```sh
python -m pytest -q compiler/test/test_indirect_certificate.py src/tests/test_epg_profile.py
(cd verification && lake build MriVerification.IndirectProducts MriVerification.ProfileConversion)
```

### Handwritten CPU profile gathers

The [repeated train](../../src/mrlang/_repeats.py) and the
[sequence adjoint](../../src/mrlang/_adjoint.py) now use the same
[descriptor and input checks](../../src/mrlang/_epg_profile.py) as
generated CPU launches. They require contiguous native arrays, signed
32-bit row widths and enough room for every referenced shape. The
repeat path checks the period and guards the pulse indices before
computing rotations in Python. It checks cached rotation dimensions
when B1 is absent. The adjoint checks array shims, B1 tangents and
the two absorption rows per profile shape when supplied.

The two modules share [one C++ gather](../../runtime/cpu/epg_profile.h).
The [Clang 18 test](../../compiler/test/test_native_profile_certificate.py)
compiles that helper on Linux x86-64 at `-O1`, retaining the nested loops.
It matches the [four-lane function](../../compiler/test/native-profile.ll.in)
and extracts the upper knot cap, two shifts and both loop bounds.
[NativeProfileProducts](../../verification/MriVerification/NativeProfileProducts.lean)
checks those five constants in Lean and refuses one mutation of each.
Six further changes fail extraction.
[IndirectAccess.nativeProfileByte](../../verification/MriVerification/IndirectAccess.lean)
bounds every field byte within the selected shape and position given
the checked dimensions and indices and a defined, nonnegative conversion.
This covers the shared address calculation. The C++ callers, floating
point preflight, other optimized binaries, concurrent changes and the
numerical freshness of precomputed rotations remain outside this proof.

New repeat modules check the pulse columns in a single native pass.
Older modules use tensor reductions. For the two-position, twelve-pulse
fixture in [the CPU tests](../../src/tests/test_epg_profile.py), varying
B1 from 0.7 to 1.3, the following median process times include a warm
call to `simulated`. Each of 100 rounds rotated the order of three
variants on one thread. The unchecked comparison bypassed the profile
check locally while retaining the period check.

| Voxels | Without profile check | Tensor check | Native check |
|---:|---:|---:|---:|
| 17 | 20 µs | 72 µs | 36 µs |
| 16,384 | 998 µs | 1,212 µs | 1,060 µs |

The local results show a remaining fixed cost for small calls.
The CPU tests compare both native paths with generated kernels, including
multiple positions and a final partial vector. To include native execution,
install the CPU repeats and epg_adjoint modules before running the tests.

```sh
python -m pytest -q compiler/test/test_native_profile_certificate.py src/tests/test_epg_profile.py
(cd verification && lake build MriVerification.NativeProfileProducts)
```

### CPU profile guards and rotation freshness

[ProfileGuards](../../verification/MriVerification/ProfileGuards.lean)
connects three integer checks to the CPU address bounds. Given the actual
extrema of signed pulse IDs, `shapeRow` puts every ID within its table.
`gathered` supplies the knot and table bounds for `nativeProfileByte` and
accounts for the view offset in the backing allocation. `rotation` bounds
the alternate nine-float read at every pulse of a valid repeated block.

The [host test](../../compiler/test/test_profile_guard_certificate.py)
extracts selected rejection predicates from the Python syntax trees and
regenerates [the Lean examples](../../verification/MriVerification/ProfileGuardProducts.lean).
Five altered constants fail Lean acceptance. Six other changes, including
omitting the storage offset, fail extraction. The proof assumes truthful
contiguous descriptors, reductions, a defined nonnegative conversion,
and no writes during use. The extractor checks these expressions locally.
Control flow, runtime metadata, the native value scan and floating-point
operations still need independent justification.

On a card the shapes, types, devices and storage bounds of the same arrays are checked
too, and the pulses' shape and transmit indices, which are read from their copy in host
memory. What would need the card to be waited for, the numbers of a B1 map or a
transmit table, is not looked at there; its kernels clamp a knot and take nan for the
first. The checks took 41 µs a launch for 1,000 pulses on a host thread.

[CPU repeat tables](../../src/mrlang/_repeats.py) now invalidate a cached
period, projections, slice views and rotations on replacement or observed
mutation of their inputs. Ordinary tensors use their PyTorch versions.
Inference tensors need a detached snapshot of their values. Slices share
the pulse snapshots and use views of the profile snapshot. Replacing a
profile or dropping it releases the stale caches on the next lookup.
A write to a materialized copy or a cached rotation forces regeneration.
With a B1 map, the native path can now skip the rotation allocation entirely.

The [cache tests](../../src/tests/test_epg_profile.py) compare the updated
signal with an independent generated CPU launch, including edits through
the base of a noncontiguous view. For the twelve-pulse fixture above with
17 voxels and no B1 map, 100 alternating warm pairs on one thread gave
median calls of 35 and 42 µs without and with input freshness checks for
ordinary tensors. Inference calls took 32 and 48 µs. Larger timings varied
too much to estimate the difference reliably. Recreate tables after
untracked writes through NumPy aliases, raw pointers or `.data`. Such
writes can bypass version counters. The checks do not synchronize
concurrent edits.

```sh
python -m pytest -q compiler/test/test_profile_guard_certificate.py src/tests/test_epg_profile.py src/tests/test_epg_cache.py
(cd verification && lake build MriVerification.ProfileGuardProducts)
```

### CPU EPG pulse loop control flow

The [control-flow extractor](../../compiler/test/test_profile_flow_certificate.py)
checks the four-lane profile worker after LLVM InstCombine and EarlyCSE.
It records all 50 branch edges, the pulse phi and increment, the signed
row test and the blocks containing all 16 gathers. It follows uses of
both pulse pointers to 13 scalar loads and checks the corresponding
[host guard](../../src/mrlang/_epg_profile.py) for equal row counts and
minimum widths of six integers and nine floats.

[ProfileFlow.invariant](../../verification/MriVerification/ProfileFlow.lean)
proves that every path into the pulse region passes the true arm of
the signed row comparison. The index can equal the row count at exit.
It stays strictly below the count at the latch and at each read, so
the i64 increment cannot wrap. Other branches may take either successor.
`readByte` bounds all four bytes of each scalar pulse load, including the
view offset. `gatherByte` uses reachability to apply the host shape-ID
extrema to the current pulse. It then composes the knot conversion and
gather field bounds to prove the selected byte is inside profile storage.
Both proofs allow arbitrary outer strides on singleton dimensions.

[Eight changes](../../verification/MriVerification/ProfileFlowProducts.lean)
fail Lean acceptance, including a direct edge around the comparison.
Nine more fail extraction. [Runtime tests](../../src/tests/test_epg_profile.py)
compare padded and offset pulse views bitwise with their compact inputs,
exercise zero-stride singleton rows and shapes, and reject a bad ID on
the last pulse. All added checks run during verification or tests.

The proof assumes truthful descriptors, stable contents, correct extrema,
defined LLVM operands and the floating-point contract above. It covers
this worker's pulse and profile reads. Other pointers, upstream arithmetic,
the whole Python launch path, other worker variants, termination and
concurrent edits remain outside its scope.

```sh
python -m pytest -q compiler/test/test_profile_flow_certificate.py src/tests/test_epg_profile.py
(cd verification && lake build MriVerification.ProfileFlowProducts)
```

### CPU EPG launch arguments and B1 reads

The [launch extractor](../../compiler/test/test_profile_launch_certificate.py)
follows the same four-lane forward worker from its public LLVM entry.
The entry receives 84 ABI words and derives a voxel count by halving
the interleaved signal width. OpenMP captures 59 integers indirectly
through stack slots and 26 pointers directly. The outlined function
reloads these words in a different order before calling the worker.
The extractor checks the capture and reload instructions, the fork
target and the [static loop](../../compiler/test/profile-launch.ll.in).

[ProfileLaunch.forwarded](../../verification/MriVerification/ProfileLaunch.lean)
checks the composition of both index maps for arbitrary word values.
`worker` recovers the count and every host argument in order.
`groupBound` proves that a nonempty interval assigned within the
requested range has a representable trip count and starting voxel.
`b1Byte` connects the B1 descriptor to the worker and bounds each
four-byte load, including the tail lanes that repeat the final voxel.
It covers broadcast and strided views whose pointers already include
the view offset. [Six mutations](../../verification/MriVerification/ProfileLaunchProducts.lean)
fail Lean acceptance and nine more fail extraction.

The [recording-kernel tests](../../src/tests/test_epg_profile.py)
run real forward and adjoint CPU launch code with and without shims.
After the guard succeeds they compare its pulse, B1, profile and
transmit tensors to the words received through the native argument
packer and the Python ctypes fallback. The recording callback replaces
the numerical kernel. These tests exercise the Python path on concrete
inputs. The B1 read proof applies to the four-lane forward worker.

This assumes a synchronous OpenMP fork, stable stack storage, a
nonempty signal with signed i64 dimensions, a valid active interval
from the static scheduler, and truthful descriptor and storage checks.
The proof does not establish scheduler coverage, absence of concurrent
writes, the general Python or native marshalling implementation, or
other generated wrappers. All checks run outside production code.

```sh
python -m pytest -q compiler/test/test_profile_launch_certificate.py src/tests/test_epg_profile.py
(cd verification && lake build MriVerification.ProfileLaunchProducts)
```

### CPU EPG signal writes across vector widths

The [store test](../../compiler/test/test_profile_store_certificate.py)
lowers the unprojected forward profile form at each register width in
[`_LANES`](../../src/mrlang/_compile.py). The 4-, 8- and 16-lane
wrappers forward the same 84 argument words and voxel count. The static
loop uses the corresponding group size. The extractor checks the output
row load from sample column two and the [whole write branch](../../compiler/test/profile-store.ll.in),
including the complex interleave, row stride, full vector store and
masked tail. It rejects extra uses of the output pointers and branches
that enter either store directly.

[ProfileStore](../../verification/MriVerification/ProfileStore.lean)
proves the following for the three checked layouts.

* `empty` checks the unsigned wrap for the runtime's empty interval.
  `group` bounds the starting voxel of each active iteration.
* `maskExact` shows both branches write exactly the live real and
  imaginary components. A short tail fits the signed i32 comparison
  after truncation and doubling.
* `signalByte` bounds each byte within signed addressing and backing
  storage. `launchedByte` connects this result to the forwarded signal
  descriptor and the current iteration of the static loop.
  `coverage` gives a group and lane for every component.
  `exclusive` proves that two active writes to the same byte must have
  the same row, group, lane and byte position. Distinct groups therefore
  cannot overwrite one another's signal values.

[Twelve altered layouts](../../verification/MriVerification/ProfileStoreProducts.lean)
fail Lean acceptance and 39 further mutations fail extraction. Clang
executes each emitted store slice for every voxel count from one through
twice the lane count plus one. The 59 cases visit groups in reverse
order and check the interleaved output, row padding and neighboring rows.

The bounds require valid sample indices and output rows, stable storage,
a unit inner stride, sufficient row spacing and signed byte span. The
concurrency conclusion assumes outputs disjoint from inputs and unique
group assignments from the [CPU runtime](../../runtime/cpu/threads.cpp).
The tests execute stores sequentially. Runtime assignment, arbitrary
sample-table edits, projected signals, derivative outputs and concurrent
external writers remain outside the proof. Only verification code runs
these checks.

```sh
python -m pytest -q compiler/test/test_profile_launch_certificate.py compiler/test/test_profile_store_certificate.py
(cd verification && lake build MriVerification.ProfileStoreProducts)
```

### Projected CPU EPG profile writes

The [projection test](../../compiler/test/test_profile_projection_certificate.py)
lowers the phased forward profile form with B1 and a temporal basis at 4,
8 and 16 lanes. It checks the same launch packet and store branches as
the unprojected worker. The [surrounding loops](../../compiler/test/profile-projection.ll.in)
allocate and clear scratch, divide output rows by the coefficient count,
read pulse boundaries and accumulate complex factors. After each part,
they write row `coefficient * parts + part` and clear scratch again.

[ProfileProjection](../../verification/MriVerification/ProfileProjection.lean)
proves that both boundary reads fit, including the unconditional load for
part zero. It bounds factor and scratch bytes, proves the two scratch slot
indices have the required low bit for LLVM's disjoint OR, and establishes
a unique coefficient and part for each output row. The launch theorem
uses the forwarded sizes and recovers the part count before applying the
full and masked store bounds. The same group ownership result below
applies to these stores. [Lean checks](../../verification/MriVerification/ProfileProjectionProducts.lean)
the extracted layouts and rejects nine changes to allocation, accumulation
or readout shifts. The extractor also rejects changes to the division,
row ordering, factor stride, loop guards, branches and scratch references.

The checker matches the two instruction orders reproduced by building
the lowering with Clang and GCC. One issues the row-zero test after the
safe previous-row load. Both require the clamped predecessor calculation
and the same selection for row zero. The projection and Jacobian checks
follow both scratch loads and the exact real and imaginary operands into
the interleaved store, including the variant that reads imaginary first.
The real scratch pointer must still feed all derivative offsets. Reversing
the order of two independent products must preserve each subtraction and
the real and imaginary lane order. Mutations of the predecessor clamp and
the imaginary scratch offset are additional negative controls.

On CPU, [simulate](../../src/mrlang/_epg.py) checks projection dimensions
before dispatch. A basis with zero columns and a matching output needs
no work. The public [sequence model](../../src/mrlang/_sequences.py)
also bypasses steady-state workspace sizing in this case and supplies a
zero Jacobian. [CPU tests](../../src/tests/test_epg_profile.py) check
empty outputs and gradients, malformed shapes and nonempty padded
multi-part projections against an explicit complex contraction.

The proofs assume valid sample indices, correctly formed and stable
descriptors, contiguous float pairs in the factor buffer, enough private
stack and signed byte spans. They also assume valid pulse boundaries,
nonaliasing outputs and the assignment conditions below. They leave the
intervening simulation arithmetic, the source of the pulse and sample
indices, derivative workers and alternate launch paths outside this
certificate. The host checks inspect shapes only, with no scan of basis
values or extra work inside generated loops.

```sh
python -m pytest -q compiler/test/test_profile_projection_certificate.py src/tests/test_epg_profile.py
(cd verification && lake build MriVerification.ProfileProjectionProducts)
```

### CPU EPG Jacobian writes for T1 and T2

The [derivative test](../../compiler/test/test_profile_derivative_certificate.py)
lowers six phased profile forms with B1, with and without projection at
4, 8 and 16 lanes. All use [one launch packet](../../verification/MriVerification/ProfileDerivativeProducts.lean)
with 110 host words and the derived voxel count. The additional 26 words
describe the real and imaginary amplitude views, the chain factors and
the Jacobian. The checker follows each clamped lane through its strided
loads and consumes the contiguous LLVM slice from the signal write
through both Jacobian writes and the row loop latch. It rejects extra
references to these descriptors, pointers or internal branches. Negative
tests alter the capture order, stride, low-level addresses, clamp, masks,
branches, projected scratch size and slot indices.

[ProfileDerivative](../../verification/MriVerification/ProfileDerivative.lean)
bounds each input byte for the selected lane, including broadcasts and
the clamped lanes of a partial vector. It bounds the four projected
derivative vector reads within six slots per coefficient. With the
forwarded pitches and extents, the launch theorem bounds Jacobian writes
in the full and masked paths. The uniqueness theorem allows padding and
proves that equal byte addresses require equal row, column, group, lane
and byte in the row-major case.

The [CPU guard](../../src/mrlang/_epg_profile.py) checks descriptors
before the shortcut or generated worker runs. It reads shape, stride,
dtype, alignment and storage metadata once per dispatch. Inputs may
broadcast. Outputs need consecutive voxels and separated rows and
columns, checked in increasing stride order. This sufficient condition
can reject exotic interleaved views.

[ProfileAlias](../../verification/MriVerification/ProfileAlias.lean)
proves byte separation for disjoint half-open envelopes. The CPU
derivative guard compares absolute addresses, including view offsets,
between each output and both chain and amplitude. Read-only inputs may
overlap. For signal and Jacobian columns of a shared allocation, the
guard also accepts a shared row pitch if the earlier row segment ends
by the start of the later segment and both fit before the next row.
The worker theorem applies that case to the two T1/T2 store formulas,
including masked lanes and either column order. These comparisons
use a fixed number of descriptors independent of the voxel count.
Overlapping envelopes in other strided layouts can conservatively fail.

The guard assumes ordinary virtual addressing with no alternate
mappings onto the same physical bytes. The forward checks extend to
the input mappings listed below.
The proof assumes stable views, valid source rows
and part and coefficient indices, sufficient private stack, and the
group assignment conditions below. It excludes the intervening physics
and accumulation loops, other derivative sets, reverse-mode workers
and the native repeat implementation.

[Runtime tests](../../src/tests/test_epg_profile.py) inspect the actual
arguments from native and Python packet builders. They compare complex
scaling and projection on padded shared output storage with a unit
derivative reference at 1, 7, 17 and 33 voxels. Rejection tests cover
a shifted cross-row collision, two wrappers around the same storage
and aliases of both outputs with each derivative input before dispatch.

```sh
python -m pytest -q compiler/test/test_profile_derivative_certificate.py src/tests/test_epg_profile.py
(cd verification && lake build MriVerification.ProfileDerivativeProducts MriVerification.ProfileAlias)
```

### CPU EPG sample routing and accumulation

Before the first shortcut or slice accumulation, the CPU
[forward entry](../../src/mrlang/_epg.py) validates even signal-only
descriptors. Both signal and derivative destinations must be separate
from tissue maps, pulse and sample tables, factors, profile, pool
lengths, basis and the active cached projection and profile tensors.
The native repeat entry also checks the actual compacted table,
rotations and profile before launch. The [runtime tests](../../src/tests/test_epg_profile.py)
exercise read/write aliases and verify the affected outputs are
unchanged even when averaging would normally zero them.

At each tracked revision, [_check_rows](../../src/mrlang/_epg_profile.py)
checks that pulse intervals partition the samples, state counts fit the
train and source samples have canonical destinations. Nonnegative
sample orders can exceed the held state count, which signifies a zero
contribution. The [repeat shortcut](../../src/mrlang/_repeats.py)
checks that the region replayed by the matrix ends at the expected
sample and that compressed basis destinations fit the output.
The scan of source rows runs once per changed table. A compacted
projection also checks the range of its cached destination column
on each repeat dispatch. Normal and derivative launches validate
real map widths, including broadcast inputs. Both
[adjoint paths](../../src/mrlang/_adjoint.py) check the actual
cotangent shape and storage before making contiguous copies.

[ProfileSamples](../../verification/MriVerification/ProfileSamples.lean)
bounds the repeated sample index in [Voxel::run](../../runtime/repeats.h),
the two factor components and the aligned private accumulation array
in [the repeat worker](../../runtime/cpu/repeats.cpp). For the
[native adjoint](../../runtime/cpu/epg_adjoint.cpp), it bounds both
components of the cotangent at each active batch lane, also for the
directional input. These source-level arithmetic results assume
the checked row partition, valid vector alignment, allocation and
sizes, correct launch arguments and the displayed index formulas.
They exclude full C++ or binary correspondence, untracked writes
through external aliases, forged internal caches, changes during
execution, general pool and scratch arithmetic and the remaining
physics and accumulation loops of the generated workers.

```sh
python -m pytest -q src/tests/test_epg_profile.py src/tests/test_epg_cache.py
(cd verification && lake build MriVerification.ProfileSamples)
```

### CPU EPG group assignment and atomic tickets

[ProfileShares](../../verification/MriVerification/ProfileShares.lean)
models the two assignment paths of
[`mrlang_kmpc_for_static_init_8u`](../../runtime/cpu/threads.cpp)
for a zero-based group loop. The contiguous shares use the quotient
and distribute the remainder to the first threads. Their boundaries
meet exactly and every group has a unique owner, including when some
shares are empty.

When stealing work, a ticket is the zero-based position of a fetch-add
in one share's atomic modification order. Its step is the share size
divided by eight and rounded up. Successful tickets cover the share
in disjoint half-open segments, clipping the last segment to the end.
`signal` combines this partition with the signal write proof. Two
different share and ticket pairs cannot write the same output byte.

The proof bounds the EPG loop by 2⁶⁰ groups and assumes a fixed team
of one to 2³¹ participants. Each share starts with a fresh zero counter.
There are at most eight useful tickets. We assume at most one failed
fetch per participant per share, since the persistent cursor advances
on a miss. Under the resulting limit of team size plus eight fetches
per share, `noWrap` and `counter` show the uint64 increment and returned
offset are exact. This relies on atomic fetch-add semantics. It does
not prove thread progress, visibility of other data, cursor lifetime or
that the host actually drains every available segment.

The [C++ probe](../../compiler/test/profile-shares.cpp) calls the real
static initializer with simulated participants on one OS thread.
It compares contiguous shares, round-robin requests and a single
participant draining all shares for 4,128 combinations of team size
and group count, including 2⁶⁰. The [source checks](../../compiler/test/test_profile_shares.py)
pin zero initialization, the eight-piece step, relaxed load and atomic
reservation.

A second part calls the runtime fork through a C++ thread backend.
It starts two, four or seven participants together and records group
visits with atomic counters. For each of six counts, including empty
shares and a 4,099-group loop, test both a matching team and one fewer
thread than requested. The latter must use contiguous ownership. Check
that every group is visited once and that the previous thread-local
cursor is restored on return. All 36 launches passed five runs each
with GCC and Clang at `-O3`. These checks exercise simultaneous
reservations and real microtask dispatch. They do not prove liveness
or verify OpenMP implementations.

```sh
python -m pytest -q compiler/test/test_profile_shares.py compiler/test/test_profile_store_certificate.py
(cd verification && lake build MriVerification.ProfileShares)
```

### CPU profile ownership across calls

[ProfileLayout](../../verification/MriVerification/ProfileLayout.lean)
extends the address argument beyond two derivative columns. In sorted
pitch order, `grow` bounds one new dimension and `separate` gives unique
coordinates for equal offsets. Applying the latter twice in `owner`
covers either ordering of the derivative and output axes, padded rows,
singleton axes and all eight bytes of a complex value. This requires a
unique voxel per lane, as in the group argument above. The host checks
the final span against backing storage.

`accumulation` bounds the projected read/modify/write through the last
byte of a vector given an allocation of the specified size. `physics`
bounds mobile pool slices and both dipolar blocks in the order loop.
The [layout test](../../compiler/test/test_profile_layout.py) verifies
the LLVM 18 entry signatures of all 15 phased, four-lane profile forms
and their 15 reverse counterparts. It checks the forward vector allocation
multiplier against twice the component count. It covers plain profiles,
flow with diffusion and the shimmed variant. The test uses the current
derivative declarations, without expanding the installed catalog.
The [runtime comparison](../../src/tests/test_epg_profile.py) includes
B1, B0, inversion efficiency and T2 prime, 33 voxels and projection into
one and nine rows. Compare a separately accumulated complex128 result
and untouched padding.

While a CPU profile simulation or public sequence adjoint is active,
the [host guard](../../src/mrlang/_epg_profile.py) reserves input and
output ranges under a lock. A different thread may share read-only
input data. Overlap with a writer, or sharing a mutable table cache,
raises before dispatch. The lock protects only the reservation registry.
Synchronous calls for partitions can nest on one thread. Exit releases
the reservation even if the kernel raises. Different padded views may
be conservatively rejected. Callers must provide valid storage and
exclude mutation through external aliases, other APIs, callbacks and
private caches until return. This is a cooperative contract.

The [product test](../../compiler/test/test_guarded_products.py)
compiles the translated native, vectorized and masked products with
Clang at `-O3` and runs the actual CPU runtime in a separate process.
Read-only operands and outputs touch either end of a page. BF16 and
FP16 with widths 32 to 35 ran with one and four workers against a
complex128 reference. This host exercised 22 shared objects, including
the six masked tails. Masked tails require AVX-512. These executions
complement the LLVM certificates. They cannot establish equivalence for
arbitrary binaries or unobserved inputs. Neither the layout lemmas nor
these tests verify the numerical physics, arbitrary stack capacity,
foreign synchronization or all instructions in every generated worker.

```sh
lean verification/MriVerification/ProfileLayout.lean
lean verification/MriVerification/ProfileSamples.lean
python -m pytest -q compiler/test/test_{profile_layout,guarded_products,solver_fields}.py
python -m pytest -q src/tests/test_epg_profile.py
python -I tools/check_solver_wheel.py --access
```

The installed Linux CPU wheel passed 69 access checks with JIT disabled.
The installed subset covers entry checks and the native packer. The
full source run passed 172 profile checks. For the optimized solver
traces and host staging see [solver memory correspondence](solver-access.md).
