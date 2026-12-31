# Local and indexed operator denotation and boundary contracts

Groundwork for #287, #288, #289 and #173 under #297. This is a semantic test
reference, not the design of a new runtime, public API or requirement to
materialize sparse matrices. Audit snapshot: `c0448d44ea57f4e493e6bdd811c87a8af1bfcb83`. Implementation
of new operators follows the stable #151 compiler; this note and independent
tests do not interfere with that work.

## Existing periodic case

- `src/mrlang/_linop.py::Gradient` defines periodic forward differences,
  one output channel per sorted axis; scales are real multipliers. Its
  `_Divergence` is the negative periodic divergence (Euclidean adjoint).
- `compiler/include/mrlang/Dialect/MRI/MRIOps.td::MRI_GradOp` explicitly
  specifies wraparound. It is not a general boundary-stencil operation.
- `runtime/common/differences.h::Near` implements periodic neighbours
  using size and stride. `Laplacian` computes the positive semidefinite
  normal, with `Grid.times` of `runtime/common/ops.h` equal to the sum
  of squared scales for the participating transforms. A zero scale or
  size-one periodic axis contributes zero. Size two may map both neighbours
  to one voxel; both contributions are required.
- Existing indexed sampling (`src/mrlang/_sampled.py`, `runtime/sampled.h`)
  uses a reached-place grouping and scatter accumulation, rather than
  interpreting repeated sample indices as unique. Preserve its normalization,
  basis and weights when generalizing. Reuse these existing structural
  facts/learning contracts; do not make a per-stencil kernel catalogue.

## One denotation, multiple possible representations

For fixed coefficients, index the domain and codomain separately. An
operator may be *denoted* by a finite multiset of contributions `(i,j,w)`:
each contributes `w*x[j]` to output `i`. The output is the sum, including
duplicate contributions. The Euclidean complex adjoint contributes
`conj(w)*y[i]` to input `j`. A stencil corresponds to a generative source
for these contributions; a sparse COO or CSR table enumerates them;
a dense matrix adds all contributions at the same pair; a factored or
matrix-free representation need not create the table. These are denotations,
not a new lower-level storage interface. Explicit finite precision/reduction
constraints still govern actual evaluation and representation switching.

Boundary mapping is part of the mathematical operator, not a planner default.
For each source term write the logical offset and the exterior extension:
periodic modulo, explicit zero exterior, clamp to nearest edge, or another
specified map. They are different discrete problems. A clamp rule is *not*
a general assertion of a Neumann PDE boundary condition. Nonzero fixed
exterior or prescribed boundary values can introduce an affine term, whose
linear derivative/adjoint is distinct from the constant. Respect spatial
spacing, coordinate and inner-product convention. For weighted quadrature
inner products the Euclidean transpose alone is not the appropriate adjoint.
Input mask (which source values may be read) and output mask (which equations
are present) are independent; masked interfaces or conservative flux
discretizations must specify the actual coefficients.

Duplicate offsets, reflected or clamped neighbours, periodic degeneracies
and repeated indices must not be deduplicated as if they were identical
arithmetic contributions. Cancellation after summing exact weights is
different from treating a small measured value as structural zero. If
coefficients are trainable or patterns change, cached structure/weights
require separate dependence and invalidation rules; an index is discrete.
For a row partition, forward evaluation can own disjoint output rows; its
adjoint can send contributions to shared input columns, which must be
accumulated, not overwritten. A tile is not an independent solve unless
cross-tile dependencies really vanish. The union of the exact source
dependencies is a conservative halo; radius addition is only appropriate
for the specified local coordinate/boundary convention.

For nonnegative real weights `W`, the identity
`<x,A.H W A x> = sum_i W_i |(A x)_i|^2 >= 0` is exact. This certifies
PSD, not invertibility, coercivity or PD: a masked or zero weight, cancellation,
or a periodic-gradient constant nullspace can make the normal singular.

## Executable reference

`compiler/test/test_local_operator_contract.py` contains a bounded written-out
gather and an independent dense adjoint built by evaluating the gather on
each coordinate basis vector. Compare it to explicit contribution-table
application and conjugate scatter, including spatially varying complex
coefficients, repeated offsets, distinct masks, unequal domain/codomain
cardinalities, odd/tiny grids, explicit zeros and mixed boundary extensions.
Test weighted energy and partitioned adjoint accumulation. The examples use
small integer complex components so these operations are exact in binary64.
No performance or native support for new boundary modes is implied.

Separately compile the **actual current** `Near` and `Laplacian` helpers
as C++17 under UBSan. Compare complex contiguous-grid gradient and normal
with the written-out gather/dense-adjoint oracle for random 1–4-D arrays,
axis subsets, sizes one/two and beyond, and signed/zero scales. This covers
the current periodic scalar helper, not real-pair handling, the full
solver/MLIR path, actual card arithmetic or concurrency. A seed is pinned
for reproducible tests; `MRLANG_LOCAL_SEED` permits fresh runs.

```sh
MRLANG_LOCAL_SEED=827916183 python compiler/test/test_local_operator_contract.py -v
```

As #287/#288 implementations land, adapt the same independent oracle to
exercise actual lowering and every supported boundary/adjoint contract.
Do not infer that a checked reference equals a compiled implementation
without a correspondence test. Keep user-specified discretization, precision,
algorithm and numerical contract binding; changing storage/scheduling is
allowed only within that contract.

## Masked face fluxes and two-step reach (#287)

The executable reference now tests a specific conservative discretization
on complex 2D and 3D fields. Axis `a` has constant spacing `h[a]`. A
positive face from `p` to `q = p + e[a]` contributes
`g = (x[q] - x[p]) / h[a]` to `D x`. Wrap only on designated periodic
axes. Close all other exterior faces and every face touching an inactive
voxel by disabling the **whole** face. Masked outputs are zero. On a
periodic axis of length two, retain both oriented faces and both
coefficients.

For real face weights `w`, use `F = D.H (w g)`. Each face sends equal
and opposite contributions to its endpoints. This preserves zero total
flux and yields a positive semidefinite operator for nonnegative weights.
With unit spacing, closed ends, input `[0, 1, 2]` and face weights
`[1, 3]`, the result is `[-1, -2, 3]`. Pointwise multiplication of the
unweighted normal would keep the middle value zero. Closing both faces
at a masked middle voxel also differs from setting its input to zero.

A nonlinear example adds `|g|² g` to the face flux. For perturbations
`dx` and `dw`, let `u = D dx`. The joint linearization sends

```
(w + |g|²) u + (dw + 2 Re(conj(g) u)) g
```

through `D.H`. The state derivative is self-adjoint under the real part
of the complex inner product. The real coefficient cotangent against
`y` is `Re(conj(g) D y)`, even at trainable zero weights. Tests compare
the incidence calculation with an independent two-sided voxel gather,
differentiate the gather along joint perturbations by a five-point
formula exact for cubics, and check the real adjoint pairing. Bounded
dyadic inputs permit exact comparisons. The mask and spacing are fixed.

For two applications, trace owned output columns back to incident
faces and their endpoints twice. A masked 5 × 3 witness gathers just
these source values, recomputes the necessary intermediate halo and
compares owned outputs with the full grid. One halo step misses a
wrapped dependency. A separate face partition adds remote transpose
contributions. These tests establish small reference examples only.
They do not measure communication, implement general lowering or
establish continuum accuracy.

## Compiler analysis for finite offsets

`compiler/include/mrlang/Dialect/MRI/LocalStencil.h` implements structural
read regions for a fixed grid with input and output channels. Each term
identifies two channels, a signed offset per axis and a coefficient slot.
Multiple terms may share a slot. The coefficient is evaluated at the
original output location, including when conjugated in the adjoint.

`reads` maps a requested tile to one source region per contributing term.
Each region is a Cartesian product of interval unions, so a wrap along
several axes needs no enumeration of points or combinations of boxes.
Zero exterior discards missing reads. Clamp in the adjoint takes the full
preimage of a requested endpoint. For example, on five points with offset
+2, input 4 receives contributions from outputs 2, 3 and 4. Merely clamping
the negated offset would lose two of them.

For singleton requests the term index and source coordinates preserve
each contribution. Larger requests give per-term unions for halo planning.
Feed each region separately into the preceding operation to compose reach.
Actual masks, zero weights and cancellation may reduce this footprint.
Invalid descriptions return `nullopt` separately from valid empty reads.

The existing `mri.grad` lowering in `LowerToLinalg.cpp` uses the same
`displacement` calculation as the region analysis for each static
positive axis. Duplicate channels share wrap arithmetic and keep their
separate contributions in the original order. If every selected axis
is statically singleton, the current scalar supplies both operands of
the difference. Keeping the subtraction preserves the behavior of
non-finite inputs. Dynamic extents still wrap inside the loop.

With a built `mrlang-opt`, run
`pytest compiler/test/test_lowering.py::test_periodic_gradient_channels`
to check the generated Linalg and compare compiled CPU forward, adjoint
and normal products to the independent denotation.

Run `python compiler/test/test_local_stencil.py` with g++ and UBSan.
The test expands small tiles and compares the resulting reads with the
boundary oracle. It checks the singleton graph with spatially varying
complex coefficients and masked inputs against direct evaluation and
the adjoint of the dense matrix obtained by probing each basis vector.
The C++ checks also cover composition across a periodic seam and signed
64-bit limits. Set `MRLANG_LOCAL_SEED` to vary coefficients and offsets.


## Weighted finite offsets in the MRI dialect

The scalar form of `mri.stencil` maps one real or complex field on a
fixed grid to another of the same type. This example sums two
weighted neighbours, one row above and one column to the right. The first
axis has zero exterior and the second wraps.

```mlir
%s = mri.stencil %w {offsets = array<i64: -1, 0, 0, 1>,
                     periodic = array<i1: false, true>}
    : tensor<2x3x5xcomplex<f32>>
    as !mri.linop<tensor<3x5xcomplex<f32>> -> tensor<3x5xcomplex<f32>>>
```

At output point `p`, term `t` reads `x[p + offset[t]]` and multiplies it
by `w[t,p]`. A rank-one weight tensor supplies `w[t]` everywhere. On
periodic and zero-exterior axes the adjoint gathers from
`q = p - offset[t]` with the conjugate of `w[t,q]`. A term that crosses
a zero boundary contributes nothing, even when a speculative in-bounds
load would encounter a NaN. Ordered terms may repeat.

The optional `clamp = array<i1: true, false>` in this example would
extend the first and last row by their nearest endpoint. A clamped axis
must have its periodic flag off. In the field adjoint a clamped endpoint
can receive multiple contributions. For each shifted clamp axis the
compiler finds the half-open interval of source coordinates mapping to
the requested coordinate. Nested SCF loops sum over their Cartesian
product, including the empty case, using the coefficient at each original
point. This keeps the outer gather parallel and avoids scatter writes.
A large offset can concentrate a whole axis of work at one endpoint.

The verifier requires positive static extents, complete signed 64-bit offset
vectors, one explicit boundary flag per axis, and f32 or f64 components.
Weights match either the field or its real component. Both directions use
the same bounded displacement calculation as tile analysis. Each application
generates one parallel Linalg gather with the term list expanded in its body.
Code size therefore grows with the number of terms and axes. The
[routed form](#channel-routes-and-shared-coefficients) adds channel
mixing. Dynamic shapes remain unsupported.

Run `pytest compiler/test/test_stencil_lowering.py` with the compiler built.
The CPU test compares generated forward, adjoint and normal products to
direct summation and scatter under AddressSanitizer. Cases include repeated
offsets, extreme shifts, mixed boundaries, spatial coefficients and empty
support. The test also checks verifier diagnostics for malformed operators.

## Derivatives by the stencil coefficients

For a fixed field `%x`, the coefficient derivative is another linear
operator. The `by_weights` flag switches which operand is fixed. Here
the domain consists of two real weights shared over a complex grid.

```mlir
%j = mri.stencil %x {by_weights, offsets = array<i64: -1, 0, 0, 1>,
                     periodic = array<i1: false, true>}
    : tensor<3x5xcomplex<f32>>
    as !mri.linop<tensor<2xf32> -> tensor<3x5xcomplex<f32>>>
```

Applying `%j` to weight perturbations uses the forward gather. Applying
its `mri.adjoint` to an output cotangent `y` gives each coefficient's
contribution `conj(x[p + offset[t]]) * y[p]`. Real weights retain only
the real part under the real inner product. Zero-exterior terms outside
the grid contribute zero. Clamped axes use the forward clamped coordinate
of the fixed field. A spatial coefficient receives its own value
at each point. A shared coefficient sums across all grid axes. Duplicate
offsets still represent distinct parameters in the scalar form.

The coefficient adjoint uses a Linalg loop over terms and grid points.
Only shared weights require reduction. The implementation uses the same
boundary mapping as the forward operator and does not construct a Jacobian.
The independent CPU test probes every weight basis vector through the
forward reference and pairs its result with the cotangent. It covers
real and complex coefficient domains, including real weights on a complex
field, both weight layouts, and compositions of the derivative with
its adjoint. The flag is explicit in the dialect.

## Internal Python frontend

In a development checkout with the CPU runtime, LLVM 18 and
`mrlang-opt` built, enable `MRLANG_JIT=1`. The internal module accepts
PyTorch CPU tensors and uses the existing runtime compiler and cache.
For example, the following sum uses zero exterior vertically and wraps
horizontally.

```python
import torch
from mrlang._stencil import stencil

x = torch.randn(3, 5, dtype=torch.complex64, requires_grad=True)
w = torch.tensor([1.0, -0.5], requires_grad=True)
offsets = [(-1, 0), (0, 1)]
periodic = [False, True]
y = stencil(x, w, offsets, periodic)
dx, dw = torch.autograd.grad(y.abs().square().sum(), (x, w))
back = stencil(y, w, offsets, periodic, adjoint=True)
```

Pass `clamp=[True, False]` to both calls to repeat the nearest row
instead of using zero exterior on the first axis. Omitting `clamp` keeps
the original boundary behavior on all axes.

Weights have shape `(terms,)` or `(terms, *x.shape)`. Grid and weight
shapes, types, offsets and boundary flags specialize the compiled form.
Changing tensor values reuses that form. The three maps come from the
real pairing `Re <y, A(w)x>`. Taking a derivative by the field applies the
adjoint, and taking one by the weights emits the adjoint of `by_weights`.
Forward-mode tangents sum the two bilinear terms. The module stays
outside the public namespace and the solver planner.

Run `pytest src/tests/test_stencil.py` with the compiler available. The
tests enable JIT in an isolated cache, compare the emitted CPU loops to
differentiable pointwise sums, and check first and second derivatives.

## Channel routes and shared coefficients

The optional `routes` attribute on `mri.stencil` encodes one triple of
zero-based indices per displacement in the order used by
[`LocalStencil.h`](../../compiler/include/mrlang/Dialect/MRI/LocalStencil.h).
Each triple names an output channel, an input channel and a coefficient
slot. The verifier checks the channel and slot ranges. The leading
channel axis has no displacement or exterior rule. The input and output
may have different channel counts. Unit strides preserve the spatial grid.

For example, the following divergence-like sum takes two forward
differences with the same pair of coefficients. The row extension
clamps to its endpoint and the column extension wraps.

```python
import torch
from mrlang._stencil import stencil

x = torch.randn(2, 3, 5, dtype=torch.complex64)
w = torch.tensor([-1., 1.], requires_grad=True)
rule = dict(
    offsets=[(0, 0), (1, 0), (0, 0), (0, 1)],
    periodic=[False, True], clamp=[True, False],
    channels=(2, 1),
    routes=[(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1)],
)
y = stencil(x, w, **rule)
back = stencil(y, w, adjoint=True, **rule)
(dw,) = torch.autograd.grad(y.abs().square().sum(), w)
```

A single generated gather owns each destination element. For the field
adjoint it matches the input channel, visits all boundary preimages and
reads the conjugated coefficient at each original output point. For the
coefficient adjoint it matches the slot and sums all uses. A sitewise
slot has one result per point. A spatially shared slot also reduces over
the grid. Duplicate contributions remain distinct and unused destinations
are zero. No channel scatter or intermediate stack of shifted fields is
needed. The implementation expands terms in the loop body and tests their
channel or slot, so large filter banks still need performance evaluation.

Run `python -m pytest -q src/tests/test_stencil_routes.py` with the CPU
compiler. Independent scalar sums and their PyTorch pullbacks cover
2D and 3D mixed boundaries, unequal channel counts, repeated slots,
joint JVPs and real or complex weights. A prebuilt bundle replays both
adjoints with JIT disabled. `compiler/test/test_stencil_lowering.py`
also checks forward, adjoint and normal products in both domains against
an independent NumPy scatter and basis probes under AddressSanitizer.

## Products of two local samples

With a fixed second input `z`, the same `mri.stencil` operation can
multiply two shifted samples per term. The optional `factor` operand
and `factor_offsets` array must occur together. By default both fields
share the forward input shape, type, channel and boundary rules. Their
offsets can differ. For a route `(o, i, s)` with offsets `d` and `e`, the
term contributes

```text
w[s,p] * z[i, boundary(p+e)] * x[i, boundary(p+d)]
```

to output `(o,p)`. Either sample falling outside a zero-exterior axis
suppresses the entire term. With spatially shared coefficients, replace
`w[s,p]` by `w[s]`. Each product is evaluated inside the existing
CPU gather. No array of shifted samples or per-term products is required.
The compiler's linear operator type remains valid because the second
field is fixed for that application. Passing the same differentiable
tensor for both fields gives a quadratic rule.

For instance, on a one-dimensional grid the following expression is
the squared forward difference, with zero difference at the clamped
endpoint. Its coefficients can be trained.

```python
import torch
from mrlang._stencil import stencil

x = torch.linspace(-1., 1., 5, dtype=torch.float64, requires_grad=True)
w = x.new_tensor([1., -2., 1.], requires_grad=True)
y = stencil(
    x, w, [(1,), (1,), (0,)], [False], clamp=[True],
    factor=x, factor_offsets=[(1,), (0,), (0,)],
)
dx, dw = torch.autograd.grad(y.sum(), (x, w))
```

The field adjoint gathers every forward preimage. Its coefficient
uses the conjugate of `w[s,p] * z[i, boundary(p+e)]` at each original
output position, including distinct preimages of a clamped endpoint.
The adjoint for `z` exchanges the fields and offsets. The weight
adjoint pairs the conjugate of the two-sample product with the output
cotangent, sums over all uses of each slot and projects to real for
real weights. The JVP sums three partial products. For a tied field
autograd adds both field contributions. The explicit `adjoint=True`
flag transposes only the first field with the second fixed.

The internal frontend copies overlapping input buffers to respect
restricted reads. This can require a field-sized copy when the two
inputs coincide. Bundles include all three adjoints, sharing identical
forms for equal displacements. Any future tiling rule must cover
both sets of offsets.

Run `python -m pytest -q src/tests/test_stencil_products.py` with the
CPU compiler. The checks include tied inputs, independent 2D and 3D
scalar sums and gradients, joint tangents, mixed second derivatives,
zero exterior with a nonfinite dummy read and JIT-disabled replay.
`compiler/test/test_stencil_lowering.py` checks the same operation as
a linear map in the first field and in the weights against NumPy sums,
scatters and coefficient basis probes with AddressSanitizer.

## Local polynomial expressions

A single CPU `mri.stencil` gather can evaluate a sum of products of
three or more samples, including repeated uses of one field. The
internal frontend accepts a sequence of `(tensor, offsets)` pairs in
`factors`. The original `factor` and `factor_offsets` arguments, if
present, precede this sequence. A term with route `(o, i, s)` and
anchor `a` contributes the following value to output `(o, p)`.

```text
w[s,p] * x[i, boundary(a + d[t])]
       * product_j z[j][i, boundary(a + e[j,t])]
```

By default all fields use the same grid, input channel, element type
and boundary extension. An absent sample on any zero-exterior axis
suppresses the entire term. The IR stores factor offsets in factor,
term, axis order.
The verifier checks every operand and the total displacement count.

For example, the following trainable cubic starts as the cube of a
forward difference. Clamping makes its last difference zero.

```python
import torch
from mrlang._stencil import stencil

x = torch.linspace(-1., 2., 5, dtype=torch.float64, requires_grad=True)
w = x.new_tensor([1., -3., 3., -1.], requires_grad=True)
y = stencil(
    x, w, [(1,), (1,), (1,), (0,)], [False], clamp=[True],
    factors=[(x, [(1,), (1,), (0,), (0,)]),
             (x, [(1,), (0,), (0,), (0,)])],
)
torch.testing.assert_close(y, torch.diff(x, append=x[-1:]).pow(3))
dx, dw = torch.autograd.grad(y.sum(), (x, w))
```

The partial derivative in any factor exchanges that operand and its
offset block with the primary field. Its adjoint gathers each preimage
with the remaining factors conjugated, just as for two samples. Tied
inputs sum their partial derivatives. A JVP evaluates the contributions
from each changing slot separately. The compiler multiplies samples
inside the gather. The frontend still copies overlapping buffers for
restricted reads and builds an adjoint form for each distinct slot.
The native argument limit applies to all field descriptors together.

Run `python -m pytest -q src/tests/test_stencil_polynomials.py` for direct
2D and 3D comparisons, four-field gradients and tangents, and JIT-off
cubic bundle replay with first and second derivatives.
`compiler/test/test_stencil_lowering.py` checks decimated routed cubic
maps against independent NumPy sums, scatters and coefficient probes.

## Mixed degrees and independent factor channels

A CPU stencil can mix linear, quadratic and higher terms in the same
gather. Supply `factor_channels` as one row per factor in operand order,
starting with `factor` if present. Each entry selects the channel to
read for one term. Use `None` to omit the factor from that term. On a
scalar grid the only channel is zero. On a routed grid each factor
can have its own number of channels. Spatial grid, element type and
boundary rules still match the primary field.

For example, the following filter combines one unmodified channel
with a second channel modulated by a shifted guide. The guide has a
third channel that the primary input lacks.

```python
import torch
from mrlang._stencil import stencil

x = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
z = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
w = x.new_tensor([1., -0.5], requires_grad=True)
y = stencil(
    x, w, [(0,), (0,)], [True], channels=(2, 1),
    routes=[(0, 0, 0), (0, 1, 1)],
    factor=z, factor_offsets=[(0,), (1,)],
    factor_channels=[(None, 2)],
)
torch.testing.assert_close(y[0], w[0]*x[0] + w[1]*x[1]*z[2].roll(-1))
dx, dw, dz = torch.autograd.grad(y.sum(), (x, w, z))
```

The IR stores `factor_channels` in factor, term order. The sentinel
`-1` denotes an omitted factor. Each term still has an offset vector
per factor, but omitted offsets cause no load or boundary check. A
sample outside a zero-exterior axis suppresses the term only if the
factor participates. Each surviving term always reads its primary
field. Constants and general expression graphs remain outside this
representation.

A partial derivative in a factor retains only the terms that use it.
The compiler uses a static `active_terms` mask so that coefficient slot
numbers and shared uses survive this restriction. A factor transpose
exchanges the primary and factor shapes, routes and offsets. Mixed
partials intersect their masks, including when a later derivative
targets a coefficient. [Bounded derivative bundles](#bounded-derivative-bundles)
cover these intersections with JIT disabled.

Run `python -m pytest -q src/tests/test_stencil_mixed.py` for direct
2D and 3D sums, mixed boundaries, decimation, coefficient and field
derivatives, JVPs, pullbacks and JIT-off replay of tied channels and
higher derivatives of a robust response. The CPU kernels are checked
against independent NumPy sums, scatters and basis probes in
`compiler/test/test_stencil_lowering.py`.

## Bounded derivative bundles

Each factor has a mask of the terms that use it. A mixed derivative
keeps the intersection of its factors' masks. Compiling a separate
kernel for every such intersection can require exponentially many
forms, even for one fixed grid.

The CPU bundle builder keeps the original gather and every nonempty
first partial directly available. Empty partials return zero. For
higher derivatives it compares two plans by counting the applicable
forward and transpose forms before deduplication.

1. Compile the distinct nonempty intersections. Stop enumerating as
   soon as this costs more forms than the second plan.
2. Keep the direct masks. Partition the terms into contiguous runs
   whose participating factors are identical. Compile only runs needed
   to cover intersections missing from the direct masks.

Every intersection is a union of whole runs. To find the necessary
runs, consider the first step of an intersection that leaves the set
of direct masks. That step intersects two direct masks. Every later
step can only remove terms. The planner therefore only needs runs
inside those pairwise intersections. A transpose for a factor is
included only when the factor participates in every retained term.

With `F` additional factors and `T` terms, the second plan uses at
most `1 + F + T` masks, each with at most `3 + F` forms. That bounds
the number of polynomial forms per base stencil for either plan.
Smooth responses add at most three forms. Identical forms are shared
across the recorded examples, including explicit derivative calls.

To cap the full library, pass a positive integer as `max_forms` in
`with mr.build_stencils(directory, max_forms=128):`. After the example
runs, exceeding the limit raises `ValueError` before the builder
creates the bundle directory. The cap counts distinct generated forms.
It does not bound library bytes, compiler memory or JIT work performed
while recording examples.

If a mixed derivative uses several compiled runs, replay resolves
all of them from the loaded bundle. It accumulates the results in
term order with one extra output-sized buffer. This can add launches,
array additions and floating-point rounding differences. The original
sum and each individual first partial still use their direct forms.

### CPU form counts

The synthetic example in `src/tests/test_stencil_bundle_masks.py` has
`F + 1` terms. Term `i` omits just factor `i`, and the last uses every
factor. Distinct shifts separate the factor transposes. The previous
exhaustive count for this family is `(3 + F/2) * 2**F`.

| Factors | Exhaustive forms | Bounded forms |
| ---: | ---: | ---: |
| 2 | 16 | 16 |
| 4 | 80 | 50 |
| 8 | 1,792 | 126 |
| 12 | 36,864 | 234 |

On a seven-point f64 grid, the four-factor shared libraries measured
128,944 and 75,696 bytes respectively on Linux x86-64-v4 with LLVM 18.
The mixed partial in the first two factors used one native call
with the exhaustive library and three with the bounded library.
On this small example, warm replay of that partial took 639 and 813
microseconds of calling-thread CPU time respectively. These are
medians over ten alternating batches of 100 calls per library on
one thread, including Python dispatch and accumulation. Forward
replay used one native call in both cases. Sizes and times depend
on the compiler, target and workload.

Run `python -m pytest -q src/tests/test_stencil_bundle_masks.py` to
check the counts, coverage of random mask intersections, the hard
limit and replay against explicit products through two nested JVPs
and four successive reverse derivatives with JIT disabled.

## Smooth robust stencil responses

The CPU frontend accepts a smooth response on the complete real or
complex stencil sum `u` at each output channel and site. For example, a
pseudo-Huber penalty of a forward difference behaves quadratically
near zero and grows linearly for large jumps. A clamped endpoint
has zero difference.

```python
import torch
from mrlang._stencil import stencil

x = torch.tensor([0., 0.1, 0.2, 4.], dtype=torch.float64, requires_grad=True)
w = x.new_tensor([-1., 1.], requires_grad=True)
rule = dict(offsets=[(0,), (1,)], periodic=[False], clamp=[True])
penalty = stencil(x, w, **rule, response="pseudo_huber")
dx, dw = torch.autograd.grad(penalty.sum(), (x, w))
influence = stencil(x, w, **rule, response="influence")
torch.testing.assert_close(dx, stencil(influence, w, **rule, adjoint=True))
```

With `h = hypot(1, abs(u))`, the real penalty is `h - 1`, its bounded
influence is `u / h` and its radial curvature is `1 / h³`. The influence
preserves the input phase. To set a positive threshold
`delta`, divide the weights by `delta` and multiply the penalty by
`delta**2`. These operations can carry derivatives of the threshold.

All boundary, routing, stride and factor rules apply before the response.
For a sum `S` and penalty gradient `g = S / h`, the penalty JVP is
`Re(conj(g) * J_S v)`. The pullback sends `g * y` into the existing
field, factor and coefficient adjoints, retaining all preimages of
clamped endpoints. For complex data the influence Jacobian is symmetric
in the real pairing. Its eigenvalues are `1 / h³` along the radius and
`1 / h` in the perpendicular direction. At zero it is the identity.
The nonlinear composition has no global linear adjoint. Use a pullback
at the chosen inputs. The explicit `adjoint=True` option requires
an ordinary stencil without a response.

The frontend emits the existing linear `mri.stencil` application and
a pointwise Linalg consumer. For finite sums it scales the hypotenuse
by the largest of one and the absolute component values before squaring.
It sums `a * (a / (h + 1))` over the real components `a` of the sum
to avoid cancellation. This leaves the precision of the original
stencil accumulation unchanged. CPU bundles include compiled forms
for the requested response, influence, ordinary sum and adjoints.
Real bundles also include the scalar curvature. Slope evaluation
recomputes the sum to avoid saving another full grid in the forward
pass. Differentiation can still allocate output-sized temporaries for
slopes and products.
The complex influence Jacobian and third derivative of the real
penalty use PyTorch operations on the compiled sum.

Run `python -m pytest -q src/tests/test_stencil_smooth.py`. Independent
2D and 3D sums check routed products, mixed boundaries, decimation,
tangents, pullbacks and mixed second derivatives. Additional tests
cover tiny and large finite sums, complex radial derivatives and
JIT-off bundle replay with both real and complex inputs. On the tested
real 2D difference the generated LLVM for each response and curvature
has one parallel region and no runtime scratch allocation. Fusion for
every possible layout and arbitrary response graphs remain open.

## Decimated CPU stencils

The optional `strides` attribute on `mri.stencil` gives one positive
integer per spatial axis. With stride `s` and input length `n`, the
output has length `ceil(n/s)`. Output coordinate `p` uses the anchor
`s*p` on the input grid. All offsets of a product are relative to
that anchor, with the usual boundary rule on the input grid. Spatially
varying weights use the output grid. The CPU loop visits only retained
anchors and needs no full-resolution intermediate.

The internal frontend infers the fine shape from a forward input. A
decimated transpose needs `input_spatial` because both seven and eight
samples yield four pairs at stride two. Omit the channel axis from
this argument. For example, these two Haar bands use a zero exterior
for the last unmatched sample.

```python
import torch
from mrlang._stencil import stencil

x = torch.arange(7, dtype=torch.float64).view(1, 7)
w = x.new_tensor([1., -1.]) / 2**0.5
rule = dict(
    channels=(1, 2),
    offsets=[(0,), (1,), (0,), (1,)],
    periodic=[False],
    routes=[(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 1)],
    strides=(2,),
    input_spatial=(7,),
)
bands = stencil(x, w, **rule)
recovered = stencil(bands, w, adjoint=True, **rule)
torch.testing.assert_close(recovered, x)
```

The transpose gathers on the fine grid. It inverts the boundary map
before checking stride alignment, which matters for odd periodic
lengths. A clamped preimage interval `[lo, hi)` contributes all coarse
indices in `[ceil(lo/s), ceil(hi/s))`. The reach query in
`LocalStencil.h` projects inverse intervals similarly. Forward queries
preserve gaps between anchors by enumerating retained coordinates
separately on each strided axis. The metadata cost can grow with the
width of a requested tile along that axis.

Run `python -m pytest -q src/tests/test_stencil_strides.py` for direct
2D and 3D comparisons, derivatives, adjoints and one-level Haar bundle
replay with JIT disabled. `compiler/test/local_stencil.cpp` checks
tile reach against enumeration. Automatic multilevel wavelet lowering
and scheduling across levels remain open.

## Differentiable finite differences

The internal CPU helper `mrlang._differences.difference` uses one
`mri.stencil` application per derivative. Supply the scheme, one positive
finite spacing per grid axis and a boundary per axis (`periodic`, `zero`
or `clamp`). Spacing may differ between axes and is constant along each
axis. Negative axes follow Python indexing.

| Axes | Scheme | Samples and weights before spacing |
| --- | --- | --- |
| `a` | `forward`, `backward` | Subtract adjacent samples at offsets (0, 1) or (−1, 0), higher minus lower. |
| `a` | `central` | Subtract offset −1 from +1 and divide by two. |
| `(a, a)` | `forward`, `backward`, `central` | Use (1, −2, 1) at consecutive offsets starting at 0, −2 or −1 respectively. |
| `(a, b)` with distinct axes | Any of the three | Take the four products of the first derivative weights along a and b. |

Divide by the spacing for every listed axis, including repeated axes.
All offsets use the original field's exterior extension. This matters for
one-sided second derivatives near a boundary, where extending an intermediate
first derivative can produce a different result.

```python
import torch
from mrlang._differences import difference

x = torch.randn(4, 6, dtype=torch.complex64, requires_grad=True)
h = torch.tensor([0.75, 2.0], requires_grad=True)
c = torch.ones(x.shape, requires_grad=True)
grid = dict(spacing=h, boundary=("clamp", "periodic"))
mixed = difference(x, (0, 1), scheme="central", coefficient=c, **grid)
dx, dh, dc = torch.autograd.grad(mixed.abs().square().sum(), (x, h, c))

g = difference(x, 0, scheme="forward", **grid)
flux = difference(g, 0, scheme="forward", **grid, coefficient=c, adjoint=True)
```

A scalar tensor or field-shaped coefficient multiplies the derivative
at the output point. Its adjoint multiplies by the conjugate before
applying the stencil adjoint. The example computes `D.H (c D x)` with a
real face coefficient and zero flux at the last row. The coefficient
multiplication is a separate PyTorch operation to avoid duplicating a
whole field for each stencil term. Changing spacing changes the weight
values of the same compiled form.

Run `pytest src/tests/test_differences.py` with the CPU compiler and
runtime available. Checks include physical polynomial derivatives, joint
field, spacing and coefficient gradients, and comparison of periodic
forward differences with `Gradient` and isotropic `TotalVariation`.

## Prebuilt CPU stencil bundles

A developer with LLVM 18, `mrlang-opt` and `MRLANG_JIT=1` can package
the scalar stencils used by a fixed application. Run representative
calls in a build process. Give the context a **new directory**.

```python
import mrlang as mr
import torch

with mr.build_stencils("bar"):
    mr.elastic_equilibrium(
        torch.tensor([[0.01, 0.02, -0.01, 0.03]], dtype=torch.double),
        material="neo_hookean", axes=(0,), boundary=("clamp",),
        scheme="forward", spacing=(1.,), shift=torch.tensor(3., dtype=torch.double),
        lam=torch.tensor(0.5, dtype=torch.double), mu=torch.tensor(0.7, dtype=torch.double),
        iters=6, cg_iters=30, tol=1e-10,
    )
```

This executes the example and then builds one shared library for the
selected CPU instruction level. Each distinct stencil contributes the
forward, field adjoint and weight adjoint forms, plus the adjoint
for each participating factor. Mixed degrees and smooth responses can
add derivative forms as described above. The builder reuses the ordinary
MLIR lowering, symbol naming and CPU calling convention. Example field
and weight values are absent from the library.

Deploy the trusted directory with the matching MRLang build, CPU runtime,
platform and instruction level. In a separate process with
`MRLANG_JIT=0`, no compiler or build cache is needed for those forms.

```python
import mrlang as mr
import torch

load = torch.tensor([[0.01, 0.02, -0.01, 0.03]], dtype=torch.double,
                    requires_grad=True)
with mr.use_stencils("bar"):
    u = mr.elastic_equilibrium(
        load, material="neo_hookean", axes=(0,), boundary=("clamp",),
        scheme="forward", spacing=(1.25,), shift=load.new_tensor(3.),
        lam=load.new_tensor(0.5), mu=load.new_tensor(0.7),
        iters=6, cg_iters=30, tol=1e-10,
    )
    (sensitivity,) = torch.autograd.grad(u.sum(), load)
```

Use the same Python execution context for all calls, including backward.
Do not nest bundle contexts or replace loaded libraries at the same path.
Only the dispatch of stencils changes. Other operators still need their own
runtime support. Include every branch that uses different grid or weight
shapes, types, offsets or boundary flags. The active bundle rejects missing
forms even with JIT enabled. Spacing can change the weights while leaving
the form unchanged. These helpers were tested on Linux x86-64.
Windows import libraries are unsupported.

Run `python -m pytest -q src/tests/test_stencil_bundle.py` on the build
host. A fresh process with JIT off, an empty executable search path and
an absent compiler checks a complex spatially weighted stencil, its JVP,
both pullbacks, a manufactured neo-Hookean bar and the derivative of
total displacement. The consumer compiled zero forms. The two example
stencils produced six exported kernels in one 18,360-byte x86-64-v4
library in the development run. Size depends on the toolchain.

## Stencils on a card

A stencil whose arrays lie on a card runs there. The same `mri.stencil`
goes through the same lowering to a sum over places and terms, and then
through the passes of all other kernels of a card. No kernel is written
by hand, and one form of any rank, reach, boundary, stride, channel
route, factor or response is the same text on every device. The answer
and the transpose by the field give each place a thread, which adds its
terms in registers.

Two rules exist for a card only.

- **Shared coefficients.** The transpose by coefficients that all places
  share is a sum over the grid, and one thread for each coefficient would
  read the whole volume. `mri-split-reductions` adds up an axis at a time,
  the outermost first, so a thread stands for each place of the axes that
  are left. A processor keeps its nested loops with the sum in a register,
  since the arrays between the sums cost it time.
- **Functions.** A card has instructions for roots, but its exponentials,
  logarithms and sines come from a library that generated kernels do not
  carry. `mri-card-functions` writes them out in single precision. In
  double precision a response that uses them raises
  `NotImplementedError` before anything is compiled.

`mr.build_stencils(directory, kinds=("cpu", "cuda"))` makes bundles for
both from calls on a processor. The host that builds needs LLVM 18 with
its NVPTX target and no card. `mr.use_stencils` takes the library of the
device on which the arrays lie. The planners of repeated steps and of
chains accept arrays on a card as well. There they choose tiles for
memory only, since `cache_bytes` is a processor's cache.

Run `python -m pytest compiler/test/test_stencil_card.py`. Random stencils
in one to three dimensions go through the passes of a card and run on
the processor under AddressSanitizer, the threads of a block in turns.
A sum written out in double precision over all places and terms is the
reference, for the forward map and every transpose.

**What this does not show.** No card has run these kernels yet. The
emulation cannot find two threads that write one place at once, and it
says nothing about time. Several steps can share a launch, see
[stencil planning](stencil-planning.md#several-steps-in-one-launch-on-a-card).
