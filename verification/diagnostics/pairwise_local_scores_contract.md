# Pair expressions and window reductions: reuse #287 for patch search

A follow-up to Claude's [#151 question](https://github.com/mcencini/mrlang/issues/151#issuecomment-8166373159)
on reusing #287/#328 for the similar-patch search. This note and the standalone
reference supplement the independent #328 tests; no production API, compiler
pass, search/shrinkage implementation, or kernel is changed. The actual
similar/LLR implementation remains Claude's lane.

Source audited: main `87d4c5bdf95428a8189329af2fcd943fd6ee6c5c`; #328 head
`b7ee2dbc4a466d96f740c36ad6345e75f8cccce1` (its
`docs/design/local-sparse-contract.md` and
`compiler/test/test_local_operator_contract.py`). The reference here is
independent of #328's eventual merge.

## Scope of current local contract

#328 expresses **linear** rows as a multiset of `(i,j,w)` contributions
`w*x[j]`, with independent source and output masks, explicit boundary maps,
and a conjugate-scatter adjoint. It verifies the current native periodic
difference/normal subset and gives reference semantics for future local/sparse
operators. It is not a built nonlinear expression IR. In particular neither
`|a-b|^2` nor arbitrary nonlinear `f(a,b)` is a fixed linear edge sum. One
can reuse the logical offset and validity machinery for several reads, and
compose the resulting values by a scalar program.

#287 M0 already asks for supported nonlinear local expressions. A minimal
general extension, *illustrative names, not an API commitment*:

- Typed read leaf `read(field, logical_offset, channel)`, with named spatial
  axes and explicit units, domain and boundary extension, optional independent
  source validity mask; offset zero is a read at the anchor. Permit bounded
  symbolic offsets in a declared displacement set. Multiple occurrences
  remain multiple arithmetic contributions even if they map to one column.
- Scalar expression DAG over these leaves and explicit coefficients/captures
  (reuse #206/#309 function-to-steps where supported). Define dtype and
  complex/real convention and supported operations; unsupported/dynamic
  expressions should be refused or use the user's original path, not silently
  replaced by a linear or approximate metric.
- Window/channel reduction over an explicitly enumerated multiset of offsets.
  Distinguish row/reference enable, candidate validity, source eligibility,
  constant exterior value, skip occurrence versus reject entire candidate,
  normalization and empty-window semantics. Independent input/output masks
  from #328 remain useful, but linear omitted-term semantics are **not**
  automatically nonlinear missing-argument semantics.
- Separate bounded candidate enumeration and discrete K-least selection.
  Distances, selection and later gather/shrink/scatter are distinct
  mathematical stages; the compiler may fuse/schedule within the stated
  contract. No automatic substitution of another distance, approximate
  nearest neighbours, soft ranking, padding, threshold, or shrinkage.

For a fixed displacement `d`, evaluate a pair field

```
s_d(p,c) = f(read(x,0,c), read(x,d,c))
D(r,d)   = sum_(w in W,c) s_d(r+w,c)
```

where `r` is a reference origin, `W` is the declared patch/window offset
multiset, and the sum/reduction respects the specified numerical contract.
The logical spatial reach relative to `r` is the set
`{w : w in W} union {w+d : w in W}`; take its union over admitted d and
map through the actual boundary rule for physical dependencies. For rectangular
nonnegative `W=[0,side-1]` and symmetric reaches, logical plane extent is
`side+2*reach`. This is not a promise that a nonlinear expression is a
linear operator or that tiles/patches are independent solves.

For identical expression/fields/masks/coefficients at a given `(p,d,c)`,
overlapping windows can share pair-score work. If the score depends separately
on reference r, a reference-local coordinate, per-window weight, adaptive
mask, or other reference-specific state, this reuse is conditional; retain
that dependency rather than factor it out. A row tile owns its reference/
candidate output rows. Overlapping reads/gradient writes still need exact
ownership and accumulation; score reuse may not deduplicate occurrences.
Cached data/places must have the intended lifetime and invalidation on source,
guidance, mask and configuration changes, distinct from fixed-placement
semantics. No requirement to materialize the full pair field or score table.

## Preserve current similar-search contracts when replacing the implementation

- `runtime/similar.h::references/reference` and
  `src/mrlang/_similar.py::Search.voxels` place regular reference starts at
  the chosen step and clamp the last start to `n-side`. This is *reference
  geometry*, not an exterior padding policy.
- CPU `runtime/cpu/similar.cpp::look` (363–441) and CUDA
  `runtime/cuda/similar.cu::k_look` (62–145) admit only candidates whose
  whole translated patch fits. A zero-filled partial window is not a valid
  cheap comparison. The score is a sum of squares over patch voxels and
  joint entries (real/imag components of complex values), or real channels
  of guidance `like` (`priors.py:1159–1170`).
- `Search.order` (61–64) sorts by displacement squared norm stably in
  enumeration order. CPU insert (444–456) compares distance then this rank;
  CUDA iterates in the order and inserts on strict improvement (83–85,
  128–135). Preserve that tie policy for finite scores and actual arithmetic
  differences; an exact score oracle does not establish equality of
  near-tie order in FP32 or under reassociated reductions. Nonfinite policies
  and strict/relaxed reduction rules must not be invented by the optimizer.
- `Similar.planes` (runtime/similar.h) accounts for side and reach, and
  `runtime/cpu/similar.cpp::enter/leave` (320–359) uses the overlap counts
  to divide outputs; the adjoint divides its inbound values first. Keep
  assembly/normalization as a separate user-defined operation with its
  weights and uncovered-voxel policy, not part of the score expression.
- `src/mrlang/_similar.py::Shrunk` (203–252) saves selected places and
  counts, with derivative where every patch keeps its place; a fixed guide
  can also supply precomputed places. Preserve exactly this derivative.
  Hard K-least indices are discrete, generally discontinuous at ties and
  not a differentiable stencil. A smooth pair score derivative does not
  imply a derivative of the search indices. If a separate soft or other
  differentiable search algorithm is offered, the user must request it.

For smooth complex-valued inputs and real squared-difference score, with
Euclidean real inner product, `f(a,b)=|a-b|²` has local gradients
`g_a=2(a-b)`, `g_b=-2(a-b)`;
`J[h]=Re(conj(g_a)*h_a+conj(g_b)*h_b)`.
The real VJP accumulates each leaf gradient times incoming real score
cotangent into its physical source column. A fixed boundary constant does
not receive a derivative. Logical duplicates and boundary aliases do;
for identical columns their contributions add (and can cancel). Window
overlap multiplies occurrence contributions accordingly. Other scalar
expressions require their own derivative rules; this does not assert an
arbitrary formula is holomorphic or admits a linear operator adjoint.

## Independent host reference

```sh
python verification/diagnostics/pairwise_local_score_reference.py -v
```

Ran all four tests in the Python stdlib host environment, including 128
pinned randomized small grid cases × two nonlinear functions
(`abs²(a-b)` and `abs²(a)*abs²(b)`); compare direct evaluation independent
of a cached pair and reduction construction. Check exact degree-≤4
directional polynomial identity and real JVP/VJP duality, including merging
two row-partition scatters; disabled rows, masks, boundary reject / constant
zero / periodic / clamp, mixed boundaries, tiny sizes and repeated
reference/window offsets. Targeted tests ensure coincident read gradients
sum/cancel, distinguish zero exterior from invalid masked or exterior read,
exercise overlapping reference windows, end-clamped reference starts,
whole-window rejection, reach and deterministic tie policy and rejection of
too few valid candidates. A discrete tie-perturbation example demonstrates
why differentiating K-least indices is not warranted.

This reference makes one deliberately explicit validity choice: any invalid
read rejects the candidate; fixed zero exterior is a valid constant zero,
and a disabled reference is invalid. Mixed-axis reject takes precedence
over zero extension. No masked-window renormalization is inferred. Native
similar semantics are the all-reject, unmasked, full-window fit subset;
other boundaries and masks are illustrative future semantic examples, not
claims of current support. Product score is a test of generic nonlinear
ability, not a proposal for a new MRI algorithm. Small integer complex
examples give exact binary64 results (the polynomial directional check is
an exact identity, not an approximate finite-difference tolerance test).

No actual compiler/MLIR, PyTorch/native kernels, SVD, fixed-place proximal
derivative, GPU, full-build CI, memory, or speed validation was performed.
The test is a standalone reference for future compiled correspondence
tests. Exact equivalence, real machine-arithmetic tie behavior, source
lifetime, scheduling, and CPU/A40 performance need end-to-end validation
before replacing existing kernels. Keep user-specified geometry, metric,
precision, mask, algorithm, overlap/normalization, ranking, derivative
convention and numerical tolerances binding.
