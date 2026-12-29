# Guarded quantized dictionary candidate rerank (#254 M1 / #173)

Checkpoint design and exact mathematical reference only. No native scorer/IR
changes, new kernels, new algorithm selection, default precision changes,
performance or hardware claims. Implementation after #151's compiler
stabilizes; users retain explicit control of matching, precision and
tolerances. The proof candidate and exact oracle are not an FP32 certificate.

## Source correspondence (main 163e9e53ccd65f4efde2c223f72a44cd77ca1079)

Since #329 matching is an equation (`_dictionary.py::Dictionary`), and the paths below name code of
before it: groups are made in `runtime/cones_maker.h`, scaling and bounds are in `runtime/cones.h`,
the search and the scoring of all atoms in `runtime/cpu/nearest.h` and `runtime/cuda/nearest.h`.
Images in double precision are scored in it, by the same step.

- `src/mrlang/_dictionary.py::Dictionary` accepts nonempty real/complex
  atoms and optionally their parameter values; image dtype selects single
  or double precision, not a new low-precision public dtype. `_grouped`
  converts the atoms to that dtype before native preprocessing; the
  preprocessing and per-device grouped layout are cached by dtype.
- `runtime/cpu/dictionary.cpp::group` (approximately lines 348–366) computes
  atom norm and normalized coefficients using double intermediates; norm
  must be positive finite and reciprocal must fit the chosen dtype.
  Group filling sorts original identifiers within each group, stores
  normalized coefficients cast to T, reciprocal original norm, and an
  `order` mapping from grouped slots to original atom indices. The final
  atom may be repeated for padding. Distinct slots do not necessarily
  represent distinct logical atoms.
- `runtime/dictionary.h::near_one` scales a nonzero finite voxel by a
  power of two to reduce underflow/overflow. CPU `Search::operator()` and
  GPU `Voxel::read` form the norm of the scaled voxel and use the existing
  zero/non-finite decision; a voxel whose scaled norm is not something
  (positive and finite) returns `p.first`, corresponding to original
  atom 0. Preserve that reference branch explicitly rather than treating
  an invalid exceptional score as a certified normal score.
- CPU `scores` and GPU `Voxel::score` compare squared magnitude of the
  Hermitian correlation of a grouped normalized atom with the scaled voxel:
  real term = sum(ar*xr + ai*xi), imag = sum(ar*xi - ai*xr).
  For real atoms the ai terms are absent, but both voxel quadratures are
  needed for complex data.
- CPU `Search::look` rejects a whole group when its maximum is strictly
  below the incumbent; within a group `find` picks the first maximum
  and `order` was sorted. Across groups, compare original indices on
  equal scores. GPU `Search::look` and `k_every` explicitly compare
  score greater than incumbent, or score equal and original index lower.
  Equality is not permission to discard a candidate merely because its
  physical position is later.
- Current `Problem::whole > 0` forces every atom to be scored; default
  may use cone bounds and a cost choice. This candidate establishes no new
  theorem about the existing cone/slack implementation. Its intended
  machine reference for #254 is the explicitly specified exhaustive
  full-precision scorer, on its selected backend, dtype, normalization,
  voxel scaling, and arithmetic/reduction semantics.
- `runtime/dictionary.h::finish` recomputes the original-precision complex
  correlation for the chosen normalized atom, gives scale by multiplying
  by its reciprocal original norm, and projects by the normalized atom.
  Values are selected using the original atom index. If a promise is made
  to reproduce all these outputs, retain the original reference atom and
  arithmetic for this finish step as well. A matching index alone does not
  imply a matching scale/projected voxel if finish is performed on a
  quantized representation.
- `_dictionary.py::Projected` and `priors.py::InDictionary` implement
  differentiation with the selected atom held fixed. Guarded matching is
  therefore also an active-set requirement. It does not make the discrete
  selection differentiable through ties or atom-switch boundaries.

## Exact selection contract

Let S_i be the finite score returned by the declared exhaustive reference
scorer for original atom i; a certified interval [L_i, U_i] must satisfy
L_i <= S_i <= U_i. This statement concerns the reference score itself,
not an approximate mathematical substitute for it.

For a nonempty dictionary choose B = max_i L_i. Retain every i with
U_i >= B. If w is any exhaustive maximizer, then for every j,

    L_j <= S_j <= S_w <= U_w.

In particular B <= U_w. Every maximizer survives, including tied
maximizers. Rescore retained atoms with the original reference scorer
and choose largest exact reference score and, on equality, smallest
original index. This returns the same score and logical original index
even with duplicate/padded physical positions. An exclusion witness is
strict upper_i < lower_j for a certified j, not <=. A known exactly
rescored incumbent could tighten the lower threshold, but this design
does not depend on that optional optimization.

`DictionaryRerank.lean` proves these statements generically over ordered
score/identifier types: threshold equivalence, equality retention, every
winner retained, strict exclusion, and unchanged maximum score/first
original index after reference rescoring. It also contains a conditional
real-arithmetic box-to-squared-score interval lemma. The explicit
`#guard_msgs` expectations are **unverified**; the file has not been
compiled with Lean. The abstract order statements do not need a specific
numeric implementation; the real box result uses Real's normal mathlib
dependency set, to be checked by CI.

If bounds are invalid, nonfinite, unavailable, stale, not outward rounded,
or not proved for the requested reference semantics, do not claim exact
matching. Fall back to the same exhaustive reference scorer. If that scorer
is itself unavailable, explicit refusal is required in an exact mode.
A capacity cap smaller than the possible-winner count also cannot license
truncating the candidate set. Either stream reference rescoring without a
cap, or fall back. Fixed top-k remains an approximate policy only when the
user explicitly chooses the corresponding approximation contract.

## An exact interval example, not a machine certificate

For standalone small tests use exact rational unit-norm atoms, including
complex atoms formed by applying a rational stereographic parameterization
to their real/imaginary components. A mathematically normalized atom A has
norm one; exact score is |<A,s>|^2. In general the same mathematical score
is |<d,s>|^2 / ||d||^2 for nonzero d.

With nearest grid quantization of each normalized real component at
step h, no saturation, and exactly decoded rational coefficients Q,
|A_component - Q_component| <= h/2. Restrict this example to an unchanged
voxel s, exact arithmetic, and no subsequent renormalization of Q.
Then the errors in real/imaginary correlation are bounded by independent
absolute sums. For complex atoms both component error bounds can be

    E = (h/2) sum_k (|Re(s_k)| + |Im(s_k)|).

For real atoms use separate E_re = (h/2) sum |Re(s_k)| and
E_im = (h/2) sum |Im(s_k)|. For either real correlation component q,
its full-reference component magnitude belongs to

    [max(0, |q|-E_component), |q|+E_component].

Square the nonnegative lower/upper endpoints for each component and add
them to obtain the score interval. This is a conservative box; it requires
no irrational square roots, and may deliberately be broad.

This interval only certifies the exact rational mathematical scorer in
the example. It **does not** bound errors of the production FP32 scorer
from its own double normalization cast, power-of-two scaling,
FMA/reduction order, FTZ/underflow/overflow, accumulation and final square,
or the low-precision arithmetic/accumulation path. A machine certificate
for exact FP32-equivalent selection must enclose the actual declared
reference score, accounting for differences on both paths, including
scaling/metadata errors, numerical event branches and any unmodeled device
behavior. Bound arithmetic itself must be outward-safe; absent these
facts fall back. Do not equate exact-real selection with exact-machine
selection, especially at near ties.

## Fixed top-k strict inversion

Take the real voxel s = (1,1) and two exactly normalized atoms:

- Decoy d = (-3/5, -4/5), exact score 49/25 = 1.96.
- Winner w = (207/305, 224/305), exact score
  185761/93025 (approximately 1.997).

Nearest rounding on the h=1/2 grid decodes the decoy
as (-1/2,-1) and the winner as (1/2,1/2). Their respective approximate
squared correlations are 9/4 and 1: a **strict** reversed ordering, not a
tie. For any fixed k, place k copies of the legitimate decoy before the
winning atom. Every low-precision top-k slot is occupied by a worse atom;
exactly rescoring only those k slots cannot recover the winner. The
certified box guard retains the true winner and returns its reference
score. The exact oracle exercises k=1,2,4,8,16,64.

An independent equality discriminator uses scores (1,1), intervals
([0,1],[1,2]) and threshold 1. Strict retention U_i > B discards logical
atom 0 and wrongly selects atom 1. Non-strict retention preserves the
specified first-index tie.

## Cost and output control

A two-pass implementation can compute the scalar maximum lower bound on
all atoms, then recompute intervals and reference-rescore retained atoms
while keeping only the incumbent score/index. No full voxel-by-atom matrix
or candidate vector is required; any batch tiling or parallel reduction
must preserve original-id tie logic and immutable data/certificates across
passes. A cap overflow may cause a full rescore (even after partially
scoring candidates), so include all passes and fallbacks in cost estimates.
Do not claim a storage win without counting original reference representation
(or its faithful regeneration), quantized values, scales, bounds, workspace,
host transfers and output tensors. A broad interval can retain every atom:
the optimization is not necessarily worthwhile, and benchmarking or
evidence-based rejection remains necessary.

## Executable evidence

`python verification/reference/check_dictionary_rerank.py`: 5 local unittest groups pass. Includes
1,728 exhaustive exact three-atom interval configurations; 480 seeded
unit-atom fixtures across real/real, real/complex and complex/complex;
4,211 enclosed exact rational scores; 109 tied fixtures; 319 capacity
fallbacks with a two-atom cap; all first-index winners preserved. Tests
also check direct scale and projection from the full reference atom,
projection idempotence, exact global complex phase score invariance,
zero-voxel tie/scale, missing/reversed/nonfinite intervals, capacity
fallback, explicit refusal without a reference scorer, and strict
fixed-top-k inversion. A deliberately too narrow interval fails to enclose
its exact score.

The exact oracle is a small standalone standard-library program. Its
tiny test lists are independent references, not a proposed dense production
score-matrix construction. The demonstrated streaming policy itself stores
only one threshold, incumbent and count. NumPy/MRLANG/FP32 native behavior,
Lean compilation, full CI, GPU, and measured end-to-end memory/time were
not tested.
