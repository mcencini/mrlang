# Compiler verification acceptance

[Issue #173](https://github.com/mcencini/mrlang/issues/173), reviewed
against b8147966 and the coverage check below. **The initial rewrite
criterion is met. The Lean prototype and compiler interface have CPU evidence. Memory, numerical guarantees and uncertainty remain partial.**
The [proof inventory](formal-verification.md) lists assumptions,
theorems, native probes and reproduction commands. Lean modules below
are in `verification/MriVerification/`. Compiler tests are in
`compiler/test/`.

## Parent requirements

| Milestone | Evidence and scope | Remaining obligation |
|---|---|---|
| 1. Reference semantics, complete | `MapBoundary`, `StridedMaps` and `ProductRules` model finite complex maps, sums, composition, adjoints, transforms and sampling assumptions. `denotation.py` and `test_denotation.py` give an executable reference. | The logical axis bijection, scale, centering and transform shared by the channels must agree with the implementation. |
| 2. General equivalences, prototype | `MapBoundary` and `StridedMaps` cover forward and adjoint contraction around a common transform. `ShortTransforms`, `SubspaceGram`, `Passes` and `LocalEdges` cover selected gather/scatter, basis, pass and incidence identities. See [the rule table](formal-verification.md#every-rule-for-products-against-what-the-operators-mean), `test_formal_subspace_gram.py` and `test_sums_in_passes.py`. | [Sparse/local correspondence](formal-verification.md#exact-routed-stencil-products-from-the-compiler) now includes six emitted loops and their guarded accesses. Later planner transformations require additional checks. Each application needs evidence for the guards. |
| 3. Compiler interface, [Gram certificates and external tools](gram-certificates.md) | `test_formal_subspace_gram.py` checks the real MLIR rewrite, axes, packed interpretation and refusals against the algebra. `test_parallel_certificate.py` extracts memory certificates after CPU bufferization. | The checker binds two theorem identifiers to guarded Gram rewrites. MLIR, SMT and Alive2 checks cover distinct obligations. General translation correctness remains open. |
| 4. Memory and concurrency, partial | `SolverLastUse`, `SolverOverlay` and `OverlayCapacity` model last uses and legal sharing in `runtime/common/list.h`. `test_solver_liveness.py` checks the native planner under ASan/UBSan. `test_{solver_sizes,scratch_sizes,budget_sizes}.py` cover specific overflow guards. `PlanOwnership`, `PassBindings`, `PassScratch`, `PassBorrow`, `PassIndirect` and `StreamLifetime` cover selected retained buffers, capacities and retirement. `PassSync`, `PassAtomic`, `PassOrdering` and `PassFallback` connect block and stream hypotheses to host probes. | [CPU extraction, host staging, physical aliases, optimized size guards and limits](solver-access.md) cover the stated solver paths. Extend correspondence for new lowerings and asynchronous work. Verify synchronization and visibility on actual devices. Host simulations assume stated ordering and atomic semantics. |
| 5. Numerical implementation, partial | Exact identities use mathematical arithmetic. `BFloatPairs`, `FixedPointError`, `test_packed_map_numerics.py`, `test_solver_half_numerics.py` and `test_cpu_reduction_numerics.py` cover selected conversion, range, residual, storage and reduction properties. | [CPU Fourier, gradient and reconstruction bounds](cpu-numerical-audit.md#fourier-and-reconstruction-error) include library and reduction checks. Repeat on the actual device at the existing tolerances. Proofs supply no performance claims. |
| 6. Trust and CI, complete in scope | [Formal CI](../../.github/workflows/formal-verification.yml) checks pinned Lean and Mathlib, theorem axiom guards in `verification/MriVerification.lean` and CPU probes. Compiler tests exercise matcher and code-generation correspondence. | Trust the proof kernel, declared axioms, extractors and specified semantic premises. The checks run offline with no proof engine at reconstruction time. |
| 7. Uncertainty, partial | `Uncertainty`, `Calibration`, `Sensitivities` and `FixedPointError` cover conditional moment, shared calibration, tangent/adjoint and contraction identities for #230. [Correspondence](uncertainty-correspondence.md) maps these to `src/mrlang/uncertainty.py`, `runtime/moments.h` and solver callbacks. See `src/tests/test_fixed_point_reference.py`. | [CPU partitions](cpu-numerical-audit.md#source-and-partition-correspondence), [finite moments and coupled responses](cpu-numerical-audit.md#moments-and-solver-derivatives) check the stated cases. The device backend and its ordering need separate validation. [#294](derivative-acceptance.md) checks selected mixed derivatives. A general compiler proof for derivative transforms remains open. |

## Full output coverage for parallel products

An in-bounds store can still leave part of the destination uninitialized.
A two-row BF16 product shortened to one row preserves all address bounds
and store uniqueness checks. `ParallelAccess.accepts` now requires the
loop extents to match the output axes. `coverage` constructs an in-domain
iteration for every logical output byte. Together with `exclusive`, this
gives one producer per byte if each iteration executes once. This claim
excludes padding and depends on the supplied allocation bindings.

The compiler test regenerates `ParallelProducts.lean` from five actual
CPU `scf.parallel` products and compares it with the module compiled in
formal CI. It also shortens a loop in a copy of the emitted text.
The resulting `missingRow` certificate must fail. The corrupted program
never executes. A [second check](formal-verification.md#addresses-after-cpu-lowering)
compares all five products after OpenMP and LLVM dialect lowering with
those same certificates. A [third check](formal-verification.md#addresses-after-llvm-ir-translation)
extracts relative addresses from unoptimized LLVM 18 IR after OpenMP
outlining. It assumes valid IR, the extractor, worksharing semantics
and the ABI. The [optimized check](formal-verification.md#addresses-after-llvm-optimization)
compares the same products after early common subexpression elimination,
control flow simplification and dead code elimination. A [vector check](formal-verification.md#vectorized-pair-products)
covers BF16 and FP16 pair products with 32–35 columns under forced
LLVM 18 vectorization. It checks the handoff to scalar tails and the
full scalar fallback. A separate [masked check](formal-verification.md#masked-vector-tails)
verifies enabled lanes and byte bounds on six LLVM 18 workers with
33–35 columns. It assumes the LLVM contract for inactive lanes. The [indirect check](formal-verification.md#indirect-gathers-and-scatters)
covers EPG profile gathers and a synthetic gather and disjoint scatter
pair. Generated CPU forward and reverse launches validate the EPG
profile tables and knot inputs. [Native repeats and sequence adjoints](formal-verification.md#handwritten-cpu-profile-gathers)
also check the inputs and share a gather with a Clang 18 and Lean
address witness. [CPU profile guards](formal-verification.md#cpu-profile-guards-and-rotation-freshness)
connect selected integer checks to absolute storage bounds. Tests cover
rotation freshness after tracked edits. `ProfileConversion` bounds the
clamped CPU knot and signed conversion under its IEEE assumptions.
The [four-lane pulse loop](formal-verification.md#cpu-epg-pulse-loop-control-flow)
has checked branch edges and a Lean row invariant under those premises.
The [four-lane launch](formal-verification.md#cpu-epg-launch-arguments-and-b1-reads)
forwards all 84 ABI words and the voxel count under the stated runtime
assumptions. Concrete tests inspect native and ctypes launch packets.
[Full and masked signal stores](formal-verification.md#cpu-epg-signal-writes-across-vector-widths)
cover all three CPU vector widths under the stated row and assignment
assumptions. [Static and stolen assignments](formal-verification.md#cpu-epg-group-assignment-and-atomic-tickets)
have checked ticket arithmetic and a concurrent runtime probe.
[Projected forward profile writes](formal-verification.md#projected-cpu-epg-profile-writes)
have checked coefficient rows, factor and scratch bounds. Empty CPU
bases return before dispatch. The [T1/T2 Jacobian writes](formal-verification.md#cpu-epg-jacobian-writes-for-t1-and-t2)
use checked host descriptors and six LLVM worker certificates. [General CPU profile layouts](formal-verification.md#cpu-profile-ownership-across-calls)
cover additional derivative sets, projection scratch, pool indexing,
reverse signatures and conflicting calls. [Solver traces](solver-access.md)
check logical fields, optimized solver lifetimes and
staging. These are conditional proofs and execution witnesses. The
individual reports specify the supported paths and premises.

From the repository root with `build/compiler/mrlang-opt`, LLVM 18's
`mlir-translate` and `opt`, a CPU C++
toolchain and the [pinned Lean environment](formal-verification.md#reproducing-proof-checks), run

```sh
python -m pytest -q compiler/test/test_{formal_subspace_gram,parallel_certificate,lowered_certificate,translated_certificate,optimized_certificate,vector_certificate,masked_certificate,indirect_certificate,native_profile_certificate,profile_guard_certificate,profile_flow_certificate,profile_launch_certificate,profile_store_certificate,profile_projection_certificate,profile_derivative_certificate,profile_shares,precision_types}.py
python -m pytest -q compiler/test/test_{solver_liveness,scratch_sizes,cpu_reduction_numerics,packed_map_numerics}.py
(cd verification && lake build MriVerification.LoweredProducts MriVerification.TranslatedProducts MriVerification.OptimizedProducts MriVerification.VectorProducts MriVerification.MaskedProducts MriVerification.IndirectProducts MriVerification.NativeProfileProducts MriVerification.ProfileGuardProducts MriVerification.ProfileConversion MriVerification.ProfileFlowProducts MriVerification.ProfileLaunchProducts MriVerification.ProfileStoreProducts MriVerification.ProfileShares MriVerification.ProfileProjectionProducts)
```
