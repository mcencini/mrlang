# CPU checks for transformation guards

These deterministic development checks supplement the [numerical and
uncertainty audit](cpu-numerical-audit.md). They exercise the acceptance
and refusal paths of actual Python plans and CPU kernels. They provide
finite witnesses, with no universal compiler, GPU or distributed hardware
claim. The [fresh references](../../src/tests/test_guard_correspondence.py)
use seeds 173073–173077.

## Independent references and refusal paths

* **Stencil, boundaries, halos and differentiation.** Form one dense
  matrix A from coordinate arithmetic on an 11 × 5 transposed complex
  image. Gather rows implement zero/clamp and periodic/zero edge pairs.
  Repeated destinations at an edge contribute with multiplicity.
  Compare a three-part execution with a three-step block and two-step
  tail to B = A⁵. For a real spatial weight perturbation D, compute
  C = ∑ᵢ Aⁱ D A⁴⁻ⁱ for i from zero through four. For half squared
  energy the mixed derivative is CᴴBx + BᴴCx. Compare value, image
  gradient, weight differential and mixed derivative at absolute and
  relative tolerance 2e−11. This reference uses no autodiff.
  The [exchange tests](../../src/tests/test_stencil_steps.py) exercise
  two local Gloo processes, transpose exchange and refusal of other
  update orders. [Compiler checks](../../compiler/test/test_stencil_access_certificate.py)
  reject mutations of the emitted stencil accesses.
* **Solver and gauge.** Manufacture a complex periodic equation on
  5 × 3 × 7 sites from shifted differences with one inactive and one
  repeated axis. Recover all three component means to image tolerances
  1e−5 relative and 2e−6 absolute. Reject opposing imaginary defects
  with zero global sum, and reject CG, LSQR and LSMR pins for this
  direct-only problem. [Accuracy checks](../../src/tests/test_solve_accuracy.py)
  guard against inferring image accuracy solely from a normal residual.
* **Block recovery.** Build a centered 15 × 15 complex128 DFT explicitly
  and form all 60 × 30 encoding entries with correlated fields, complex
  sampling and missing frequencies. Compare both field-split and Schur CG
  solutions to a dense damped solve. Require relative original normal
  residual below 1e−5 and relative solution error below 1e−4.
  [Local references](../../src/tests/test_field_split.py) separately
  check the preconditioner and its failure as a standalone solution.
* **Precision.** The exact spectral norm for a complex diagonal storage
  perturbation is its maximum absolute entry. Compare that in complex128
  to the planner bound for BF16 pairs. The measured maximum and the
  bound both give 0.0038472311574278377. Inspect every choice before
  binding kernels. One binary64 step below the reported bound requires
  full storage. With space for only half the bytes, the exact bound admits
  BF16 and the tighter bound admits no choices. Bind both feasible
  policies with `plan_precision` and compare the public operators on
  complex ones to the independently rounded and full diagonals at
  1e−6 relative and 1e−7 absolute. [Shared normal tests](../../src/tests/test_operator_precision.py)
  compare composition bounds to dense singular values. These bounds cover
  coefficient storage. Arithmetic and solver error need separate tests.
* **Candidate exclusion.** Capture indices reaching original-row scoring
  before the first-index tie break. For real and complex directions with
  near ties, duplicates across tiles, zero and extreme queries, compare
  to the complete complex128 winning set. Check that the ordinary FP32
  screen actually prunes and the reduced matmul policy refines every
  row. The [refined screen](../../src/mrlang/_refined_dictionary.py)
  remains approximate. These examples establish no general exactness
  guarantee. [Dictionary policy tests](../../src/tests/test_tune_dictionary.py)
  require the default to retain ordinary matching or refuse an impossible
  budget. [Compact tests](../../src/tests/test_compact_dictionary.py)
  compare grouped search to exhaustive decoded scoring, including
  rejected decoder preparation. Agreement on decoded atoms leaves the
  original-label approximation a separate decision.

## Reproduction

Run in Bash with the CPU native extensions, x86-64-v4 kernels, LLVM
tools and mrlang-opt available. The first two commands passed 192 and
113 tests respectively at `8bc3a39c`, with no skips. The last command
passed all nine new witnesses and 51 operator precision tests on
`6a439810` plus this change, using Python 3.12 and Torch 2.16.0+cpu.

For the replay, [the host builder](../../tools/build_lines.py) linked
`support.cu`, `any.cu` and one emitted CPU unit,
`mrlang_k_0045c82a10c31fc3152a.cu`. The v4 build used G++ 14.2 with
`-O3 -std=c++17 -DMRLANG_LINES_LIBRARY -ffp-contract=fast -fno-math-errno
-Wno-psabi -fopenmp-simd -march=x86-64-v4 -fPIC` and the lines include
directory. This checks generic CPU execution. It does not certify the
complete set of 941 emitted host specializations.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MRLANG_JIT=1 MRLANG_HALVES=0 MRLANG_WISDOM=0
python -m pytest -q src/tests/test_{stencil_plan,stencil_steps,stencil_stages,field_split,periodic_poisson,least_squares_choice,solve_policy,solve_accuracy,precision_policy,refined_dictionary,operator_precision}.py \
  compiler/test/test_{stencil_access_certificate,stencil_certificate}.py
python -m pytest -q src/tests/test_{compact_dictionary,dictionary_storage,tune_dictionary}.py
python -m pytest -q src/tests/test_guard_correspondence.py src/tests/test_operator_precision.py
```
