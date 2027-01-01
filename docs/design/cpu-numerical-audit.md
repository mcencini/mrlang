# CPU numerical and uncertainty checks for #173

The examples use the public CPU API and native libraries of the Phase 1
tree at `a6f62428` with the guards and tests in this change. They use
deterministic synthetic inputs. They require neither campaign data nor
accelerator execution. Exact identities in this review apply under the
stated mathematical hypotheses. Floating-point comparisons below use
independent double references and are subject to their own rounding.

## Fourier and reconstruction error

The [transform test](../../src/tests/test_cpu_transform_envelope.py)
evaluates every canonical input to the forward and adjoint of each small
complex64 operator. Let F and B be the resulting matrices and D the
complex128 directly evaluated centered DFT. Its entries have modulus
1/√n with n voxels and m sample rows. Nonuniform sample coordinates are
in grid units in reverse axis order. The test uses no Toeplitz substitution.
It runs both the built-in and torch FFT library settings. The NUFFT uses
the CPU implementation behind the selected setting. Two settings need
not result in independent NUFFT code.

Let a = ‖F − D‖F, b = ‖B − Dᴴ‖F, M = √m. In exact arithmetic D has
Frobenius norm M even with duplicate rows. The triangle inequality and
submultiplicativity give

    ‖BF − DᴴD‖F ≤ b (M + a) + M a = G.

The host implementation has finite precision. For the actual output z
and image gradient g of half squared residual at x with data y, measure
r = ‖z − Fx‖ and s = ‖g − B(z − y)‖. Expanding around F and B gives
an a posteriori bound for this call,

    ‖g − Dᴴ(Dx − y)‖ ≤ G ‖x‖ + b ‖y‖ + (M + b) r + s.

For the trajectory gradient of Re⟨y, Ax⟩ let P contain centered voxel
positions divided by their axis lengths and W = diag(x)P. The reference
is Re(diag(conj(y)) (−2πi) D W). The Frobenius norm of the change
in this gradient on replacing D by F is at most 2π max|y| a ‖W‖F. Add the measured discrepancy between that surrogate and
the implementation. All bounds are checked separately from direct
accuracy gates to avoid accepting an inaccurate operator just because
its bound is large.

Across seeds 173041–173043 on 5 × 7 and 4 × 5 × 6 grids, the
nonuniform cases include 29 samples, a repeated coordinate and zero.
Image magnitudes are scaled by 10⁻³ to 10. The table gives maxima
over both library settings, shapes and seeds. Forward and adjoint
errors divide by the input norm, matrix errors by M, the image
gradient error by M ‖x‖ + ‖y‖ and the trajectory gradient error by
the reference gradient norm.

| Method | Forward | Adjoint | max(a,b)/M | Image gradient | Trajectory gradient |
|---|---:|---:|---:|---:|---:|
| Centered FFT | 1.61e−7 | 1.27e−7 | 7.73e−8 | 3.66e−8 | — |
| NUFFT 1e−3, 1.25× | 6.00e−4 | 5.35e−4 | 4.77e−4 | 1.47e−4 | 5.32e−4 |
| NUFFT 1e−6, 2× | 6.15e−7 | 6.67e−7 | 6.45e−7 | 1.78e−7 | 7.56e−7 |

The independent regression limits are 1e−6, 1e−2 and 1e−5 respectively.
This assumes complex128 DFT phase, exponential and accumulation errors
are negligible at these thresholds. The measured discrepancies include
library and rounding effects. They supply no global FINUFFT error
constant, precise decomposition of those effects or bitwise guarantee.

A separate 7 × 9 image and 89-sample problem at seed 173046 tests the
actual CG result against H = DᴴD + λI, b = Dᴴy. Positivity gives
‖x − xref‖ ≤ (‖Hx − b‖ + ‖Hxref − b‖) / λ for any two iterates.
This includes the residual of the dense reference. The following values
divide by ‖xref‖. All long runs used at most 100 iterations with CG
tolerance 1e−6. After one step the errors were 0.793 and 0.314.

| λ | NUFFT request | Final error | Residual bound |
|---:|---:|---:|---:|
| 0.1 | 1e−3 | 1.61e−3 | 1.09e−2 |
| 2 | 1e−3 | 9.30e−4 | 1.48e−3 |
| 0.1 | 1e−6 | 3.31e−6 | 1.44e−5 |
| 2 | 1e−6 | 1.12e−6 | 1.69e−6 |

The requested transform tolerance alone did not bound solution error.
The residual argument needs positive λ or another lower spectral bound.

## Precision and reduction order

The [direct reduction test](../../compiler/test/test_cpu_reduction_numerics.py)
extracts only the direct loop from `Cpu::run`. A later scalar method
had inadvertently been included in the previous source slice. The
[dyadic reference and error bound](cpu-reduction-numerics.md) compare
the exact values of binary inputs with the actual inner product and
norm passes. In this run the cancellation example with exact sum one
returned one on one worker and zero on two and four workers in each
precision. The FP32 squared norms of 2⁻⁸⁰ and 2⁶⁴ returned zero and
infinity respectively. Finite, normal-range arithmetic and absolute
error bounds matter even with double accumulators over runs.

The [coil-map codec](packed-map-numerics.md) and
[half-state codec](solver-half-storage-numerics.md) tests include
range boundaries and explicit behavior outside their claimed envelopes.
Separate [trainable NUFFT tests](../../src/tests/test_trainable_nufft_solve.py)
compare solve derivatives with dense Fourier products, including trainable
maps, weights and sample points. These are CPU checks at existing
tolerances. A different reduction tree, codec or device needs separate
evidence.

## Source and partition correspondence

[SourcePartition](../../verification/MriVerification/SourcePartition.lean)
proves that the two positional source ranges are disjoint, a slab's
local address translates to the full array for outer-plane and channel
cuts, and the scaled location uses the global plane and inner index
under any broadcast strides. It also bounds the factor's signed
32-bit pair index and separates 1024-voxel moment blocks. The forward
channel split keeps earlier input channels available. The transpose
must keep the full channel axis together when it mixes coils.
[Noisy](../../src/mrlang/uncertainty.py) rejects out-of-range factor
dimensions before building them. The program checks positional source
capacity and sample counts before executing a long request, including
the extra diagnostic sample.

The [ABI test](../../compiler/test/test_source_partition.py) checks
both structure sizes, alignments, and every field width and offset
against the compiled C++ header. It substitutes a scale-copying
consumer at the dispatch boundary and calls the actual `Draw::at` and
`Draw::sigma` for all 1,600 combinations of real or complex data,
five channel layouts, 16 broadcast masks and ten contiguous cuts of
a 4 × 3 × 5 × 2 source. The [numerical test](../../src/tests/test_cpu_moment_reference.py)
checks actual native transposed factors against dense double products,
including broadcast and expanded scale buffers. Partitioned and
whole transposes agree exactly on the tested splits.

Theorems use mathematical naturals given valid positive dimensions
and pitches and sufficient storage. The checks assume valid contiguous
physical views, no concurrent mutation and matching libraries. They
exclude arbitrary foreign pointers, unknown pointer aliases, device
launches and asynchronous lifetime. Logical ID separation cannot
establish statistical independence of a finite generator.

## Moments and solver derivatives

The numerical test supplies 17 deterministic samples to the actual
blocked CPU moment kernel. Each has 1,031 voxels and either three
complex outputs with every pair or 17 with diagonal entries only,
crossing the 32-channel boundary. A direct FP64 reference checks
noncontiguous inputs, single accumulation and merges of 3, 0, 7 and
7 samples. For uncentered products the absolute error gate is
γ(K+4) times the mean of absolute products, with γ(j) = ju/(1 − ju)
and u = 2⁻²⁴. One product, at most K additions including merges and
the final division fit in this allowance, with two extra units for
the FP64 comparison. It assumes round to nearest, normal range or
exact zeros, and ordinary or contracted multiply-add arithmetic.

Centered moments subtract an estimated mean. Their tests use measured
error limits, without applying the uncentered proof. The maximum
absolute error divided by the squared fluctuation scale was 2.92e−7
at zero offset, including scale 2⁴⁰. With offset 1024 and scale 0.25
it reached 6.99e−4. Nonfinite samples and a finite 2⁸⁰ outlier leave
the affected variance invalid and trigger a warning. A finite-bit
Gaussian approximation, independence, correct input covariance and
the assumed noise law remain statistical premises. In particular
unbiased products require correct second moments with fixed J, and
the centered K−1 correction requires IID outputs with finite variance.

A complex gain fitted from the same measurements as the image uses
both paths through its argument. The independent reference differentiates
the ridge quotient by hand and applies each real unit perturbation
through the coil factor and spatial scales. The variance of the real
task is 0.001615 for a shared input versus 0.001545 for two independent
positions holding the same `Noisy` object. Real-imaginary covariance
changes from 0.0002861 to 0.00002586. The public gradient estimator
matches all three entries without stochastic sampling. This is a
linearized estimate conditioned on the specified sources.

For a separate coupled nine-variable fixed point x = tanh(Ax + p),
‖A‖₂ < 0.42 certifies global contraction. With D = diag(1 − x²)
the reference solves J = (I − DA)⁻¹ D and evaluates mixed curvature
J (−2 x ⊙ (AJv + v) ⊙ (AJw + w)). The relative errors of Jv, Jᵀw
and the mixed product were at most 3.40e−6 in FP32 and 2.73e−13 in
FP64. A displaced candidate fails the residual check. The existing
[complex fixed-point reference](../../src/tests/test_fixed_point_reference.py)
also checks the native IST fixed point with and without Anderson
mixing, its tangent and adjoint, and an ROI covariance. These examples
require a smooth selected solution with a well-conditioned derivative
system. A finite iteration, active-set change or unconverged solution
requires a separate contract.

## Reproduction

Run from the root of a CPU build with the development x86-64-v4
native libraries, GCC and OpenMP, Lean 4.19 and Python dependencies.
The checks used one CPU thread except for the explicit reduction tests.
The combined run passed 87 tests and 54 subtests. Lean checked the
standalone source module and all six axiom guards independently.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MRLANG_JIT=0 MRLANG_HALVES=0 MRLANG_WISDOM=0
export MRLANG_REDUCTION_SEED=173044 MRLANG_PACKED_MAPS_SEED=173045
python -m pytest -qs compiler/test/test_{packed_map,solver_half,cpu_reduction}_numerics.py \
  compiler/test/test_source_partition.py src/tests/test_trainable_nufft_solve.py \
  src/tests/test_{fixed_point_reference,root_response,cpu_moment_reference,cpu_transform_envelope}.py
lean verification/MriVerification/SourcePartition.lean
```

## The same on a card

These have not run on a card yet. They keep the bounds above unchanged:

```bash
# transforms, reconstruction error and moments (rows 173.04 and 173.05)
python -m pytest -qs src/tests/test_cpu_transform_envelope.py \
  src/tests/test_cpu_moment_reference.py -k cuda
# every way through random products (row 173.03)
PYTHONPATH=src:src/tests python bench/every_way_on_card.py 0 200
# the same, with freed memory given back to the driver at once
PYTORCH_NO_CUDA_MEMORY_CACHING=1 PYTHONPATH=src:src/tests \
  python bench/every_way_on_card.py 0 50
```

`every_way_on_card.py` compares each way by its name with the factors written out in
double precision, in memory that holds nan before. `src/tests/test_every_way.py` does so
with the card's code on a processor, but there the threads of a block take turns.

## CPU review

**Accept the CPU evidence for 173.01–05 within the contracts below. Keep
#173 open.** Rows 173.01 and 173.02 meet the scoped rewrite and interface
criteria. Device obligations in 173.03–05 remain. Applying an existing
rule to a new program still requires matching its guards, storage and
execution order.

| Row | What was checked | Limits and negative results |
|---|---|---|
| 173.01 | The [rule inventory](formal-verification.md) covers finite maps, gather and scatter, common transforms, basis products and sparse local edges. Re-extraction checks signed terms of six emitted stencil loops against the checked Lean input. | Exact algebra assumes matching axes, boundaries, scaling and shared transforms. It supplies no floating-point tolerance. |
| 173.02 | [Gram certificates](gram-certificates.md) connect the paired and single-mask theorems to nine admitted guard tuples. Replay rejects changed operands, packing, returns and theorem names. | MLIR well-formedness allows some mathematical changes. The Z3 checks require declared layouts. Alive2 checked a defined integer fragment. Its unrestricted timeout remains inconclusive. |
| 173.03 | [Output coverage](verification-acceptance.md#full-output-coverage-for-parallel-products), exclusive stencil stores, [EPG ownership](formal-verification.md#cpu-epg-group-assignment-and-atomic-tickets), last use and borrowing cover the stated loops, buffers and schedules. A shortened parallel loop can be in bounds and race free yet leave output unwritten. The checker rejects it. | Assume valid allocation sizes, physical bindings, team and counter contracts and no outside mutation. Unrelated foreign pointers, device barriers, atomics, streams and asynchronous retirement need independent checks. |
| 173.04 | The transform, packed range and reduction checks above separate exact rewrites from measured errors. Dense DFT and residual comparisons include the image and trajectory derivatives. | A requested NUFFT tolerance does not certify the solution. A positive spectral lower bound is needed. The replay's exact sum of one became zero on two workers and one on four, whereas the earlier four-worker observation was zero. The same envelope applies to both orders. |
| 173.05 | The source ABI, moment kernel, shared calibration, adjoints and coupled fixed point above connect [#230 identities](uncertainty-correspondence.md) to deterministic native calls. | Centering can amplify cancellation. A displaced root fails the residual check. Independent sources, correct covariance, finite moments and a smooth selected solution are premises. Device partition and arithmetic remain unvalidated. |

The five shared CPU checks are covered by [guard witnesses](cpu-guard-correspondence.md),
[17 independent API cases](fresh-cpu-regressions.md), [host peaks and
budgets](solver-peaks.md), [two-rank loopback exchange](stencil-halos.md#cpu-checks)
and [installed execution](solver-delivery.md#installed-execution).
The approximate dictionary screen carries no exact exclusion guarantee.
These measurements include process overhead and provide no proof of
performance. Loopback does not establish peer-device or scanner behavior.
Deployment applies to the tested binaries and named families only.

### Review replay

At `a96d4b87`, use the CPU environment above with Python 3.12,
PyTorch 2.16.0+cpu, LLVM 18 and the [generic line bundle](cpu-guard-correspondence.md#reproduction).
The initial bundle lacked the moments and NUFFT modules. Build the CPU
modules with `tools/build_modules.py "$MRLANG_KERNELS" --only moments`
and `tools/build_nufft.py "$MRLANG_KERNELS"` with NVCC unset. Only the
x86-64-v4 level was needed here. Point `MRLANG_OPT` at the developer
compiler. The Gram fixture normally reads `build/compiler/mrlang-opt`.
For this out-of-tree build the same executable was passed via
`test_rules.OPT`. The replay compares generated Lean inputs to the
versioned modules. It relies on the earlier Lean, SMT and Alive2 checks.
All 104 tests and 54 subtests passed across the three commands below
after resolving those build dependencies. No tolerances were changed.

```bash
python -m pytest -qs verification/diagnostics/gram/test_certify.py \
  compiler/test/test_{stencil_certificate,stencil_access_certificate,parallel_certificate,source_partition,cpu_reduction_numerics}.py \
  src/tests/test_cpu_moment_reference.py
python -m pytest -q compiler/test/test_formal_subspace_gram.py
python -m pytest -q src/tests/test_cpu_transform_envelope.py
```

The [development solve archive](data/host-solve-audit.jsonl) separately
checks the numerical gates used for [six host grids](host-solve-audit.md).
Recomputing the ranks and losses from 429 timings for 39 plans gave the
recorded order and losses to 1e−12. The largest recorded discrepancy
was 2.305e−7 against a 2e−5 gate. This checks archive consistency and
the reported errors without remeasuring execution.

```python
import json, statistics
runs = list(map(json.loads, open("docs/design/data/host-solve-audit.jsonl")))
assert len(runs) == 6
for d in runs:
    times = {k: statistics.median(v) for k,v in d["timings_ms"].items()}
    assert set(times) == set(d["workspace"])
    assert sorted(times, key=times.get) == d["ranked"]
    assert abs(times[d["selected"]] / min(times.values()) - 1 - d["loss"]) < 1e-12
    assert 0 < d["first_peak_kib"] <= d["process_peak_kib"]
    assert all(len(v) == 11 for v in d["timings_ms"].values())
    assert set(d["errors"]) == set(times) | {"forward", "adjoint", "auto", "pairing"}
    assert all(0 <= e < 2e-5 for e in d["errors"].values())
print(sum(len(d["ranked"]) for d in runs), max(max(d["errors"].values()) for d in runs))
```
