# Automatic selection for packed Hermitian imaging blocks

`mr.solve(mr.LeastSquares(A, b, damp=d))` on CPU now admits a fixed
`Mix(..., packed=True)` with unitary FFTs on either or both sides.
For example, a small Hermitian encoding may vary over frequency bins
while sharing each block across the other image axes. The rule reads
the packed axis and trailing weight strides. It has no acquisition
name, field count or spatial dimensionality requirement.

## Eligibility and recovery

For `A = U M V` with unitary U and V, put `q = V x`. Then

    ‖A x − b‖² + d² ‖x‖² = ‖M q − Uᴴ b‖² + d² ‖q‖².

The identity holds even when M varies along transformed axes. Each
coordinate outside the mixing axis defines a separate system with
local matrix B. Reconstruct the lower triangle by conjugation and
require a real diagonal, since the packed operator supplies its own
adjoint. The objective uses B as the **encoding**. The system to solve
is `(Bᴴ B + d² I) q = Bᴴ (Uᴴ b)` per block, even for an indefinite B.
The positive shift gives a unique solution. Recover `x = Vᴴ q`.
Passing a previously formed normal in place of the encoding changes
the objective.

The direct path reuses the native dense block solver, its weak-shift
and precision checks, and final verification of the **original packed**
normal residual. Complex128 tests construct a spatial Fourier
reference and check the primal, data JVP and VJP, mixed derivatives
and Hessian products. Implicit data derivatives use double factors.
A change to the packed source invalidates saved sensitivities.
For a [batch of acquisitions](mix-acquisitions.md), preserve packing as
the mixing axis moves and verify every result separately. Detect a
materialized broadcast that differs from its compact source before
selecting a joint or independent solve. This check also covers dense
CPU Mix. A single global triangle stays matrix-free even in a batch.

## Cost and controls

For field count n and K distinct matrices, direct setup charges
`K n² sizeof(weight)` additional bytes before unpacking. The matrix
expansion preserves structural broadcasts. Factor and vector panels
are tiled separately. All distinct local matrices must fit together.
The implementation never expands a single global packed matrix.
Operator scratch and process overhead remain outside the solver budget.

* Automatic latency selection may use direct factors. A tight budget can
  reduce the tile or keep the original packed operator for iteration.
* Pinning direct or its factor precision requires that reduction to
  fit and pass its checks. Pinning CG, LSQR or LSMR skips expansion.
  Memory priority favors CG in automatic mode.
* `mr.tune_solve` can compare eligible choices and export a policy.
  Replay fingerprints the packed representation. The lower-level
  `least_squares` API supports iteration on these packed operators.
  Budgeted direct expansion is confined to `mr.solve`.

Only fixed float32 or complex64 packed weights in ordinary storage
are admitted. Indexed places, runs, mirrored layouts, trainable
triangles and additional coupled factors require separate arguments.

## CPU development comparison

Run `python src/tests/bench_packed_solve.py` with native CPU libraries.
The synthetic case has four fields, 64 × 64 sites, 64 distinct
Hermitian blocks, damping 0.15 and relative normal tolerance 1e-5.
The table reports one thread, one warmup, then seven rounds in shuffled
order on a shared CPU. Each call includes validation, expansion if
needed, factorization or iteration, and residual checking. Image error
is relative to independent complex128 local solves.

| Requested | Selected | Median ms | Iterations | Planned bytes | Relative normal residual | Relative image error |
|---|---|---:|---:|---:|---:|---:|
| Auto | Direct, double | 45.64 | 0 | 1,728,512 | 1.04e-7 | 2.53e-8 |
| CG | CG | 203.35 | 100 | 655,360 | 3.58e-6 | 2.64e-5 |
| LSQR | LSQR | 229.18 | 92 | 786,432 | 9.04e-6 | 6.94e-5 |
| LSMR | LSMR | 215.58 | 84 | 917,504 | 8.90e-6 | 2.56e-4 |

The direct choice spent more solver memory and was faster here.
Absolute timings depend on CPU contention. This example does not
establish a universal crossover. See
[`test_problem_packed.py`](../../src/tests/test_problem_packed.py) for
independent reference, pin, replay and one-byte budget boundary checks.
