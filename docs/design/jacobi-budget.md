# Optional Cartesian Jacobi in mr.solve

For joint factor precision, preconditioning and solver trials under a common
budget, see [CPU integration and acceptance](cpu-integration.md).

`mr.solve(problem, precond="auto")` lets the CPU planner consider
Jacobi scaling for CG, LSQR or LSMR. Omit the option or pass
`precond=None` to keep iteration unscaled. To require a scaled
solve, pin both choices, for example
`mr.solve(problem, method="lsmr", precond="jacobi")`. A required
preconditioner that fails a guard raises. With automatic selection a
direct reduction still takes priority. Explicit direct and factor
precision pins conflict with preconditioning, as does `implicit=True`.
For a custom
preconditioner use the existing `mr.cg` interface.

This is for a fixed, positively damped Cartesian SENSE encoding with
full spatial FFT axes. It delegates to `mr.cg_plan` with the original
image RHS and shift. That plan checks the paired normal, full-precision
factors, setup space, image size, iteration cap, diagonal spread and
inverse range. Even a mathematically equivalent rewrite may remove the
explicit pairing evidence. Inspect `fit.refusals` for a decline. A
declined automatic plan leaves the method unchanged and includes any extra setup adjoint
in `fit.result.adjoint_calls`. Memory optimization skips setup. The
selected plan appears in `fit.result.reason`.

## Objective and stopping

For coil maps C and sampling weights W, the shifted normal diagonal is

```text
D(x) = damp² + sum_c |C_c(x)|² mean_k |W_c(k)|² .
```

All entries of a spatial unitary Fourier matrix have equal magnitude.
The existing plan supplies the positive inverse diagonal. With
S = D^(-1/2), write x = S y and apply the existing native counted CG
to the adjoint pair of the stacked operator y ↦ (A S y, damp S y) with RHS
S Aᴴ b. The damping row scales too. A scalar ridge on y would change
the solution. The stacked operator uses the encoding and its adjoint
without building the full normal matrix.

For LSQR and LSMR the native bidiagonalization directly uses the same
stacked operator and its adjoint, with data (b, 0). Its scalar damping
argument is zero since the stack already includes the full penalty.
The reported forward and adjoint counts include the original-equation
checks, the initial adjoint and the native loop's residual checks.

If g is the original normal residual, the transformed residual is S g.
Request a relative tolerance of
`accuracy * min(S) * ||Aᴴ b|| / ||S Aᴴ b||` in transformed coordinates
because `||g|| <= ||S g|| / min(S)`. Native CG applies its usual
rounding margin and precision floor. Recompute both residuals after
undoing the scaling. Failure of the original normal test raises without
restarting or spending another iteration budget. Scaling changes the
iteration trace. This path supplies no derivative rule.

For image and data bytes I and B, reserve one RHS during setup and
require room for the existing 16-image setup guard. Model the iteration
as 8I + 2B for four CG vectors, scales, intermediate images and the
augmented data workspace. The plan requires the larger of that and
17I. For LSQR and LSMR replace the CG iteration estimate with
4I or 5I for image vectors, 3(B + I) for the padded input and two
data vectors, and 4I for scales, setup RHS and intermediates.
Operator scratch, library buffers and caller-owned data are outside
this solver estimate. This is a conservative planning target, not RSS.

## Reproduction on a shared CPU

Run from the root with a matching CPU build, one worker and the test
helpers on PYTHONPATH. These synthetic cases use six smooth coils with
a 20-fold sensitivity ramp and an irregular seeded Cartesian mask.

```sh
PYTHONPATH=src:src/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
MRLANG_WISDOM=0 MRLANG_JIT=0 taskset -c 0 python - <<'PY'
import statistics
import time
import mrlang as mr
import torch
from test_cg_plan import cartesian
from test_precond import disc

torch.set_num_threads(1)
for n in (64, 128):
    a = cartesian(n=n)
    task = mr.LeastSquares(a, a(disc(n)), 0.003**0.5)
    times = {None: [], "auto": []}
    for i in range(10):
        for key in list(times)[::1 if i % 2 else -1]:
            start = time.perf_counter()
            fit = mr.solve(task, precond=key)
            elapsed = time.perf_counter() - start
            if i >= 2:
                times[key].append(1000 * elapsed)
            if i == 9:
                r = fit.result
                print(n, key, r.iterations, fit.peak_planned_bytes,
                      statistics.median(times[key]),
                      r.normal_residual / r.initial_normal_residual)
PY
```

Xeon Platinum 8573C, torch 2.16.0+cpu, eight alternating pairs after
two warmup pairs. Medians include setup and the original residual check.

| Grid | CG scaling | Steps | Planned KiB | Median ms | Relative normal residual |
|---|---|---:|---:|---:|---:|
| 64² | None | 60 | 320 | 23.11 | 4.54e-6 |
| 64² | Jacobi | 25 | 640 | 23.17 | 2.80e-6 |
| 128² | None | 65 | 1280 | 97.69 | 3.02e-6 |
| 128² | Jacobi | 30 | 2560 | 66.45 | 1.89e-6 |

The 64² medians were effectively tied. Jacobi won all eight 128² pairs
while doubling modeled storage. These two examples cannot predict a
crossover. [Tests](../../src/tests/test_problem_jacobi.py) independently
recompute the damped normal with complex128 torch FFTs and cover declined
plans, mutable factors, pins, tight budgets and injected residual failure.


## Scaled bidiagonalization

On the same six-coil example, eight alternating pairs after two warmup
pairs gave these medians with one CPU worker, accuracy 1e-5 and check
interval five. Use `method="lsqr"` or `method="lsmr"` in the loop
above and compare `precond=None` with `precond="jacobi"`.

| Grid | Method | Steps plain / scaled | ms plain / scaled | Scaled relative normal residual |
|---|---|---:|---:|---:|
| 64² | LSQR | 55 / 25 | 13.34 / 15.62 | 2.80e-6 |
| 64² | LSMR | 50 / 25 | 12.98 / 13.34 | 1.94e-6 |
| 128² | LSQR | 60 / 25 | 59.81 / 41.57 | 5.71e-6 |
| 128² | LSMR | 50 / 25 | 51.95 / 42.63 | 3.76e-6 |

The final column uses an independent complex128 Fourier calculation.
Fewer iterations did not cover setup and augmented operator costs at
64². At 128² scaling won eight LSQR pairs and seven LSMR pairs.
The crossover depends on the data, machine and encoding.
