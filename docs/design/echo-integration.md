# Stationary Look-Locker fit on CPU

The [paired records](data/echo-integration.jsonl) cover a noisy 32²
inversion-recovery image. Eight nonuniform sample times span 0.04 to
2.6 seconds. A two-tissue phantom has a varying real apparent rate and
two complex amplitudes with different phase gradients. Generate
observations in complex128 from the inversion-recovery equation with
seeded complex noise, then round the data and the independent prior once
to complex64. Both programs minimize

```text
½ ‖b − (b + m) exp(−t R) − y‖² + ½ λ ‖(R,b,m) − x₀‖²,  λ = 1.5.
```

The loss is the mean fitted rate R. Hold data and prior fixed, differentiate
the loss by λ, then differentiate that scalar by all eight sample times.
Both programs use [implicit_echo_fit](implicit-echo.md) on the detached
candidate, including curvature from the remaining misfit. These are local
stationary derivatives. The derivative excludes the iterative search and
the rounding of stored Jacobian coefficients.

## Paired programs

Each fit starts from the same prior and takes eight full Gauss–Newton
steps with up to seven CG iterations each. A separate native counter
check on the first input recorded eight solves and 56 CG steps for
each route. The full route uses `LookLocker.linearize` in complex64 and
`mr.cg`. The mixed route starts with four steps of `mr.gauss_newton`
using BF16 Jacobian coefficients. It continues with four full-precision
steps. Corrections keep the penalty centered on the original prior.
Both routes end with the same stationarity and local Hessian checks.

For each acquisition an independent complex128 calculation eliminates
both amplitudes by a regularized two-column solve at each voxel. Six
scalar Newton updates use the Schur complement of the full Hessian.
At the resulting detached root two differentiable Newton updates recover
first and second derivatives since the Newton map has zero derivative
in the state there. A separate test checks a mixed direction using
centered differences of four independent refits.

Check stationarity in all original map coordinates by differentiation of
the original objective in double precision. The maximum gradient norm
over voxels must be below 1e−11 for the reference and at most 1e−5
for each candidate. Require relative map error at most 1e−5, relative
first and mixed derivative errors at most 5e−4, and relative data
misfit above 1%. All relative errors use Euclidean norms.

## Reproduction

From the repository root with native CPU libraries and PyTorch's CPU
allocation profiler available, run each benchmark in a fresh process.

```sh
python -m bench.echo_integration
python -m bench.echo_integration --mixed-first
python -m pytest -q bench/test_echo_integration.py src/tests/test_looklocker_fits.py
```

One CPU thread, PyTorch 2.16.0+cpu, MRLang sources at 0afbda39.
Construction measures the phantom, prior and first acquisition after
imports. The first call includes lazy initialization. Each timed call
includes model construction, candidate fitting, acceptance, and both
derivatives. Six subsequent acquisitions use seeds 295 through 300.
Alternate the order within each pair. The second process reverses the
first caller. Reference checks are untimed. No planning or tuning runs.

## Results

The recorded runs were pinned to logical CPU 0 on a shared machine.
The first-call column reports only the first method in each process.
Both warm columns give medians in milliseconds.

| First method | Setup ms | First call ms | Full warm ms | Mixed warm ms | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| Full | 8.50 | 2583 | 121.99 | 130.39 | 338.18 |
| Mixed | 7.13 | 2164 | 109.34 | 100.37 | 337.87 |

The mixed route won six of twelve warm pairs. The faster median changed
with run order. Both routes peaked at 3.28 MiB in a separate replay
of the final acquisition. For this workload the evidence supports
neither a consistent speed advantage nor a lower peak from switching
precision. The routes also differ in how the outer loop runs.

The 128 MiB comparison allowance applies to the measured peak increase
in live CPU tensor bytes during the profiled replay. Sum the signed CPU
allocation events from PyTorch's Kineto profiler in time order and take
the largest prefix sum. This excludes preexisting inputs, allocations
outside the tracked allocator and any memory still held by the allocator
after tensor release. This is a retrospective check. Linux peak RSS
covers the entire process through validation, before profiling.

| Method | Max stationarity norm | Relative map error | Relative λ derivative error | Relative mixed error |
|---|---:|---:|---:|---:|
| Full | 1.20e−6 | 3.89e−8 | 2.72e−7 | 8.83e−8 |
| Mixed | 1.24e−6 | 4.10e−8 | 1.12e−7 | 5.97e−8 |

These are upper bounds rounded up over the seven acquisitions. Relative
data misfit stayed between 7.49% and 7.52%. On the last acquisition
eight compact steps without correction left a stationarity norm of
5.49e−4. The implicit fit rejected that proposal. Four full-precision
corrections were sufficient on these inputs. The example uses a fixed
switch point and a stable local branch without an encoding or temporal
basis. It provides no general convergence or precision policy.
