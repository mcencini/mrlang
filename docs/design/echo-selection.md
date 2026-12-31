# Choosing inner solves for joint Look-Locker fitting

The [CPU comparison](data/echo-selection.jsonl) uses public `mr.solve`
inside a fixed eight-step Gauss–Newton fit. The caller still chooses
the nonlinear model, update rule and stationary derivative contract.
Only the linearized solves have automatic dispatch.

## Same objective and coordinates

Fit the real rate and both complex amplitudes of the
[noisy Look-Locker phantom](echo-integration.md). The regular case uses
the original eight times and λ = 1.5. A second synthetic acquisition uses
0.18 times the sample times, λ = 0.01, both amplitudes from the prior,
a rate 0.04 above the prior and complex noise of scale 0.001. The shorter
train makes the late amplitude and rate harder to distinguish. Maximum
initial voxel condition numbers of JᵀJ + λI are 4.75 and 645.

With model F, current maps x, prior p and Jacobian J, solve for
u = x_next − p. The objective at each step is

```text
½ ‖J u − (y − F(x) + J(x − p))‖² + ½ λ ‖u‖².
```

This keeps the penalty at the original prior even after moving away
from it. Five constant image directions through `LookLocker.linearize`
give the full local columns because voxels are independent here.
Stack real and imaginary echoes to represent each voxel by a real
16 × 5 `Mix`. Pass √λ as least-squares damping. Complex storage is
convenient for the solver. The unique solution must have zero imaginary
part, checked before unpacking. This construction requires independent
voxels and a real rate prior. It excludes spatial coupling and smoothing.

The manual and custom routes use the original operator products and
up to seven CG steps per update. Manual uses full precision throughout.
Custom uses four BF16-coefficient updates followed by four full-precision
updates. Pinned direct (double factors), pinned CG and both automatic
routes use the local representation with accuracy 1e−6, check interval 1
and limit 100. Every accepted local solve must converge. The tight
automatic route caps **inner solver state** at 72 KiB (288 bytes per
voxel). This excludes the caller's model, observations, Jacobian
construction and derivative graph. A direct pin at that budget raises
a memory error.

All routes attach `implicit_echo_fit` to a detached candidate and require
the same stationarity and full Hessian checks. The derivatives are those
of the local stationary fit. The discrete decisions and finite search
steps lie outside that derivative. Compare all maps, the penalty
derivative of mean rate and its mixed derivative with respect to the
eight times against independent complex128 amplitude elimination and
scalar Newton refits. Also check the gradient of the original objective
in double precision. Tests include a four-corner mixed difference on
the short train, the shifted normal equation away from the prior,
and refusals for nonstationarity and an excessive Hessian condition.

## CPU development results

One shared host, CPU 4, one thread, PyTorch 2.16.0+cpu, local development
solver libraries and CPU JIT. Each case uses a 16 × 16 grid. Record the
first acquisition separately, then rotate policy order across six more
matched noise realizations. These medians in milliseconds include model
setup, linearizations, packing, solver retries and stationary attachment
in the fit column. Derivatives include both reverse products. The total
is the median of paired sums. Data synthesis, reference and allocation
profiling are outside the timings.

| Policy | Regular fit | Derivatives | Total | Short fit | Derivatives | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Manual | 81.8 | 36.8 | 119.8 | 92.6 | 46.2 | 142.6 |
| Custom | 57.7 | 33.4 | 91.1 | 69.5 | 34.9 | 111.9 |
| Direct pin | 120.6 | 36.2 | 156.7 | 129.9 | 34.9 | 162.3 |
| CG pin | 96.2 | 40.0 | 136.1 | 122.5 | 38.4 | 167.1 |
| Automatic | 129.7 | 40.2 | 177.5 | 161.9 | 38.8 | 202.8 |
| Automatic, tight | 105.8 | 36.4 | 143.9 | 117.6 | 37.4 | 154.2 |

The custom route won both cases. Uncapped automatic chose single direct
on 55 of 56 regular steps and double on the remaining step. All 56
short-train attempts rejected single on local image error and retried
in double. Pinning double avoided those repeated attempts. Tight
automatic took CG on every step. The records count products for the
accepted inner method only and report refusals separately. The highest
planned direct state was 1,564,672 bytes. A separate replay traced
860,276 peak live PyTorch tensor bytes during each full program.
Planned workspace estimates and traced tensor allocations have different
coverage. Neither is whole-process peak memory.

Across all 84 fits, maximum voxel gradient norm was below 1.80e−6 and
relative errors were below 1.64e−7 for the maps, 9.86e−6 for the penalty
derivative and 4.27e−6 for the mixed derivative. The independent
reference passed a 1e−11 stationarity bound. Timing differences on
this small shared CPU run do not establish a general crossover.

With native CPU solvers, compiler and the PyTorch CPU profiler available,
run from the repository root on an available core.

```sh
export MRLANG_JIT=1 MRLANG_WISDOM=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 4 python -m bench.echo_selection
python -m pytest -q bench/test_echo_selection.py bench/test_echo_integration.py
```

## Avoiding repeated precision failures

The table above is the baseline before the following change. The
single-factor check in `runtime/small.h` requires the local residual
norm divided by the solution norm to stay below λ tol / (1 + tol).
The input to the policy is the positive damping d, so λ = d². When
there are at least 32 independent dense matrices and room for either
factor precision, inspect the largest squared column norm of the
first matrix. If that times FP32 epsilon already exceeds the target,
start in double. This is a risk estimate. It can miss bad matrices
and can reject a viable single path. Explicit single pins, packed
triangles and panels where only single fits bypass this screen.
The actual residual and numerical checks still apply.

[Repeat measurements](data/echo-selection-guard.jsonl) use the same
driver. All 56 short-train steps started in double, saving 56 rejected
single attempts. The regular example kept all 55 single successes
and needed one numerical retry. The largest map, penalty and mixed
errors stayed below 1.64e−7, 9.86e−6 and 4.27e−6 respectively.

| Median total ms | Manual | Custom | Direct pin | CG pin | Auto | Auto tight |
|---|---:|---:|---:|---:|---:|---:|
| Regular | 87.2 | 70.5 | 117.1 | 102.2 | 121.3 | 113.7 |
| Short train | 85.4 | 76.9 | 125.5 | 118.2 | 121.8 | 122.1 |

The custom route remains fastest. Host timing also changed for unchanged
methods between runs. The count of avoided solves is a direct comparison.
These separate measurements cannot isolate a wall-time speedup.
