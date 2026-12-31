# Adaptive CPU precision for proximal and nonlinear fits

The [opt-in controllers](../../src/mrlang/_adaptive_stages.py) change
storage for selected normal products and check the original problem.
Each returns `.x`, `.residual` and `.stages`. A stage records storage,
normal perturbation bound, checked residual, decision and number of
solver normal calls in that stage. The counts exclude separate verification
products and subsequent derivatives. `precision="full"` keeps the
reference coefficients throughout. Existing solver entry points and
defaults stay unchanged.

## Sparse voxelwise mixtures

```python
problem = mr.LeastSquares(mr.Mix(weights, image_shape), data, damp=0.5)
fit = mr.adaptive_proximal(problem, method="admm", weight=0.1)
```

Choose `"admm"` or `"fista"` for a fixed dense axis-zero real FP32
voxelwise matrix A and complex64 CPU observations y. Let μ = damp² > 0
and α = weight > 0. Both methods minimize

```text
½ ‖A x − y‖² + ½ μ ‖x‖² + α ‖x‖₁.
```

The generated normal reads one shared matrix twice. A BF16 proposal
must reduce storage and have a normal perturbation bound δ ≤ μ/2.
Use step τ = 0.95 divided by the largest squared block Frobenius norm
plus 1.5μ, with the whole sum in the denominator. This covers the
compact normal as well. FISTA uses the published momentum and ADMM
uses the geometric mean of the lower and upper curvature bounds as ρ.
ADMM uses at most twelve CG iterations per image update.

After each compact window of `check` outer iterations, measure the
original optimality residual in complex128. With
z = x − τ(Aᴴ(Ax − y) + μx) and P complex soft thresholding at τα,
the residual is ‖x − P(z)‖ / (τ ‖Aᴴy‖), using the FP32 normal minimum
as denominator floor for ‖Aᴴy‖. A stalled proposal is discarded.
Once the unnormalized gradient mapping norm reaches δ ‖x‖, switch
to the original normal. A restart passes the current image and
resets momentum or split state. Reserve at least one window for
reference correction if a compact window runs. Both phases together
use at most `iters` outer iterations. Refuse an unmet tolerance.

Untracked data may finish on the compact proposal after passing
the original check. Data derivatives require the original final solve.
With the original smooth Hessian bounded below by μ and above by 1/τ,
the distance to the unique solution is bounded in exact arithmetic
by ‖x − P(z)‖ / (τ μ). Since the argument z is nonexpansive in x,
refuse derivatives if any threshold margin is within that distance
plus a roundoff allowance. The numerical test cannot prove a machine
error bound. The existing ADMM and FISTA implicit rules differentiate
the stationary solution with respect to the data. The encoding,
penalty and L1 weight are fixed.

## Joint Look-Locker fit

```python
fit = mr.adaptive_echo_fit(mr.LookLocker(times, prior.shape[1:]),
                           data, prior, lam=1.5)
```

This fits one complex64 CPU image without interpolation or a basis.
Keep the [original quadratic penalty](echo-integration.md) at the
supplied prior throughout. Compute the original gradient and its maximum
voxel norm divided locally by max(1, ‖x‖). Let η be the smaller of 0.25
and the current residual divided by the initial one. Both Jacobian
bindings share a linearization. A compact normal must cost less storage
and have perturbation at most ηλ. Check the proposed CG update against
the original shifted Gauss–Newton equation at relative tolerance η.
Also require decrease in the original objective evaluated in complex128.
If either check fails, retry from the same point in full precision.
For reference steps require a reduced linear residual and objective
decrease. A failed reference step or an unmet final tolerance raises.

Once the gradient test passes, [implicit_echo_fit](implicit-echo.md)
checks local stationarity and the full Hessian. Derivatives include
residual curvature and the penalty center. These are local stationary
contracts. Neither controller differentiates precision decisions or the
finite search. Use the existing unrolled methods for algorithm derivatives.

## Cost screen and observations

The [coefficient traffic model](operator-precision.md#accounting-for-reuse)
charges BF16 conversion and the perturbation scan against repeated
reads. The original matrix must remain available either way. Require
the compact setup plus two compact reads per normal to cost less than
the reference reads alone. Use the compact window length for the
proximal estimate and the CG limit for the first echo proposal.
Too few actual normal calls in an accepted echo proposal suppress
later compact attempts. This models coefficient traffic, excluding
solver-state traffic, launch overhead and timing variation.

[Matched measurements](data/adaptive-stages.jsonl) include setup,
verification and derivatives. Entries are median milliseconds over
four warmed pairs in alternating order after one initial pair. The
shared host ran one CPU thread per process. Changes of timing order
at this scale do not establish a general speed advantage.

| Problem | Full | Adaptive | Adaptive coefficient sequence |
|---|---:|---:|---|
| FISTA | 33.39 | 32.74 | 10 BF16 calls, 51 FP32 |
| ADMM | 61.28 | 61.87 | 26 BF16 calls, 69 FP32 |
| Look-Locker | 118.80 | 101.05 | 2 compact steps, 5 full |
| Short echo train | 71.76 | 76.91 | All 3 steps full |

On the 16 × 16 two-component mixture each voxel's WᵀW is scalar times
identity. A complex128 closed form soft-thresholds Wᵀy and divides by
that scalar plus μ. Relative image and data pullback errors were below
1.30e−7. For two [8 × 8 echo cases](echo-selection.md), independent
complex128 amplitude elimination and scalar Newton refits gave relative
errors below 1.06e−7 in fitted maps, 3.61e−5 in the penalty derivative
of mean rate and 5.86e−7 in its mixed derivative by time. Tests also
exercise the data JVP, ambiguous active sets, nonconvergence, stalled
compact proposals and full-precision retries.

```sh
export MRLANG_JIT=0 MRLANG_WISDOM=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 4 python -m bench.adaptive_stages
taskset -c 4 python -m pytest -q bench/test_adaptive_stages.py
```
