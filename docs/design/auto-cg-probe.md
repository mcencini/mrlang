# When does a circulant pay for one CG solve?

This [CPU probe](../../src/tests/bench_auto_cg.py) starts #259 with
one user-specified system and algorithm. The only choice is whether
to build a circulant. A fresh call to the existing ADMM helper
`_precond.chosen` accounts for problem structure, iterations and
available memory. No change to public CG or its defaults.

## Eligibility

Construct the normal from the encoding and require a positive finite
shift in the normal FP32 range. For an exact AᴴA this gives a unique
solution. The shift is supplied by the experiment. Never insert one
to make preconditioning eligible. With A = [1 0] and b = (1,0),
one CG step from zero returns (1,0). Using the positive definite
inverse preconditioner [[2,1],[1,2]] gives (1,0.5). Both residuals vanish.
A singular problem therefore needs more information about which
solution the caller intended.

This probe assumes the encoding implements the intended normal to
sufficient accuracy. A positive shift alone cannot certify a perturbed
or [quantized normal](toeplitz-int8.md). Arbitrary user operators,
trained parameters and differentiation through the policy remain open.

## One CPU worker

Use 64 by 64 images, six smooth coil maps, a shift of 0.001 times
the estimated largest eigenvalue, up to 300 iterations and tolerance
1e-5. Warm each method once and alternate order across three measured
pairs. Total time includes proposal and setup. Recompute the relative
residual of the original shifted system independently after each solve.
Suppress speedups unless every run reaches tolerance.

| Input | Plain ms | Proposed ms | Setup ms | Spectrum KiB | Largest residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full grid | 3.43 | 3.74 | 0.20 | 0 | 1.26e-7 |
| Spiral | 40.77 | 35.17 | 13.00 | 16 | 7.62e-6 |
| Radial | 54.17 | 42.89 | 14.13 | 16 | 6.85e-6 |
| Three coefficients | 208.19 | 157.53 | 29.60 | 96 | 8.70e-6 |

The proposal declined on the full grid and still cost time to check.
On the other three examples the median ratio ranged from 1.16 to 1.32.
The last solutions differed by up to 0.123% in relative norm despite
meeting the same residual threshold. Spectrum size excludes temporary
storage and the extra CG vector. Peak memory, cross-machine timing,
accuracy over a wider distribution and end-to-end derivatives still
need measurement before adopting any automatic policy.

[Samples](data/auto-cg-probe.jsonl) used 262cde15 Python with the
existing Cloud CPU modules including the 83757ef8 lines build. These
short timings on a shared host are exploratory. With a CPU build and
the Python package on the path, run from the root with wisdom off.

```sh
MRLANG_WISDOM=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python src/tests/bench_auto_cg.py
python -m pytest -q src/tests/test_auto_cg_probe.py
```

## Does the choice survive a change of shift?

On the same four inputs, sweep the shift from 0.0001 to 10 times the
estimated largest eigenvalue. The original proposal pays setup at every
shift on all three non-Cartesian problems. At ratios 0.1 and above this
took over 25% longer than plain CG on all nine comparisons.

Test one cheap screen. When the structural and iteration guards allow
setup, apply the normal N once to the right side b and compute
`q = Re(bᴴNb) / (bᴴb)`. Skip the circulant when
`sqrt(1 + q / lam)` is below the existing minimum iteration count for
setup (10). This is a heuristic motivated by the square root of the
condition number in the CG convergence estimate. A single direction
can miss large eigenvalues. The estimate neither guarantees convergence
nor changes the requested stopping criterion. The shift sweep informed
the heuristic, so these are exploratory results.

| Relative shift | Spiral | Radial | Basis |
| --- | ---: | ---: | ---: |
| 0.0001 | 1.25 / 1.38 | 1.48 / 1.25 | 1.74 / 1.82 |
| 0.001 | 0.98 / 1.34 | 1.24 / 1.34 | 1.45 / 1.18 |
| 0.01 | 1.00 / 1.04 | 1.14 / 0.96 | 0.99 / 0.91 |
| 0.1 | 0.59 / 0.91 | 0.51 / 1.17 | 0.55 / 0.92 |
| 1 | 0.21 / 0.72 | 0.39 / 0.79 | 0.63 / 0.89 |
| 10 | 0.32 / 0.79 | 0.31 / 0.94 | 0.40 / 0.75 |

Each pair shows plain time divided by total time for the original
proposal and screened proposal respectively. Each has its own plain
control. Medians include setup and the extra product. All measured
residuals passed. Both skip the grid, where even the identical solver
varied appreciably in these short timings. The screen chose the
circulant for the first two ratios alone and reduced slowdowns over
25% from nine to four of the 18 cases above. The extra product can
itself cost too much on easy solves. Keep this policy experimental.

[Raw pairs](data/cg-shift.jsonl) used the same Cloud CPU modules,
one worker pinned to core 3 and Python from dc9b70d5. Run
`python src/tests/bench_cg_shift.py` with the environment above.

## Reusing a scale already used to set the shift

The [scale experiment](../../src/tests/bench_cg_scale.py) asks how much
the extra normal product costs. All four inputs already estimate the
largest eigenvalue of the same unshifted normal with `mr.max_eig` to
set the shift. Give this estimate `top` to a second screen. It declines
setup when `lam >= top / 10²`, using the same minimum iteration count
as above. Below that cutoff it consults the original proposal, including
the shift, structure, iteration and memory guards. An invalid scale
cannot authorize setup. The policy never applies the normal to estimate
spread. It does not change the supplied shift.

This rule is specific to a scale already available for the **same**
normal. Neither a stale estimate after changing the encoding nor a
power iteration paid for just to make this choice was tested. The
cutoff uses the scale ratio directly, omitting the additive one in the
sampled screen. It was chosen with the earlier sweep in view. A dominant
eigenvalue may be irrelevant to a particular right side, and near
the cutoff the two rules can disagree.

Warm each method once. Run plain CG and both screens in all six orders
per case, measuring setup and solve together. Divide each round's
plain time by each screened time and take the median across rounds,
then the median across cases in each row. This paired statistic differs
from the ratio of medians above. Setup columns are medians of the
individual setup times in each group.

| Cases | Count | Plain / sampled | Plain / supplied | Sampled setup ms | Supplied setup ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full grid, all shifts | 6 | 0.87 | 0.97 | 0.236 | 0.009 |
| Non-Cartesian, ratios 0.0001 and 0.001 | 6 | 1.30 | 1.41 | 23.41 | 17.13 |
| Non-Cartesian, ratios 0.01 through 10 | 12 | 0.89 | 1.04 | 3.336 | 0.013 |

Both screens built a circulant only in the middle row. On the last
row the median of the 72 direct sampled / supplied time ratios was
1.14. Both ran plain CG after screening, so departures of the supplied
ratio from one illustrate timing noise. The measured saving is in
selection overhead. These cases provide no evidence that one screen
selects a better preconditioner.

All 432 timed solves met the original residual tolerance of 1e-5 with
a maximum relative residual of 9.494e-6. The largest relative solution
difference from the paired plain solve was 0.788%. The experiment
withholds both speedups for a case if any measured solve misses.
[Raw rounds](data/cg-scale.jsonl) used Python from 3afb2c64 plus the
probe, the same Cloud CPU modules and one worker pinned to CPU 3.
Reproduce from the root with the CPU build on the path.

```sh
MRLANG_WISDOM=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 3 python src/tests/bench_cg_scale.py
python -m pytest -q src/tests/test_auto_cg_probe.py
```

## Planning a single CPU CG solve

[`mr.cg_plan`](../../src/mrlang/_precond.py) separates a request
to choose a preconditioner from the public solver. Supply an encoding
A, the fixed right side b and the exact settings of the upcoming call.
For a direct NUFFT, also pass `top`, a Python estimate of the largest
eigenvalue already available for this same A.N. Cartesian planning
needs no scale estimate.
Keep the encoding and its tensors fixed between planning and solving.

```python
import mrlang as mr

settings = dict(lam=lam, iters=iters)
plan = mr.cg_plan(A, b, precond="auto", **settings)
print(plan.eligible, plan.reason)
x = mr.cg(plan.normal, b, precond=plan.precond, tol=tol, **settings)
residual = A.H(A(x)) + lam * x - b
if not residual.norm() <= tol * b.norm():
    raise RuntimeError("missed original equation tolerance")
```

Only the planner accepts this request. A default, explicit
`None` or supplied operator passes through unchanged. A spelling error
raises. `eligible` records successful automatic setup. Declining an
automatic request returns the same A.N and no preconditioner. The
automatic circulant spends its spectrum on the inverse during binding,
so this plan is for **one solve**. It delegates no choice of solver,
shift, tolerance, initial state or iteration cap.

### Direct NUFFT circulant

The [normal facts](weighted-normal-facts.md) used here are narrow.
Accept a direct forward NUFFT (`toeplitz=False`), optionally after
coil multiplication, with no coefficient basis or extra batch axes.
Verify the forward factors in A.N are the same handles as in A and
that every reverse factor is its adjoint partner. For exact arithmetic
the resulting quadratic form is ‖Ax‖² + λ‖x‖², strictly positive for
nonzero x and positive λ. This argument needs no full-rank assumption.
Stored Toeplitz normals, including float32 approximations, have no such
factor check here. Neither a square operator nor a spectral estimate
proves the sign. Numerical adjoint error, conditioning and convergence
remain separate concerns.

Automatic setup requires one fixed complex64 CPU image with finite
nonzero norm, finite CPU factors at single precision, and shift and
scale in the positive FP32 normal range. The supplied-scale screen
above runs before circulant construction. Existing size, iteration and
memory guards still apply. The plan checks the scalar spectrum and
bounds both its floored denominator and its reciprocal in the normal
FP32 range. It never silently lifts a shift or calculates a new scale.

[CPU tests](../../src/tests/test_cg_plan.py) check the original residual
using A.H(A(x)) on direct radial and six-coil radial data. The earlier
timing tables used default normals. They do not measure performance
of this restricted plan, which also scans inputs for finiteness.

### Cartesian SENSE Jacobi

For A = D F C with coil expansion C, a unitary FFT F on every spatial
axis and sample weights D, every entry in each coil's Fourier matrix
has squared magnitude 1/n. Thus the diagonal of AᴴA + λI is

    h[j] = λ + Σ_c |C[c,j]|² mean_k |D[c,k]|².

A positive shift makes 1/h a positive definite diagonal preconditioner.
The plan checks that A.N still contains the original forward factors and
their adjoint partners. A rewritten normal such as one with complex
weights already combined into a single power diagonal can be refused.
The calculation uses fixed single-precision CPU factors and accumulates
one coil at a time in double precision. It checks the shifted range
before rounding the inverse to one real FP32 image.

The planner requires at least 4,096 image elements, ten requested
iterations, spare storage for four complex images and a budget of at
least sixteen. These are setup guards, with no bound on total process
memory. The ratio max(h)/min(h) is a lower bound on the spectral
condition number by the coordinate Rayleigh quotients. The planner
declines ratios below ten. This threshold is a heuristic. Large
diagonal variation alone does not guarantee faster convergence or
a reduction in total cost.

Run `PYTHONPATH=src taskset -c 2 python src/tests/bench_cg_jacobi.py`
for six smooth normalized coil maps under an irregular 70% Bernoulli
mask. The gain ramp multiplies all maps from 0.05 to 1 across the
image, moving the shifted diagonal ratio from 1 to about 148.
The shift was 0.003 with tolerance 3e-6 and 300 steps allowed.
Eight paired rounds after warmup alternated order on one pinned
Xeon Platinum 8573C thread with a focused CPU build, JIT enabled
and PyTorch 2.16.0+cpu. Times are medians in ms on a shared host.
Both totals include planning. Caps give the first multiple of the
five-step check interval reproducing the returned image bit for bit
on a separate replay, an indirect measure of iteration count.

| Grid | Maps | Automatic choice | Auto setup | Plain total | Auto total | Plain / auto caps |
|---|---|---|---:|---:|---:|---:|
| 64² | Normalized | None | 1.51 | 6.73 | 7.00 | 30 / 30 |
| 64² | Ramp | Jacobi | 1.46 | 12.52 | 7.07 | 65 / 25 |
| 128² | Normalized | None | 2.13 | 24.08 | 23.11 | 35 / 35 |
| 128² | Ramp | Jacobi | 3.03 | 45.87 | 25.66 | 70 / 30 |

All independently recomputed relative residuals were below 2.81e-6.
The normalized cases paid setup time and ran identical CG algorithms.
Their timing differences illustrate host variation.
