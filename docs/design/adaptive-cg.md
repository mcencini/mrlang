# Adaptive CG for CPU SENSE

`mr.adaptive_cg` solves the original damped problem. It can round maps in
a correction, use FP32 arithmetic in generated CPU passes, and switch to
FP64 CG if the corrections stall. Each proposed image is checked in
complex128 using the supplied maps. Ordinary `mr.solve` and `mr.cg` are
unchanged.

```python
import mrlang as mr

A = mr.Sense(maps, mask=mask)
problem = mr.LeastSquares(A, data, damp=0.5)
fit = mr.adaptive_cg(problem, accuracy=1e-8, image_accuracy=1e-4, iters=100)
print(fit.relative_residual, fit.image_bound)
for step in fit.corrections:
    print(step.map_storage, step.arithmetic, step.relative_residual, step.outcome)
print(fit.decisions)
```

Supply finite complex64 CPU maps and measurements of shape
(coils, height, width), a centered orthonormal forward FFT and optional
shared binary sampling. Damping must be positive. The result is a complex128
image. Casting to another dtype can change the residual. Keep the inputs
unchanged for the duration of the call. The default rejects tracked inputs.

## Automatic map storage

The default `map_policy="auto"` screens setup cost before converting
the maps. Set `"compact"` for the previous smallest-eligible-storage
policy or `"full"` to keep complex64 maps. A complex64 pin on the
original coils always wins. The policy also applies to implicit
response solves. None of these options bypasses the original checks.

For one call, estimate the product count for the first correction from
the classical CG energy contraction, converting to a relative residual
estimate with the square root of the condition bound. With s = √(U/λ)
and t the initial exact-map inner target, use the smaller of `iters`
and ceil(log(2s/t) / log((s+1)/(s−1))). Count one product for s = 1.
For each complex coefficient, two reads of a BF16 pair can save eight
bytes per product. Charge roughly 64 additional bytes for conversion,
FP64 differencing and norm evaluation after allowing for the full copy.
Keep full maps for eight products or fewer. For longer solves the
existing rounding screen and planner decide. This is a traffic heuristic.
It does not predict actual cache hits, conversion throughput or clustered
spectra. The trace explains the decision.

## Repeated solves with a fixed encoding

For many measurements on the same geometry, calibrate once with
representative nonzero data. The following example assumes the maps,
mask and measurement tensors are fixed, with no derivatives requested.

```python
plan = mr.tune_adaptive_cg(problem, accuracy=0.02, reuses=200)
print(plan.reason, plan.selected.storage, plan.tuning_ns)
for trial in plan.trials:
    print(trial.setup_ns, trial.times_ns, trial.relative_residual)
result = plan.solve(next_data)
```

The plan snapshots original maps, mask, coil powers and the selected
generated correction. It keeps no calibration measurements. Re-plan to
change the encoding or numerical settings. Changes to the PyTorch thread
count or MRLang memory budget require retuning. This API requires native
CPU CG and generated passes. Use `adaptive_cg` directly when the single-precision condition check fails.

After verified warmups, alternate the order of full and compact solves
on the same data within each pair. The timer includes original residual
checks and any promotion or rescue. Require a lower total time and a
win in at least 75% of paired rounds. Compare the median paired saving less its median
absolute deviation, multiplied by `reuses`, to the extra setup cost.
Charge the faster of two setup times in opposite orders for each format.
Keep full maps on a tie. A sole eligible format needs no timed rounds.
Calibration time is a separate expense. Trial byte counts cover the
generated plan and its reported workspace, excluding the original
snapshot, CG vectors, checks and transient calibration storage.

Run `python -m bench.adaptive_precision` on CPU to compare the three
one-shot policies with replay on fresh synthetic measurements. One
single-thread development run used six calibration pairs and twelve
counterbalanced measurement rounds after four warmups. At damping 0.5
and target 0.02, the tuner kept full maps at all three sizes. The table
reports median milliseconds. The last column divides calibration time
by the mean paired saving against one-shot auto, rounded up.

| Image | Auto | Full | Compact | Replay | Calibration | Break-even solves |
|---|---:|---:|---:|---:|---:|---:|
| 128² | 18.13 | 21.13 | 18.46 | 12.63 | 258 | 46 |
| 192² | 39.81 | 40.26 | 40.50 | 32.00 | 594 | 60 |
| 256² | 77.34 | 79.72 | 77.69 | 61.67 | 1072 | 92 |

The maximum original relative residual was below 0.00287. Auto and
full chose the same format, so their timing differences illustrate
machine noise. The replay saving includes avoiding setup and reusing
geometry. These results do not establish a general BF16 speedup.

## Joint training policy

For a fixed binary mask and positive damping, time the solve **and**
one implicit pullback in the original coil maps and data. Supply a
representative fixed, nonzero complex image cotangent. Calibration uses
private gradient leaves. It leaves the training graph and .grad untouched.

```python
plan = mr.tune_adaptive_cg(
    problem, reuses=100, accuracy=1e-8, rounds=6,
    samples=[second_data.detach(), third_data.detach()],
    precond="auto", cotangent=image_direction.detach(),
)
print(plan.selected.storage, plan.selected.precond, plan.rejections)
result = plan.solve(next_data, maps=current_maps)
dm, dy = torch.autograd.grad(result.x, (current_maps, next_data), image_direction)
```

The example assumes both replay inputs require gradients. Without a
cotangent the plan still uses a fixed snapshot and accepts untracked
data only. Pass at most one acquisition per two rounds, counting the
original data. Rotate trial order and reverse it for the second member
of each pair. Numerical failures disqualify that candidate. The reported
residual and correction count are maxima over the checked primals.
The first verified policy is the baseline, starting with full unscaled
maps in automatic mode. Among qualifying replacements minimize setup
plus median time times expected reuse. Calibration costs are separate.

With `precond="auto"` compare both ordinary and Jacobi CG for each
eligible format. The default is ordinary CG. Pin Jacobi with
`precond="jacobi"` here or on `adaptive_cg`. Single-precision iterations
use the original inverse shifted diagonal normalized to a maximum of
one. Its FP32 storage is `trial.precond_bytes`. The final FP64 rescue
keeps its own symmetric scaling. The derivative targets the original
system and excludes the planner, preconditioner and stopping policy.
Response solves independently enforce their tighter rounding budget.

Pass the current maps on every implicit replay. Equal values reuse the
calibrated primal and diagonal, with derivatives bound to the supplied
tensors. After a change, rebuild for those values and check BF16
eligibility again. The immutable snapshot stays unchanged. Recalibrate
for repeated use of updated maps or a different workload. Fixed mask,
shape, CPU complex64 inputs and damping are required. Trainable sampling,
non-Cartesian encodings, torch.func transforms and device kernels are
outside this policy. A small primal residual alone cannot certify gradients.

On one CPU thread with six smooth coils, a 20-fold sensitivity ramp,
96² disc and a random 70% mask (seed 259), calibrate on vertical shifts
0, 3 and 6 with the disc cotangent and 300 inner steps maximum. Compare
against the same tuner without Jacobi. Alternate order on horizontal
shifts 1 through 12 and discard the first two pairs. For damping √0.003
and target 1e-8 the selected full Jacobi median was 110.37 ms versus
155.81 ms, winning nine pairs. Calibration took 1.91 s and the maximum
original relative residual was 2.48e-9. With damping 0.5 and target
0.02 the BF16 Jacobi median during calibration was lower but failed the
selection rule. Both plans kept ordinary full CG, with replay medians
42.30 and 41.10 ms. See `test_adaptive_pcg.py` for independent dense
DFT comparisons of the primal, gradients and mixed products.

## Implicit differentiation

Enable gradients on the maps before building the encoding. Supply the
original maps, fixed sampling and a fixed positive scalar damping value.
Keep the maps and data unchanged through backward.

```python
import torch

maps.requires_grad_()
data.requires_grad_()
problem = mr.LeastSquares(mr.Sense(maps, mask=mask), data, damp=0.5)
fit = mr.adaptive_cg(problem, implicit=True, accuracy=1e-10, image_accuracy=1e-8)
loss = fit.x.abs().square().sum()
dm, dy = torch.autograd.grad(loss, (maps, data), create_graph=True)
```

With H = AᴴA + damp² I and b = Aᴴ data, the tangent solves
H dx = db − (dH)x. For a cotangent g, solve H z = g and pull back
Re ⟨z, db − (dH)x⟩. The two uses of the coil maps contribute separately.
Recursive response solves preserve higher derivatives. No CG iterate
history is saved for differentiation. Each response solve uses the
original maps and the forward mask snapshot, the same iteration limit
and image target, and a residual target of min(accuracy, 1e-10).
A missed response target raises even if the primal converged.

This is the sensitivity of the original equation evaluated at numerical
solutions. It excludes derivatives of quantization, stopping decisions and
trace fields. The primal still uses the requested tolerances. A loose
primal can spoil map gradients and curvature. The image bound applies to
the image alone. Use tight tolerances and check sensitivity to them when
training. Products use complex128 Fourier operations and return gradients
in the input dtypes. They can allocate full coil stacks. Native PyTorch
reverse mode and forward AD are supported. torch.func and trainable masks
are outside this path.

## What is checked

Let H = AᴴA + λI, λ = damp², b = Aᴴ data and r = b − Hx. The target
`accuracy` is an upper limit on ||r|| / ||b||. A small residual can still
correspond to a poor image at weak damping. For example, a nearly
unobserved voxel can contribute very little to ||r||.

The optional `image_accuracy` also limits ||x − x★|| / ||x★|| for
x★ = H⁻¹b. This is error against the original damped reconstruction.
It says nothing about distance to a physical ground truth.
The largest squared coil-vector norm plus λ bounds ||H|| by U. Since
H ≥ λI, both ||b|| / U and ||x|| − ||r|| / λ are lower bounds on ||x★||.
The reported bound uses the larger of the two.

    image_bound = ||r|| / (λ max(||b|| / U, ||x|| − ||r|| / λ))

For an exactly zero computed right side, the solution is zero and both
ratios are reported as zero by convention. These are numerical checks
without directed rounding. They can conservatively reject an acceptable
solution. If the requested checks still fail after the last correction,
the call raises `FloatingPointError`.

## Choosing a correction

* The inner goal starts at `accuracy`. With an image target τ, reduce it
  to at most τλ/U. The solver still checks the returned image itself.
* Let Q approximate AᴴA within operator norm e. For the normalized
  correction equation with shift λ, a relative inner residual t implies
  a relative original residual at most t + (1 + t)e/λ in exact arithmetic.
  This follows by bounding the correction norm by (1 + t)/λ. Reserve
  λ times half the square root of the goal for e. The
  [precision planner](operator-precision.md) selects storage jointly
  for both uses of each factor. The largest-power voxel alone can rule
  out BF16 before conversion of the entire map. The screen only rejects.
* Normalize the residual before converting it to complex64. Rescale the
  correction and accumulate it in complex128. Recompute the original
  gradient one coil at a time with the original sampling and FFT. Discard
  nonfinite or non-improving steps. Repeat an improving correction only
  if its observed contraction predicts success in one more step.
* On a miss with approximate coefficients, switch to exact coefficients.
  On a miss with exact coefficients, switch to double arithmetic. Skip
  single precision entirely when the native CPU backend is unavailable,
  U exceeds the FP32 range, or (U/λ) times FP32 epsilon reaches one.
* The final FP64 correction uses symmetric Jacobi scaling. With sampling
  fraction d, the diagonal of H is d times the squared coil-vector norm
  plus λ. For S equal to its inverse square root, solve S H S y = S r
  and add S y. The shift is inside H so scaling preserves the objective.

`iters` limits each inner call. There are at most two attempts per
single-precision storage policy and one FP64 attempt. The trace reports
the requested inner tolerance and the checked residual of each proposal.
Its byte counts cover the selected generated plan's tensors and reported
workspace only. The original maps remain live, along with solver vectors,
checks and FFT workspace. The double path uses no generated plan. There is
no claim of a net memory saving or hard process cap.

## Earlier CPU measurements before the cost screen

A four-coil 128² problem from `bench.cg_refinement.inputs(837, .5, 128)`
used damping 0.5 and one CPU thread. Median whole-call times include
planning, corrections and original residual checks. Six measured rounds
alternated order after two warmup rounds. The pinned control sets
`storage=torch.complex64` on Coils. The double control uses the fallback
path with the generated CPU backend unavailable.

| Residual target | Adaptive | Pinned maps | FP64 control | Adaptive residual |
|---|---:|---:|---:|---:|
| 0.02 | 36.7 ms | 30.8 ms | 31.5 ms | 0.00282 |
| 1e-10 | 42.4 ms | 42.8 ms | 84.5 ms | 1.27e-11 |

Before the [setup improvement](operator-precision.md#one-shot-setup),
one BF16-map correction passed at the loose target, but its setup cost
outweighed the saving. At the strict target two exact-map FP32
corrections passed. Timing varies on a shared CPU. These results do not
establish an advantage over pinned maps.
