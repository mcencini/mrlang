# Adaptive CG for fixed CPU SENSE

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

Supply fixed finite complex64 CPU maps and measurements of shape
(coils, height, width), a centered orthonormal forward FFT and optional
shared binary sampling. Damping must be positive. The result is a complex128
image. Casting to another dtype can change the residual. Keep the inputs
unchanged for the duration of the call. Use the existing implicit solver
for derivatives. This path rejects tracked inputs.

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

## CPU development measurements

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

At the loose target one BF16-map correction passed, but its setup cost
outweighed the saving. At the strict target two exact-map FP32
corrections passed. Timing varies on a shared CPU. These results do not
establish an advantage over pinned maps.
