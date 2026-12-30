# Implicit derivatives for echo fits

`mr.implicit_echo_fit` checks a detached candidate and returns its value
with the local solution derivative. The caller chooses how to find the
candidate. For example, with a CPU echo model and measured data, a prior
`x0` and a trainable positive scalar tensor `lam`, use

```python
with torch.no_grad():
    fit = mr.gauss_newton(model, y, x0, iters=20, cg_iters=6, damping=0, lam=lam)
x = mr.implicit_echo_fit(model, y, x0, solution=fit, lam=lam)
loss = torch.view_as_real(x).square().mean()
(g,) = torch.autograd.grad(loss, lam, create_graph=True)
(second,) = torch.autograd.grad(g, lam)
```

The example counts carry no guarantee of convergence. The check uses
the single-precision signal expression even when the candidate came
from an approximate Jacobian. A failed check raises without taking more
steps. Use [gauss_newton_steps](gauss-newton-steps.md) for derivatives
of fixed iterations. The original `gauss_newton` implicit rule still
omits residual curvature.

## Look-Locker relaxation fits

For `LookLocker` and `LookLockerT1` the two fitting APIs differentiate
the original CPU signal expression. This includes the stabilized reciprocal
`r / (r² + 1e-8)` used in the physical model for the combined rate r.
Interpolation is unsupported. An optional real float32 basis projects the
signal before the residual is formed. Data, prior, penalty, sample times
and basis entries can carry derivatives.

```python
import mrlang as mr
import torch

times = torch.tensor([0.08, 0.3, 0.7, 1.3], requires_grad=True)
model = mr.LookLocker(times, (2,))
x0 = torch.tensor([[0.8, 1.0], [1.0, 1.1], [1.2, 0.9]], dtype=torch.complex64)
with torch.no_grad():
    y = model(x0) + 0.03j
    fit = mr.gauss_newton_steps(model, y, x0, iters=3, cg_iters=3, lam=2.0)
x = mr.implicit_echo_fit(model, y, x0, solution=fit, lam=2.0)
(dt,) = torch.autograd.grad(x[0].real.sum(), times)
```

Here the data stay fixed as the sampling times vary. The correction and
Hessian checks determine whether the candidate qualifies. Three steps
suffice for this example only.

## Fully sampled Cartesian SENSE

For complex64 CPU coil maps shared across echoes, pass the observed
k-space data of shape `(echoes, coils, *spatial)` and a detached candidate
for the encoded objective `||E F(x) - y||² + lam ||x - x0||²`.

```python
maps.requires_grad_()
E = mr.Sense(maps)
x = mr.implicit_echo_fit(model, y, x0, solution=fit, lam=lam, encoding=E)
(g,) = torch.autograd.grad(x.abs().square().mean(), maps, create_graph=True)
```

The spatial FFT is unitary. Consequently `E* E` multiplies by the sum
of squared coil magnitudes at each voxel. The signal pullback acts on
`power * F(x) - E* y`. Both the power and the adjoint data depend on
the maps. No division is needed, even where all maps vanish. The local
Hessian checks below still apply.

For reverse derivatives construct E with gradients enabled and keep it
fixed through backward. Encoded fits also accept forward tangents and
both orders of mixed forward and reverse differentiation. For example,
to perturb only the maps by `dm` on a fixed grid, pass a dual to the
encoding constructor.

```python
fw = torch.autograd.forward_ad
with torch.no_grad(), fw.dual_level():
    E = mr.Sense(fw.make_dual(maps, dm), mask=mask)
    x = mr.implicit_echo_fit(model, y, x0, solution=fit, lam=lam, encoding=E)
    dx = fw.unpack_dual(x).tangent
```

Use `mask=None` for full sampling. A map perturbation affects both the
normal and the adjoint data, even under `no_grad`. For example, at zero
maps the normal has zero differential but the adjoint data can still
change. The mask itself must carry no tangent in the implicit fit.

For full sampling, omit the mask. For a finite fit with trainable
sampling weights see [encoded steps](gauss-newton-steps.md).

## Trainable echo and coil gains

For a fixed Cartesian sampling pattern, optional `gains` multiply the
predicted k-space data. Supply a finite float32 or complex64 CPU tensor
of shape `(echoes, coils)`. The first index follows the model output,
including the flattened inversion and echo index for inversion fits.
The factor is constant across the spatial sample positions of each pair.

```python
E = mr.Sense(maps, mask=mask)
gains.requires_grad_()
x = mr.implicit_echo_fit(model, y, x0, solution=fit, lam=lam,
                         encoding=E, gains=gains)
(dg,) = torch.autograd.grad(x.abs().square().mean(), gains, create_graph=True)
```

Supply `fit` for the objective `||G E F(x) - y||² + lam ||x - x0||²`
at the current gains G. Keep y in measured coordinates. The function
checks the candidate and attaches the local derivative. It does not
estimate the gains or refit the image when the gains change.

The adjoint data are `E* conj(G) y`. At full sampling the voxel power
for echo e is the sum over coils c of `|G[e,c]|² |maps[c]|²`. For
regular alias groups the normal becomes `C* diag(|G[e,:]|²) C / R`
with C and R as below. The per-echo powers or Gram blocks replace a
single shared normal, so their storage scales with echo count. Omitting
`gains` keeps the shared representation. Zero gains are permitted.
Their squared magnitude has zero first derivative at zero, while the
adjoint data can still change and the normal contributes to curvature.
A trainable mask or spatially varying sample gains remain unsupported.

## Regular Cartesian sampling

The mask may select one residue class per spatial axis, with the stride
on each axis dividing its length. The product R of the strides must be
at most four. The sampled positions must agree across coils and echoes.
Acquired weights must have constant finite positive magnitude per coil.
Their signs may vary. Supply observations in the output coordinates of E.
The same grid test and relative Fourier phases are used by the
[direct SENSE solver](least-squares.md).

For example, acquiring one of every three columns couples triples of
voxels when the width is divisible by three.

```python
mask = torch.arange(width) % 3 == 2
E = mr.Sense(maps, mask=mask)
x = mr.implicit_echo_fit(model, y, x0, solution=fit, lam=lam, encoding=E)
```

For each alias group, let C contain the coil sensitivities with one
column per site. Multiply column j by
`exp(-2πi sum_d j_d offset_d / stride_d)`, where offsets are measured
from DC. Scale each coil row by its acquired magnitude. The SENSE
normal in the group is then `C* C / R` using the adjusted C. Its full
off-diagonal terms enter the signal pullback and its derivatives.
The positive penalty can make the local system definite even with
fewer coils than aliases. The full Hessian checks still decide eligibility.
Each real block has R times the width of a single-voxel block, with
1/R as many blocks, so Hessian storage grows by a factor of R.

Irregular sampling, extra central lines and trainable masks are refused.
Their derivatives can couple more sites than the fixed grid allows.

### Alternating Cartesian lines

A fixed binary mask may retain every other index on one even spatial
axis. Both offsets work. For a 2D scan with even height, use
`mask = (torch.arange(height) % 2 == 0)[:, None]` and
`E = mr.Sense(maps, mask=mask)` in the encoded example, with observations
and candidate from that scan.

For length n along the sampled axis, let T shift an image by n/2.
Write s = 1 if the mask keeps DC, and s = −1 otherwise. In a centered
FFT the DC index is n/2. For the unitary Fourier transform U and this
mask M, the alternating frequencies give `U* M U = (I + s T) / 2`.
With coil maps c the corresponding SENSE normal is

```text
(E* E u)(i) = ½ sum_c |c(i)|² u(i)
            + ½ s sum_c conj(c(i)) c(i + n/2) u(i + n/2).
```

Indices wrap along the sampled axis. Both coefficients and `E* y`
remain differentiable in the maps. The signal pullback acts on
`E* E F(x) - E* y`. Grouping the two coupled sites on the map axis
keeps the complete off-diagonal terms and residual curvature. Each
real Hessian block doubles in width and the number of blocks halves.
Storing all blocks therefore costs twice as much as for full sampling.

`src/tests/test_implicit_sense.py` checks tangents, gradients and joint Hessian
products in the observations, prior, times, maps and penalty against a
complex128 DFT and a converged dense real Newton solve for full sampling
and both offsets of an alternating mask, threefold and fourfold
sampling, and a two-axis product mask with different acquired magnitudes
per coil. Each of the eight patterns is tested with gains omitted and
with real and complex trainable gains, including one zero entry. In the
16 gain cases, maximum absolute differences after casting the reference
to the output dtype were below 6.6e−7 overall and 2.3e−8 in gain
gradients and Hessian products. A separate gain-only forward test checks
the conjugated data tangent under `no_grad` at all-zero gains.

## Local contract

Write `r = F(x) - y` in real coordinates including both parts of each
complex map. The gradient of half the penalized objective is
`G = Jᵀr + lam (x - x0)`. Its derivative by x is

```text
H = JᵀJ + sum_i r_i Hessian(F_i) + lam I.
```

The eligible models are unsmoothed MultiEcho and InversionMultiEcho,
and noninterpolated LookLocker and LookLockerT1. Supply a single complex64
CPU data set. Each site or alias group has one
block H. A pullback per real coordinate gives a column of each transposed
block. This uses storage proportional to voxel count times the square of
the real coordinate count. It forms neither a global matrix nor a history
of solver iterations. Local spectral checks and solves run in double
precision on derivatives of the single-precision expression.

For each block require a positive definite Hessian, spectral condition
number at most `max_condition` (default 10000, range 1 to 100000), and
`||H⁻¹G|| ≤ tol max(1, ||x||)` (default 1e-5, positive up to 0.01).
The last check bounds a proposed Newton correction in map coordinates.
It cannot certify global uniqueness or distance to a root. Sensitivities
use the accepted point and assume the same smooth local branch persists.

For output cotangent v solve `Hᵀu = v`. The pullback to all parameters p
is `-(∂G/∂p)ᵀu`. Reverse-over-reverse differentiates this computation,
including the implicit dependence of the saved output on p. Keep inputs
and model fixed through backward.

For a simultaneous parameter perturbation dp, the forward derivative
solves `H dx = -(∂G/∂p) dp`. The right side comes from transposing the
same linear parameter pullback. This avoids opening a nested forward AD
level. For example, perturb only the penalty on an unencoded fit.

```python
fw = torch.autograd.forward_ad
with torch.no_grad(), fw.dual_level():
    dual = fw.make_dual(lam, torch.ones_like(lam))
    x = mr.implicit_echo_fit(model, y, x0, solution=fit, lam=dual)
    dx = fw.unpack_dual(x).tangent
```

The detached candidate itself must carry no forward tangent. With
recording enabled, a reverse pass through a tangent and a tangent of a
reverse pass both give mixed products. Direct torch.func transforms of
the public function are unsupported.

Run `python -m pytest -q src/tests/test_implicit_echo.py`. A separate
double-precision calculation eliminates the water amplitude and solves
the scalar rate equation. The test compares joint Hessian products for
data, prior, echo times and penalty with a nonzero remaining misfit. A
second test compares an inversion fit with a dense real Jacobian. A
stationary saddle with positive Gauss–Newton matrix must be rejected.
