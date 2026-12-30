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

Construct E with gradients enabled and keep it fixed through backward.
Encoded fits support reverse mode including mixed second derivatives.
Sampling factors are refused even for a mask of ones. A general mask can
couple spatial sites and invalidate the local solves. For a finite fit
with trainable sampling weights see [encoded steps](gauss-newton-steps.md).

`src/tests/test_implicit_sense.py` checks gradients and joint Hessian
products in the observations, prior, times, maps and penalty against a
complex128 DFT and a converged dense real Newton solve.

## Local contract

Write `r = F(x) - y` in real coordinates including both parts of each
complex map. The gradient of half the penalized objective is
`G = Jᵀr + lam (x - x0)`. Its derivative by x is

```text
H = JᵀJ + sum_i r_i Hessian(F_i) + lam I.
```

Only unsmoothed MultiEcho and InversionMultiEcho with a single complex64
CPU data set are eligible. Each spatial site has its own block H. One
pullback per real map coordinate obtains that column of every transposed
block. This uses storage proportional to voxel count times the square of
the real coordinate count. It forms neither a global matrix nor a history
of solver iterations. Local spectral checks and solves run in double
precision on derivatives of the single-precision expression.

At every voxel require a positive definite Hessian, spectral condition
number at most `max_condition` (default 10000, range 1 to 100000), and
`||H⁻¹G|| ≤ tol max(1, ||x||)` (default 1e-5, positive up to 0.01).
The last check bounds a proposed Newton correction in map coordinates.
It cannot certify global uniqueness or distance to a root. Sensitivities
use the accepted point and assume the same smooth local branch persists.

For output cotangent v solve `Hᵀu = v`. The pullback to all parameters p
is `-(∂G/∂p)ᵀu`. Reverse-over-reverse differentiates this computation,
including the implicit dependence of the saved output on p. Keep inputs
and model fixed through backward.

For unencoded fits with simultaneous parameter perturbation dp, the forward derivative
solves `H dx = -(∂G/∂p) dp`. The right side comes from transposing the
same linear parameter pullback. This avoids opening a nested forward AD
level. For example, perturb only the penalty on an accepted fit.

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
