# Differentiating a finite echo fit

Use `mr.gauss_newton_steps` to differentiate a fixed number of full
Gauss–Newton updates. For example, given measured complex64 CPU echoes
`y` of shape `(3, 32, 32)`, the following computes the effect of an echo
time perturbation on the gradient of a water energy.

```python
import mrlang as mr
import torch

t = torch.tensor([0.005, 0.014, 0.028], requires_grad=True)
model = mr.MultiEcho(t, (32, 32), field=False, scale={"R2": 25.0})
x0 = model.initial(R2=15, water=1)
x = mr.gauss_newton_steps(model, y, x0, iters=2, cg_iters=2, lam=0.3)
energy = x[1].abs().square().mean()
(g,) = torch.autograd.grad(energy, t, create_graph=True)
(hv,) = torch.autograd.grad(g, t, torch.tensor([0.0, 0.001, 0.0]))
```

At each iterate `x` the real-linear Jacobian `J` of the signal `F` defines

```text
A p = J* (J p) + lam p
b   = J* (y - F(x)) - lam (x - x0)
```

The star uses the real part of the complex inner product. The routine
adds the result of `cg_steps` on this system starting from zero. It reuses
a PyTorch pullback per outer step and computes a JVP per normal product.
Both products remain in the graph, so a change in the linearization point
or echo times changes the step too. Storage grows with the iteration
counts. For reverse mode, `checkpoint_every=k` recomputes segments of up
to k inner steps on backward. The outer iterates and pullbacks remain live.
Keep the model and inputs unchanged through backward.

This contract covers one unsmoothed MultiEcho or InversionMultiEcho fit,
or a LookLocker or LookLockerT1 fit without interpolation. An optional
Look-Locker basis must be a real float32 matrix. Gradients can reach
times and basis entries. The fixed nominal rate and scale of LookLockerT1
are Python constants. All fits require a positive scalar penalty in the
normal float32 range. The penalty
also controls directions the signal ignores, including imaginary parts
of real maps. A positive shift alone gives no conditioning guarantee.
An exactly zero residual before a requested inner step or invalid
curvature raises. There is no tolerance, line search, adaptive damping,
preconditioner or convergence assumption.

The existing `mr.gauss_newton` retains its implicit derivative contract,
which assumes convergence and omits residual-weighted model curvature.
Its approximate Jacobian can store bfloat16 coefficients for a water-only
fit without a field map. The finite API uses the single-precision signal
expression even there. Matching iteration counts alone therefore does
not guarantee identical iterates.

Run `python -m pytest -q src/tests/test_gauss_newton_steps.py`. The tests
form independent double-precision real Jacobians and project onto
`span(b, A b)` at two successive updates. They require a nonzero remaining
linear residual and check values, gradients and mixed Hessian products
in the data, initial maps, penalty and echo times. A complex identity
echo projection keeps the native forward comparison in single precision.

## Fitting shared Cartesian SENSE data

With `encoding=E`, each echo uses the same spatial operator. The objective
is `||E F(x) - y||² + lam ||x - x0||²`. Given the model and start above,
complex64 CPU coil maps of shape `(coils, 32, 32)`, real sampling weights
of shape `(32, 32)` and observations of shape `(3, coils, 32, 32)`, use

```python
maps.requires_grad_()
E = mr.Sense(maps, mask=weights)
x = mr.gauss_newton_steps(
    model, observations, x0, encoding=E, iters=2, cg_iters=2,
    checkpoint_every=1, lam=0.3,
)
(g,) = torch.autograd.grad(x[1].abs().square().mean(), maps, create_graph=True)
```

Pass observations in the output coordinates of E. The solver uses them
as given, including when a sample weight changes. It computes
`J* E* (y - E F(x))` on the right and `J* E* E J p` in each application
of the normal operator. Both E and its adjoint participate in the
derivative. These calls can materialize full coil data. Checkpointing
recomputes the inner applications.

For reverse mode, construct the encoding with gradients enabled. Keep its
description and weights unchanged through backward. The fit supports trainable
complex64 maps and continuous float32 sampling weights, including
mixed second derivatives. A Boolean mask fixes the sampling decisions.
Only spatial FFT after coil expansion, optionally followed by Sampling,
is eligible. The [implicit fit](implicit-echo.md) accepts unencoded data
or a shared Cartesian Sense encoding with full sampling or a fixed
regular Cartesian grid of at most four aliases.

### Forward and mixed derivatives

Omit checkpointing for `torch.autograd.forward_ad` or `torch.func`.
To vary both maps and sampling weights, construct E inside the
transformed function.

```python
def loss(m, w):
    E = mr.Sense(m, mask=w)
    x = mr.gauss_newton_steps(
        model, observations, x0, encoding=E, iters=2, cg_iters=2, lam=0.3
    )
    return x[1].abs().square().mean()

gradient = torch.func.grad(loss, argnums=(0, 1))
first, mixed = torch.func.jvp(gradient, (maps, weights), (dm, dw))
```

Here `dm` and `dw` match the shape and dtype of the map and weight
tensors. The weights must be floating point to carry a tangent.
A raw forward AD level cannot nest another one. In that case the
solver transposes the existing real-linear pullback once at each
outer point and reuses it for the inner JVPs. Under `no_grad` both
applications of the encoding still propagate weight tangents. During
torch.func transforms each echo uses the single-image operator rules.

`src/tests/test_encoded_echo_steps.py` compares a weighted two-coil
case with a dense complex128 DFT and projected real Jacobian systems.
It checks joint tangents and both mixed orders in the data, initial maps,
times, coil sensitivities, sampling weights and penalty. It also checks
that a fully sampled unitary transform with normalized
maps preserves the image-domain fit.

## Finite and stationary responses with non-Cartesian SENSE

`mr.gauss_newton_steps` also accepts a smooth `mr.SignalModel` equation,
a real float32 CPU start of shape `(*spatial, parameters)` and complex64
measurements. The equation returns the last axis of contrasts. Without
an acquisition, the data have contrasts first. With a non-Cartesian
SENSE acquisition, its input spans the whole stack of contrasts, and
its output gives the data coordinates. All voxels and parameters share
one CG recurrence.

For example, vary the coil maps and trajectory independently, leaving the
observations fixed. Here `model` is a SignalModel, `probe` has the shape
of the start, and `dm` and `dk` match their respective parameters.

```python
s, t = torch.zeros(2, requires_grad=True).unbind()
E = mr.Sense(
    maps + s * dm, image_shape=model(start).shape, traj=trajectory + t * dk,
    tolerance=1e-6, upsampling=2, toeplitz=False,
)
fit = mr.gauss_newton_steps(
    model, data, start, encoding=E, lam=6.0, iters=2, cg_iters=2,
    checkpoint_every=1,
)
(ds,) = torch.autograd.grad((fit * probe).sum(), s, create_graph=True)
(mixed,) = torch.autograd.grad(ds, t)
```

This path records ordinary reverse derivatives through the signal
equation and both directions of the acquisition. Use shared complex64
coil maps and a float32 trajectory on a 2D or 3D grid. Sample weights
and temporal basis entries may be trainable float32 or complex64.
Supply a deterministic equation with automatic derivatives. Keep inputs
fixed through backward. Outer forward AD, `torch.func` transforms and
custom Jacobian rules are unsupported for this path. Checkpointing
recomputes inner CG segments. Outer linearizations remain live.

Use [stationary_mixed](signal-equations.md#mixed-second-responses-at-a-stationary-fit)
when the target is the smooth stationary solution. A small difference
between fitted images alone does not establish agreement between their
derivatives.

### CPU comparison on a common objective

Run `python -m pytest -q src/tests/test_signal_derivative_targets.py`.
The noisy 3 × 3 case uses two coils, three coefficients and four frames
of three samples each. One direction varies the maps and temporal basis.
The other varies the trajectory and complex sampling weights, including
a zero weight. The test pairs the fitted parameters with a fixed probe.

| Target | CPU mixed product | Independent reference |
|---|---:|---:|
| Two full updates with two inner CG steps each | 1.157604 | 1.157608 |
| Same steps with inner checkpointing | 1.157604 | 1.157608 |
| Six full updates with two inner CG steps each | 1.171203 | 1.171204 at the stationary point |
| Stationary product at the six-update candidate | 1.171203 | 1.171204 |

At two updates the distance from the stationary
point is about 0.000029, while the mixed derivative
still differs by about 0.014. Both reverse orders agree. The reference
uses explicit complex128 Fourier sums. At each finite update it projects
the real Jacobian system onto the span of b and A b, with a nonzero
remaining residual. For the stationary solution it refits by dense
float64 Newton iterations. Both use four-corner differences with step
sizes 0.002, 0.001, 0.0005 and 0.00025. The test checks error refinement
and extrapolates the last two estimates. This small example tests
derivative semantics and gives no performance or general convergence
guarantee.
