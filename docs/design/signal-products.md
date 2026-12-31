# Compiled CPU signal products across consumers (#294 M1 and M3)

[signal_derivatives](../../src/mrlang/_signal_products.py) binds one smooth
voxel equation F, a channel-last tissue map x, a direction d and an optional
linear encoding E. A supplied linear map dE is the directional derivative of
the **entire** acquisition. For Cartesian SENSE changing only the coil maps,
construct dE with the map direction and the same sampling, basis and FFT.
Omitting it holds acquisition fixed. All products use real inner products
on complex arrays.

```python
import mrlang as mr
import torch

x = torch.rand(3, 3, 2)
d = torch.ones_like(x)
maps = torch.randn(2, 3, 3, dtype=torch.complex64)
dmaps = 0.1 * maps
model = mr.SignalModel(lambda p: torch.exp(-p))
ops = mr.signal_derivatives(
    model, x, d, contrasts=1,
    encoding=mr.Sense(maps, (2, 3, 3)),
    dencoding=mr.Sense(dmaps, (2, 3, 3)),
)
target = torch.zeros(ops.oshape, dtype=torch.complex64)
loss, gradient, hvp = ops.loss(target)
noise = mr.uncertainty.Noisy(x, std=0.1)
variance, change = ops.variance(noise, torch.ones_like(target))
image, response = ops.normal_response(d, lam=2.0, precond=1 + x)
```

## Representation and scope

The signal equation and its directional equation use the existing CPU formula
writer. Both compile signal, product and adjoint programs. The bound direction
is a known voxel map, so differentiating the directional program in x yields
a mixed product. The formulas share captured map snapshots where their
addressing agrees. The writer caches programs by equation and requested
contrast interval. The signal plan never asks for a dense Jacobian or Hessian.
The ordinary linear precision planner binds the encoding and its variation
with zero coefficient rounding allowance. Generated adjoints share the
private weights of their forward passes.

Inspect `ops.plan` for the channel and contrast counts, contrast partition,
user or automatic JVP rule, precision, fallback policy, chosen weight formats,
retained encoding storage and largest encoding pass workspace. These counts
exclude the signal maps, I/O, intermediate images, solver vectors and process
overhead. One contrast-first image stack remains available even when formula
programs run on individual tiles. This allows downstream encoding to mix
contrasts. Only the adjoint tissue image is accumulated across tiles.

The outputs are explicit detached products at a snapshot. Rebuild when
changing the point, direction, captured maps, rule or encoding. Inputs must
be detached CPU float32 tissue and complex64 image or acquisition arrays.
Smoothness and correctness of a manual `jvp(p, d)` are the caller's
responsibility. A model exposing custom derivatives requires an explicit
traceable JVP for this request. The ordinary first products differentiate
the primal equation. The mixed products differentiate the supplied JVP
equation. Both must describe the same map. Nonsmooth opcodes, unsupported
traces, missing generated passes and incompatible shapes raise. There is
no dense or approximate fallback.

## Composed readouts and explicit higher rules

Use the optional `readout` for smooth complex64 maps after the acquisition.
This example composes an explicit square with an automatic real-linear
readout. The square could be an opaque function without usable AD.

```python
shape = (2, 3, 3)
square = mr.TorchFunction(
    lambda z: z.square(), shape, shape,
    jvp=lambda z, v: 2 * z * v,
    vjp=lambda z, y: 2 * z.conj() * y,
)
pair = (lambda z, d, v: 2 * d * v, lambda z, d, y: 2 * d.conj() * y)
mirror = mr.TorchFunction(lambda z: z.conj(), shape, shape)
products = mr.signal_derivatives(
    model, x, d, readout=mirror @ square + 0.1j * square,
    mixed_rules={square: pair},
)
products.loss(torch.zeros(shape, dtype=torch.complex64))
```

The [readout pass](../../src/mrlang/_signal_readout.py) visits the ordinary
nonlinear operator algebra of sums, complex scaling and chains. It shares a
stage reached with the same input, adds its cotangents before transposing
and conjugates the scalar coefficients. The variation of a stage product
R′v is R′dv + R″[d,v], where d includes the acquisition change. The
variation of a pullback R′ᵀy is R′ᵀdy + R″[d,·]ᵀy. A user rule pair supplies
the second terms in this order. A stage with a manual derivative requires
both first products and both mixed rules, even for zero curvature. Unused
rules, unsupported stages and mismatched shapes or dtypes raise.

The plan reports stage names and rules, storage for the generated linear
passes, their largest scratch space and unique backing bytes for saved
readout activations and directions. Intermediate linear values need only
survive when another nonlinear stage needs their point. Captures, temporary
products, AD scratch and predictor storage are outside these counts.
Readout linear passes use the same zero rounding budget as E. Pure
`TorchFunction` stages without manual rules use nested `torch.func`
transforms and stay in PyTorch. They must be smooth through both orders
including all operations on the path. Strict first JVPs reject entirely
disconnected outputs. Partial detaches, hidden state and invalid custom
gradients cannot generally be detected. Use explicit rules for opaque
functions. The caller must guarantee pure callbacks, fixed captures and
correct manual products for the plan's lifetime.

## Requests

Write J = E F′ and L = E F″[d, ·] + dE F′. The same two operator pairs
serve all consumers. With a readout R, substitute R(E F) for the value
and propagate J and L through all stages by the chain rules above.

| Call | Result |
|---|---|
| `signal()`, `directional()` | E F and its change E F′ d + dE F |
| `jvp(v)`, `vjp(y)` | J v and Jᵀ y |
| `mixed(v)`, `mixed_vjp(y)` | L v and Lᵀ y |
| `loss(target)` | Half squared error, tissue gradient and its change. For residual r, gradient curvature includes both Jᵀ dr and Lᵀ r. |
| `training_loss(target, predict, parameters, tangents)` | Loss, gradients of the predictor parameters, and their change including the curvature of the predictor. |
| `variance(noise, probe, dstd=...)` | Linearized variance of the real pairing with the probe and its directional change, including the optional change in tissue standard deviations. |
| `normal_response(b, lam=...)` | Solution z of (JᵀJ + λ I) z = b and the response with right side −(LᵀJ + JᵀL) z. |

For training, supply a smooth deterministic PyTorch predictor of x with
explicit detached parameter and tangent tuples. Its forward value and JVP
must match the point and direction exactly. Use
`x, d = torch.func.jvp(predict, parameters, tangents)` when building the
plan. The prediction is replayed for the nested parameter pullback.
No optimizer or step count is selected. Use the returned tuples directly
and rebind after any update.

For real `Noisy` inputs with standard deviations D and fixed channel
covariance C = B Bᵀ, variance is the squared norm of Bᵀ D Jᵀ probe.
The calculation uses the stored Cholesky factor along the declared axis
and is deterministic. Without a covariance use B = I. Changing the width
of a zero-noise coordinate or varying C is outside the contract.
The normal solve holds the positive shift and right side fixed. Optional
positive inverse diagonal preconditioning uses symmetric scaling. CG checks
the scaled equations and both original residuals relative to their right
sides, globally with an encoding or readout and otherwise per voxel. The
defaults are 100 iterations per solve and tolerance 1e-5. A residual check
alone does not bound image error independently of conditioning. Explicit
finite iterations have [a separate contract](solver-responses.md).

## CPU evidence

[Tests](../../src/tests/test_signal_products.py) perturb tissue and coil
maps together in a four-contrast two-coil acquisition, compare weighted
Cartesian SENSE against a centered complex128 Fourier matrix, and prohibit
native dense linearization. They exercise single-contrast, three-contrast
and whole-stack passes. Central differences at 1e-4 check the loss
curvature, variance change including changing noise, and the response
of a dense double reference solve. The tests also check reuse after
source mutation, an inconsistent materialized broadcast, missing custom
rules and failed CG residuals.

A four-pulse example differentiates prescribed RF rotations and Euler
recovery in rate and pulse interval. The mixed response agrees with the
closed discrete recurrence and differs from continuous exponential
recovery. Another example varies the prescribed time of a nonlinear reset
in Euler and explicit midpoint programs. Independent augmented-matrix
powers check pre/post observations, controls, stage times and mixed
derivatives of the two discretizations, with fixed step counts. The
caller must keep the event interior and the ordering and counts fixed.

A shared explicit square, generated diagonal and automatic cross-voxel
readout with a complex skip connection exercise mixed products, loss
curvature, correlated noise and a normal response against complex128
dense references. A sigmoid tissue predictor checks parameter gradients
and curvature against double reverse AD. Implicit event location,
changing topology, arbitrary program partitions, general training graph
capture, continuous adjoints and accelerators remain outside this scope.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q src/tests/test_{signal_products,signal_curvature,signal_derivative_targets}.py
```
