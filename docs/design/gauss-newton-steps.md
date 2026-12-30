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

This contract covers one unsmoothed MultiEcho or InversionMultiEcho fit
with a positive scalar penalty in the normal float32 range. The penalty
also controls directions the signal ignores, including imaginary parts
of real maps. A positive shift alone gives no conditioning guarantee.
An exactly zero residual before a requested inner step or invalid
curvature raises. There is no tolerance, line search, adaptive damping,
preconditioner, encoding or convergence assumption.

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
