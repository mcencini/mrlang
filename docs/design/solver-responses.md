# Finite iterations and checked CPU solution responses (#294 M2)

The differentiation target is part of the call. For a finite algorithm use
`cg_steps`, [`gauss_newton_steps`](gauss-newton-steps.md) or
`Unrolled` with the chosen blocks. Those derivatives include the requested
starting state and recorded schedule. For a local equilibrium supply a
candidate solution to one of the explicit [CPU response functions](../../src/mrlang/_root_response.py).
That request can reject the candidate even if its solver returned normally.

## A reproducible difference

For a fixed diagonal normal with entries 1.2 and step 0.5, the two
nonzero groups of the [IST regression](../../src/tests/test_root_response.py)
keep their directions. In each group the coefficient multiplying the
shrunken right hand side is the geometric sum (1 − 0.4ⁿ) / 1.2 from
zero. At the minimizer the coefficient is 1 / 1.2. The test differentiates
the real image sum with respect to the data along a given direction and
then the group weight. Here are the analytic targets.

| Target | Mixed response |
|---|---:|
| One recorded IST iteration | −0.12569742 |
| Sixteen recorded IST iterations | −0.20949561 |
| Stationary group solution | −0.20949570 |

Both finite products are tested with and without checkpointing. Their
coefficients come from the requested recurrence, even if a different
solver could have found the optimum faster. A changing active set may
invalidate a smooth derivative even where a program chooses a subgradient.

## One response system

```python
import mrlang as mr
import torch

b = torch.tensor([1.0, 0.2], dtype=torch.float64)
q = torch.tensor(0.25, dtype=b.dtype)
point = b / (1 + q)
dx = mr.fixed_point_response(
    lambda x, y, a: y - a*x, point, (b, q),
    contraction=0.25, radius=1.0, tangent=(b, torch.zeros_like(q)),
)
```

For a pure step F and supplied x near x = F(x,p), let K be the
state derivative and B the parameter derivative. The products use
`torch.func` on the step with real pairing for complex variables.
No Jacobian, Hessian or inverse is assembled. Each request is detached.

* `tangent=u` solves (I − K) xᵤ = B u.
* `cotangent=g` solves (I − Kᵀ) z = g and returns Bᵀ z as a tuple.
* `mixed=(u,v)` solves for both first responses and then solves
  (I − K) xᵤᵥ = D²F[(xᵤ,u),(xᵥ,v)]. Both directions are constant.
  This includes state, state-parameter and parameter curvature.

All parameters and directions are tuples of detached CPU tensors.
Every differentiable dependency belongs in the step arguments. Supply
a smooth deterministic map with valid nested PyTorch rules. An explicit
detach, custom backward or hidden state in the supplied callback can
invalidate those premises.

The caller of `fixed_point_response` must establish smoothness in the
state and parameters on a neighborhood of the closed ball about the
candidate and a state Lipschitz bound q below one throughout that ball.
The candidate defect must be strictly below (1 − q) times its radius.
This makes the ball invariant with a unique local solution. Two
disjoint such balls can select different solutions, as tested on
x² = p. The inverse norm is bounded by 1 / (1 − q). A sampled product
violating the supplied bound triggers refusal. Passing samples cannot
validate an arbitrary user's bound.

The contraction gap must exceed the square root of the largest machine
epsilon among the inputs. The primal defect must be at most
(1 − q) tol max(1, ‖x‖). Each response solve iterates the linearized map
and checks its own equation residual against (1 − q) tol ‖rhs‖, with at
most `iters` evaluations. The check controls that linear solve at the
candidate. Errors in the point, curvature evaluations and earlier
responses can still affect a mixed product. There is no global accuracy
or uniqueness guarantee.

## Checked specializations

`ist_response(diagonal, b, weight, solution=x, step=h, ...)` accepts
directions in that argument order, with an optional tuple of
`joint_axes`. The point x is the image after the final proximal operation.
For a positive real diagonal D the step is
proxₕw(x + h(b − Dx)), using MRLang group soft thresholding. The prox
is nonexpansive, giving q = max |1 − hD|. Half the smallest group
distance to threshold bounds a ball with stable active sets. Positivity,
numerical separation, contraction and candidate accuracy are required.
The normal may vary within a group.

`calibration_response(sources, targets, ridge, solution=W, ...)`
differentiates the fitted kernel W against sample matrices S and T and a
positive scalar ridge r. With n source rows and λ = r ‖S‖² / n the
equation is (T − WS) Sᴴ − λW = 0. Its curvature spectrum lies in
[λ, λ + ‖S‖²]. Dividing the residual by the upper endpoint before
adding it to W gives q = n / (n + r). That step scale is fixed for the
derivative. The ridge term still varies with both r and S. Products use
sample-space multiplications. Redundant rows are allowed with sufficient
ridge. A zero source, zero ridge, poor bound or insufficient iterations
leads to refusal. This is a conservative test even for otherwise usable
calibrations. Discrete lattice selection and sample offsets stay fixed.
For overlapping patch extractions the caller supplies both gathered
directions and sums their pullbacks into shared samples.

## Evidence and boundaries

The tests use kernels from an actual `Grappa` fit and a grouped
`FixedPoint(ISTBlock(...))` image. Independent double precision
references solve a dense ridge equation, scalar bisections per group,
and a nonlinear equilibrium by Newton iterations. Central differences
and four-corner mixed differences use step sizes 0.02, 0.01 and 0.005.
The suite checks both mixed orders, real adjoint pairing, and refusal
at threshold changes, weak conditioning, nonconvergence and rank loss.

The line-search case tests the **solution** after `nmapg` against a
quadratic optimum. Its first iterate fails the stationarity check.
`adaptive_cg(implicit=True)` likewise differentiates the original damped
equation. The derivatives of discrete acceptance, storage or restart
decisions are outside these contracts. Finite Gauss–Newton steps use a
fixed update and fixed inner count. Checkpointing replays recorded work
in reverse mode. General adaptive finite tapes, noncontractive equilibria,
opaque first-order callbacks, arbitrary nonsmooth priors and accelerator
execution remain outside the checked CPU scope.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q src/tests/test_{root_response,proximal_curvature,grappa_calibration_reference,fixed_point_reference}.py
python -m pytest -q src/tests/test_{gauss_newton_steps,encoded_echo_steps,stationary_signal,cg_steps,adaptive_grad}.py
```

## Installed verification

At d58ec645 the [CPU wheel check](../../tools/check_solver_wheel.py)
passed 300 tests with zero JIT compilations, including all eleven
response checks using the public exports. The [build procedure](solver-delivery.md)
uses CPU libraries for x86-64-v4. The CPU response interface does
not support accelerator tensors.
