# Mixed derivatives of parameterized estimation problems (#294)

For the current implementation and its first-order guards, see the
[derivative inventory](derivative-coverage.md). The reference below is historical.

This is a pre-implementation verification contract, not a second derivative
feature, a new solver, a proposed automatic choice of solver, or a completeness
claim. Implementation follows stabilization of #151; connect to #173, #230,
#260, #283, #289 and #291 rather than creating another AD pipeline.

## Source correspondence and current boundary

At main c0448d44ea57f4e493e6bdd811c87a8af1bfcb83,
`src/mrlang/_autograd.py` has `Once` (lines 134–178), whose ordinary backward
deliberately refuses second derivatives via an input-connected `_Refuse` edge.
`_Transposed` (103–131) calls an existing JVP for transposition; that is not a
general nested parameter derivative rule. `Solution(Once)` (294–315) defines
the first-order solve at a fixed primal x with source b-Kx; its own comment
explicitly notes no second derivative. `ProximalSolution(Once)` (317–348)
uses first-order tangent/adjoint callbacks at fixed arguments. Preserve these
refusals until the compiler actually supports and verifies the relevant
parameter-dependent derivative. Do not remove the guard just to make a
nested transform return a tensor.

The reference in `compiler/test/test_implicit_second_order_reference.py` is a
standalone NumPy oracle, independent of MRLang, PyTorch and AD. It demonstrates
one exact smooth problem, not that any current MRLang path supports it.

## A minimal nontrivial exact reference

Let parameters s,t be real; A and y complex; lambda positive. Let each vary
bilinearly with s,t, including a nonzero mixed term. Define

- K = A^H A + lambda I; b = A^H y; Kx = b.
- K_i = A_i^H A + A^H A_i + lambda_i I;
  b_i = A_i^H y + A^H y_i.
- K_st = A_st^H A + A_s^H A_t + A_t^H A_s + A^H A_st + lambda_st I;
  b_st = A_st^H y + A_s^H y_t + A_t^H y_s + A^H y_st.
- K x_i = b_i - K_i x; K x_st = b_st - K_st x - K_s x_t - K_t x_s.

Each derivative solve is a matrix-free action in the envisioned compiler,
not a reason to synthesize dense K or a Hessian in production. Dense matrices
are deliberately confined to the reference. The mixed real derivative of
L = ||x-target||^2/2 is Re(<x_t,x_s> + <x-target,x_st>), using the
complex Hermitian inner product. Omitting the second term is not the exact
mixed curvature of this problem.

For a fixed Hermitian positive-definite input noise covariance C =
E[delta-y delta-y^H] and complex-linear map J = K^-1 A^H, the complex covariance
V = J C J^H obeys
V_st = J_st C J^H + J_s C J_t^H + J_t C J_s^H + J C J_st^H.
J jets use the same solve identity with right-hand side A^H. If the noise
covariance depends on the parameters, additional product terms are necessary.
For circular noise with equal independent real and imaginary quadrature variance
sigma^2, C = 2 sigma^2 I; no implicit change of covariance convention is allowed.

## Differentiate the selected target, not a replacement algorithm

The same fixture differentiates the exact prescribed four-step Richardson
recurrence x_next = x + step (b-Kx), starting at zero with constant step.
Its derivatives advance simultaneously, with the old x, x_s, x_t, x_st
on the right hand sides. It has a different mixed derivative from the
converged solution; after 800 contracting iterations the two agree for
these fixtures. This is not a recommendation to use Richardson or 800
steps: it is a simple independently checkable discriminator between
finite-program and converged-root semantics.

An eventual compiler should require explicit user permission for switching
between finite derivative, root derivative, approximations, truncation,
Gauss–Newton, or surrogate objectives. Expose the target, derivative order,
solver and stopping criteria, primal/adjoint residuals, numerical
assumptions, and missing rules. Exact requests must fail explicitly where
the selected rules do not exist. Constant step and initial state are
fixture assumptions; if the user's algorithm differentiates either of them
the resulting terms must not be dropped. User-supplied derivatives and
manual choices remain first-class.

Positive ridge here ensures a unique smooth solution locally. This example
cannot establish implicit differentiability of singular/nonunique solves,
ill-conditioned or nonconverged problems, active-set changes, nonlinear
proximal fixed points, or discontinuous stopping decisions. Their conditions
and contracts require separate tests/proofs. Never imply that a finite
iteration derivative equals a converged derivative because the primal
happens to have small residual; derivative conditioning and accuracy need
their own validation.

## Executable evidence

Run with Python and NumPy (no MRLang build):
```sh
python compiler/test/test_implicit_second_order_reference.py
```

Local Cloud run: 128 deterministic complex 5-by-3 fixtures, with first
derivatives of x and V, mixed derivatives of x, V and scalar loss, reversed
parameter order, covariance structure, four-step primal and derivative
checks, and comparison against a converged recurrence. Both unittest groups
passed. For mixed derivative central differences, the maximum across seeds
of ||analytic - difference|| / max(1, ||analytic||) was:

| Target | h=0.002 | h=0.001 | h=0.0005 |
|---|---:|---:|---:|
| x (root) | 4.31e-6 | 1.08e-6 | 2.69e-7 |
| V | 1.36e-6 | 3.39e-7 | 8.47e-8 |
| loss (root) | 4.75e-6 | 1.19e-6 | 2.97e-7 |
| x (four steps) | 2.27e-7 | 5.67e-8 | 1.41e-8 |

Absolute norm difference between four-step and root mixed derivatives ranged
from 0.0847 to 0.801. This supports a semantic test separating the two
targets, not a universal bound on error or a performance result.

Future implementation validation: compare compiled products with these
references without loosening tolerances; add explicit negative cases,
conditioning/error policies, nonlinear and non-smooth cases, AD rule
composition, and implementation correspondence obligations. Full compiler
integration, formal proof and actual CPU/A40 performance are still open.
