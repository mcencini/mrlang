# Exact objective and masked training statistics (#283)

> **Scope note (30 December 2026):** The standalone mathematical
> reference is preserved from the tested checkpoint `b3987fc7`.
> The source inventory below describes its explicitly dated historical
> snapshot, not the current public API or implementation status.
> The training activation-budget repairs in #726 do not establish a general lifetime/cost-aware planner (see #283 and #173 comment 8215505357). The quadratic reference is not an implemented objective rewrite, nor an actual MRI training or memory benchmark.


Local pre-implementation verification/reference only; not a new loss, optimizer,
solver, compiler pass or claimed performance result. Implementation after stable
#151; share the structure facts (#289), invalidation (#257), differentiation
(#294) and explicit locks (#297). No changes to the chosen reconstruction,
training method, objective, optimizer, stopping, masks, randomness or precision.

## Relevant existing boundaries

At the audited main `163e9e53ccd65f4efde2c223f72a44cd77ca1079`,
`src/mrlang/_linop.py::LinearOperator.N` exposes the normal operator;
`_solvers.py::cg` uses user-specified solves; `_tape.py::Native.normal` and
the whole-step representation can reuse that structure. `_unrolled.py::Unrolled`
and user's PyTorch forward/backward/loss preserve chosen steps. None of these facts
constitutes a compiler pass authorizing substitution of an arbitrary user loss
with a quadratic. #308 merged exact zero-start pruning (including zero
parameter gradients and RNG preservation), and #296 merged a native proximal
gradient-convergence check reducing live allocations. These are relevant
existing optimization evidence, not proof of the #283 training goals or a
physics-guided workload benchmark.

## Fixed linear encoding and real-coordinate complex derivative

For an explicitly selected training mask M, data b_M, encoding A_M and
nonnegative diagonal weights W_M, define the *specified* objective

`L = 1/2 ||W_M^(1/2) (A_M x - b_M)||^2`.

The exact normal statistics K=A_M^H W_M A_M, h=A_M^H W_M b_M and
c=b_M^H W_M b_M give L=(Re(x^H K x)-2 Re(x^H h)+c)/2, and the Euclidean
gradient in real coordinates represented by complex x is Kx-h. Normal
operator equivalence and scaling must respect actual W, sample selection and
normalization. Do not equate arbitrary density weights with inverse noise
variance or nonquadratic/normalised L1-L2 SSDU losses with this objective.
Do not explicitly materialize a global K in a production MRI application:
the fixture is deliberately small and dense. Reuse an existing exact or
explicitly approved approximate normal representation only where legal.

If A, W or b changes with parameters, the above *image* gradient is only one
part of the chain rule. With r=A x-b, directional derivative is
Re((dA x + A dx - db)^H W r) + (r^H dW r)/2.
A frozen-statistics derivative drops the other dependencies. If a target is
unsupported, refuse the shortcut or use the original path. Treat a cache of
fixed numerical artifacts separately from the executable plan; weights,
masks, input data, model/learned coefficients, version, precision and dtype
are relevant dependencies. The fixed reference has a diagonal W; general
joint weighting requires a different lawful partition argument.

## Keep the objective accurate, including its value

The expanded loss can catastrophically cancel when residuals are small
relative to sample values, even in a case where Kx-h agrees with the direct
image gradient. Do not use an expanded scalar for validation/early stopping,
loss normalization, adaptive step control or reporting unless its numerical
error is bounded to the requested accuracy. Retain the stable residual-based
evaluation when necessary; gradient optimization does not imply a cheaper
scalar loss or justify changing the optimizer. Avoid extrapolating the small
reference's behavior to NUFFT/Toeplitz approximations or all FP32 gradients.

## Data separation, additive reuse and explicit choices

Cache only training statistics derived from the exact declared training
subset. Use the independent validation subset for the user's specified
criterion; do not allow it to enter training or normalization implicitly.
The example mutates held-out data, weights and encoding rows while keeping
training rows unchanged, requiring the training stats/value/gradient to
remain identical. The direct full-union statistics *do* change the training
gradient and are intentionally rejected. Common calibration is only shared
if the declared protocol allows it; this fixture does not establish that
real acquisition preprocessing is leakage-free.

Disjoint row masks of a fixed encoding with consistent additive diagonal
weights give additive normal statistics in exact arithmetic. Overlap, changed
weighting/normalisation, shared correlations and finite-precision subtraction
can invalidate a proposed reuse. The identity permits bounded lawful
aggregation; it does not permit replacing the user's selected masks, training
algorithm, validation scheme or stopping criteria. If the caller explicitly
uses residual-space evaluation, preserve that path or ask for opt-in to a
numerically distinct transformation.

## Local verification and remaining gates

Run the independent NumPy reference with
`python compiler/test/test_training_quadratic_reference.py`. Cloud local
run: 128 complex128 random fixtures, each comparing direct residual,
normal form, analytic full parameter derivative and central differences;
separate held-out perturbation and disjoint-mask aggregation checks. A
float32 cancellation example gives direct loss 0.015625 versus expanded
loss 8.0 on NumPy 2.3.5 locally (the gradient is [0.125, -0.125] either
way). This is a counterexample, not a universal bound nor speed claim.
The assertion checks unequal scalar results rather than requiring identical
floating promotion across NumPy versions. Both unittest groups pass.
Full native correspondence, solver/training integration, actual cold/warm
CPU/A40 latency and peak memory, SSDU protocol and true time-to-quality
experiments remain unverified. Keep #283 milestones open until their gates
are met.
