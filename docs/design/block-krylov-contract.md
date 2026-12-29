# Multi-RHS solver contracts and reference cases (#260, M0)

This note and its dense FP64 reference are design groundwork, not a new
compiler transformation or solver. No production code, option defaults,
kernels, memory policy or automatically selected algorithms are changed.
Block algorithms and subspace recycling must remain explicitly selectable,
or permissible in an intentionally enabled automatic algorithm-selection
mode. An explicit scalar solve, custom loop, pinned finite trace, requested
initial iterate, preconditioner, stopping rule and precision remain under
user control; preserve unrelated operator and hardware optimizations.

## Current implementation (main c0448d4)

- `src/mrlang/_solvers.py::cg` solves `(N + lam I) x = b`. Its
  documented contract is Hermitian positive semidefinite `N` (it need not
  yield a positive definite system). It takes a specified start,
  preconditioner, iteration cap, and relative tolerance with periodic
  checks. The public function applies a rounding/tolerance floor and
  binds the preconditioner. Its fallback `_cg_in_python` uses scalar
  dot products over all entries of one problem, a recursive residual,
  and a rounding guard. This note does not change those rules.
- With compatible leading axes of `b`, `_places.images` and
  `_places.each` reshape to a stack of independent problems, using
  the working memory of one, with each start preserved. `_cg` also
  considers partitioned or laid-out operators. `_each.solve` may
  package these loops into a native entry, not couple their searches.
  `runtime/solvers.h::each` loops over images/parts, gets each whole
  image norm, and uses the existing part tolerance rule. Its aggregate
  return is not a new per-RHS convergence-status API.
- `runtime/solvers.h::cg` is a scalar CG/PCG recurrence with one
  x/r/p/q state and one set of reduction scalars per solve; with inverse
  preconditioning it additionally uses z and the scalar inner product
  of r and z. A warm start is applied before the recurrence; its
  stopping test is after a step. No block Gram matrix or shared
  Krylov basis is involved.
- ADMM's system in `_solvers._penalised` and
  `_tape.LinearSolve` is `N + rho sum_j G_j^H G_j` (including
  identity terms). Tape SOLVE records the RHS, shape, solve descriptor,
  rho scalar, and optional start. `LinearSolve.key()` identifies
  solve descriptors by live objects and settings; the normal operator
  and rho are supplied separately. It is not by itself a sufficient
  identity for recycling a numerical basis across calls. `resume`
  can reuse a known residual at a start, conditional on the same rho;
  that is not recycling a Krylov subspace.
- The ordinary public solver uses implicit derivatives of the
  converged solution: for a tangent solve, the RHS is `db - dK x`.
  `_autograd.Solution` reuses a solver in backward and forward mode at
  the known linearization. This is distinct from differentiating a
  fixed number of unrolled steps. Changing the recurrence of an
  explicitly unrolled solver changes its finite-step differentiation.
- In `src/mrlang/uncertainty.py`, `_Sensitivity.forth` transposes the
  recorded gradient graph for a single draw; the covariance probe loop
  obtains that draw with its original (seed, source index, draw index)
  and accumulates each result into `_Moments`. The optional linearity
  check draw is not included in the covariance estimate. The current
  memory contract is one draw at a time. Multiple tangents at one
  frozen linearization may be candidates for a bounded multi-RHS
  operator application; unrelated linearizations or forward replicas
  do not establish such compatibility.

## Separate mathematical contracts

### Independent batched scalar CG/PCG

For a fixed HPD operator K, preconditioner M, and independent RHS j,
write the scalar iteration using that column's x, r, p, q and z:

    r_j = b_j - K x_j
    z_j = M r_j
    gamma_j = <r_j,z_j>
    q_j = K p_j
    alpha_j = gamma_j / <p_j,q_j>
    x_j += alpha_j p_j
    r_j -= alpha_j q_j
    beta_j = gamma_new_j / gamma_j
    p_j = z_new_j + beta_j p_j

Inner products here are real on the appropriate self-adjoint quadratic
forms of complex vectors; M is the identity for unpreconditioned CG.
In exact arithmetic, stacking p columns for one K P application
changes none of these columnwise products or coefficients. Replacing
them by a single reduction, off-diagonal Gram matrix or shared search
direction is a different algorithm. Each lane needs its own iteration
limit, stop predicates and status; a converged lane freezes, while
others continue. It must not be updated by blocks that belong to
still-active solves. A fixed-step trace does not acquire a new early
stopping rule because another lane has converged.

Floating-point evaluation is a separate obligation: even columnwise
CG can have different finite iterates and stopping decisions if fusion
changes reduction order, precision, operation ordering, or rounding
guards. For example, among the randomized dense reference cases,
NumPy 2.3.5 on the Cloud CPU produced one stopping-count difference
with scalar vs batched reductions: seed 7260, trial 35, RHS index 4,
12 vs 14 steps, with threshold 1e-13. Their true residuals at step 12
were about 9.38e-14 and 1.39e-13, respectively; both final true residuals
satisfied the requested threshold. This is a reference observation,
not a native mrlang failure or a portable bit-pattern expectation. An
exact locked trace/status needs the relevant machine evaluation
contract preserved, not just equality of limiting solutions.

### Opted-in coupled block Krylov

Initially restrict to a shared HPD K with compatible known
preconditioning (unpreconditioned in this reference). Let the initial
residual columns be R0 = B - K X0. The polynomial block Krylov space
is the span of columns of R0, K R0, and higher powers. If Q contains an
independent basis of a subspace, a dense Galerkin reference solves

    (Q^H K Q) C = Q^H R0
    X = X0 + Q C

For exactly Hermitian positive definite K and full-column-rank Q,
Q^H K Q is HPD: every nonzero vector c has
c^H Q^H K Q c = (Qc)^H K (Qc) > 0. Thus the small system is nonsingular
and the corrected residual is orthogonal to the span of Q
(Q^H (R0 - K Q C) = 0). This does **not** make a residual small enough
for any particular RHS. Because Q is a shared search space, the
individual finite iterates are generally different from scalar CG.

A rank-deficient candidate basis is not a failure of the original
linear system. Deflate dependent directions (rank-revealing
orthogonalization) rather than blindly inverting a singular Gram
matrix. Keep every original RHS column, initial guess, result and
requested accuracy. A duplicate RHS does not disappear as a requested
output or uncertainty probe; a zero RHS is not an excuse to divide by
zero. A zero RHS with a nonzero supplied start may still require
iterations. Near dependence and scale disparities must not turn a
small RHS into a silent nonconvergence. A conservative reference can
normalize initial nonzero residual columns and truncate nearly
dependent basis directions, but must report an unresolved RHS if rank
exhaustion occurs before that RHS meets its tolerance. A real opted-in
implementation may explicitly restart or fall back on the same
system, with the requested controls. The dense reference does not
choose a production rank threshold or short-recurrence block-CG
algorithm.

Per-RHS true residuals are essential in opted-in modes. A Frobenius
relative norm alone can hide a completely wrong weak RHS: with
b1 = (1e8, 0), b2 = (0, 1), and residuals r1 = 0, r2 = b2, the
global relative residual is about 1e-8, yet the second relative
residual is 1. Check the requested tolerance/scale independently,
and distinguish an iteration cap or rank exhaustion from
convergence. A separate absolute tolerance is used in some of the
dense fixtures to illustrate a zero RHS with a nonzero start; it is
not an assertion that the current public CG API already has this
option or should change its relative stopping contract.

### Recycling a subspace, not a stale operator

A basis Q generated for K_old may be useful for a changed compatible
operator K_new, but the projected matrix and new residual must be
computed with K_new. Even the Galerkin correction for K_new merely
removes the projected residual; the full true residual can remain
large. The reference checks this by a two-matrix example in which
using the old projected Gram matrix is wrong. It is not a complete
recycling algorithm, a warm-start policy, or evidence that retaining
such bases is beneficial.

## Eligibility and user control

For a hardware-only shared operator application, require actual operator
equivalence or explicit dependency evidence for compatible calls,
correct layout and independent algorithm/state. For the initially
supported coupled or recycled solver class, additionally require explicit
permission and a known HPD contract (including compatible
preconditioning, when supported). The small dense reference checks
Hermitian symmetry and Cholesky plus exact matrix values and a dependency
token for this purpose; matrix-free production eligibility must be
established from the operator and its dependencies, not by inspecting
a dense matrix or guessing from shape.

A future compiler should distinguish:

- Matrix-defining values: encoding, coil maps, trajectory, weights,
  regularization, rho/lambda and all penalty terms, derivative
  linearization, current dependency versions, domain/distribution,
  orientation of operator/adjoint and relevant numerical representation.
  A changed RHS alone does not change K; conversely a same-shape image
  or same live Python object can have changed K.
- Algorithm-defining values: scalar vs opted-in coupled/recycled,
  preconditioner (including its state), each initial guess, tolerance,
  check and iteration cap, precision and finite-step vs converged
  implicit derivative semantics. For independent batching, per-lane
  settings may differ if the implementation truly preserves them.
- Numerical reuse lifetime and storage: basis ownership, invalidation
  of projections when K changes, rank/stability, size limits,
  synchronization/communication and full current residual checks.
  A plan should explain choices and fallback or refusal. Keep requested
  sample identities, number of draws, shared sources, and estimator
  denominator for uncertainty; rank reduction does not change the
  experimental sample count.

Users must be able to pin algorithms and starts, grouping size,
recycle policy/budget, preconditioner, stopping and precision, or disable
reuse. A cheap independent batched application is not authority to
replace an explicit scalar algorithm with a coupled one. Unknown
positive definiteness, singular/indefinite problems and unsupported
preconditioners need an appropriate requested solver/alternative or
a clear refusal, not silent modifications to K.

## Evidence and remaining work

Run from the root (Python and NumPy only):

    python compiler/test/test_block_krylov_reference.py

The reference compares separate scalar PCG and independently vectorized
PCG, including every pinned iterate (within FP64 numerical error),
per-lane checks, freezes and caps; a separate coupled dense Galerkin
reference checks rank deficiency, zero/repeated RHS, uneven convergence,
a near-dependence truncation refusal, Frobenius false convergence,
sample multiplicity, matrix-change projections and conservative
algorithm eligibility. 64 deterministic random HPD matrices also check
against direct FP64 solves and each actual true residual. Deliberate
shared-alpha and false-convergence-on-rank-loss mutants fail. These are
independent executable design examples; no existing solver was run or
modified, and no new formal theorem has been checked in Lean.

Remaining M0/M1/M2/M3 tasks include native/reference correspondence,
precise machine reduction and stop contracts, rank-stable block solver
and opt-in recycling implementation, compiler legality/provenance
guards, varied preconditioning/distributed/mixed-precision paths,
derivative-specific correspondence and memory-bounded streaming. Compare
total operator applications, basis memory, rank/orthogonalization work,
runtime and actual output/gradient accuracy on realistic CPU and A40
workloads under the original user settings. No performance benefit
or native/accelerator behavior is inferred from this small reference.
