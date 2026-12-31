# Opt-in mathematical problem selection: exact reductions (#259 M0/M1)

> **Scope note (30 December 2026):** The standalone mathematical
> reference is preserved from the tested checkpoint `b3987fc7`.
> The source inventory below describes its explicitly dated historical
> snapshot, not the current public API or implementation status.
> Current fixed CPU solver choices and admissibility are documented in
> `docs/design/shifted-choice.md`, `docs/design/least-squares.md` and #259.
> They supersede the historical inventory below. This reference does not
> authorize additional automatic mathematical transformations.

Design and independent FP64 examples, not a new planner, API or
solver. Since the historical audit below, the fixed CPU subset has
advanced: merged #790 adds explicit `implicit=True` for the converged
positively damped fixed-encoding data derivative, with separate primal
and reverse state estimates, precision locks and original-equation
checks. See `docs/design/least-squares.md` for current supported
semantics and exclusions (encoding and damping derivatives, for
example). The solver-state budget is not a measured whole-program peak.
The examples below do not test that implementation, authorize new
transformations or imply the remaining #259 milestones are met.
Broader integration remains subject to #151; #289 supplies verified
property facts, #290 handles more general numerical methods and explicit
singular solution conventions, and #294 concerns derivative contracts.

## Existing foundations and boundary

Audit of main `163e9e53ccd65f4efde2c223f72a44cd77ca1079`:

- `src/mrlang/_solvers.py::cg` takes the normal operator, RHS,
  regularization, initial state, iterations, tolerance/check cadence
  and an explicit preconditioner (default None). It uses C++ or
  fallback execution of that recurrence, and documents implicit
  derivatives of its converged system. `solver_plan` explains
  native vs callback execution of a chosen solver. This is not a
  reason to replace chosen CG with a new direct method.
- ADMM has a distinct already-documented default `precond="auto"`
  and explicit None meaning never. `_solvers.admm` tests its auto
  state, the actual rho policy and available split, and calls
  `_precond.chosen` conditionally. "Auto" for that preconditioner
  does not delegate the solver, its priors, number of iterations or
  convergence policy. Keep these existing defaults and overrides.
  `_precond.held/chosen` currently reason about operator/axes,
  iteration count, shapes, memory and device, reject unsuitable
  live/streamed/unsupported terms and may select no preconditioner.
- `_places.plan` uses known independent readout/other axes
  together with whether priors and extra penalty terms can be moved
  and where they act; `_layout.plan/solved` may change execution
  layout and transform priors consistently. This evidence can feed
  reduction eligibility, not permission to split a coupled objective
  or change the algorithm trace. `docs/design/whole-step.md`
  documents the native list-wide execution and memory/cost
  planner, and `rules-in-mlir.md` tracks normal and axis rewrites.
- `src/mrlang/_varpro.py::varpro` is an explicit existing nonlinear
  fit to a voxel's image series: a linear complex voxel amplitude
  is analytically fitted, other parameters use small LM solves,
  optional lam is specified relative to a normalized signal.
  `_model._Reduced` reduces each voxel's Jacobian/misfit products
  for fitting without encoding. The amplitude identity for local
  image data cannot be transferred to arbitrary global spatial
  encoding/design, other constraints, or coupled regularization.
  Preserve the selected local fit API and derivative semantics.

This is a contract audit, not a claim that existing MRLang code
performs incorrect reformulation. The references run independently.

## Exact alias-group reduction

Consider a synthetic eligible subclass: unshifted unitary DFT of a
1-D complex image with known coil sensitivities S, N=G R samples
in the image, uniform Cartesian k-space undersampling (k=R m for
m=0,...,G-1), no k-space weights, no field encoding, no other axes.
For each coil c, write its aliased data after a length-G unitary
inverse DFT as

    y'_c[g] = (1/sqrt(R)) sum_{j=0}^{R-1} S_c[g+jG] x[g+jG].

This follows by summing the G inverse-DFT roots of unity; it
preserves the data LS norm exactly. Independently validate the
actual sampling offset, Fourier normalization, coordinate grouping,
coils, axes and all weights for any extended use. The alias group
coordinate labels are n mod G; image-neighbor coordinates are not
generally in the same alias group.

For the user-chosen quadratic objective

    F(x) = (||A x-y||^2 + lam ||x||^2 + ||T x||^2) / 2

with positive lam, the normal system has a unique minimizer. If each
row of T operates on only one declared alias group, the objective
is a sum of independent local quadratics. On each group the
transformed data matrix is a C-by-R coil matrix and the complete
local least-squares design stacks it, sqrt(lam) I, and precisely
the regularizer rows for that group. The direct answer can use
an established QR/small solver; do not form the whole Cartesian
encoding matrix or global normal matrix in production.

The condition on T is deliberately sufficient for this explicit
row model, not an exhaustive detector of algebraic cancellations.
Full exact locality (including data weights, priors, constraints,
known model and actual axes) is an admissibility obligation. A
nonconstant weight in sampled k-space, nonlocal encoding or
spatially coupled prior can invalidate this use of the alias
group theorem. Unknown/approximate structure needs a conservative
fallback or an explicitly allowed approximation, not an assumed
zero coupling. In particular:
a nearest-neighbor spatial difference has edges between alias
groups and couples the objective. Dropping its rows or retaining
only some local blocks solves another problem; storage partitioning
with correct exchanges is a different possibility.

The independent fixture verifies this alias identity and adjoint
directly against FFTs, uses a complete small augmented-system
SVD as the independent oracle, and compares an exact local
direct solve and a matrix-free CG solve at achieved accuracy
for the original same objective. The invalid coupled-regularizer
case in the fixture has a strictly worse objective and a nonzero
original-system residual when one silently drops that regularizer.

## Conditional analytic elimination with coupling retained

For the optional conditional block reduction of a complex least
squares problem, combine **all** data/regularizer rows (and any
nonzero targets) in a design [A E], and denote variables x,z.
For fixed x, if G=E^H E is HPD, the conditional minimizer is

    z*(x) = G^(-1) (E^H y - E^H A x).

The complete original quadratic has equivalent reduced objective

    F_reduced(x) = (x^H H x)/2 - Re(x^H h) + c
    H = A^H A - (A^H E) G^(-1) (E^H A)
    h = A^H y - (A^H E) G^(-1) E^H y
    c = (||y||^2 - (E^H y)^H G^(-1) E^H y)/2.

This is exact when every eliminated variable is recovered by the
conditional minimizer with the actual domain and constraints, and
its stability and cost are separately admitted. It is not necessarily
local, even if the original signal parameters enter a model linearly.
A nonlinear or block-coupled constraint/regularizer needs a justified
conditional solve or refusal. If the eliminated block is not
injective, its conditional optimum may lack a unique
representative. The fixture refuses it; a different explicitly
authorized least-squares/gauge contract belongs to #290, not
implicit rank truncation, substitution of a pseudoinverse or
new damping.

The dense small Schur formula is the *reference*, not a proposed
globally materialized normal matrix. Production candidates may use
QR, an operator subsolve, or compatible local solves with proven
conditioning. If the subsolve is inexact, account for its effect
on the declared accuracy and semantics. A Schur formulation can
increase coupling or work per application; not all admissible
reductions should win.

At a smooth exact conditional optimum, the first derivative of the
**reduced objective value** with respect to a retained parameter
has an envelope identity because the gradient along the
eliminated feasible directions vanishes. The recovered eliminated
variables' derivative still requires the derivative of their
conditional solve. If the gauge, constraints, target or weights
depend on the parameter, their declared dependencies also matter.
A finite iterative subsolve, nonlinear nonstationarity or rank
change cannot silently use that stationary derivative as a
replacement for finite-step differentiation. The reference checks
full objective-value equivalence even away from the reduced
optimum; higher-order and full derivative validation remain under
#294 and #173.

## Algorithm authorization and concrete planning costs

A selection capability must separate its legal candidates from
the planner's preference:

1. Record the original user objective, domain, constraints,
   requested solution/gauge, weights, derivative mode and numerical
   accuracy, plus any fixed solver, formulation, preconditioner,
   initial state, iteration count/check schedule, randomization
   and other numerical locks.
2. Require eligibility/provenance for each proposed reformulation or
   preconditioner, including actual operator/regularizer
   dependency versions and the selected arithmetic semantics. Only
   options separately delegated by the user may change. Explicit
   CG, ADMM, FISTA, custom loops and finite/unrolled algorithms are
   not invitations to replace them with a faster mathematical
   method. Unrelated legal execution optimizations stay available.
3. Filter candidates by pins, budgets and compatibility **before**
   ranking. Recommendation/inspection is separate from execution;
   even a correct inexpensive direct minimizer can be illegal for
   a chosen one-step CG trace (the fixture gives an explicit
   output difference). A locked unavailable or invalid plan must
   produce a clear diagnostic, not fall back by changing a pin.
   With independently delegated preconditioning, no preconditioner
   may be the chosen candidate; with an explicit None, it is
   binding. Use a recorded numerical trace/algorithm contract for
   finite differentiation, not merely a boolean "solver supports
   finite iterations".
4. Compare costs only at the declared matched accuracy and
   solution semantics. Expose candidate eligibility/exclusions,
   estimates, chosen method and actual setup/iteration/status,
   residual checks on the original problem, memory/recompute and
   reproducibility/fallback. Hardware changes can invalidate
   estimates without invalidating the scientific objective. A
   numerical replay can require stronger guarantees than replaying
   a selected algorithm name.

For the initial local Cartesian case, let C be coils, R alias
factor, G groups, L local regularizer rows per group.
Approximate work/memory terms, not measured speed:

| Candidate | Setup and solve work | Important storage |
| --- | --- | --- |
| Local direct QR | One data IFFT per coil: O(CG log G); G small QR factorizations of (C+R+L)-by-R designs O(G(C+R+L)R^2); subsequent solves with unchanged factors cost O(G(C+R+L)R), including transformed RHS action. | Keep QR factors O(G(C+R+L)R) if reused, or stream group blocks; include maps, data/output and local temporary storage. |
| Matrix-free CG | Each normal product A^H A plus penalty action uses a forward/adjoint pair of C length-N FFTs (O(CN log N)), coil mixing and penalty operations; iteration count and convergence unknown until validated. Initial and final true residual work depends on the specified stop/start. | O(N) search vectors, maps and data; include FFT workspaces and layouts. Budgeted CG may stream groups/arrays where legal. |
| Exact Schur via operator subsolves | Apply H as K_xx minus K_xz G^(-1) K_zx; count all inner solves, setup of reusable factors/preconditioners, b reduction, and z recovery. | Potential retained factors/inner solve buffers as well as outer vectors. Never materialize global dense H solely for the transformation. |

These are qualitative estimates with ordinary dense QR and FFT
cost assumptions. They do not prove actual acceleration, stability,
setup amortization, cache behavior or which method wins on specific
CPU/GPU. Factorization and any model/weight changes invalidate
the relevant reused setup; if reused across RHS, derivative probes
or iterations, count that actual lifetime and dependency identity.
Measured synchronization, operator/preconditioner counts, actual
residuals and accuracy, memory and derivative costs, single/multi
device placement, and hardware-specific setup remain needed.

## Independent executable evidence

Run with Python and NumPy:

    python compiler/test/test_opt_in_algorithm_selection_reference.py

Four standalone unittest groups pass. There are 32 seeded complex
regular Cartesian cases comparing true FFT aliasing, independent
adjoints, the dense augmented SVD, local grouped solves and
matrix-free CG against the same objective with positive identity
and local regularization. A spatially coupled difference example
checks rejection and quantifies the wrong-objective alternative.
Another 32 seeded coupled complex quadratics verify Schur
elimination/recovery against a direct SVD and full objective-value
equivalence both at and away from the minimizer; a singular block
is refused. An illustrative legality filter, using arbitrary
hypothetical cost/byte inputs (not hardware measurements), checks
method, formulation, preconditioner, finite-trace and memory locks,
rejection for missing eligibility, and a one-step CG output that
differs from the direct optimum.

Local diagnostic run: the 32 separable matrix-free CG cases used
7--20 normal applications (initial residual included, external
true-residual check excluded), maximum true normal-residual norm
2.70e-12 and local-vs-CG objective difference 3.56e-15. In the
coupled example, dropping the regularizer increased the original
objective by 0.489 and left original normal-residual norm 1.87.
Three local deliberately mutated references (accept cross-group
penalty, ignore solver pin, omit Schur coupling) failed these
checks. The small synthetic block rank is tested numerically
only for the finite reference fixtures, not as a generic proof
or production threshold.

These are CPU-only independent contracts, no native execution or
Lean proof, implementation, A40, benchmark, or production API.
Once #151 is stable, support exact typed IR facts of the admitted
problem, link #173 conditional equivalence and guard proofs to
real passes, then validate actual methods and primal/derivative
behavior on representative CPU/A40 workloads under full explicit
user controls.
