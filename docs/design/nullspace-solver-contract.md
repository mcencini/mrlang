# Singular systems, null spaces and explicit gauges (#290 M0/M2)

> **Scope note (30 December 2026):** The standalone mathematical
> reference is preserved from the tested checkpoint `b3987fc7`.
> The source inventory below describes its explicitly dated historical
> snapshot, not the current public API or implementation status.
> Since this audit, #579/#588/#603 and follow-ups introduced fixed CPU LSQR/LSMR and damped derivatives; see `docs/design/least-squares.md` and #290. Older solver/AD descriptions below are historical. General explicit null-space/gauge support, actual peak memory and hardware validation remain open.


Design and independent FP64 examples, not a new solver, null-space
discovery engine or automatic policy. #289 covers the structural facts
needed for admissibility; #260 covers block/recycled algorithms. This note
addresses the solution convention, incompatible data, and what the chosen
preconditioner and derivative mean on singular systems. No production
paths, optimizations, kernels, defaults or solver locks are changed.
Implementation remains after the stable composable compiler (#151).

## Existing source audit

Main `163e9e53ccd65f4efde2c223f72a44cd77ca1079`:

- `src/mrlang/_solvers.py::cg` documents a Hermitian PSD normal operator,
  relative residual stopping with a rounding floor and checks at the
  configured iteration intervals, a supplied initial state, and an
  inverse-type PD preconditioner. It also documents implicit derivative
  re-solves, no gradient for the initial state/preconditioner and no
  second derivatives. Its statement that a preconditioner changes speed
  rather than solution needs a qualified meaning for a nonunique
  solution: a fixed objective/linear system alone does not determine the
  representative.
- `square` only refuses unequal input/output shapes; it does not
  certify PSD, coercivity, compatible RHS, rank or the user's gauge.
  `_cg_in_python` uses r=b-Kx at a warm start and z=M r for fixed
  inverse preconditioning. A rounding guard may stop an unregularized
  solve. This alone does not establish a null-space convention or a
  certificate of solvability.
- `runtime/solvers.h::cg` reduces against the original residual
  and tests after the step at configured intervals. Its current
  guard for a possible unregularized singular system depends on
  zero rho and lam; positive rho multiplying differences may still
  leave an unobserved constant or per-component gauge. The guard
  is not a proof of injectivity. `_solvers._penalised` really uses
  N + rho sum_j G_j^H G_j, where G can be nonidentity or identity.
  Positivity of the coefficient of a nonidentity penalty alone does
  not eliminate all null directions.
- `src/mrlang/_precond.py::bind` accepts Circulant or a LinearOperator;
  `_Fixed` checks matching image shapes, not a gauge invariant range
  or a certificate of definiteness. Its operator is the approximate
  inverse; treating it as the system or metric changes the problem.
- `src/mrlang/_autograd.py::Solution` applies a tangent/adjoint solve
  to the derivative of b-Kx at the supplied x. No separate moving-gauge
  equation is represented in that interface. Its documented linear
  inverse identity needs an actual solution-map convention when K is
  singular. See #294 for broader derivative requirements.

This is a source contract audit and a separate mathematical reference,
not a demonstrated failure of the current native solver on MRI data.

## Specify the stated problem, not an easier substitute

Let K be finite dimensional, Hermitian PSD on the declared Hilbert space.
Let N have orthonormal columns spanning **all** of ker(K) in that space,
P=I-NN^H, and Q any orthonormal basis of range(P). The reference uses the
standard complex Euclidean inner product; on a real-restricted or other
metric space the compatible adjoint, orthonormality and norm must all
use that same declared space. In exact arithmetic:

- Kx=b is consistent iff N^H b=0. If compatible, the minimum Euclidean
  norm solution is x_min=Q (Q^H K Q)^(-1) Q^H b. Every solution is
  x_min+N c and has equal residual and objective fit but not generally
  equal norm. In particular, testing the true residual alone cannot
  certify minimum norm or a user-selected gauge.
- Given a compatible b and an explicit gauge C^H x=g with
  C^H N square invertible, x_g=x_min+N (C^H N)^(-1)
  (g-C^H x_min) is the same fit/linear-system solution, uniquely
  selected by that gauge. Rank-deficient or excessive constraints
  require separate compatibility and uniqueness conditions. An
  arbitrary constraint on the identifiable range may change or make
  infeasible the scientific problem.
- An incompatible b has irreducible true residual at least
  norm(N^H b). Solving Kx=P b is compatible, but is a changed
  system. It also gives an LS solution of Kx approximately b,
  which is a distinct valid *requested* formulation. Do not silently
  project b, lift K by adding lambda I, or declare convergence of
  the original equation from a projected residual when it is
  incompatible. Show compatibility defect and relevant status.
- Rectangular LS, min norm of x among minimizers of norm(Ax-y),
  differs from exact solution of Ax=y. The latter can be
  inconsistent even while K=A^H A and b=A^H y give a compatible
  normal system. A nonzero data residual is not necessarily a
  failed LS solve; its normal residual A^H(Ax-y) can vanish.
  An arbitrary extra term added to the normal RHS is not covered
  by that compatibility fact. The same principles apply to the
  user-specified weighted/damped problem with its actual operator,
  penalty and corresponding adjoints, not an unannounced replacement.

The known basis in these small examples is exact up to the stated
FP64 evaluation; in production, completeness, actual domain and
operator dependency provenance are needed before claiming its
orthogonal complement coercive. A few nearly-null vectors or a
truncated numerical rank are different evidence, not an exact
kernel certificate. Validate any approximate removal under separately
authorized error semantics.

## Warm starts, preconditioners and stopping

For compatible Kx=b, unpreconditioned exact CG's residual and search
directions lie in range(K). The initial component N^H x0 remains.
Thus zero-start CG can select the Euclidean minimum-norm solution
when it converges, but warm-start CG need not. If b=0, any x in
ker(K) already solves the system; the appropriate action depends on
the selected initialization, stop convention and representative.

For PCG with a fixed SPD inverse M, z=M r need not belong to range(K).
With K=diag(2,0), b=(4,0), and M=[[2,1],[1,2]], an exact first
PCG step from zero gives x=(2,1), while the minimum Euclidean norm
solution is (2,0), and unpreconditioned CG from x0=(0,7) gives
(2,7). All three true residuals are zero. The first is the
minimum M^(-1)-norm representative (N^H M^(-1) x=0) from zero;
an arbitrary preconditioner is not merely a speed choice for the
Euclidean minimum-norm solution of a singular system.

For an explicitly selected Euclidean range-restricted solver, one
may define the fixed inverse as P M P, or equivalently Q^H M Q in
reduced coordinates. This is PD on range(P) if M is PD there, even
though the embedded full-space P M P is singular. Enforce the
selected gauge on x0 and its corrections. Adding projection changes
the algorithm/trace if the user instead requested ordinary PCG.
Singular, indefinite or variable preconditioners need method-specific
contracts rather than an implied fixed-SPD PCG guarantee. A
preconditioner that mixes identifiable and null directions may be
admissible for another explicit solution convention but not for
locked Euclidean range invariance.

A future plan must record at least:

- requested problem (rectangular LS, exact Hermitian system, projected
  or constrained system), data/system weights and scaling, declared
  null directions and domain, gauge/initial-state policy;
- relevant true data/system/normal residual as specified by the
  user, its norm and scaling (including zero RHS), normal-equation
  compatibility defect, constraint defect, and separate absolute/
  relative stopping tolerances, checks, cap and breakdown status;
- whether a residual is computed recursively, recomputed on the
  full original operator, or projected. Report all appropriate
  diagnostics without silently redefining the stop or introducing early
  stopping/new restart in a pinned finite trace;
- selected residual/preconditioner metric, fixed/flexible method,
  range-preservation requirements and admitted certificate evidence.

If one requests LSQR/LSMR for A and A^H, use precisely the requested
problem, damping and stopping convention; do not silently substitute
CG on K merely because their exact minimizers may coincide.
The example deliberately prefers neither formulation and does not
implement LSQR, LSMR, MINRES, GMRES, a new multilevel algorithm or
an automatic solver-selection policy. For coarse correction, explicit
null-space/constraint preservation across levels and compatible coarse
systems have to be established; a coarser fit is not the selected
fine problem. See #259 for the separately opted-in algorithm chooser.

## Differentiation of the representative

With fixed compatible rank and moving K,b, the differentiated
equation is still K dx=db-dK x. It fixes only the identifiable
component. For selected C^H x=g, differentiate the actual gauge too:
C^H dx=dg-(dC)^H x. For an orthogonal minimum-norm representative
the gauge C=N can itself move. For example, take
v(t)=(cos t,sin t), K(t)=v(t)v(t)^T, b(t)=v(t).
The constant-rank minimum-norm answer is x(t)=v(t). At t=0,
db-dK x=0, so a minimum-norm solve of just the derivative
equation gives zero, incorrectly: dx=(0,1) is required by the
moving gauge. Validate both the derivative equation and the gauge,
including its parameter dependence. Rank change, incomplete gauge
or incompatible derivative directions can require refusal or a
different explicitly selected sensitivity contract; do not assume
smoothness automatically.

No fixed-point derivative substitutes for differentiation of the
actual finite iteration, initial state or projection if that was
selected. Preserve algorithmic locks, precision, status and
user-supplied derivatives. The above exact identities are not
a bound on floating-point accuracy under arbitrary conditioning.

## Verification and remaining work

Run from the root (Python and NumPy only):

    python compiler/test/test_nullspace_solver_reference.py

Five standalone unittest groups pass. In 64 seeded complex masked
path incidence fixtures, the known null-space complement solves
the compatible normal problem independently of an SVD least-squares
oracle. Missing edges (including singletons) and phase-demodulated
anchors construct multiple gauges; a repeated row with oppositely
perturbed measurements gives an irreducible nonzero data residual
while the normal residual vanishes. The reference additionally
checks singular/incompatible b (projected residual zero vs true
residual five), compatible nonunique warm-start and SPD PCG
representatives, a constraint that is not merely a gauge, and the
moving-null-space derivative against direct SVD finite differences
at three step sizes.

The local thresholds are for these small fixed-rank FP64 matrices,
not production compatibility/deflation tolerances. No native
algorithm has been run or changed, no formal Lean proof is claimed,
and no hardware timings or accelerator outcomes are inferred.
Once the compiler and explicit solver contract are stable, the above
obligations can be linked to actual IR eligibility, native algorithm
execution/diagnostics and derivatives, and CPU/A40 validations.
Separately compare rectangular/native LSQR/LSMR, indefinite and
general methods, appropriate preconditioners, block/elimination
and multilevel candidates against independent trusted solvers and
realistic MRI workloads using the user's exact selected contract.
