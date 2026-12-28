# Weighted normal operators: structural facts and eligibility (#289)

M0 design/reference note supporting #259 and #290, not a new inference engine
or solver. Source audit: main `c0448d44ea57f4e493e6bdd811c87a8af1bfcb83`.
Coordinate eventual implementation with #151/#173, preserving explicit
algorithms. Block/recycling methods (#260) and higher derivatives (#294) are
outside this note.

## Existing facts and where they stop

| Source | Current useful fact | Missing premise for stronger inference |
| --- | --- | --- |
| `src/mrlang/_linop.py`, `LinearOperator.N`, `_squared`, `_Compose._normal`, `_own_adjoint` | `A.N` is the represented normal; mirrored factors recognize a self-adjoint sandwich. | Injectivity of A or positivity of a middle factor. Self-adjoint is not positive definite. |
| `_linop.Multiply._own_adjoint`, `Diagonal`, `Sampling`, `Mix(packed=True)` | Equal-shape real multiplication and packed Hermitian matrix forms. A Sampling constructor checks imaginary parts, not a positive lower bound. | Sign, finiteness, rank, same coordinate basis and invariance after mutation. Real or packed-Hermitian weights can be negative, indefinite or singular. |
| `_linop._unitary`, `FFT._unitary`, `_rewrite._Names` | Isometry and coisometry are separate flags, and FFT's adjoint undoes it. | Do not infer the opposite one-sided inverse, tensor-axis independence, or commutation with nonconstant weights. |
| `_algebra._Block._own_adjoint/_normal`, `_rewrite._Held.form`; `NormalRules.cpp::ShareEnds` | Real-coefficient self-adjoint sums, disjoint-output block normal, compatible real/packed weight forms and legal common-end factoring. | Nonnegative coefficients, positive lower bounds or shared rank/kernel facts. Negative real coefficients are allowed algebraically. |
| `NormalRules.cpp::SubspaceGram` | Recognizes `B^H M^H M B`, and the once-weighted `B^H W B` with real W under structural guards; produces packed Gram matrices. | Full rank of B after each actual sampling pattern; positivity of W in the once case. Packed shape alone is not a certificate. |
| `_linop.RealPart/RealPairs`, `_layout._constrained`, `NormalRules.cpp::GatherNumbers` | Real-inner-product adjoints; real and complex scalar movement distinguished. | Record the actual scalar field and domain restriction at every composition/sum; no blanket complex-linearity or complex scalar commutation. |
| `_layout.weighted/about_image` | Pulls explicit adjoint-paired image weights out as factors of the same expression. | Nonzero weights where inversion is suggested; never interpret factoring as permission to commute a diagonal through a mixing/FFT operator. |
| `_solvers.cg/square/_penalised`; `runtime/solvers.h::cg` | Existing user-specified CG, shape admissibility, additive identity/penalty regularization, fixed inverse-type preconditioner recurrence. | `square` checks shapes, not definiteness; `rho > 0` for a difference penalty does not guarantee positive definite. Native guard depending on `rho == 0 && lam == 0` is a stopping-policy detail, not a sufficient structural certificate. |
| `_solvers.max_eig`; `_precond.Circulant/_Bound/_Fixed/bind` | Lanczos largest-eigenvalue estimate; floored spectrum and inverse of an approximate circulant; custom square inverse-type operator. | An estimated extremum or a type/shape check does not certify positivity, coercivity, conditioning or a fixed preconditioner. Check the actual finite represented floor, operator and scope. |

The table describes what source constructs/guards say, not a claim that the
current explicit CG API misbehaves on any particular hardware. In particular
the current documentation describes CG for PSD normals and an inverse-type
PD preconditioner; auto eligibility requires a separate complete contract,
including compatibility and any chosen null-space convention.

## Minimal guarded facts over the existing typed IR

Use facts on existing values/operations with provenance and dependency
versions (see #257). No separate symbolic IR. Record domain and codomain
(including inner product/scalar field, axes/layout and boundary convention),
structural property and any bounds, premises/proof rule or runtime guard,
scope, versions/precision policy and diagnostics for rejection.

For an exact finite-dimensional linear map A and adjoint on the declared
Hilbert spaces, K denotes A* W A. Here * is conjugate transpose for a
complex-linear map, transpose of the real-expanded matrix for a real-linear
map, and the declared compatible adjoint in other metrics. In exact arithmetic:

| Property | Sufficient condition / consequence |
| --- | --- |
| Self-adjoint K | W self-adjoint; no sign follows. |
| PSD K | W PSD; K is the normal of W^(1/2) A, so the quadratic energy is nonnegative. |
| Kernel/rank | If W PSD, ker(K) = ker(W^(1/2) A); rank(K) = rank(W^(1/2) A) ≤ min(rank(A), rank(W)). If W PD, ker(K) = ker(A). |
| PD K | W PSD **and** W^(1/2) A injective on the declared domain. W PD plus A injective is a useful sufficient condition. Rectangular A may be injective; a square or unitary-looking factor alone is not proof. |
| Quantitative lower bound | If W ≥ w_min I with w_min > 0 and norm(Ax) ≥ σ_min norm(x) on the domain, K ≥ w_min σ_min² I. This establishes a bound, not a finite-precision condition guarantee. |
| Semidefinite sums | For PSD K_i and strictly positive real c_i, ker(sum c_i K_i) = intersection of ker(K_i); PD iff that intersection is trivial on the domain. Zero coefficients omit constraints; negative or complex coefficients invalidate this rule. |
| Identity shift | PSD K + λ I with λ > 0 is PD and ≥ λ I. A rho > 0 shift by G*G is not necessarily coercive. |
| Congruence | D* K D preserves PSD. It preserves PD if K PD and D is injective; for invertible D rank is preserved and the nullspace is D^(-1) ker(K). |
| Products | Two self-adjoint operators have a self-adjoint product iff they commute. If PSD and commuting, their product is PSD; for PD commuting factors it is PD. Positivity or same shape alone gives no commute fact. |
| Pointwise weights | Diagonals commute in the **same basis**. A positive nonconstant diagonal generally does not commute with Fourier/mixing or a spatially coupled matrix. Keep the basis transform, or prove an actual invariance. |

For a diagonal W, PSD iff its weights are nonnegative real on the
appropriate space; if some are zero, use the active rows of A for rank/ker.
Contrast `A.H @ W @ A` with `(W @ A).N`: the latter includes W*W, not just
W. With complex weights, explicitly validate conjugation and placement.
An indefinite W need not produce an indefinite K (A's range may lie in a
positive subspace); absence of sufficient evidence is **unknown**, not
a negative property declaration.

For real tissue coefficients encoded in complex arrays, a projection
P(z)=Re(z) is real-linear but not complex-linear. With complex scale s,
T(z)=s Re(z), T*(y)=Re(conj(s) y) under Re(inner product). T*T can be
positive definite on a restricted real domain and still have a nullspace
on the full complex-array realification. Treat direct sum/scalar adjoints
carefully: (i P)* = P (-i I), not (-i I) P. Follow
`GatherNumbers`' explicit distinction and test `_Block._reversed`/complex
weighted real-linear sum paths independently before deriving stronger
facts there. This is a mathematical counterexample and audit target, not a
claim that native execution of that composed case has been reproduced.

## Eligibility and user control

For fixed CG/PCG, require a proven/checked self-adjoint PD K on its actual
solution space for an SPD-specific auto candidate. If K is PSD, admitting a
supported singular case requires compatible RHS in range(K) = ker(K)^perp,
declared gauge/solution convention and algorithm-specific hypotheses.
For A*W A with W PSD, A*W y is compatible; an arbitrary b need not be.
A previous solution and a null vector may solve the same current equation,
so equality of residuals does not certify uniqueness, agreed minimizer or
derivative. Do not silently project b, lift the null space by λ I, select a
gauge, or switch an explicit CG solve to a different method.

The current native preconditioner acts as an approximate inverse M on the
residual, not as the physical-system matrix K. Fixed linear self-adjoint PD M
makes M K self-adjoint in the M^(-1) metric and similar to the Hermitian
congruence M^(1/2) K M^(1/2); M K need not be Euclidean Hermitian. This is
why a simple left multiplication treated as a new Euclidean CG operator is
not the same algorithm. A singular K remains singular under invertible
preconditioning. A singular or indefinite M loses the positive inner
product, and a varying M does not satisfy ordinary fixed-M PCG conjugacy
assumptions even if each M is PD. Admit flexible methods only under their
own explicit algorithm contracts. A circulant or multilevel approximation
may precondition the original system, not silently replace its objective.

For #290 methods, keep separate facts for rectangular A and its matched
adjoint, Hermitian indefinite K with a compatible metric/preconditioner,
general non-Hermitian K, fixed versus flexible M, and exact nullspace and RHS
compatibility; each solver declares the actual prerequisites. Do not
derive one candidate's eligibility from an unrelated estimate. Preserve
explicit stopping/initial state/iterations and differentiation semantics.
Only #259's opted-in policy delegates mathematical algorithm choices; a
fact verifier may diagnose an invalid user assertion/lock but cannot
authorize an algorithm change, weaker precision, regularizer or constraint.

## Fact provenance, invalidation, and verification path

- Keep exact rule derivations, runtime-check evidence, user-declared trusted
  assumptions, empirical estimates and unknown distinct in diagnostics.
  No measured curvature, few random probes, apparent convergence or small
  Ritz value can prove all directions positive or a structural rank bound.
  A nonzero tiny singular value is not a structural zero. Approximate
  equality/truncation needs separate explicitly chosen error semantics.
- Bind any runtime value-dependent fact to actual storage/version, view,
  data domain, model parameters, coefficient, precision/materialization
  format and scope. Invalidate dependent facts after mutations, changed
  masks, estimated maps or regularization; do not assume storage identity
  implies stationary weights. Reject unobservable writes or opaque
  callbacks without a contract. Structural facts and facts proved on a
  matrix of represented values are different from numerical stability on
  finite-precision generated kernels. An exact identity may hold over the
  declared algebra and a computed result still have nonzero round-off.
- Feed proof/guard provenance into existing normal rewrites, list/planner
  fact fields and eligibility extraction. #173 can formalize these finite-
  dimensional exact hypotheses separately from actual IR correspondence.
  Do not call the examples formal Lean proofs or propose a new solver/
  iterative kernel. Keep unknown as a conservative fallback/refusal for
  auto candidates, rather than inventing positivity from a protocol name.

## Executable independent reference

`src/tests/test_weighted_normal_reference.py`: run standalone with
`python src/tests/test_weighted_normal_reference.py`. Six tests compare
small weighted Gram matrices against independent row energy and exact
Gaussian-elimination rank; 100 randomly generated small rational matrices
with positive and masked weights, and PSD sums, cross-check rank against
active rows or stacked rows. Complex Gaussian-integer examples compare
factored weights and real adjoint with realification. Explicit examples
give singular weighted normals, deficient per-sample temporal Gram despite
full-rank basis, indefinite weights, a singular rho-regularized system,
noncommuting positive diagonal, a non-Hermitian product of PD matrices,
wrong real-linear complex scalar adjoint, preconditioned metric and a
nonzero K-inner product of successive directions when a fixed-M PCG update
uses a different PD M. A tiny exact positive singular value remains rank 2.

These are CPU-only test/reference matrices, not native MRI or GPU tests,
formal certificates or performance claims. Next: prove supported exact
rules, link them to actual operator metadata and guards, then independently
validate actual CPU/A40 weighted operators, real/complex domains, native
solver residual/status and explicit algorithm locks at the user's policy.
