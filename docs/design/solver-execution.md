# CPU solver execution and derivative targets

This covers the methods admitted for [#290](https://github.com/mcencini/mrlang/issues/290).
The [method decisions](solver-decisions.md) explain the equations and deferrals.
The [execution tests](../../src/tests/test_solver_execution.py) check both sides of
the distinction between the last requested iterate and a converged solution.

## Which derivative is requested?

For `K x = b` with unique solution, a tangent satisfies
`K dx = db − dK x`. For output cotangent g, solve `K.H y = g` and pair
y with `db − dK x` using the real part of the complex inner product.
A fixed start and an invertible preconditioner disappear from this equation.
Both can affect a finite iterate even with the same operator and load.

| CPU entry | Differentiation target and boundary |
|---|---|
| `cg_steps` | Exactly the requested number of CG or PCG steps, including the initial iterate, RHS, shift, learned normal and learned inverse scaling. Breakdown raises. Reverse checkpointing replays segments. Forward AD requires the ordinary trace. |
| `cg` | The solution of the shifted equation. Ordinary autograd assumes the caller has allowed convergence, even when given a short iteration cap. The positive-shift `torch.func` path checks primal and sensitivity residuals, and requires a fixed preconditioner. Use `cg_steps` for a prescribed trace. |
| `least_squares`, `lsqr`, `lsmr` | With `implicit=True`, positive damping and fixed encoding A, differentiate in the data. For damping d, the Jacobian is `(A.H A + d² I)^−1 A.H`. The pullback solves the transposed damped problem by the same selected method. This includes direct and CG pins. |
| `solve(LeastSquares(...))` | The checked damped solution. Supported trainable encodings use image-space solves for the derivative of both occurrences of A and the data term. An LSQR/LSMR pin with live weights raises. Implicit mode rejects a single-precision factor pin and preconditioner pins. See [derivative coverage](derivative-coverage.md). |
| `gmres` | With `implicit=True`, a unique square solution for [checked invertible factors](square-mri-solvers.md#trainable-gains-and-mixing). The adjoint uses A.H even for nonsymmetric systems. The active diagonal and dense Mix occurrences remain in the residual derivatives. |
| Field splits, two-level correction, periodic gauges and `solve_many` | These opt-in entries admit fixed inputs. A gauge choice, coarse transfer, factorization plan or amortization decision provides no derivative contract. |

For a least-squares or GMRES iteration cap, fixed inputs can yield a
nonconverged result to inspect. Active inputs require an admitted implicit
solve. Neither entry exposes differentiable finite steps. The tests force
one iteration and require a failure for the primal, for a tangent and
for the pullback. The latter two start with a converged zero load. Checking
only the primal would incorrectly accept both sensitivities.

## Independent finite and converged checks

Take a complex 8 × 6 receiver matrix W, `K = W.H W + 0.7 I`, a nonzero
initial image s and a positive diagonal inverse scaling P. Pin two steps.
In complex128, independently build

```text
r = b − K s
V = [P r, P K P r]
x₂ = s + V (V.H K V)^−1 V.H r.
```

Compare the native two-step iterate with `cg_steps`, then compare both
the iterate and its derivatives with this Galerkin solution. Separately
compare converged PCG and explicit GMRES on the same K with a direct solve.
Only the small reference and the test's explicit square Mix form K.
Joint perturbations check the JVP, reverse gradient and three second-order
products of squared image norm against centered differences of the dense
solution and gradient at ±2e−5. Test reverse over reverse, forward over
reverse and reverse over forward. A separate nonsymmetric calibration
check exercises [GMRES in both orientations](square-mri-solvers.md#trainable-gains-and-mixing).

For the independent output cotangent in the test the absolute error in
the finite image was 6.46e−8 and each of the five pullback errors was below
2.90e−7 in Euclidean norm. The start and scaling gradients had norms
0.203 and 0.148. Substituting the converged solution would change the
image by 0.118 and the RHS gradient by 0.164. The same finite gradients
pass with checkpoint intervals one and two. The test requires all four
differences from the wrong target to exceed 0.01.

A fixed operator can be called again by a pullback even when its weights
were never saved by PyTorch. The finite CG wrapper records the original
source version counters after forward, including fixed weights of derived
normals and preconditioners. A write invalidates the old backward pass
even if a new solve has already refreshed those operators. The shift is
checked too. These counters do not hold image storage. Inference tensors,
untracked external storage writes and custom callback state remain the
caller's responsibility. Keep all inputs unchanged through differentiation.

## Native programs, vector work and bounds

The [step tape](../../src/mrlang/_tape.py) records a SOLVE descriptor
for the inner CG equation `normal + rho sum_j G_j.H G_j`, including
the preconditioner, stopping controls, RHS, penalty and optional start.
A rectangular product pair or nonsymmetric square operator would change
that equation. Their explicit entries reuse the native operator programs
directly. They introduce no new step opcode or implicit change to an
ADMM inner solve. The finite CG trace stays visible to PyTorch AD.

For image and sample sizes I and D **in bytes**, the tests count bound
programs on an 8 × 6 complex64 problem. Counts apply per numerical solve,
independent of the number of iterations.

| Method | Bound programs | Vector state | Forward / adjoint bytes |
|---|---:|---|---:|
| LSQR | 2 | 4 I + 2 D | 320 / 352 |
| LSMR | 2 | 5 I + 2 D | 368 / 416 |
| Least-squares CG | 1 | 4 I + D | 256 / 304 |

[Native binding](../../src/mrlang/_least_squares.py) supplies one buffer
pool and forward and adjoint programs, or a single paired normal program.
[Golub–Kahan updates](../../runtime/least_squares.h) combine each new
vector with its norm pass, retain unnormalized vectors, use double rotation
scalars and advance the direction and solution together. True residuals
reuse the next-vector slots. [CG](../../runtime/solvers.h) uses the same
operator program interface and reduction machinery. The solver state cap
is checked before binding in each direction. The test removes one byte
from each limit, then checks the exact fit and a dense pullback. Automatic
iterative selection uses the larger directional estimate in
[the common planner](../../runtime/common/choice.h). An explicit pin can
fit forward and later exceed the cap on backward.

[Restarted GMRES](square-mri-solvers.md#cpu-execution) binds one CPU
program. It converts each direction while normalizing the basis vector,
uses a complex128 basis and projected problem with complex64 products,
and rereads the original equation on each rounded restart. Its planned
state for n complex entries and effective restart m ≤ 128 is the larger
of `16 ((m+12)n + 4(m+1)²)` bytes and one rank-check panel. No Krylov
basis survives for backward. The Python fallback is tested separately.

The enclosing memory budget is shared with operator planning. Direct
factor storage needs its own tiled plan, so low-level direct solves
reject the iterative state cap. The reported state excludes caller
arrays, operator storage, library scratch and the autograd graph.
The explicit finite CG trace uses differentiable vector arithmetic and
MRLang operator calls. Its saved images grow with the number of steps.
Checkpointing trades retained states for recomputation. No fixed solver
workspace bound applies to the whole PyTorch graph.

[Field splits](field-split.md) and [two levels](screened-poisson.md)
include setup storage and verify the original fine equation. The
[periodic solver](periodic-poisson.md) checks compatibility and the
chosen gauge. The precision planner reserves double factors for implicit
alias and Mix solves. Adaptive SENSE derivatives use the original maps
and mask in the residual and check a fresh response solve. The rounded
storage policy and retry decisions are outside the differentiation target.

## Placement and reuse

With a [replicated image](solver-decisions.md#communication-decision),
the distributed normal sums partial images. Scalar CG reductions remain
local. The two-rank Gloo tests count one image reduction per iteration
and compare distributed data and map derivatives with an unsplit solve.
The new least-squares and GMRES entries have no sharded-vector contract.
This decision leaves the current placement and communication planner
in control of supported distributed normal products.

The [multi-RHS contract](block-krylov-contract.md) requires independent
coefficients and stopping for independent traces. `solve_many` can share
a fixed direct factorization. Iterative pins preserve independent
recurrences. [Explicit recycled CG](mix-acquisitions.md#explicit-recycled-cg)
uses a projected start only for fixed, independent systems. No finite trace is batched into a shared Krylov subspace
or silently substituted by a recycled solve. General distributed Krylov
vectors, additional derivative modes, GPU and packaged builds require
separate evidence.

## Reproduce

Use the [CPU environment](solver-acceptance.md#reproduction-and-delivery-gates)
with a native CPU library including GMRES. From the repository root in Bash run

```bash
python -m pytest -q src/tests/test_{solver_execution,cg_steps,elastic_steps,cg_weights,func_cg,gmres,gmres_grad,gmres_parameters,least_squares,least_squares_grad,many_solve,field_split,periodic_poisson,screened_poisson,adaptive_grad}.py
python -m pytest -q src/tests/test_{problem_grad,encoding_solve,trainable_nufft_solve,adaptive_pcg,problem_jacobi}.py
python -m pytest -q src/tests/test_distributed.py -k 'replicated_cg_reduces_images_only or gradients_are_those_of_the_whole'
```
