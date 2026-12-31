# Solver decisions for the first supported equations

This is the decision record for #290 M0, the conditional communication
decision in M1 and the numerical demonstrations in M3. It also checks
the initial direct reductions in #259 M1. It does not certify performance
on another machine, grant new auto choices or change an explicit solve.

## Admission and failure

Use the real Euclidean pairing on real fields and the conjugate transpose
on complex fields. For real losses on complex variables take the real
part of that pairing. All norms below are Euclidean. Derive a property
from the actual expression and current parameters. A square shape, a
name like “normal” or a positive sampled Rayleigh quotient cannot certify
an unknown operator. A paired AᴴA gives semidefiniteness. Only a separate
rank argument or a positive shift gives definiteness on the whole space.

| Request | Required facts and operations | Acceptance and failure |
|---|---|---|
| [LSQR or LSMR](least-squares.md) | Linear A and its matched adjoint, zero start. For weighted data supply both WE and Wy. Damping d ≥ 0 is explicit. | For r = Ax − b check ‖Aᴴr + d²x‖ ≤ tol ‖Aᴴb‖. Report ‖r‖ separately. A stationary zero start succeeds. At a limit or breakdown inspect the recomputed residual and `converged`. No uniqueness guarantee at rank loss with d = 0. |
| [Direct or CG for least squares](../../src/mrlang/_precision_solve.py) | The opt-in CPU problem requires d > 0. The lower bound d² follows from ‖Ax‖² + d²‖x‖². Form only certified direct blocks or apply the damped normal. | Check the same original gradient after scaling, recovery and rounding. `mr.solve` raises on failure. Only an unpinned choice may retry within policy. Inspect `refusals`, `result` and `peak_planned_bytes`. |
| [Explicit square GMRES](square-mri-solvers.md#explicit-restarted-gmres) | Square complex64 CPU action, zero start, fixed operator, no symmetry assumption. Arnoldi cap `iters`, restart 1–128. No preconditioner. | Require ‖Ax − b‖ ≤ tol ‖b‖ after readback. Inspect `status`, `breakdown` and `converged`. An invariant subspace can terminate successfully or unsuccessfully. No inferred gauge. Implicit sensitivities require the checked invertible chain and successful adjoint solves. |
| [Periodic gradient](periodic-poisson.md) | Certified periodic axes, fixed scales and permitted complete components. The caller specifies a gauge and the equation or gradient fit. | Check compatibility per component before inversion, then the requested means and original equation or normal residual per component. Incompatible data or failed recovery raises. No automatic projection of the load. |
| [Screened diffusion](screened-poisson.md) | Fixed active faces, finite nonnegative weights, positive shift and permitted boundaries. The fine quadratic form is bounded below by the shift. | Require the rounded solution to pass the fine residual test against the masked load. Reject invalid weights and failed recovery. Auto may decline a coarse solve. Explicit choices must fit. |

The low-level [CG interface](../../src/mrlang/_solvers.py) takes the
caller's operator contract. Its shift is λ, equal to d² for this
least-squares objective. Its tensor result alone gives no convergence
certificate. Check the original equation when using that interface.
The [new tests](../../src/tests/test_rectangular_mri.py) reject a raw
nonsymmetric operator, a singular normal and zero damping in the
problem selector. The same rank-one encoding succeeds under explicitly
requested positive damping.

**Preconditioning.** Require a fixed linear self-adjoint positive
inverse action for ordinary PCG. The caller owns that guarantee for
custom actions. For automatic choices check the paired structure and
inverse range for [Jacobi](jacobi-budget.md), the local Cholesky
factors for [field splits](field-split.md) or positive coarse pivots,
adjoint transfers and symmetric smoothing for screened diffusion.
Transform both the residual and damping terms under a coordinate
change. Retain all couplings in the final equation. Never feed an
iteration-dependent, nonlinear or inexact varying inverse to these
ordinary recurrences. A future flexible method would need explicit
authorization, an action for each step, storage of each preconditioned
direction and a fresh original residual. The current selector refuses
custom varying actions. Updating a fixed factor between solves is legal.

**Failure boundaries.** Reject unsupported structure, contradictory
pins and invalid arguments before changing the problem. A memory cap
can exclude an unpinned method or raise for a pin. Never infer success
from nonfinite arithmetic. Check each sensitivity solve separately.
A derivative of the converged solution assumes the declared uniqueness
and adequate convergence. A specified trace requires the finite
algorithm, including its initial state and parameter dependencies.
See [execution and differentiation](solver-execution.md) and [explicit reuse](mix-acquisitions.md#explicit-recycled-cg) for 290.09 and 290.10.

## Structural checks and reconstruction error

The [CPU comparison](../../src/tests/test_rectangular_mri.py) uses a
16 × 16 complex phantom with three smooth, nearly parallel sensitivity
maps, alternating phase-encode lines, complex noise and d = 0.01.
The augmented matrix has condition number 135.88. Its normal has
condition number about 18,460. A complex128 FFT on unit images builds
the independent reference only. LAPACK SVD solves the augmented problem.
SciPy LSMR agrees with that solution. Two controls use positive
pointwise gains or a shared 6 × 3 complex matrix across four independent
batches and eight positions. Both have d = 0.5. A full block-diagonal
reference checks that the solver retains the coupling inside each block.

All methods passed the same relative normal test at 1e-6. Columns give
reported forward plus adjoint calls, independent relative normal
residual, relative error against SVD, modeled peak bytes and median
milliseconds. Direct calls include the check, not a count of the local
factorizations. The SENSE relative data residual was 0.00238–0.00239.

| Problem | Method | Calls | Normal | Image error | Bytes | ms |
|---|---|---:|---:|---:|---:|---:|
| SENSE | Direct | 1 + 2 | 4.03e-8 | 3.60e-6 | 94,208 | 2.14 |
| SENSE | CG | 5 + 6 | 1.31e-7 | 6.23e-4 | 14,336 | 1.73 |
| SENSE | LSQR | 4 + 5 | 5.04e-7 | 4.40e-6 | 20,480 | 1.59 |
| SENSE | LSMR | 4 + 5 | 5.03e-7 | 2.58e-4 | 22,528 | 1.76 |
| Diagonal | Direct | 1 + 2 | 4.94e-8 | 5.00e-8 | 3,840 | 0.74 |
| Diagonal | CG | 17 + 18 | 4.92e-7 | 7.09e-7 | 3,840 | 0.93 |
| Blocks | Direct | 1 + 2 | 3.27e-8 | 2.20e-8 | 38,944 | 1.43 |
| Blocks | CG | 4 + 5 | 3.13e-7 | 2.17e-7 | 4,608 | 1.05 |

One shared CPU thread, Torch 2.16.0+cpu, SciPy 1.17.0, local
unoptimized native solver build. Twelve warm solves rotated the method
order. Timing includes planning, factorization and checks each call,
excluding problem construction, first-use loading and independent
references. Bytes exclude library scratch and process overhead.
These timings are diagnostic. Structural auto chose direct on all
three, although only the diagonal case won on elapsed time. The SENSE
CG solution error exceeded the direct error by over 170 times. Do not
substitute a cheaper residual test for a requested image error bound.

Independent alias groups require a regular weighted sampling lattice
and compatible local penalties. [Production tests](../../src/tests/test_least_squares_aliases.py)
reject missing or extra samples and inconsistent offsets. The
[selection reference](../../compiler/test/test_opt_in_algorithm_selection_reference.py)
checks that a spatial difference couples alias groups. Removing it
worsens the objective. The public least-squares problem accepts scalar
damping. It gives no permission to split an arbitrary spatial prior.

## Methods retained and declined

- Retain the existing direct and CG paths, LSQR for storage and LSMR
  for stationarity. The [condition sweep](least-squares.md#controlled-cpu-comparison)
  shows different product counts and failure of residual alone to
  predict solution error. Keep damping explicit.
- Retain explicit restarted GMRES for [nonsymmetric coil consistency](square-mri-solvers.md#nonsymmetric-coil-consistency).
  At ridge 0.01 its 45 products compare with 573 for LSQR at the cost
  of 169,024 versus 24,576 state bytes. Keep direct inversion for
  separable products. The [indefinite constraint](square-mri-solvers.md#indefinite-hard-constraints)
  admits exact recovery after reduced CG on this workload. Defer MINRES
  and flexible GMRES until a problem needs them.
- Retain explicit periodic gauges, Schur scaling and guarded two-level
  correction. [Plain CG won two smaller field grids](field-split.md#development-evidence).
  At 64² Schur reduced 148 steps to 13. On [masked diffusion](screened-poisson.md#cpu-development-comparison)
  the small shift took 73 versus 291 fine products. At shift one plain
  CG won with 27 versus 40. The new tests cross-check both small systems
  against SciPy CG and independent dense solves. The field reference
  includes the full DFT coupling. The face reference assembles vertex
  pairs with the actual mask and boundaries.
- Keep existing operator programs, bounded native recurrences and
  library factorizations. See [LSQR and LSMR sources](least-squares.md#selection-and-stopping)
  and [GMRES sources](square-mri-solvers.md#explicit-restarted-gmres).
  The [MIT project](../../LICENSE) uses its existing PyTorch dependency
  for small LAPACK least squares, Cholesky and triangular solves.
  SciPy is a test reference. No new library, copied implementation,
  runtime compiler requirement or kernel catalogue entry was introduced.
  Whole-program AOT and device delivery still require separate evidence.

## Communication decision

Decline a pipelined or reduced-synchronization Krylov variant for the
current [replicated image layout](distributed.md#layout). CG dot products
are local. Each coil partition contributes an image to the normal.
In the [two-process Gloo test](../../src/tests/test_distributed.py),
five coils split unevenly. One and five steps produced exactly one and
five all-reduces per rank of 2,048 bytes each, with no scalar all-reduce.
Both processes agreed with each other and with the unsplit solve. The
probe counts calls through the current PyTorch all-reduce interface
during CG, excluding setup, RHS formation and test broadcasts.

The [equal-core measurements](distributed.md#time-and-memory) put five
CG steps at 783 ms in one process and 995 ms in two. A scalar-reduction
pipeline cannot remove the required image sum. Prioritize image
placement and communication in #258. Reopen this method decision if a
partition distributes Krylov vectors and profiles identify scalar
collectives on the critical path. Require a distinct opt-in algorithm,
finite-precision comparisons and original residual replacement tests
before admission. No GPU topology conclusions follow from Gloo.

## Reproduce

Use the [CPU test environment](solver-acceptance.md#reproduction-and-delivery-gates)
with SciPy and Gloo enabled.

```bash
python src/tests/test_rectangular_mri.py
python -m pytest -q src/tests/test_{rectangular_mri,distributed}.py \
  -k 'rectangular_mri or replicated_cg_reduces_images_only'
python -m pytest -q src/tests/test_{square_mri,gmres,gmres_grad,gmres_parameters,least_squares,least_squares_aliases,least_squares_choice,least_squares_grad,field_split,screened_poisson,periodic_poisson,problem_jacobi,problem_solve,problem_mix,problem_pointwise,solve_policy}.py
python -m pytest -q compiler/test/test_{opt_in_algorithm_selection,block_krylov,nullspace_solver}_reference.py
```
