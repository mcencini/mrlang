# CPU solver acceptance

This review covers [selection #259](https://github.com/mcencini/mrlang/issues/259)
and [numerical methods #290](https://github.com/mcencini/mrlang/issues/290).
Both remain open. Numbers within a milestone follow the original requirements,
excluding added progress entries. Test names are relative to `src/tests/test_*.py`
or to the compiler reference suites listed below.

The [solver decisions](solver-decisions.md) settle 259.03, 290.02,
290.03, 290.05 and 290.11. The two remaining numerical-method
requirements are integration with the tape and derivative contracts,
and legal selection with reuse and diagnostics. Device and package
verification remain delivery gates for the issue as a whole.

## #259 — Who chooses the algorithm?

| Requirement | Implementation and check | Limit |
|---|---|---|
| M0.1 Problem description | `mr.LeastSquares(A, b, damp=d)` represents the squared residual plus d² times squared image norm. Positive damping gives a unique minimizer. See `problem_solve` and [solver semantics](least-squares.md). | No general representation of constraints, priors or nonconvex basins. |
| M0.2 Equivalence | [Reduction contract](opt-in-problem-selection.md) and `opt_in_algorithm_selection_reference` distinguish the solution from an iteration trace. Check the original normal residual. `least_squares` includes zero damping. | A small residual need not imply small image error. The selector cannot infer a gauge or change damping. |
| M0.3 Explicit control | The new entry points are opt-in. Explicit CG, proximal steps, user loops and callbacks remain independent. See `cg_steps`, `step_gradients` and `precond`. | Custom algorithms remain the caller's responsibility. |
| M0.4 Locks | `_precision_solve.py` accepts method, precision, preconditioner, accuracy and memory controls. `problem_jacobi` and `solve_policy` exercise refusal and replay. | No unified lock for every partition, lowering and approximation. |
| M1.1 Direct blocks | `_least_squares.py` checks regular alias groups, pointwise normals and local Mix. Compare `least_squares_aliases`, `problem_pointwise`, `problem_mix` and [Cartesian timings](cpu-integration.md#cartesian-reconstruction). | Independent solves require actual separation. Coupled regularization is outside this problem class. |
| M1.2 Elimination | `runtime/varpro.h` eliminates amplitude in a voxelwise fit (`varpro`). The selection reference checks Schur recovery and broken coupling. | The Schur example is a mathematical reference. Spatial encoding can couple amplitudes. |
| M1.3 Structure | [Shifted reductions](shifted-choice.md), `shifted` and `shifted_fft` check axes, unitary factors and compact weights against the original system. | No general packed-IR reformulation pass. Dense local factors do not authorize a global dense normal. |
| M2.1 Preconditioning | [Jacobi](jacobi-budget.md) competes with no scaling in `tune_solve`. [Field splits](field-split.md) add two CG preconditioners for sampled Cartesian mixtures. [ScreenedPoisson](screened-poisson.md) compares plain CG, Jacobi and a two-level correction for fixed masked diffusion. The private shifted path screens circulant setup. | No joint public search over circulant, coarse and low-rank alternatives. |
| M2.2 Methods | `_tune_solve.py` compares eligible direct, CG, LSQR and LSMR solves. `tune_toeplitz` checks optional convolution with direct residuals. [PeriodicPoisson](periodic-poisson.md) restricts automatic selection to eligible direct Fourier solves with a supplied gauge. | No automatic swap of proximal algorithms, nonlinear fits or unrolled steps. |
| M2.3 Cost | `tune_solve` checks sample coverage, refusal and estimated payback. `problem_grad` checks adjoint budgets. | Empirical CPU trials include setup, optionally a data gradient. They do not predict convergence on new data or account for total device memory. |
| M3.1 Planning | Inspect trials, rejections, peaks, residuals and selected policy. Compare `least_squares_grad` with `cg_steps` for solution versus trace derivatives. | No single pre-execution recommendation spanning the whole derivative program. |
| M3.2 Replay | [Versioned JSON](solve-policy.md) and `solve_policy` check pinning across equivalent CPU encodings without timing. `least_squares_policy` covers the separate lower-level tuner. | Fixed sources and CPU context. No bitwise, timing or execution schedule guarantee. |
| M3.3 Workloads | [Cartesian](cpu-integration.md#cartesian-reconstruction), [temporal SENSE](noncartesian-integration.md) and [nonlinear](echo-integration.md) compare matched targets. | The nonlinear example compares precision policies. It does not establish automatic selection of a joint nonlinear algorithm. |

The shifted checks above cover the CPU direct studies #488, #496, #507,
#511 and #517 and Fourier guards #537, #542, #552, #556 and #563.
The setup probes #463, #472, #475 and #482 concern the private shifted path.

## #290 — Which equations can be solved?

| Requirement | Evidence and open scope |
|---|---|
| M0.1 Audit | [Solver overview](solvers.md), [null-space audit](nullspace-solver-contract.md), `varpro` and `step_gradients` distinguish square, rectangular and singular problems and finite versus converged derivatives. The [square-system audit](square-mri-solvers.md) identifies an indefinite constraint, a nonsymmetric calibration problem and the limits of changing preconditioners. |
| M0.2 Applicability | [Least squares](least-squares.md) specifies paired products, damping, complex convention, stopping and status. `least_squares_choice` checks admission. A normal alone gives no positive-definiteness guarantee. [Admission and failure](solver-decisions.md#admission-and-failure) specify positive-definiteness evidence and exclude varying preconditioners from ordinary recurrences. |
| M0.3 Priorities | The conditioning experiment below and the imaging comparisons above show when extra vectors or setup can pay. [Retain or decline each method](solver-decisions.md#methods-retained-and-declined) on these workloads. |
| M1.1 Rectangular | `runtime/least_squares.h` uses forward and adjoint products for LSQR and LSMR. `least_squares` checks complex128 references and both residuals. Use explicit square-root weights on both data and operator. See the comparison below. No arbitrary constraints. |
| M1.2 Indefinite and general | [Explicit CPU GMRES](square-mri-solvers.md#explicit-restarted-gmres) uses [one CPU program](square-mri-solvers.md#cpu-execution), bounded restarts, two orthogonalization passes and the original residual. For fixed invertible factors, [implicit GMRES data derivatives](square-mri-solvers.md#converged-right-hand-side-derivatives) passed independent checks. Joint second derivatives with [trainable gains and mixing](square-mri-solvers.md#trainable-gains-and-mixing) agree with a direct inverse, which was faster on the separable examples. The tested hard Fourier constraint reduces to CG. Defer MINRES and flexible GMRES pending a workload needing them. |
| M1.3 Communication | [Two-process Gloo](solver-decisions.md#communication-decision) shows full-image sums and no scalar collectives in the current layout. Decline pipelining for this layout. |
| M2.1 Gauges | `nullspace_solver_reference` checks compatibility and representative choice. Zero-start rectangular solvers have an exact-arithmetic minimum-norm convention. [Periodic gradient systems and fits](periodic-poisson.md) check structural null spaces, compatibility, mask and gauge. See `test_periodic_poisson.py`. Arbitrary declared bases and changing gauges remain outside this path. |
| M2.2 Blocks | `opt_in_algorithm_selection_reference` checks coupled elimination. [Block reference](block-krylov-contract.md) distinguishes batching, shared subspaces and recycling. [Bounded field splits](field-split.md) retain the original coupling and check recovery with native CG. See `test_field_split.py`. Other encodings and changing preconditioners remain open. |
| M2.3 Multilevel | [Masked screened Poisson](screened-poisson.md#cpu-development-comparison) checks connected aggregates, symmetric smoothing and Galerkin correction against the original fine system. On one CPU image the smaller shift benefited and the larger shift favored plain CG. General encoding operators remain outside this path. |
| M3.1 Execution | Native bounded vectors, `least_squares_grad`, `problem_grad` and `cg_steps` cover selected CPU paths. No general distributed plan or finite LSQR/LSMR differentiation. |
| M3.2 Diagnostics | `least_squares_choice`, `problem_jacobi` and `solve_policy` cover explicit choices, method, residuals, status, work and refusal. #260 recycling and restart diagnostics remain outside this policy. |
| M3.3 Imaging evidence | See the imaging comparisons and condition sweep. See [hard constraints and coil completion](square-mri-solvers.md) and [masked diffusion](screened-poisson.md). General device and deployment comparisons remain open. |

## Sensitivity to the stopping test

On a one-thread CPU rerun at b8147966, all 18 cases in the command
below satisfied the independently checked relative normal tolerance
of 1e-5. At nominal condition 100,000 without damping, relative solution
errors against the complex128 reference were 0.9697 (CG), 0.9695 (LSQR)
and 0.9698 (LSMR). At explicit damping 0.01, the respective errors were
0.00335, 0.00336 and 0.0311. LSMR took 49 products there, versus 61
in the earlier comparison. Its normal residual of 9.97e-6 narrowly
passed. Ranking by product count at a common residual tolerance does
not establish equal reconstruction accuracy. Keep the requested damping
fixed and check the quantity of interest separately.

## Reproduction and delivery gates

Use the native CPU libraries including low-rank and wavelet modules and a compiler for generated operators.
From the repository root in Bash run

```bash
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MRLANG_WISDOM=0
python -m pytest -q src/tests/test_{gmres,gmres_grad,gmres_parameters,square_mri,solve_policy,tune_solve,tune_toeplitz,least_squares*,problem_*,cg_steps,step_gradients,precond,varpro,shifted,shifted_fft}.py -k "not test_the_kernels_of_a_card"
python -m pytest -q compiler/test/test_{opt_in_algorithm_selection,block_krylov,nullspace_solver}_reference.py
python src/tests/bench_least_squares.py
```

- **Algebra and memory.** [Proof inventory](verification-acceptance.md),
  `AliasFold`, `SolverLastUse`, `SolverOverlay` and [panel proofs](solver-panel-proof.md)
  cover selected identities and storage assumptions. Full guard correspondence,
  solver convergence, Schur, gauge and multilevel proofs remain open.
- **Numerics and locks.** The [condition sweep](least-squares.md#controlled-cpu-comparison)
  compares counted products, solver bytes and complex128 errors at equal
  tolerances. Extend external-solver comparisons, new random whole programs,
  derivative checks, custom prior, RNG and override regressions.
- **Delivery.** Native recurrences coexist with Python selection. General
  AOT planning and matched unrestricted and tight-budget measurements of
  total peak memory, setup and communications on CPU, A40 and multiple
  devices are outstanding. Solver-array budgets exclude operator scratch.
