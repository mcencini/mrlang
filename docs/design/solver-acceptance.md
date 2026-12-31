# CPU solver acceptance

This review covers [selection #259](https://github.com/mcencini/mrlang/issues/259)
and [numerical methods #290](https://github.com/mcencini/mrlang/issues/290).
Both remain open. Numbers within a milestone follow the original requirements,
excluding added progress entries. Test names are relative to `src/tests/test_*.py`
or to the compiler reference suites listed below.

The [solver decisions](solver-decisions.md) settle 259.03, 290.02,
290.03, 290.05 and 290.11. See [elimination](elimination-decisions.md)
for 259.04, [packed blocks](packed-solve.md) for 259.05 and the [CPU review](#cpu-review) for the numerical-method
decisions and outstanding delivery evidence.

## #259 — Who chooses the algorithm?

[Solver planning](solver-planning.md) covers 259.01–02, 259.07, 259.09
and 259.10 for the supported problem classes. [Preconditioner
selection](preconditioner-selection.md) covers 259.06. The open
cost requirement 259.08 needs a way to include operator and library
storage and data movement in the choice under a total budget.
The [measured peaks](solver-peaks.md) show why a solver-array cap alone
is insufficient. Device checks remain separate.

| Requirement | Implementation and check | Limit |
|---|---|---|
| M0.1 Problem description | [Problem facts](solver-planning.md#admission) record objectives, priors, constraints, fitted and known parameters, derivative intent and certified structure. | Three explicit CPU problem types. No inferred nonlinear basin or condition number. |
| M0.2 Equivalence | [Reduction contract](opt-in-problem-selection.md) and `opt_in_algorithm_selection_reference` distinguish the solution from an iteration trace. Check the original normal residual. `least_squares` includes zero damping. | A small residual need not imply small image error. The selector cannot infer a gauge or change damping. |
| M0.3 Explicit control | The new entry points are opt-in. Explicit CG, proximal steps, user loops and callbacks remain independent. See `cg_steps`, `step_gradients` and `precond`. | Custom algorithms remain the caller's responsibility. |
| M0.4 Locks | [Replay controls](solver-planning.md#control-and-replay) cover the numerical choice, scaling, stopping rule, precision, exact direct panel and paired replay. | Backend scheduling is separate. Unsupported tiles, gauges and numerical pins raise. |
| M1.1 Direct blocks | `_least_squares.py` checks regular alias groups, pointwise normals and local Mix. Compare `least_squares_aliases`, `problem_pointwise`, `problem_mix` and [Cartesian timings](cpu-integration.md#cartesian-reconstruction). | Independent solves require actual separation. Coupled regularization is outside this problem class. |
| M1.2 Elimination | [Variable projection and Schur elimination](elimination-decisions.md) check recovered variables, constrained solves, damping, derivatives and rejection of a spatial shortcut. | Keep unverified reductions out of selection. |
| M1.3 Structure | [Shifted reductions](shifted-choice.md), `shifted` and `shifted_fft` check axes, unitary factors and compact weights against the original system. | [Packed Hermitian blocks](packed-solve.md) now support the same unitary reductions on verified local axes. Trainable or indexed triangles and global expansion are excluded. |
| M2.1 Preconditioning | [CPU comparison](preconditioner-selection.md) includes none, diagonal, independent and Schur field splits, circulant and two-level scaling. | Keep recycling explicit. Scaling can lose despite fewer iterations. |
| M2.2 Methods | `_tune_solve.py` compares eligible direct, CG, LSQR and LSMR solves. `tune_toeplitz` checks optional convolution with direct residuals. [PeriodicPoisson](periodic-poisson.md) restricts automatic selection to eligible direct Fourier solves with a supplied gauge. | No automatic swap of proximal algorithms, nonlinear fits or unrolled steps. |
| M2.3 Cost | `tune_solve` checks sample coverage, refusal and estimated payback. `problem_grad` checks adjoint budgets. | Empirical CPU trials include setup, optionally a data gradient. They do not predict convergence on new data or account for total device memory. |
| M3.1 Planning | [Inspection](solver-planning.md) exposes candidates, reasons, locked choices and workspace for primal and sensitivity solves. Compare the returned decision and residual to the proposal. | Numerical admission remains conditional on actual execution. Only converged sensitivities are selectable. |
| M3.2 Replay | [Versioned JSON](solve-policy.md) and `solve_policy` check pinning across equivalent CPU encodings without timing. `least_squares_policy` covers the separate lower-level tuner. | Fixed sources and CPU context. No bitwise, timing or execution schedule guarantee. |
| M3.3 Workloads | [Automatic, pinned and manual MRI programs](solver-planning.md#imaging-comparisons) and a [joint stationary fit](echo-selection.md) check estimates and derivatives. | A custom mixed fit wins. The nonlinear objective and search remain explicit. |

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
| M3.1 Execution | [Execution and differentiation](solver-execution.md) distinguish the finite PCG trace from converged sensitivities. Includes native programs, basis bounds, version checks and replicated reductions. No finite LSQR, LSMR or GMRES derivative is exposed. |
| M3.2 Diagnostics | [Explicit reuse](mix-acquisitions.md#explicit-recycled-cg), [method and gauge contracts](solver-decisions.md#admission-and-failure) and [execution checks](solver-execution.md) cover pins, preconditioners, work, restart, memory, refusals and returned residuals. |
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
- **Delivery.** [Installed CPU execution](solver-delivery.md) and
  [matched peak comparisons](solver-peaks.md) cover the admitted CPU
  paths. A40 and multi-device measurements remain open. Solver-array
  budgets exclude operator scratch.

## CPU review

All eleven original numerical-method rows have evidence for their
admitted scope. The CPU review accepts these paths within the limits below.

- [x] 290.01–05 and 290.11. [Compare equations and methods](solver-decisions.md)
  including rank loss, hard constraints, negative results, library
  choices and communication. Keep the true residual separate from
  solution error. Defer changing-preconditioner and pipelined variants.
- [x] 290.06–08. Check [component gauges](periodic-poisson.md),
  [coupling and recovery](field-split.md) and [coarse correction](screened-poisson.md)
  against independent solutions. These depend on explicit structural
  assumptions. Decline an unsupported gauge or reduction.
- [x] 290.09–10. [Validate the differentiated algorithm](solver-execution.md)
  and [bounded reuse](mix-acquisitions.md#explicit-recycled-cg) on top of
  8fd959e7. With the CPU environment above, repeat the following
  subset without the compiler. It passed 120 tests in this checkout.

```bash
MRLANG_JIT=0 MRLANG_OPT=/missing/opt python -m pytest -q \
  src/tests/test_{recycled_cg,gmres,least_squares,gmres_parameters,field_split,screened_poisson,solver_execution,elimination_decisions,periodic_poisson}.py
```

- [x] [Exercise an installed CPU wheel](solver-delivery.md) with
  native admission and matrix-free programs, no compiler on PATH,
  no JIT and independent solution checks.
- [x] [Compare default and tight-cap peaks](solver-peaks.md) across
  square, rectangular, coupled and coarse problems. Include planning,
  repeated solves and independent original residuals.
- [ ] Complete the device review. [#854](https://github.com/mcencini/mrlang/pull/854)
  reports CPU testing and CUDA compilation. The parent still calls for
  actual synchronized A40 checks with memory and work, plus multi-device
  evidence where available. Scheduling measurements cannot substitute
  for solver results.
