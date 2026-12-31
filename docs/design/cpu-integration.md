# CPU integration and acceptance plan

Use the [three-phase completion checklist](acceptance-checklist.md) for all
remaining work and closure decisions. Each numbered box there comes from
one of seven parent issues. This page records the narrower CPU examples
and how to reproduce them. Passing one example establishes its stated
scope only. The former 13/16 count mixed these examples with issue closure
and is retired.

## 1. Connect the existing implementations

- [x] [Solver selection](https://github.com/mcencini/mrlang/issues/259)
  and [numerical methods](https://github.com/mcencini/mrlang/issues/290).
  Compare direct factor precisions and scaled or unscaled CPU CG, LSQR
  and LSMR under one solver-state budget using `mr.tune_solve` below.
  - [x] [Check coupled fields and original residuals](field-split.md)
    with independent and Schur splits, explicit pins and measured tuning.
  - [x] [Choose a representative on singular periodic systems](periodic-poisson.md)
    with a checked gauge and whole-component mask via `mr.solve`.
- [x] [Precision](https://github.com/mcencini/mrlang/issues/254).
  Apply a [reuse estimate](operator-precision.md) to generated products
  beyond Cartesian SENSE. Keep rounding and byte limits independent of
  the ranking rule.
  - [x] [Plan a fixed Jacobian and its acquisition together](jacobian-precision.md#planning-the-acquisition-with-the-derivative).
    [Recheck a damped step](jacobian-precision.md#checking-a-complete-gaussnewton-step)
    against the original equation and account for the full plan used to check it.
  - [x] [Correct an encoded step automatically](jacobian-precision.md#automatic-correction-with-a-byte-limit)
    within an execution tensor budget and retry in reference precision if needed.
  - [x] [Share reference storage and release encoded data early](jacobian-precision.md#four-coil-memory-check).
    Recheck the equation with an independent derivative and centered FFTs.
  - [x] [Reuse the private residual](jacobian-precision.md#reusing-the-correction-residual)
    and regenerate the original right-hand side when only six vectors fit.
  - [x] [Share repeated Jacobian blocks](jacobian-precision.md#four-coil-memory-check)
    across leading sample axes and test both uniform and varying rates.
  - [x] [Avoid the full coil stack](jacobian-precision.md#avoiding-the-intermediate-coil-stack)
    in eligible CPU solves with spatially varying derivatives.
  - [x] [Regenerate BF16 matrix tiles](jacobian-precision.md#regenerating-a-compact-matrix-in-tiles)
    under an explicit memory cap and check the actual rounded values.
  - [x] [Stream tight-cap setup](jacobian-precision.md#setup-and-execution-peaks)
    and measure the setup peak, execution peak and refill time.
  - [x] [Defer allocation until encoding costs are known](jacobian-precision.md#encoding-costs-and-matrix-reuse)
    and measure one and eight uses at the same accuracy.
- [x] [Differentiation](https://github.com/mcencini/mrlang/issues/294).
  Document [supported derivatives and guard coverage](derivative-coverage.md).
  Include the cost of the data pullback in measured CPU solve selection.
  - [x] [Differentiate a stationary voxel fit](signal-equations.md#stationary-fit-sensitivity)
    with residual curvature. Check both directions against independent refits.
  - [x] [Include a fixed acquisition](signal-equations.md#stationary-fits-with-a-fixed-acquisition)
    in the coupled response and verify the adjoint against masked two-coil refits.
  - [x] [Vary shared Cartesian coil maps](signal-equations.md#stationary-fits-with-trainable-coil-maps)
    and check the response against independent refits and a 3D solution.
  - [x] [Vary continuous Cartesian sampling weights](signal-equations.md#stationary-fits-with-trainable-sampling-weights)
    at fixed locations, including zero weights and joint coil map changes.
  - [x] [Vary real and complex temporal bases](signal-equations.md#stationary-fits-with-a-trainable-temporal-basis)
    with the sampling weights and coil maps. Check zero frames and refits.
  - [x] [Vary non-Cartesian trajectories and shared maps](signal-equations.md#stationary-fits-with-a-trainable-trajectory)
    together and compare with independent 2D and 3D Fourier refits.
  - [x] [Vary non-Cartesian sample weights and bases](signal-equations.md#stationary-fits-with-non-cartesian-weights-and-bases)
    including real, complex, zero and broadcast parameters.
  - [x] [Differentiate the fitted parameters twice](signal-equations.md#mixed-second-responses-at-a-stationary-fit)
    with independent refits and swapped directions.
  - [x] [Compare finite and converged mixed derivatives](gauss-newton-steps.md#cpu-comparison-on-a-common-objective)
    on one trainable non-Cartesian acquisition with independent Fourier sums.
- [x] [Mechanics](https://github.com/mcencini/mrlang/issues/287).
  Expose shifted StVK and neo-Hookean [equilibria](grid-finite-strain.md)
  and reaction sensitivities through `mr.elastic_equilibrium`.
- [x] [Verification](https://github.com/mcencini/mrlang/issues/173).
  Check [memory accesses from emitted parallel products](formal-verification.md)
  against Lean certificates for the supported static loop form.
- [ ] [Scheduling](https://github.com/mcencini/mrlang/issues/412).
  Reconcile the full planner trace with actual device observations.
  CPU trace checks alone do not establish S1.
  - [x] [Integrate the optional observer, trial identity and ordered finalists](scheduling-acceptance.md#production-trace-integration).
  - [x] [Measure long CPU reuse](scheduling-acceptance.md#measuring-1000-additional-solves)
    with independent finite CG reference checks.
  - [x] [Replay #332, #372 and #402](schedule-history.md#enumeration-and-execution-checks)
    through native enumeration, plan restoration and CPU execution.
  - [x] [Cross-check development timing overlaps](scheduling-acceptance.md#server-activity-during-the-development-runs)
    against public comparator times, selected plans and cold phases.
  - [x] [Match cache hits to archived trials](scheduling-acceptance.md#which-trial-supplied-a-cache-hit)
    across process restarts and replacements using the draft CPU producer.
  - [x] [Match 16,008 public development profiles](scheduling-acceptance.md#public-launch-resources-on-the-development-archive)
    to plan traces and compare launch resources across starts.
  - [x] [Replay exclusions and trial choices](scheduling-acceptance.md#replay-of-refusals-and-trial-choices)
    for 585 recorded pass shortlists and check 603 recorded timing tables.
  - [x] [Check the ordered finalists after screening](scheduling-acceptance.md#replay-the-actual-finalists)
    on one and four CPU workers using the draft producer and fresh processes.
  - [x] [Check CUDA 12.6 block dimensions](scheduling-acceptance.md#cuda-126-block-dimensions)
    on an offline fixture for exact, maximum and unreported limits.
  - [x] [Compare compiler resource diagnostics](scheduling-acceptance.md#compile-only-build-feedback)
    on two x86 compilers and two offline CUDA targets.
  - [x] [Compare executable choices with trial shortlists](scheduling-acceptance.md#cpu-coverage-at-equal-trial-budgets)
    in 24 synthetic starts and replay three policies at equal budgets.
  - [x] [Measure adaptive trial costs on two CPU builds](scheduling-acceptance.md#adaptive-trials-across-cpu-builds)
    and compare projected payback with the untimed rule.
  - [x] [Cross call scope with grouping](scheduling-acceptance.md#four-worker-call-timing)
    for four workers in six fresh processes.
- [x] Exercise [trainable Cartesian coil maps](adaptive-cg.md#joint-training-policy),
  adaptive arithmetic, precision-aware setup and preconditioning together.
  Record unsupported combinations.
- [ ] Extend stencil deployment beyond the CPU compiler path and check
  access certificates through later lowering stages.
  - [x] [Load prebuilt CPU stencil bundles](local-sparse-contract.md#prebuilt-cpu-stencil-bundles)
    and exercise both adjoints.
  - [x] [Generate products of two local samples](local-sparse-contract.md#products-of-two-local-samples)
    and exercise field and coefficient pullbacks with JIT disabled.
  - [x] [Lower channel routes and shared slots](local-sparse-contract.md#channel-routes-and-shared-coefficients)
    and check both adjoints under mixed boundary conditions.
  - [x] [Check five static CPU products](formal-verification.md#addresses-after-cpu-lowering)
    through the final OpenMP and LLVM dialects in MLIR.
  - [x] [Check the same products after LLVM 18 translation](formal-verification.md#addresses-after-llvm-ir-translation)
    and prove relative byte correspondence for the extracted accesses.
  - [x] [Verify relative addresses after three LLVM 18 optimizations](formal-verification.md#addresses-after-llvm-optimization)
    on the same five products.
  - [x] [Check vectorized BF16 and FP16 pair products](formal-verification.md#vectorized-pair-products)
    and their scalar fallback for contiguous 32-column rows.
  - [x] [Verify the vector-to-scalar handoff](formal-verification.md#vectorized-pair-products)
    for one, two and three trailing columns in both formats.
  - [x] [Check masked vector tails](formal-verification.md#masked-vector-tails)
    for both formats under LLVM 18 masked load and store semantics.
  - [x] [Check EPG profile gathers and a disjoint scatter fixture](formal-verification.md#indirect-gathers-and-scatters)
    through the CPU backend with explicit index and allocation assumptions.
  - [x] [Guard the profile gathers](formal-verification.md#indirect-gathers-and-scatters)
    before generated CPU forward and reverse launches.
  - [x] [Verify knot conversion bounds](formal-verification.md#indirect-gathers-and-scatters)
    for the generated CPU profile path and test the emitted LLVM.
  - [x] [Invalidate stale CPU pulse artifacts and check host guards](formal-verification.md#cpu-profile-guards-and-rotation-freshness)
    against source expressions and Lean storage bounds.
  - [x] [Check native profile gathers](formal-verification.md#handwritten-cpu-profile-gathers)
    in repeated trains and sequence adjoints against a Clang 18 witness.

## 2. Compare complete programs

Use independent development inputs. Compare the same objective, accuracy,
derivative semantics and memory allowance. Report cold setup, warm latency,
peak working memory, iterations and the numerical checks on the original
system. Separate planning measurements from execution measurements.

- [x] [Cartesian parallel imaging](#cartesian-reconstruction) with regular and irregular sampling.
- [x] [Non-Cartesian and temporal subspace imaging](noncartesian-integration.md) with paired adjoints.
- [x] [Quantitative reconstruction](quantitative-integration.md) with dictionary projection inside the loop.
- [x] [Nonlinear relaxation fitting](echo-integration.md) with nonzero residual and a mixed derivative.
- [x] [Spatial regularization and finite-strain mechanics](mechanics-integration.md) with boundaries.

## 3. Review each parent issue

- [x] Match each original requirement to code, a reproducible check and
  its supported domain. Keep a partial result scoped to its actual domain.
- [x] Identify [remaining requirements and agreed scope changes](#remaining-requirements).
- [ ] Close each issue only when its agreed acceptance criteria are met.

### Remaining requirements

After #944, all seven parents remain open. The linked reviews
list individual acceptance tests and gaps. Completing this inventory
does not discharge the requirements.

| Tracker | Checked CPU scope | What still blocks closure |
|---|---|---|
| [#294](derivative-acceptance.md) | [Native mixed products](signal-equations.md#mixed-second-products-on-cpu) and stationary sensitivities for smooth fits with fixed acquisitions, shared trainable Cartesian maps, continuous sampling weights, dense temporal bases and non-Cartesian trajectories, maps, weights and bases | Extend higher products through nonlinear and implicit solves. Keep finite and converged semantics explicit. Extend guards, reuse and independent application evidence. |
| [#254](precision-acceptance.md) | [Dictionary refinement accounting](dictionary-memory.md) and [Joint Jacobian and encoding planning](jacobian-precision.md) with repeated-block sharing, combined encoding normals, tiled BF16 refills and six- or seven-vector checked corrections at a fixed iterate | Propagate accuracy and storage through whole programs, account for calibration and peak memory, and measure realistic volumes and device arithmetic. |
| [#259](solver-acceptance.md) | [Packed Hermitian selection](packed-solve.md), [elimination checks](elimination-decisions.md) and [Method locks and calibration image checks](solve-policy.md) for damped least squares plus [masked diffusion selection](screened-poisson.md#selection-and-cost) | [Planning, replay and imaging comparisons](solver-planning.md) and [preconditioner selection](preconditioner-selection.md) cover the supported CPU problems. [CPU deployment pricing](solver-workload.md) includes measured total memory and movement. Device checks remain open. |
| [#290](solver-acceptance.md) | [Finite and converged checks](solver-execution.md), [explicit recycling](mix-acquisitions.md#explicit-recycled-cg), Matrix-free CPU LSQR, LSMR and [native restarted GMRES](square-mri-solvers.md#cpu-execution) with [checked data derivatives](square-mri-solvers.md#converged-right-hand-side-derivatives) and [trainable gains and mixing](square-mri-solvers.md#trainable-gains-and-mixing), [certified periodic gauges](periodic-poisson.md), [coupled field splits](field-split.md) and [two-level correction](screened-poisson.md) | [Installed CPU checks](solver-delivery.md) and [peak comparisons](solver-peaks.md) complete the CPU review. Device evidence is outstanding.
| [#287](mechanics-acceptance.md) | [Prebuilt CPU stencils and both adjoints](local-sparse-contract.md#prebuilt-cpu-stencil-bundles) including [decimation](local-sparse-contract.md#decimated-cpu-stencils), [mixed degrees and factor channels](local-sparse-contract.md#mixed-degrees-and-independent-factor-channels) with [bounded derivative bundles](local-sparse-contract.md#bounded-derivative-bundles) and [smooth responses](local-sparse-contract.md#smooth-robust-stencil-responses) | General lowering and device deployment, fusion, halo exchange, memory planning and realistic application comparisons. |
| [#173](verification-acceptance.md) | Loop bounds, exclusivity and coverage for selected products, with relative byte checks through three LLVM 18 passes and vectorized rows of 32–35 columns in two formats, [EPG profile gathers and pulse loop](formal-verification.md#cpu-epg-pulse-loop-control-flow), [launch arguments](formal-verification.md#cpu-epg-launch-arguments-and-b1-reads), [exclusive signal writes](formal-verification.md#cpu-epg-signal-writes-across-vector-widths), [projected rows](formal-verification.md#projected-cpu-epg-profile-writes), [T1/T2 Jacobian writes](formal-verification.md#cpu-epg-jacobian-writes-for-t1-and-t2) and a disjoint scatter fixture | Extend correspondence through full optimization, runtime index validation, conflicting writes, machine code and device lowering. Cover asynchronous execution and floating-point implementation. Extend uncertainty correspondence. |
| [#412](scheduling-acceptance.md) | [All three development starts](scheduling-acceptance.md#reproduce-the-development-replay) replayed offline with public launch resources and trial choices, plus [repeated CPU solves](scheduling-acceptance.md#measuring-1000-additional-solves), [work distribution](scheduling-acceptance.md#cpu-work-distribution-on-matched-graphs), [worker waits and FFT traffic](scheduling-acceptance.md#worker-waits-and-fft-buffer-visits), [FFT batching and synchronization](scheduling-acceptance.md#fft-batching-and-ordered-cpu-writes) and [integrated trial provenance](scheduling-acceptance.md#production-trace-integration) | Check device stack use and other missing resource data. Complete outstanding S2 and S4–S7 obligations. |

**Scope decisions.** [#412 S7](https://github.com/mcencini/mrlang/issues/412)
limits this campaign to the A40. Transfer to a second card remains
untested. AMD and Metal belong to [#590](https://github.com/mcencini/mrlang/issues/590).
The [development review](https://github.com/mcencini/mrlang/issues/412#issuecomment-8237211174)
accepted the numerical qualification only. No other scope reduction
is assumed. CPU-only evidence, fixed shapes and synthetic inputs
remain implementation limits wherever the parent requires more.

## Timing a solver policy

Use `mr.solve` for one acquisition. When many acquisitions share the
same CPU encoding, `mr.tune_solve` measures complete calls, including
operator setup, preconditioning, original residual checks and optionally
the data gradient. No extra calibration occurs on ordinary solves.
[Save and replay a numerical choice](solve-policy.md) on another fixed
CPU encoding with the same structure and weights.

```python
import mrlang as mr

problem = mr.LeastSquares(encoding, data, damp=0.1)
plan = mr.tune_solve(
    problem, samples=[another_acquisition], memory="128MiB",
    accuracy=1e-5, rounds=6,
)
print(plan.selected, plan.reason, plan.break_even_solves())
for trial in plan.trials:
    print(trial.method, trial.precision, trial.precond,
          trial.median_ns, trial.peak_planned_bytes, trial.rejection)
decision = plan.solve(next_acquisition)
print(decision.result.method, decision.precision, decision.result.reason)
```

Supply fixed untracked complex64 CPU data and a positive damping value.
Each policy warms up once. In every timed round all surviving policies
receive the same acquisition, cycling through the first and extra samples.
The order of policies is shuffled reproducibly. Include all representative
acquisitions in the three to 31 timed rounds. A single failed acquisition
disqualifies the policy. Inspect each trial's `samples` for the actual
method, direct precision, iterations, modeled peak and relative normal
residual. With an automatic baseline these can vary across acquisitions.

The baseline is structural `mr.solve`. Candidates include single and
double direct factors when eligible and CG, LSQR and LSMR with and
without [right scaling](jacobi-budget.md). A replacement must have
lower total and median times and win at least 75% of paired rounds.
The lowest median wins among qualifiers. When the baseline fails, use
the fastest eligible median. `break_even_solves()` divides tuning cost
by mean measured savings over the baseline, rounded up. It returns
`None` if there is no converged baseline or no positive saving.
This estimate assumes the same acquisition mix. Time new data separately
to check it. Calibration is inappropriate for short one-off runs.

For a fixed encoding, pass one nonzero complex64 image `cotangent` to
time the actual implicit data VJP on every acquisition. This excludes
Jacobi and single factors. The timed inputs remain untracked. Replay
then supports tracked data and [the implicit data derivative](least-squares.md).
The plan retains the encoding and policy. Each solve rebuilds the needed
factors and checks convergence, without silently retrying an unscaled
method for a required Jacobi choice. Recalibrate after weight edits,
CPU thread-count changes or a change to the surrounding memory budget.
The modeled peak excludes operator and library scratch and caller arrays.
Trainable encodings, adaptive map storage and GPU execution remain
separate. Use [adaptive CG](adaptive-cg.md) for controlled map rounding.

## Development example

Six smooth coils with a 20-fold sensitivity ramp and irregular Cartesian
sampling from `test_cg_plan.cartesian`, one CPU thread, damping √0.003,
accuracy 1e-5. Six paired calibration rounds alternated the encoding of
`test_precond.disc(n)` and that image rolled two samples on axis zero.
Replay used ten axis-one shifts, dropping the first two pairs for timing.

| Grid | Selected | Calibration | Structural median | Replay median | Max checked relative residual |
|---|---|---:|---:|---:|---:|
| 64² | Structural CG | 855 ms | 12.11 ms | 11.86 ms | 4.18e-6 |
| 128² | Jacobi CG | 2421 ms | 51.43 ms | 34.82 ms | 4.91e-6 |

The final column uses an independent complex128 torch FFT on both
outputs. The 64² policies ran the same method. The small difference
there illustrates timing variability. A calibration can cost many
replays even when it finds a faster method.

## Cartesian reconstruction

Run each command in a fresh process with native CPU libraries. The
[paired records](data/cartesian-integration.jsonl) include actual methods,
iterations, peak planned bytes and independent residuals. The example
used the solver from 2e069119 with one CPU thread.

```sh
python -m bench.cartesian_integration regular
python -m bench.cartesian_integration irregular
```

Generate acquisitions independently with centered complex128 PyTorch
FFTs and round the measurements once to complex64. Six smooth coils
have a 20-fold sensitivity ramp across a 128² complex phantom. Both
masks keep exactly half the Fourier coefficients. Regular sampling
keeps alternating columns. Irregular sampling uses a seeded permutation.
Both reconstructions minimize the same damped least-squares objective
for each acquisition, with damping √0.003, a 128 MiB solver-state
allowance, up to 300 iterations and no derivative requested.

Time the first encoding and problem construction (including lazy
initialization), then the first structural solve. Calibrate for six
rounds on vertical shifts 0 and 2. Compare the default `mr.solve`
and `plan.solve` on ten fresh horizontal shifts, reversing order
each time. Replay includes all per-call solver setup. After timing,
recompute the original relative normal residual in complex128 using
independent Fourier products. Reject either output above 1e-5.

| Sampling | Construction | First solve | Calibration | Process peak RSS |
|---|---:|---:|---:|---:|
| Regular | 508 ms | 219 ms | 2443 ms | 308.8 MiB |
| Irregular | 363 ms | 101 ms | 2800 ms | 302.3 MiB |

| Sampling and policy | Method | Median | Median iterations | Peak solver arrays | Worst residual |
|---|---|---:|---:|---:|---:|
| Regular structural | Direct double | 36.36 ms | 0 | 2.625 MiB | 1.19e-7 |
| Regular tuned | Jacobi CG | 30.77 ms | 15 | 2.500 MiB | 5.95e-7 |
| Irregular structural | CG | 49.42 ms | 65 | 1.250 MiB | 3.98e-6 |
| Irregular tuned | CG | 53.49 ms | 65 | 1.250 MiB | 3.98e-6 |

The direct solve has no Krylov steps. Solver array peaks are modeled
per policy. Linux peak RSS covers the entire process including imports,
calibration, both methods and reference checks. It cannot attribute
memory to a single solve.

Jacobi won nine regular pairs. Dividing calibration time by the mean
paired saving gives 231 replays to recover calibration on this run.
The irregular scan kept the same CG method and gained nothing from
calibration. The timing spread between those identical policies is
one reason to check on fresh data before relying on a speedup.
