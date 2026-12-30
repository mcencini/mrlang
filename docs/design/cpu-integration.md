# CPU integration and acceptance plan

The first milestone is a working path through the public APIs for each
supported MRI problem. The next is evidence from complete applications.
The checkboxes below describe scoped capabilities. Each linked issue
tracks the full requirements, including deployment targets beyond CPU.

## 1. Connect the existing implementations

- [x] [Solver selection](https://github.com/mcencini/mrlang/issues/259)
  and [numerical methods](https://github.com/mcencini/mrlang/issues/290).
  Compare direct factor precisions and scaled or unscaled CPU CG, LSQR
  and LSMR under one solver-state budget using `mr.tune_solve` below.
- [x] [Precision](https://github.com/mcencini/mrlang/issues/254).
  Apply a [reuse estimate](operator-precision.md) to generated products
  beyond Cartesian SENSE. Keep rounding and byte limits independent of
  the ranking rule.
- [x] [Differentiation](https://github.com/mcencini/mrlang/issues/294).
  Document [supported derivatives and guard coverage](derivative-coverage.md).
  Include the cost of the data pullback in measured CPU solve selection.
- [x] [Mechanics](https://github.com/mcencini/mrlang/issues/287).
  Expose shifted StVK and neo-Hookean [equilibria](grid-finite-strain.md)
  and reaction sensitivities through `mr.elastic_equilibrium`.
- [x] [Verification](https://github.com/mcencini/mrlang/issues/173).
  Check [memory accesses from emitted parallel products](formal-verification.md)
  against Lean certificates for the supported static loop form.
- [ ] [Scheduling](https://github.com/mcencini/mrlang/issues/412).
  Reconcile the full planner trace with actual device observations after
  independent campaign review. CPU trace checks alone do not establish S1.
- [x] Exercise [trainable Cartesian coil maps](adaptive-cg.md#joint-training-policy),
  adaptive arithmetic, precision-aware setup and preconditioning together.
  Record unsupported combinations.
- [ ] Extend stencil deployment beyond the CPU compiler path and check
  access certificates through later lowering stages.

## 2. Compare complete programs

Use independent development inputs. Compare the same objective, accuracy,
derivative semantics and memory allowance. Report cold setup, warm latency,
peak working memory, iterations and the numerical checks on the original
system. Separate planning measurements from execution measurements.

- [ ] Cartesian parallel imaging with regular and irregular sampling.
- [ ] Non-Cartesian and temporal subspace imaging with paired adjoints.
- [ ] Quantitative reconstruction with dictionary projection inside the loop.
- [ ] Nonlinear relaxation fitting with nonzero residual and a mixed derivative.
- [ ] Spatial regularization and finite-strain mechanics with boundaries.

## 3. Review each parent issue

- [ ] Match each original requirement to code, a reproducible check and
  its supported domain. Keep a partial result scoped to its actual domain.
- [ ] Identify remaining requirements and document any agreed scope changes.
- [ ] Close each issue only when its agreed acceptance criteria are met.

## Timing a solver policy

Use `mr.solve` for one acquisition. When many acquisitions share the
same CPU encoding, `mr.tune_solve` measures complete calls, including
operator setup, preconditioning, original residual checks and optionally
the data gradient. No extra calibration occurs on ordinary solves.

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
