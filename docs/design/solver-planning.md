# Choosing and locking a CPU solver

Use `mr.plan_solve` to see which choices are legal before reconstructing
an image. For example, with a CPU encoding A and complex64 measurements b,

```python
import mrlang as mr

problem = mr.LeastSquares(A, b, damp=0.15)
plan = mr.plan_solve(problem, implicit=True, memory="128MiB", iters=300)
print(plan.facts, plan.options, plan.recommendation)
print(plan.candidates())
decision = plan.pin().solve()
print(decision.result.method, decision.result.converged, decision.refusals)

# A deliberate change, preserving damping, budget and sensitivity intent.
other = plan.override(method="cg", check=2).pin()
x = other.solve(b).x
```

The example requires a supported least-squares encoding and a feasible
CG workspace. Call `plan.solve()` to retain the original freedom to retry.
Use [measured selection](solve-policy.md) for repeated acquisitions,
per-trial costs and portable numerical choices on equivalent CPU encodings.
An in-memory pin applies to one encoding and CPU context.

## Admission

The facts describe the mathematical problem independent of benchmark
rankings. Unknown conditioning stays unknown. The direct plan reports
the certified separation when it uses one. A positive shift bounds
eigenvalues from below but gives no upper bound on the condition number.

| Problem | Fixed by the caller | Delegated choices |
|---|---|---|
| LeastSquares | Linear encoding, observed data, positive damping, converged sensitivity request | [Exact reductions](solver-decisions.md) for pointwise, local and alias groups, otherwise compatible CG, LSQR or LSMR. Optional [preconditioning](preconditioner-selection.md) on eligible primal solves. |
| PeriodicPoisson | Gradient, component mask, equation or gradient fit, gauge and compatibility tolerance | [Component Fourier inversion](periodic-poisson.md) after checking compatibility. No guessed gauge. |
| ScreenedPoisson | Positive shift, nonnegative active face weights, boundaries and active set | Double CG and optional [two-level correction](screened-poisson.md) or diagonal scaling. |

The preview uses the same dispatch and validation branches as execution.
It stops before the numerical image solve. Inspecting all candidates
can apply the operator, build local or coarse factors and repeat setup.
The result describes the first admissible attempt. Numerical accuracy
is still checked on execution. A rejection includes its reason.
A stalled solve that misses the original normal equation raises. The
budget covers modeled solver arrays. Operator, allocator and library
costs can add [substantial memory](solver-peaks.md).

## Control and replay

- Problem construction fixes the objective, constraints and formulation.
  `override` creates a new request. An explicit method restricts the
  candidate list. `precond=None` leaves scaling off. Only an explicit
  delegation authorizes automatic scaling. Required scalings fail on
  ineligible operators.
- Set `accuracy`, `iters` and `check` independently of factor precision.
  A converged-solution request cannot be replaced with a finite trace.
  For a direct least-squares pin, `tile=k` selects the exact primal
  panel width (1 to 1024). Local Mix uses the same width in reverse.
  Multiple right sides must respect whole matrix groups. Memory priority
  requests a single site. An infeasible width raises.
- `pin()` locks the method, scaling, factor kind and both partitions,
  including a single Cartesian primal with a double sensitivity solve.
  A stationary zero right side can skip unused factors. Changes to
  versioned weights, data layout, thread count or surrounding budget
  invalidate replay. Keep operators and their storage unchanged.
  External writes outside PyTorch version tracking can evade detection.
  A tighter backward budget cannot silently shrink a locked panel.
- The [tests](../../src/tests/test_solve_plan.py) check direct, iterative,
  packed, trainable, screened, component and preconditioned branches,
  independent complex128 solutions, data gradients, Hessian products,
  weight gradients and failures. The numerical policy makes no promise
  of identical wall time or bitwise reproduction.

## Methods kept explicit

A proximal algorithm requires a specified prior, proximal step and
solution semantics. An arbitrary denoiser may have none of the required
convexity or fixed-point guarantees. The admitted quadratics already
have a direct or positive-definite route. Introducing proximal splitting
here would add a state, step policy and a stopping test without a new
constraint to enforce. Preserve explicit IST, FISTA, ADMM, custom and
unrolled programs. See the [step derivatives](../../src/tests/test_step_gradients.py),
[random steps](../../src/tests/test_random_steps.py) and
[finite solver checks](solver-execution.md). Use [variable projection](elimination-decisions.md)
only with its own invertibility and recovery checks. A nonlinear fit
can delegate a linearized step without delegating the nonlinear basin.

The additional square-system test uses circular feedback with Fourier
symbol 1 − ρ exp(iθ) on a 32² grid. At ρ = 0.2, GMRES(8) agrees with
direct complex128 inversion. At 0.985 it misses tolerance in 64 steps.
At 1 the measured DC component is incompatible. The same operator
shape spans all three outcomes. Together with [coil and gain
comparisons](square-mri-solvers.md), this supports keeping GMRES
explicit. Reject unclassified square equations and opaque objectives.

## Imaging comparisons

[Raw measurements](data/solver-choices.jsonl) cover six rotated
acquisitions after a warmup. These CPU development measurements use
one thread and a shared host. Every entry includes the primal and the
data pullback. The independent custom CG reference uses complex128
FFT or explicit radial Fourier sums to relative residual 1e−11.
A manufactured cotangent (AᴴA + d²I)z gives the independent pullback Az.

| Scan and solver budget | Auto ms | Locked ms | Manual ms | Auto method | Manual method |
|---|---:|---:|---:|---|---|
| Regular six-coil 64², 128 MiB | 43.8 | 42.2 | 315.2 | Direct | CG |
| Same, 640 KiB | 305.2 | 269.9 | 275.7 | CG | CG |
| Radial four-coil two-component 20², 128 MiB | 59.0 | 64.6 | 58.4 | LSMR | LSMR |
| Same, 320 KiB | 143.9 | 155.5 | 170.4 | LSMR | LSMR |

Inspection cost 2.1 to 6.2 ms separately. Across all methods the
maximum relative residual was below 4.4e−6, image error below 1.5e−5
and pullback error below 5.3e−5. Replaying a pin confers no intrinsic
speed advantage when the algorithms agree. The regular scan has a
clear direct win under the larger budget. Also see the [calibrated
temporal comparison](noncartesian-integration.md), [condition sweep](solver-acceptance.md#sensitivity-to-the-stopping-test)
and [joint nonlinear fit](echo-selection.md) where a custom mixed
program wins. Automatic admission alone cannot predict that ranking.

```bash
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MRLANG_WISDOM=0
python -m bench.solver_choices
python -m bench.echo_selection
python -m pytest -q src/tests/test_{solve_plan,problem_*,solver_execution,cg_steps,step_gradients,random_steps,varpro}.py bench/test_echo_selection.py -k 'not card and not cuda'
```

## Installed CPU verification

At bc9515d3, including the slab ownership fix in #953, the isolated
[wheel check](../../tools/check_solver_wheel.py) passed 283 tests
on x86-64-v4 with zero JIT compilations. Use the [CPU packaging
procedure](solver-delivery.md). The source-tree checks below passed
222 tests, including the dropped-operator and retained-normal regressions.
These suites overlap. No accelerator was exercised.

```bash
python -m pytest -q src/tests/test_frontend.py::test_operators_that_a_solve_drops_leave_no_plan_behind \
  src/tests/test_{retained_normal,solve_plan,problem*,encoding_solve,trainable_nufft_solve,tune_solve,tune_toeplitz,solve_policy,field_split,screened_poisson,periodic_poisson}.py \
  bench/test_echo_{selection,integration}.py -k 'not card and not cuda'
```
