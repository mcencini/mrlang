# Opt-in CPU preconditioner selection (#259.06)

Pass `precond="auto"` to `mr.solve` for one structural choice. Leave
`precond=None` to skip setup. For repeated fixed least-squares problems
`mr.tune_solve` times full solves with and without eligible scaling on
representative acquisitions. Use the same `method` to compare scaling
alone. A pin either runs as asked or reports why it cannot.

```python
problem = mr.LeastSquares(encoding, data, damp=0.15)
one = mr.solve(problem, method="cg", precond="auto", check=2)
print(one.preconditioner, one.refusals, one.result.reason)
plan = mr.tune_solve(problem, method="cg", rounds=5, check=2)
print(plan.selected.precond, plan.reason, plan.break_even_solves())
repeated = plan.solve(next_data)
```

| CPU problem | Alternative to plain iteration | Eligibility and controls |
|---|---|---|
| Cartesian SENSE | [Jacobi](jacobi-budget.md) | Check the paired normal, diagonal spread and setup budget. Scale CG, LSQR or LSMR. |
| Cartesian field mixtures | [Field blocks](field-split.md) | CG can use independent field splits or local Schur scaling. One-shot selection uses a spread screen. Timed trials compare both. |
| Direct NUFFT or non-Cartesian SENSE | [Circulant](../../src/mrlang/_circulant_solve.py) | CG, LSQR or LSMR on scalar images. Use the directional screen below. |
| Masked diffusion | [Symmetric two-level correction](screened-poisson.md) | ScreenedPoisson uses the grid, shift, transfer cost and conditioning of the coarse factor. Plain or Jacobi CG can also be pinned. Selection for this family is structural. |

The coarse correction has an explicit subspace and a checked Galerkin
factor. We declined an additional generic low-rank inverse for single
acquisitions. No subspace is supplied by the fixed least-squares
contract, and a projected inverse alone can be singular. Building k
directions costs extra products and storage before the first iteration.
[Recycling on related acquisitions](mix-acquisitions.md#explicit-recycled-cg)
is a different contract. On unrelated data a two-direction start raised
the product count from 54 to 64. Keep it explicit.

## Circulant selection and safety

Require a fixed direct 2D or 3D CPU NUFFT with its actual paired
adjoint and optionally coil maps. Reject trainable operators, bases,
approximate Toeplitz products and implicit derivatives on this route.
Require the user's positive damping d. The spectrum changes coordinates
only. All products in the objective still use the original encoding.

1. Screen for latency priority, at least 4,096 image elements and at
   least 10 permitted iterations. A one-shot automatic decision leaves
   systems with fewer samples than unknowns unscaled. A probe along
   the right side misses their null space. Timed trials and explicit
   pins can still try scaling.
2. Check both memory phases before setup. For complex64 image, coil
   grid and sample bytes I, C, B, reserve a setup allowance of
   `(20 + 2^ndim) I + 2 C + B`. It covers the normal RHS, directional
   sample, corner responses and full correlation fallback. Iteration
   counts native vectors for the augmented shape, another I+B panel
   and six image arrays for scaling, transforms and checks. The higher
   phase controls admission. Operator scratch, library allocations and
   caller inputs are outside this model.
3. For `r = Aᴴ b`, measure `q = ‖A r‖²/‖r‖²` using one extra forward
   application. Reject zero or unsafe scales and require `q > 100 d²`
   following the [CPU setup study](auto-cg-probe.md). This is a
   directional estimate. It cannot certify the condition number.
4. Reuse the guarded scalar `cg_plan` spectrum. Build one response per
   spatial corner for the sampling normal, with coil autocorrelation
   when needed. The reason records these setup responses separately
   from the encoding product counts for the probe, recurrence and
   checks. Shift by d² and floor at 1e-4 of the largest unshifted
   component. Require a safe reciprocal and shifted spread above two.
   Drop near-uniform scalings. A refusal before iteration allows plain
   iteration in auto mode. A required scaling raises.
5. For centered unitary F and positive diagonal S equal to the inverse
   square root of that spectrum, substitute `x = Fᴴ S y`. Solve with
   rows `[A Fᴴ S, d S]` and targets `[b, 0]`. Unitarity gives
   `‖d Fᴴ S y‖ = ‖d S y‖`, and the substitution is invertible.
   The transformed normal residual is `S F g`, where
   `g = Aᴴ(Ax − b) + d² x`. Scale the stopping tolerance using
   `‖S F g‖ ≥ min(S) ‖g‖`. Recompute the original residual on the
   recovered image and require `‖g‖ ≤ accuracy ‖Aᴴ b‖`. Failure raises
   or excludes a calibration trial.

Explicit `precond="circulant"` requires a pinned Krylov method.
[JSON replay](solve-policy.md) retains that choice and reruns the
admission checks on new inputs. Fixed operator version checks still
apply. No changes to explicit `mr.cg`, unrolled steps or prior semantics.

## Matched CPU evidence

Run `python src/tests/bench_preconditioner_selection.py` with the native
CPU libraries. These are synthetic problems on a shared one-worker CPU,
one warmup and five alternating pairs. CG has 500 iterations available,
checks every two steps and targets 1e-5. Times are median milliseconds
including setup. The residual is the relative original normal residual
or, for diffusion, the fine equation residual.

| Case | Auto scaling | Steps plain / auto | ms plain / auto | Planned KiB plain / auto | Auto residual |
|---|---|---:|---:|---:|---:|
| Weighted 64² NUFFT grid | Circulant | 54 / 2 | 38.99 / 23.89 | 160 / 864 | 4.92e-7 |
| Radial SENSE, four coils | Circulant | 60 / 38 | 179.26 / 182.35 | 224 / 1120 | 8.56e-7 |
| Same radial data, d = 5 | None | 6 / 6 | 27.29 / 30.00 | 224 / 1120 | 3.73e-6 |
| Cartesian SENSE | Jacobi | 60 / 26 | 49.43 / 48.96 | 320 / 640 | 1.77e-6 |
| Three coupled fields | Schur | 108 / 12 | 33.09 / 41.67 | 36 / 1066.5 | 2.06e-6 |
| Masked diffusion | Two-level | 130 / 16 | 72.57 / 34.68 | 320 / 631.8 | 4.90e-6 |

The weighted and radial circulant setups through scaling preparation
took 12.94 and 37.33 ms respectively. The larger shift declined after
the directional check. The reported allowance includes the setup
envelope even on this early exit. Relative image error against an
independent complex128 Fourier solution was 1.54e-5 plain and 1.38e-6
scaled on the weighted grid.

A separate five-round `tune_solve` run held CG fixed and shuffled
candidate order. To displace a converged baseline, an alternative needs
lower total and median times and wins in at least 75% of paired rounds.

| Case | Plain ms | Alternative ms | Selected | Calibration ms |
|---|---:|---:|---|---:|
| Weighted grid | 45.86 | Circulant 23.53 | Circulant | 1094 |
| Radial SENSE | 162.57 | Circulant 189.65 | None | 1837 |
| Radial single coil, undersampled | 26.32 | Circulant 67.01 | None | 700 |
| Coupled fields | 11.85 | Field split 16.16, Schur 9.07 | Schur | 315 |

Fewer iterations can still cost more after setup. The field timings
also varied between these two runs. Calibration pays only when the
acquisition mix repeats enough times. The independent
[tests](../../src/tests/test_problem_circulant.py) include a fractional
3D Fourier trajectory, all three Krylov methods, memory boundaries,
source invalidation and refusal of a deliberately wrong solution.
Use image references during calibration when residual accuracy alone is
insufficient.
