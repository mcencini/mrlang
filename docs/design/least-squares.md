# Matrix-free MRI least squares (#290, #259)

Use the acquisition data directly. For example, with a square-root sample
weight W, encoding E and data y, solve ||W(E x − y)||² + λ ||x||².

```python
import mrlang as mr

fit = mr.least_squares(W @ E, W(y), method="auto", damp=lam**0.5)
if not fit.converged:
    raise RuntimeError(f"normal residual {fit.normal_residual:g}")
image = fit.x
```

The two explicit calls are `mr.lsqr(A, b, damp=d)` and
`mr.lsmr(A, b, damp=d)`. They pin the method. Here A = W E, b = W y
and d is the nonnegative damping coefficient. No weight, constraint,
damping or preconditioner is inferred. A shifted normal right side by
itself does not specify these data. The existing shifted solver and CG
retain their original interfaces and never switch to a least-squares method.

The initial scope is one fixed complex64 CPU acquisition with the exact
output shape. Examples include dense Mix, coil sensitivities, diagonal
sampling, FFT and direct NUFFT without a Toeplitz approximation.
Use a rebuilt CPU solvers library. There is no GPU loop, warm start,
general constraint handling, batching over extra dimensions or AD rule yet.

## Selection and stopping

The native loop binds the forward and adjoint programs once. Each step
extends a Golub–Kahan bidiagonalization. The rotations follow Paige and
Saunders (LSQR, 1982) or Fong and Saunders (LSMR, 2011). Existing vector
passes update a bounded set of buffers. No normal matrix is assembled.
The zero start gives the minimum-norm convention in exact arithmetic
for undamped singular problems. Finite precision may lose orthogonality.

Every `check` steps, at breakdown and at the iteration cap, recompute
r = A x − b and g = Aᴴ r + d² x from the original programs. The result
reports both norms and requires ||g|| ≤ tol ||Aᴴ b|| for convergence.
A stationary zero start returns immediately. Each check costs another
forward and adjoint pair. Nonconverged results remain explicit.

Auto prefers LSMR because it minimizes the normal residual over the
current Krylov subspace in exact arithmetic. LSQR minimizes the augmented
residual and saves one image. For n image and m data entries, LSQR holds
8(4n + 2m) bytes and LSMR holds 8(5n + 2m). Auto selects LSQR if only
it fits `max_state_bytes`. An infeasible request raises before allocating
the vectors. The budget includes x and excludes the input, any input
layout copy, operator scratch, weights and metadata. This is a state
budget, with no prediction of wall time or total peak memory.

## Controlled CPU comparison

Run `PYTHONPATH=src python src/tests/bench_least_squares.py` with the
rebuilt module. On a seeded 48 × 24 complex Mix with tolerance 1e-5,
check interval 5 and 100 steps maximum, these are total forward and
adjoint products including right-side preparation and internal checks.
CG uses a counted callback for Aᴴ(A x), so timings would be misleading.

| Nominal condition | d | CG | LSQR | LSMR |
| --- | --- | --- | --- | --- |
| 10 | 0 | 71 | 85 | 73 |
| 10 | .01 | 71 | 85 | 73 |
| 1,000 | 0 | 191 | 205 | 145 |
| 1,000 | .01 | 101 | 121 | 109 |
| 100,000 | 0 | 71 | 85 | 85 |
| 100,000 | .01 | 51 | 61 | 61 |

CG held 960 bytes including its right side, LSQR 1,536 and LSMR 1,728.
All 18 passed an independent complex128 normal-residual check. At 100,000
without damping, all three differed by about 97% from the complex128 SVD
solution. At d = .01 the errors against the corresponding damped solution
were 0.33–0.36%. A small normal residual alone gives little protection
against ill-conditioning. Changing d changes the reconstruction objective
and always requires an explicit request.
