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
general constraint handling or batching over extra dimensions.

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

## Implicit derivatives in the acquisition data (#290, #294)

For a fixed Cartesian or local encoding and positive damping, pass
`implicit=True` to differentiate the converged solution. For example,

```python
y = y.detach().requires_grad_()
fit = mr.lsmr(E, y, damp=0.1, implicit=True)
gradient, = torch.autograd.grad(fit.x.abs().square().sum(), y)
```

With J = (Aᴴ A + d² I)⁻¹ Aᴴ the forward tangent is J δb. The adjoint
Jᴴ = (A Aᴴ + d² I)⁻¹ A follows by multiplying both sides by the two
shifted matrices. Both are invertible because d > 0. The reverse pass
therefore solves the same least-squares problem with Aᴴ as its encoding.
This also gives repeated reverse derivatives through nonlinear losses.
No iteration history is retained. The derivative describes the unique
minimizer, independently of the precise iteration where the solve stops.

Each call reuses the selected method and enforces the same tolerances,
iteration limit and state cap. The reverse solve swaps image and data
sizes, so it can exceed a cap that admits the primal. Nonconvergence
raises even for the primal in implicit mode. Statistics describe only
the original solve. Keep the encoding fixed through all derivatives.

Supported interfaces are PyTorch autograd and forward AD. Trainable
weights, NUFFT derivatives, torch.func transforms and derivatives of
truncated LSQR or LSMR iterations remain outside this contract.

## Opting into direct reductions and CG (#259)

For a fixed, positively damped CPU problem, authorize normal equations
when choosing a solver with

```python
fit = mr.least_squares(A, b, method="auto", damp=0.5, allow_normal=True)
print(fit.method, fit.reason, fit.converged, fit.state_bytes)
```

The existing default keeps selection between LSQR and LSMR. A request
for any of `"direct"`, `"cg"`, `"lsqr"` or `"lsmr"` pins that algorithm.
The first two require positive damping and `implicit=False`. Auto keeps
the original pair for undamped or implicit solves. No shift is added
to obtain eligibility.

The selector uses structure and vector storage. It makes no wall-time
prediction. With n image entries and m acquisition entries it applies
these rules in order.

1. With no state cap, prefer a verified direct reduction from the
   [shifted solver](shifted-choice.md). These include pointwise coil
   power, unitary Fourier coordinate changes and independent dense Mix
   blocks. Automatic Cholesky requires at most as many columns as rows
   and as the iteration limit. Forming the local Gram alone takes work
   proportional to one matrix application per column.
2. Consider CG for m ≥ 2n, where keeping one fewer acquisition vector
   saves at least a quarter of LSQR state. Also use CG if LSQR exceeds
   the cap and CG fits. Bind A and Aᴴ once as successive programs. The
   original right side Aᴴb becomes the initial residual, giving 8(4n+m)
   bytes of vector state including the intermediate data vector.
3. Otherwise prefer LSMR and then LSQR as described above. If no eligible
   solver fits, raise before allocating the solver vectors.

Direct reports the solution, image residual and data residual sizes
together. Local factors, coordinate changes and operator workspace are
extra. With a state cap, auto excludes direct and a pinned direct request
raises. A solver-state cap does not bound process peak memory.

Direct and CG solve (AᴴA + d²I)x = Aᴴb. Both count right-side formation
and a final forward and adjoint check of the original residual. Direct
reports zero iterations. CG tests its recursive residual periodically,
with the native single-precision tolerance floor. Only the recomputed
normal residual at the user's tolerance determines `converged`. No
algorithm is substituted after a failed solve.

The test `test_budget_boundaries_and_pins` uses the same complex 5 × 4
Mix and data at d = 0.5. Uncapped auto selected direct. Caps of 240,
208 and 168 bytes selected LSMR, LSQR and CG respectively. All four
agreed within the tested tolerance. A cap of 167 bytes was rejected.
