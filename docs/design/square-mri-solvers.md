# Square systems and MRI solver applicability

## Which equation is being solved?

This audit covers fixed systems and the changing-preconditioner question
in [#290](https://github.com/mcencini/mrlang/issues/290). Test names below
refer to `src/tests/test_*.py`. The two new experiments are synthetic.
No automatic policy changes.

| MRI problem and structural evidence | Current route, derivative contract and reference |
|---|---|
| Cartesian or direct non-Cartesian least squares, possibly rectangular | `least_squares` uses paired native forward and adjoint products for LSQR/LSMR. The adjoint uses conjugate transpose. Positive damping makes the normal positive definite. Compare SciPy and dense complex128 solutions in `least_squares`, implicit derivatives in `least_squares_grad`. With zero damping, a normal can have a kernel. |
| Masked gradient fitting and unobserved components | [PeriodicPoisson](periodic-poisson.md) checks explicit gauges and range compatibility, with a CPU double FFT and independent pseudoinverse in `periodic_poisson`. See the [null-space analysis](nullspace-solver-contract.md) for why a residual alone cannot certify a representative. |
| Positive damped image normal | `cg` binds a native product or callback, with fixed positive definite inverse scaling. [Field splits](field-split.md) and [two levels](screened-poisson.md) have bounded setup and dense checks. Circulant approximations require positive spectra in the admitted space. `cg_steps` checks finite traces separately from implicit solution derivatives. |
| Sparse regularization, image constraints and nonlinear models | ADMM, FISTA and IRGNM use the existing proximal or linearized loops and tapes. A positive normal within an iteration gives no positivity certificate for a constraint multiplier system. Variable projection eliminates amplitude in eligible voxel fits. See `varpro`, `step_gradients` and the [solver overview](solvers.md). Preserve explicit outer loops and chosen derivative semantics. |
| Hard Fourier samples and spatial quadratic penalty | The full KKT system below is Hermitian indefinite. With known orthonormal sampling rows, elimination admits existing CG. Compare full complex128 KKT and realified SciPy MINRES in `square_mri`. |
| Calibrated coil prediction on missing samples | No symmetry guarantee. Explicit restarted GMRES uses only forward products. Compare independent shift matrices, direct solve, SciPy GMRES and native LSQR/LSMR in `square_mri`. |
| Changing inner accuracy or updated coil scaling within a solve | A flexible right-preconditioned method must retain each actual direction. `test_last_scaling_cannot_recover_a_variable_basis` gives a two-coil counterexample. No admitted variable preconditioner in GMRES. |

### Where a change of solver would change the problem

In `runtime/solvers.h`, CG applies a fixed normal during one solve.
ADMM can update its penalty **between** solves. The circulant inverse
includes the shift and the current penalty term and must be rebuilt
when either changes. An update between solves does not require flexible
CG inside one solve. FISTA applies a forward gradient step and a prox.
Acceleration changes the finite trace. Its stationary derivative instead
uses the linearized fixed point where the prox is differentiable. IRGNM
relinearizes between steps, with a damped normal or an inner proximal
solve when a prior is present. A changing Jacobian between outer steps
does not by itself motivate flexible Arnoldi either.

The [operator tape](solvers.md) in `_tape.py` and `runtime/common/list.h`
records block arithmetic, operator callbacks and the lifetime of their
buffers. A recorded ADMM block may contain an implicit linear solve.
Replacing it by a fixed restart count would change both the stopping
contract and the derivative. Likewise, eliminating a voxel amplitude by
variable projection depends on separability and a nonsingular local
fit. It cannot remove a spatially coupled unknown without a recovery
rule. See [finite versus stationary fits](gauss-newton-steps.md) and
[checked field recovery](field-split.md). Keep the new square method
explicit and outside these derivative and tape contracts.

## Explicit restarted GMRES

```python
import mrlang as mr
import torch

matrix = torch.tensor([[2, 1j], [1, 1]], dtype=torch.complex64)
a = mr.Mix(matrix, (2,), axis=0)
b = torch.tensor([1, 0], dtype=torch.complex64)
r = mr.gmres(a, b, restart=2, iters=20, tol=1e-5)
if not r.converged:
    raise RuntimeError((r.status, r.residual))
```

Supply a square operator and complex64 CPU data. The default requires
fixed inputs satisfying the `least_squares` checks. Opt in to derivatives
for [right-hand sides](#converged-right-hand-side-derivatives) and
[trainable gains and mixing](#trainable-gains-and-mixing). Arbitrary
callbacks, preconditioning and external torch.func transforms are unsupported.
Use the ordinary complex Euclidean pairing. The loop starts from zero
and never forms a normal. The caller specifies a total Arnoldi step cap
and restart interval from 1 through 128. Matrix-free products use existing
MRLang operator plans. The CPU loop builds a complex128 Arnoldi basis
by twice-applied classical Gram-Schmidt. LAPACK via
`torch.linalg.lstsq(driver="gelsd")` solves the small Hessenberg
least-squares problem at each cycle end. The implementation follows
[Saad and Schultz, 1986](https://doi.org/10.1137/0907058).
SciPy is an optional test reference.

Re-evaluate the **original equation** on the returned complex64 iterate
at each cycle end, final step or breakdown. Only
`||a(x)-b|| <= tol ||b||` grants success. A zero load returns zero
without products. Otherwise each cycle costs one readback in addition
to one forward product per step. A new basis starts from the fresh
residual. When the remaining direction is at most 32 double epsilons
times its initial norm, the cycle ends with `breakdown=True`. This can
be successful. Inspect `status` for `converged`, `breakdown` or
`iteration_limit`. Nonfinite products or residuals raise. In a singular
system this result makes no promise of minimum norm or gauge.

For n entries and m = min(restart, iters, n), solver state reserves
`16 ((m+12)n + 4(m+1)^2)` bytes for the basis, vector temporaries
and projected arrays. The state cap and enclosing budget are checked
before basis allocation. Operator plans share the enclosing budget.
This model excludes caller inputs, operator arrays and library scratch.
It does not measure total process memory. No automatic shortening or
method fallback. The mixed-precision operator and basis can stagnate at
tight tolerance. See `gmres` for an orthogonality stress, a short final
cycle, successful and unsuccessful breakdown, direct solutions and limits.

### CPU execution

The solver library binds a single forward program to the fixed operator
and a private buffer pool on each call. Every cycle uses that program
for the Arnoldi directions and for the residual on the rounded iterate.
Operator changes between calls are observed when binding the next solve.
The native loop in `runtime/cpu/gmres.h` owns the restart and iteration
counters, complex orthogonalization, updates and convergence tests.
The caller supplies all arrays. One spare basis row doubles as the
residual and product vector. Short projection coefficients also hold the
solution of the small projected system.

Each cycle calls back once to the same PyTorch LAPACK routine used in
the original loop. A bound operator may itself have host steps. Neither
a failed product nor a failed small solve silently retries in Python.
When the CPU library lacks the GMRES entry point, the original PyTorch
loop handles the entire solve. Both paths use the same restart cap,
workspace model and equation test. Reduction order can differ, so a
numerical agreement test allows rounding differences. A zero load uses
no program or basis.

The single-precision CPU `solvers` module includes the header directly.
`tools/build_modules.py` recompiles this translation unit when building
the module, and the wheel packages the existing module. No dedicated
kernel or new library is needed.

### Converged right-hand-side derivatives

Use `implicit=True` to differentiate the solution of `A x = b` in b
with A fixed and nonsingular. The same GMRES settings apply to every
solve. This contract concerns the unique solution. There is no gradient
through the restart count, Arnoldi steps or stopping test.

```python
b = b.detach().requires_grad_()
x = mr.gmres(a, b, restart=2, iters=20, tol=1e-5, implicit=True).x
energy = x.abs().square().sum()
grad = torch.autograd.grad(energy, b, create_graph=True)[0]
direction = torch.ones_like(b)
hvp = torch.autograd.grad(grad, b, direction)[0]
```

With the complex Euclidean pairing, linearization and its transpose give

```text
A dx   = db             forward-mode tangent
A.H db_bar = x_bar      reverse-mode cotangent
H db   = 2 A^-H A^-1 db for energy = ||x||².
```

The backward solve therefore uses the adjoint operator even for
nonsymmetric A. The fixed-data autograd wrapper records weight versions
and identities. It retains neither the Arnoldi basis nor intermediate
iterates. In-place changes and replaced sources fail on backward. A
failed true-residual test raises in this mode for the primal, tangent or
adjoint, including when a zero-load primal has already converged.
A small residual does not bound forward error independently of conditioning.

Only products of individually invertible factors are admitted, including
their adjoints. Unitary FFTs need no numerical check. Diagonal weights
must be finite and nonzero. Each dense k by k Mix matrix must be finite
and its smallest singular value must exceed
`k * eps(float32) * largest singular value`, using a complex128 SVD.
This is a numerical guard. It does not certify the conditioning of a
long product. Zero masks, unmatched rectangular factors and unverified
encodings are rejected, even if a particular load admits a solution.
The masked system below therefore remains outside this derivative
contract. Ordinary PyTorch reverse mode and
`torch.autograd.forward_ad` are covered.

For a Mix weight tensor with rank d, reserve `64 (k²+k+d)` bytes per
site for gathered and widened blocks, short factors and coordinates.
The solver peak is the larger of the Arnoldi estimate and one site of
the largest Mix check. Process up to 1024 sites within that peak and
check broadcast copies once. Validation finishes before basis allocation.
Each derivative replays the original state limit and checks the current
enclosing memory budget. Peak solver state is per solve, excluding
caller inputs, retained outputs, operator storage and library scratch.

#### Calibration cost

`test_gmres_grad.py` constructs a two-receiver Cartesian calibration
`A = F W F.H D`. W varies over the image and couples the two channels
asymmetrically. D is a nonzero complex gain in sample space. On a
4 by 4 grid the test assembles an independent complex128 Fourier matrix
and compares primal, JVP, VJP and a quadratic-loss Hessian product.
It also checks the complex adjoint identity and centered perturbations
of size 0.25, 0.125 and 0.0625. The same test exercises the Python
fallback.

This family has a particularly strong direct baseline. Apply
`D^-1 F W^-1 F.H` using PyTorch FFTs and batched two-channel solves
in complex128. Differentiate that reference directly. The table compares
complete calls, including the primal for each derivative. GMRES uses
restart 5, at most 60 steps and relative tolerance 2e-6. All individual
relative residuals were below 6.45e-7. The relative errors compare the
returned quantity with the direct reference.

| Grid | Request | GMRES products | Relative error | GMRES wall / CPU ms | Direct wall / CPU ms |
|---|---|---:|---:|---:|---:|
| 8² | Primal | 12 | 2.85e-7 | 3.520 / 3.523 | 0.100 / 0.100 |
| 8² | JVP | 24 | 3.04e-7 | 10.628 / 10.631 | 0.316 / 0.318 |
| 8² | VJP | 24 | 3.40e-7 | 7.877 / 7.882 | 0.599 / 0.598 |
| 8² | HVP | 48 | 5.11e-7 | 15.608 / 15.602 | 0.997 / 0.999 |
| 32² | Primal | 12 | 6.76e-7 | 6.195 / 6.196 | 0.250 / 0.251 |
| 32² | JVP | 24 | 6.91e-7 | 11.814 / 11.818 | 0.560 / 0.562 |
| 32² | VJP | 24 | 6.39e-7 | 12.777 / 12.780 | 0.730 / 0.732 |
| 32² | HVP | 48 | 1.07e-6 | 25.891 / 25.895 | 3.604 / 3.607 |

The modeled GMRES state was 37,120 bytes at 8² and 559,360 bytes at
32². Times are medians of seven warmed calls pinned to a single CPU,
including factor checks and operator binding. Concurrent work used
about 2.40 other CPUs and the cgroup experienced 12 throttled periods
during the process. A prior run during heavy compilation saw 339 such
periods and the 32² GMRES HVP took 80.73 ms wall time. The direct
reference used less process CPU time for every request in both runs.
These results support retaining explicit GMRES selection on this
separable family.

### Trainable gains and mixing

The same `implicit=True` contract supports simultaneous changes in b
and full-precision float32 or complex64 CPU weights. For example, take
data of shape `(2, n, n)`, dense receiver matrices of shape `(2, 2, n, n)`
and nonzero gains of shape `(n, n)` shared by both channels.

```python
b, matrix, gain = [v.detach().requires_grad_() for v in (b, matrix, gain)]
f = mr.FFT(b.shape, axes=(1, 2))
a = f @ mr.Mix(matrix, b.shape) @ f.H @ mr.Diagonal(gain, b.shape)
x = mr.gmres(a, b, restart=5, iters=60, tol=2e-6, implicit=True).x
loss = torch.view_as_real(x).square().sum()
grad = torch.autograd.grad(loss, (b, matrix, gain), create_graph=True)
```

With parameter vector w, output cotangent g and the real part of the
complex Euclidean pairing, use

```text
A dx  = db - dA[dw] x
A.H y = g
grad_b = y
Re <grad_w, dw> = -Re <y, dA[dw] x>.
```

Rebuild the numerical operator from current weight sources on each
call. The weight partial holds x fixed while differentiating the
residual. Keep x and y connected for subsequent derivatives, including
the dependence of the adjoint solution on w. Repeated occurrences of a
weight contribute to the same gradient. Ordinary backward saves the
solution and source tensors for each solve. The per-solve state limit
above excludes those retained outputs, operator copies, gradients and
the PyTorch differentiation graph. A source change before backward
invalidates that solve.

Admit square FFT, Diagonal, dense Mix and fixed Sampling factors and
their adjoints subject to the same nonsingularity checks. Use Diagonal
for continuous gains. Trainable sampling masks, packed or rounded
weights and rectangular intermediates are outside this contract.

`test_gmres_parameters.py` compares joint derivatives on the 4 by 4
calibration against a dense complex128 solve. Centered differences of
the reference gradients at offsets ±2e-5 check reverse over reverse,
forward over reverse and reverse over forward Hessian products. The
test covers native and Python GMRES, real and complex gains, shared
weights, rejected factors and convergence failures.

Run `python src/tests/test_gmres_parameters.py` with a native CPU build
to compare a full joint Hessian product with the direct FFT and small
matrix solves above. Each product took four GMRES solves of 12 products
each, excluding residual partials. Each solve reached relative residual
below 6.57e-7. The maximum relative errors over b, matrix and gain stayed
below 7.10e-7 at 8² and 1.38e-6 at 32². Median wall times over seven
warm trials were 81.6 and 127.6 ms for GMRES versus 4.1 and 10.6 ms
for the direct reference. These are development diagnostics with an
unoptimized solver library. The process was pinned to one CPU with
concurrent work using 3.63 other CPUs and 422 throttling periods.

## Nonsymmetric coil consistency

The 16 by 16 two-coil example measures every third Fourier row plus
seven central rows. Fit a complex 3 by 3 convolution G from the central
5 by 5 target region using all eight neighboring offsets in both coils.
Ridge here affects calibration only. For measured data y zero-filled at
missing sites and missing mask U, seek a completion `y + U z` satisfying

```text
U (I - G) U z = -U (I - G) y.
```

This is a fixed point on the missing sites. It does not impose
self-consistency on measured sites. The chosen equation preserves every
measurement. The full-space representation has zero measured rows and
columns, and the zero initial state and products stay on missing sites.
The test independently builds G from physical shifts, compresses to the
160 unknowns and compares a complex128 direct solution with SciPy GMRES
and the MRLang result. The operator implementation uses
`Sampling @ FFT @ Mix @ FFT.H @ Sampling` with the image-space symbol
of the calibrated defect. No Hermitian assumption follows from these
factors.

All rows below passed the common independent relative equation residual
target of 1e-5. Native LSQR/LSMR check their relative **normal**
residual at 2e-6 every step. GMRES checks its equation at 1e-5 every
eight steps. The cap is 300. Products include readbacks and both
directions. The independent solution error is relative to the direct
solution. Each timing is the median of three process medians, in
milliseconds. Each process took five warm calls after one excluded call,
including solver setup and excluding common calibration, operator
construction and dense references. The CPU solver library used GCC 14.2
with -O3 and x86-64-v4. The Python GMRES row forces the older loop with
the same operator libraries.

| Ridge | Method | Products | Modeled state bytes | Equation residual | Solution error | ms |
|---|---|---:|---:|---:|---:|---:|
| 0.01 | LSQR | 573 | 24,576 | 7.01e-6 | 4.45e-5 | 15.62 |
| 0.01 | LSMR | 565 | 28,672 | 9.67e-6 | 5.96e-5 | 16.75 |
| 0.01 | Python GMRES(8) | 45 | 169,024 | 7.84e-6 | 3.86e-5 | 11.09 |
| 0.01 | Native GMRES(8) | 45 | 169,024 | 7.84e-6 | 3.86e-5 | 2.57 |
| 1 | LSQR | 105 | 24,576 | 2.50e-6 | 3.62e-6 | 3.57 |
| 1 | LSMR | 105 | 28,672 | 2.71e-6 | 4.40e-6 | 2.57 |
| 1 | Python GMRES(8) | 18 | 169,024 | 1.24e-6 | 1.25e-6 | 3.33 |
| 1 | Native GMRES(8) | 18 | 169,024 | 1.24e-6 | 1.25e-6 | 1.46 |

In the [earlier comparison with the Python loop](https://github.com/mcencini/mrlang/blob/cb67d976/docs/design/square-mri-solvers.md#nonsymmetric-coil-consistency),
least squares won the best elapsed comparison on each example.
Native GMRES was faster on both examples in this run and used more workspace than
LSQR or LSMR. At ridge 0.01 the native and Python GMRES process medians
ranged from 2.19 to 3.76 ms and from 10.14 to 12.02 ms respectively.
The host was shared. Other cgroup work averaged 0.06 to 0.67 CPUs
per process run with 0, 4 and 2 throttled periods. One ridge 1 LSMR
median reached 35.22 ms. These measurements do not establish a general
speedup or justify an automatic policy change.

## Indefinite hard constraints

Take one coil and minimize `x.H W x / 2` subject to `M F x = y`,
where M extracts acquired coefficients of the unitary Fourier transform
and W is a positive spatial diagonal penalizing peripheral signal.
The independent check builds the Hermitian matrix

```text
[ W      F.H M.H ] [ x ]   [ 0 ]
[ M F        0   ] [ p ] = [ y ].
```

Its Schur complement in p is negative definite because M F has
independent rows. Test both eigenvalue signs. With U the complementary
mask, write `x = F.H (M.H y + U z)`. The reduced operator
`U F W F.H U` is positive definite on the missing subspace. Apply
zero-start CG there and recover `p = -M F W x`. Check the full residual
including feasibility and compare both fields to the dense solution.
This reduction requires the given hard Fourier constraint and positive W.

The projected MRLang CG solve including recovery took 0.79 ms with
relative KKT residual 9.00e-8. SciPy MINRES applied to the real and
imaginary parts of the full complex Hermitian problem took 50 products,
11.79 ms and reached 1.08e-7. The respective internal tolerances were
1e-6 and 1e-8 with a 300-step cap. Both met the same 1e-5 independent
target. Precision and implementation differ. This example supports
retaining explicit reduction and CG. Defer a new MINRES implementation
until a non-eliminable problem justifies it. Never send the full KKT
matrix to CG.

A changing inner inverse would need a flexible method with columns
`z_j = B_j v_j` and a correction `sum_j y_j z_j`. Applying the latest
inverse to the basis combination can give a wrong answer even when
each inverse is positive diagonal. Neither measured problem requires
that extra basis. Defer FGMRES pending a measured use case.
The projected solver still calls PyTorch.
GPU execution, standalone AOT and finite-step derivatives remain outside
this scope.

### Reproduce

With native CPU libraries available, run from the repository root with
SciPy 1.17 or a compatible version.

```bash
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MRLANG_WISDOM=0
python -m pytest -q src/tests/test_{gmres,gmres_grad,square_mri}.py
# Choose an available core. The reported timings used core 4.
taskset -c 4 python src/tests/test_gmres_grad.py
for run in 1 2 3; do taskset -c 4 python src/tests/test_square_mri.py; done
```
