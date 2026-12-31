# Two-level correction for masked face diffusion

Use `mr.ScreenedPoisson` for a fixed 2D real or complex CPU image on
a rectangular grid. For example, denoising with fidelity weight
`shift > 0` and unit face weights solves
`(shift I + D.H W D) x = shift M y` on a Boolean mask `M`.

```python
import mrlang as mr
import torch

y = torch.randn(64, 64, dtype=torch.complex128)
mask = torch.ones_like(y, dtype=torch.bool)
mask[21:32, 29:35] = False
shift = 0.001
p = mr.ScreenedPoisson(
    shift * y, torch.ones(2, dtype=y.real.dtype),
    shift=shift, boundary=("closed", "periodic"), active=mask,
)
choice = mr.solve(p, precond="auto", accuracy=1e-8, check=1, iters=500)
print(choice.result.preconditioner, choice.result.residual, choice.refusals)
```

The general input is a load, without automatic shift scaling. Each face
starts at the indexed pixel and points forward along its axis. As in
`face_diffusion`, closed axes omit the outgoing face at the last pixel,
periodic axes wrap, and a missing endpoint closes a face. Supply two
finite nonnegative conductivities or one per face, including any inverse
squared spacing. Data on inactive pixels and weights on closed faces
are ignored. The solution is zero outside the mask. A positive shift
fixes even isolated components. For singular periodic systems see
[PeriodicPoisson](periodic-poisson.md).

## Control and numerical checks

Default `precond=None` runs plain CG. With `method="cg"`, pin
`precond="jacobi"` for diagonal scaling or `"two_level"` for symmetric
pre- and post-smoothing around a coarse correction. All three use the
same CPU PyTorch CG loop and matrix-free fine products. Each solve
widening single precision to double checks the fine residual **after**
rounding back to the input dtype. Success requires
`||K x - M load|| <= accuracy ||M load||` where `K = shift I + D.H W D`.
A very weak shift and single precision can make this impossible. The
solve then raises. Use double inputs to retain a double result. The
solve rejects trainable inputs, implicit differentiation, other methods
and single precision factor pins.

The coarse basis has one indicator per connected component inside each
geometric 4 by 4 tile, including partial tiles. Positive open faces define
connectivity. Zero conductivities, holes and closed boundaries cannot
join disconnected fragments. Prolongation `P` copies a value to each
member and inserts zero outside. Restriction `P.H` sums members. For
`C = P.H K P` each crossing face contributes a two-node Laplacian and
each diagonal gains the shift times the member count. Internal
differences vanish. Only C is dense. Double precision Cholesky solves
the real and imaginary columns. A guard rejects a weak lower bound
`shift <= 32 size(C) eps max(diag(C))`, failed factorization or
nonfinite factors. Here size denotes row count.

The cycle uses `S = (2/3) diag(K)^-1` and applies

```text
2 S - S K S + (I - S K) P C^-1 P.H (I - K S).
```

Each face satisfies `|x_i - x_j|² <= 2 (|x_i|² + |x_j|²)`, so
`0 < K <= 2 diag(K)` in quadratic forms. This makes the smoothing
part positive definite. The correction adds a positive semidefinite
term. The fixed symmetric cycle is therefore eligible for PCG. Only
the full-resolution CG iterate can be returned. This construction
assumes a local positive graph energy and does not apply to a general
Fourier or nonlocal MRI normal.

## Selection and cost

`precond="auto"` considers the cycle under latency priority with at
least 64 active pixels and `max(diag(K)) > 64 shift`. This heuristic
screens out many small or strongly shifted problems. It cannot predict
the iteration count or guarantee speedup. The coarse size must be
smaller than the active count and at most 512. Excessive size, a failed
factor check or insufficient workspace produces a recorded refusal
and plain CG in automatic mode. A required cycle raises instead.
Every solve needs enough memory for its fine vectors.

The conservative modeled peak uses 320 bytes per pixel for the wide
fine solve and 32 more for diagonal setup. Transfers and setup reserve
another 192 per pixel plus 32 bytes per entry of the coarse square with
one extra row and column for the inactive label. These bounds cover
solver tensor storage and exclude caller inputs, allocator overhead and
library scratch. They do not measure process memory. `peak_planned_bytes`
includes any attempted setup. `fine_products` includes the two products
per cycle and the final readback.

### CPU development comparison

A synthetic 64 by 64 complex128 noisy image with an elliptical mask,
a hole, unit weights and closed edges gives 187 coarse unknowns.
The table reports median elapsed milliseconds on one shared CPU thread,
including setup and readback. The four choices were interleaved for
eight passes with the first excluded. Timing varies with machine load.

| Shift | Requested → used | Iterations | Fine products | Planned bytes | Relative residual | ms |
|---|---|---:|---:|---:|---:|---:|
| 0.001 | Plain | 290 | 291 | 1,310,720 | 9.83e-9 | 82.24 |
| 0.001 | Jacobi | 286 | 287 | 1,441,792 | 9.56e-9 | 89.38 |
| 0.001 | Two-level | 24 | 73 | 3,359,232 | 8.61e-9 | 27.99 |
| 0.001 | Auto → two-level | 24 | 73 | 3,359,232 | 8.61e-9 | 27.77 |
| 1 | Plain | 26 | 27 | 1,310,720 | 7.68e-9 | 8.83 |
| 1 | Jacobi | 26 | 27 | 1,441,792 | 8.39e-9 | 9.56 |
| 1 | Two-level | 13 | 40 | 3,359,232 | 3.37e-9 | 18.95 |
| 1 | Auto → plain | 26 | 27 | 1,441,792 | 7.68e-9 | 8.53 |

At shift 1 the cycle halves iterations but increases work and elapsed
time. Automatic selection keeps plain CG in that case.

Reproduce with `src` and `src/tests` on `PYTHONPATH`, setting
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` before starting Python.

```python
from statistics import median
from time import perf_counter

import mrlang as mr
from test_screened_poisson import _image

for shift in (0.001, 1.0):
    p = _image(64, shift)
    elapsed = {key: [] for key in (None, "jacobi", "two_level", "auto")}
    for trial in range(8):
        for key in elapsed:
            start = perf_counter()
            r = mr.solve(
                p, method="cg", precond=key, accuracy=1e-8, check=1, iters=500
            ).result
            elapsed[key].append((perf_counter() - start) * 1000)
            if trial == 7:
                print(shift, key, r.preconditioner, r.iterations, r.fine_products,
                      r.coarse_size, r.state_bytes, r.residual / r.initial_residual,
                      median(elapsed[key][1:]))
```
