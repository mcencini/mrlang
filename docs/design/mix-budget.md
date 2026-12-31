# Budgeted dense Mix in mr.solve

For a fixed dense CPU Mix, solve a positively damped least-squares
problem in independent blocks. One unitary FFT on either or both sides
is allowed. Both the encoding and its adjoint are eligible.

```python
import mrlang as mr
import torch

weights = torch.randn(5, 2, 6, dtype=torch.complex64)
data = torch.randn(5, 6, dtype=torch.complex64, requires_grad=True)
a = mr.Mix(weights, (2, 6))
fit = mr.solve(mr.LeastSquares(a, data, damp=2), memory="5KiB", implicit=True)
print(fit.result.method, fit.precision, fit.tile, fit.adjoint_tile)
print(fit.peak_planned_bytes, fit.peak_gram_bytes, fit.refusals)
grad = torch.autograd.grad(fit.x.abs().square().sum(), data)[0]
```

For A = U M V, transform the data by Uᴴ and the answer by Vᴴ.
Each local matrix W uses the smaller of the two equivalent solves

```text
(Wᴴ W + d² I)⁻¹ Wᴴ y = Wᴴ (W Wᴴ + d² I)⁻¹ y.
```

Here d is the requested positive damping. A tall block projects the
right side, a wide block projects the solution. The two orientations
use the same [local solver](../../src/mrlang/_mix_solve.py). Complex128
projections and local residual checks surround the factorization.
Double precision can switch to thin SVD for weak shifts. A single
factor attempt must also pass the shift and local image error tests.
Finally, the original operator verifies the normal residual relative
to the norm of Aᴴ data, including any surrounding FFTs.

## Selection and derivatives

- With automatic latency selection, skip blocks whose smaller dimension
  exceeds `iters`. Try single then double on tall or square blocks.
  Wide and implicit solves use double. If no direct attempt fits or
  passes its numerical checks, retain the refusal reasons and use the
  existing CG, LSQR or LSMR selection. The final accuracy remains binding.
- A factor precision pin requires direct. A direct pin allows precision
  retries only with automatic precision. A single pin is invalid for wide
  or implicit solves. Iterative pins skip block selection. Automatic
  memory optimization uses CG unless direct or precision is pinned,
  in which case the direct tile is one.
- Fixed weights support implicit data derivatives. The adjoint solves
  the same problem with Aᴴ and reversed shapes. Forward AD and nested
  derivatives reuse the same budget and method. The paired plan covers
  both directions even at zero data, where the primal skips factorization.
  A tighter surrounding budget can still reject the replay. Trainable
  Mix weights keep the CG sensitivity path.
- Packed, mirrored and compressed matrices are excluded. This path
  adds no preconditioner, tuning or global encoding matrix.

## What counts against the target

Let I and D be the complex64 image and data bytes. Reserve 4I + 2D
for solver vectors and the original residual. With `implicit=True`
take the maximum of that and 4D + 2I. The vectors in the two directions
are used at different times. With m ≥ n the sorted local dimensions,
r the image rank and f the factor element size (8 or 16 bytes), the
additional modeled bytes for a tile of T vectors using P matrices are

```text
P × ((16 + f) mn + 2 f n² + 64 n) + T × (16 (2n + 6m) + 64 (r + 2)).
```

The first term includes the matrix panels, two square panels and
rank-test scales. The second covers projection and residual vectors
and gather coordinates. This is a bound: the code in C++ (`runtime/small.h`)
holds matrices only for the threads at work and for shared factors.

A zero stride on a trailing weight axis proves that every index along
it uses the same matrix. Treat those coordinates as additional right
sides, moving axes by views for the gather and scatter. The solver
does no value comparisons. A contiguous copy with identical values
has separate matrices. This rule also applies to the data derivatives.
The original native operator may still expand weights for its own use.

Cap T at 1024 and the number of independent right sides. Fit as many
matrices as possible at one vector each. When all fit, spend remaining
space on additional groups of P vectors. Each factor is reused until
all its right sides have been processed. The reservation reduces the remaining
operator budget. The Gram field counts one matrix panel across the
simultaneously factored blocks. The planned peak includes the largest
modeled attempt, including refused numerical attempts. It excludes
caller-owned storage, autograd history and library scratch and cannot
bound process RSS.

[CPU tests](../../src/tests/test_problem_mix.py) check both FFT-wrapped
orientations against independent complex128 matrices, including JVP,
VJP and mixed second derivatives. They also exercise expanded weights,
interleaved SVD and Cholesky tiles, mutation guards, one-byte budget
boundaries and an injected bad local answer. These tests establish
correctness on the stated cases. They do not measure a speed crossover.

## Broadcast example

A complex64 10×6 Mix on 32×32 at damping 3 and a 1 MiB target.
The first two columns identify which spatial axes were broadcast.
The times compare complete solves with the expanded view and its
contiguous copy using identical values. Both used single factors.

| Stored spatial shape | Shared axes | Tile T | Gram bytes | View ms | Copy ms | Faster pairs for view |
|---|---|---:|---:|---:|---:|---:|
| 1×1 | Both | 465 | 288 | 5.37 | 11.18 | 8/8 |
| 1×32 | First | 384 | 9,216 | 6.12 | 12.73 | 8/8 |
| 32×1 | Last | 384 | 9,216 | 6.61 | 13.86 | 8/8 |
| 32×32 | Neither | 177 | 50,976 | 11.38 | 12.52 | 5/8 |

The contiguous cases all used T = 177 and 50,976 Gram bytes, as
did the expanded views before this change on e8596b5b. Total modeled
solver space stays near the cap since more vectors now fit. The largest
relative normal residual across layouts was below 1.2e-7 using separate
complex128 products. The final row runs the same layout twice and
illustrates timing variability. These are medians after two warmup pairs
on a shared Xeon Platinum 8573C, torch 2.16.0+cpu. The cost of making
the contiguous copy is outside the timing.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MRLANG_JIT=0 \
MRLANG_WISDOM=0 taskset -c 0 python - <<'PY'
import statistics
import time
import mrlang as mr
import torch

torch.set_num_threads(1)
rng = torch.Generator().manual_seed(808)
for extent in ((1, 1), (1, 32), (32, 1), (32, 32)):
    w = torch.randn(10, 6, *extent, dtype=torch.complex64, generator=rng)
    w = w.expand(10, 6, 32, 32)
    b = torch.randn(10, 32, 32, dtype=w.dtype, generator=rng)
    tasks = [mr.LeastSquares(mr.Mix(v, (6, 32, 32)), b, 3)
             for v in (w, w.contiguous())]
    times = [[], []]
    for i in range(10):
        for k in (i % 2, 1 - i % 2):
            start = time.perf_counter()
            fit = mr.solve(tasks[k], memory="1MiB")
            elapsed = time.perf_counter() - start
            if i >= 2:
                times[k].append(1000 * elapsed)
            if i == 9:
                x, a = fit.x.cdouble(), w.cdouble()
                r = torch.einsum("mnij,nij->mij", a, x) - b

                def adjoint(y):
                    return torch.einsum("mnij,mij->nij", a.conj(), y)

                error = (adjoint(r) + 9 * x).norm() / adjoint(b.cdouble()).norm()
                print(extent, k, statistics.median(times[k]), fit.tile,
                      fit.peak_gram_bytes, float(error))
    print(sum(x < y for x, y in zip(*times)))
PY
```
