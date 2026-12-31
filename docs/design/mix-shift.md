# Direct shifted block solves for dense Mix (#259, #289)

[`_mix_solve.shifted`](../../src/mrlang/_mix_solve.py) is a private
CPU reduction. The caller explicitly requests a solution of a shifted
normal equation, with A the **encoding** and b the right side of that
equation. No public solver dispatches here.

```python
from mrlang import _mix_solve

# W has shape (6, 3, 32, 32), b has shape (4, 3, 32, 32).
A = mr.Mix(W, b.shape, axis=1)
x = _mix_solve.shifted(A, b, lam=0.25, tol=1e-5, tile=256)
```

## Which coordinates separate?

Mix contracts one input axis of length n to m outputs. Its trailing
weight axes select the matrix Wₚ at position p. All other coordinates
index independent vectors sharing Wₚ, including axes before the
contraction and any intervening axes after it. Permuting these axes
gives independent systems

```text
(Wₚᴴ Wₚ + λ I) Xₚ = Bₚ
```

where each column of Bₚ is a right side. The quadratic form on a
nonzero vector v is ‖Wₚv‖² + λ‖v‖² > 0 for λ > 0, including when
the unshifted matrix is rectangular or rank deficient. This proves
uniqueness in exact arithmetic. The reduction generalizes the
[pointwise solve](diagonal-shift.md) to coupled coefficients within
each position. It does not separate variables across an FFT, gradient
penalty or any other surrounding composition.

## Numerical and memory contract

Only a fixed dense Mix with float32 or complex64 weights and one
complex64 right side matching its input shape is accepted. Packed,
compressed, mirrored, rewritten and trainable inputs are excluded.
The shift must be a positive Python number in the FP32 normal range.
For each position, construct the Gram matrix and factor the shifted
system by Cholesky in complex128. Return complex64. Forming a Gram can
lose precision for ill-conditioned blocks, including the loss of a
small shift. Failure raises without extra damping or switching methods.

After rounding each vector x, recompute Wₚᴴ(Wₚx) + λx − b in
complex128 using the original weights. Require its norm to be at most
`tol * ‖b‖` for **each** vector, including a zero residual requirement
for zero b. Nonfinite inputs, a failed factor or a missed tolerance
reject the entire call. This checks residual accuracy in the stated
arithmetic. It cannot certify solution error or bitwise agreement
with native single-precision products.

Each vector is one item of a loop in C++ (`runtime/small.h`), done from the
Gram matrix to the check by one thread, on a processor or a card. It finds
its entries by their addresses, including those of expanded weights. Where
several vectors share a matrix, factor at most T positions together, for
the tile limit T, and reuse their factors for all vectors. Excluding the
inputs and the result, the storage is n(n + 3)/2 numbers for each of these
factors. Vectors with more than eight unknowns also need n(n + 9)/2 numbers,
for each thread of a processor or for T of them on a card. Those with a weak
shift, solved from singular values, need n(m + n + 5). No full spatial matrix or batch
of all position-wise factors is required. Coincident values at distinct
trailing positions can still be factored separately.

The [tests](../../src/tests/test_mix_solve.py) compare with an explicit
tiny complex128 encoding matrix assembled from unit images, and check
the original residual with both A.H(A(x)) and A.N(x). They exercise
real and complex weights, shared and varying coefficients, a conjugate
strided right side, and refusal when a shift is lost or the requested
accuracy cannot survive output rounding. No timing or peak-memory
claim follows from this bound.

```sh
python -m pytest -q src/tests/test_mix_solve.py src/tests/test_diagonal_shift.py
```

## Two small CPU comparisons

The [probe](../../src/tests/bench_mix_shift.py) uses seeded complex64
weights and right sides. One 8 × 4 matrix serves 48 × 48 positions in
the first case. In the second, each of 32 × 32 positions has its own
6 × 3 matrix shared by four images. The shift is one. Compute the
condition number of the full shifted normal outside the timer using
the largest and smallest singular values across all blocks.

Warm each method once. Alternate order for six measured pairs.
Include fresh Mix construction and all normal construction or local
factorization in each call. Direct includes its complex128 per-vector
check, with T = 1024. CG uses its regular precision, no preconditioner,
up to 100 iterations and tolerance 1e-5. After every call, check the
same global relative residual ‖Aᴴ(Ax) + x − b‖ / ‖b‖ with the original
native encoding, outside the timer. Fail the comparison above 1e-5.

| Case | Condition | CG median ms | Direct median ms | Worst CG residual | Worst direct residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared | 2.23 | 7.54 | 4.42 | 9.25e-8 | 5.73e-8 |
| Spatial | 4.67 | 21.74 | 10.42 | 2.62e-7 | 5.26e-8 |

[Raw samples](data/mix-shift.jsonl) used 73530d7f plus this probe and
the Cloud CPU modules, one worker pinned to CPU 3. The last spatial
pair took 199 and 125 ms and is retained. These short timings on a
shared host cover two well-conditioned examples. They establish no
general crossover rule or peak-memory result.

A separate test expands a 6 × 3 × 1 × 7 weight tensor across five
rows with a zero stride. It checks that the direct call keeps the
operator's expanded array unmaterialized, agrees with a contiguous
copy at a different tile size, and satisfies both native residuals.

```sh
MRLANG_WISDOM=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 3 python src/tests/bench_mix_shift.py
python -m pytest -q src/tests/test_mix_solve.py
```
