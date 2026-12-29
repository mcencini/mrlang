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

For tile limit T, factor at most T positions together. For a group of
P positions, process at most floor(T/P) right sides per position at
once, reusing those factors. Index views directly, including expanded
weights. Excluding the inputs, result and library-internal workspace,
the local matrix and vector storage is O(T(mn + n² + m + n)) numbers,
plus O(T × rank) coordinate entries. No full spatial matrix or batch
of all position-wise factors is required. Coincident values at distinct
trailing positions can still be factored separately.

The [tests](../../src/tests/test_mix_solve.py) compare with an explicit
tiny complex128 encoding matrix assembled from unit images, and check
the original residual with both A.H(A(x)) and A.N(x). They exercise
real and complex weights, shared and varying coefficients, a conjugate
strided right side, and refusal when a shift is lost or the requested
accuracy cannot survive output rounding. With 10 trailing positions,
12 shared vectors each and T = 4, they observe factor batches of 4,
4 and 2, and at most four vectors per solve. No timing or peak-memory
claim follows from this bound.

```sh
python -m pytest -q src/tests/test_mix_solve.py src/tests/test_diagonal_shift.py
```
