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
additional modeled bytes per tile entry are

```text
(16 + f) mn + 2 f n² + 16 (2n + 6m) + 64 (r + 2) + 64 n.
```

This includes the matrix panels, two square panels, projection and
residual vectors, gather coordinates and rank-test scales. Release the
Gram before the thin SVD. Cap the tile at 1024, the number of independent
right sides and the number of entries that fit. Shared right sides reuse
each factorization within the tile. The reservation reduces the remaining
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
