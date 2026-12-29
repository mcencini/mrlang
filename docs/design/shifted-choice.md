# Choosing a shifted CPU solve (#259)

[`_shifted.solve`](../../src/mrlang/_shifted.py) is a private opt-in
entry point for the solution of (AᴴA + λI)x = b. Give it the encoding A
and the right side b of that equation. Every call specifies a method.
Existing calls to CG and other solvers are unchanged.

```python
import torch
import mrlang as mr
from mrlang import _shifted

a = mr.Diagonal(torch.tensor([1., 2., 0., -0.5]))
b = torch.tensor([1 + 2j, 2, -3, 0.25], dtype=torch.complex64)
result = _shifted.solve(a, b, lam=0.5, method="auto")
print(result.method, result.preconditioner, result.reason, result.residual)
cg = _shifted.solve(a, b, lam=0.5, method="cg", precond=None, iters=30)
```

## Locks

| Request | Consequence |
| --- | --- |
| `method="direct"` | Require an applicable reduction. A CG-only setting conflicts and raises. |
| `method="cg"` | Run CG even when a direct reduction exists. |
| `method="auto"` | Prefer an available direct reduction. A CG-only setting requires CG. |
| `precond=None` (default) | No preconditioner. |
| `precond="auto"` | Only if CG runs, consult the guarded circulant plan. |
| Supplied preconditioner | Use that exact object with CG. Never replace a failed explicit choice. |

A non-None `iters`, `check`, `x0` or supplied preconditioner is a CG-only
setting. CG otherwise starts from zero with a cap of 30 and checks every
five iterations. Its usual internal rounding guard applies. Explicit
preconditioners here are Identity, a positive real fixed float32 CPU
Diagonal or a caller-provided CPU Circulant. The caller remains responsible
for the suitability of a supplied inverse. Unknown requests raise.

## Structure, accuracy and refusal

- [Pointwise](diagonal-shift.md) encodings give a diagonal normal,
  including a stack of coils. The direct calculation uses FP32.
- [Dense Mix](mix-shift.md) gives independent shifted blocks. The
  direct calculation uses local complex128 Cholesky solves with a
  complex64 result and per-vector accuracy checks.
- For A = B F, where B is one of those local encodings and F is a
  two-sided unitary FFT or its adjoint, solve (BᴴB + λI)y = F b and
  return x = Fᴴy. This includes weighted Cartesian sampling with zeros.
  The reported method is `fft_diagonal` or `fft_mix`. B need not
  commute with F.
- For A = F B, the unitary output transform cancels in AᴴA = BᴴB.
  Use the original right side and report `diagonal` or `mix` with
  the cancellation in the reason. For example, fully sampled coil
  imaging gives x = b / (Σᵢ |cᵢ|² + λ) pointwise, including at a
  zero of every sensitivity map.
- For A = D F C with coil maps C and a float32 or complex64 `Diagonal`
  or a float32 `Sampling` D, check each FFT axis separately. Where |D| is constant,
  DᴴD commutes with that transform and it cancels. Where |D| varies,
  require C to be constant along that axis, including its phase. Move
  those remaining transforms through C onto the input image, calling
  their product T. The normal is Tᴴ diag(Σᵢ |dᵢ cᵢ|²) T. Apply T to
  the right side, solve the shifted diagonal system and apply Tᴴ.
  Report `diagonal` if every axis cancels and `fft_diagonal` otherwise.

  For example, a partial Cartesian mask varying only along the phase
  direction allows maps varying only along readout. A masked FFT along
  the coil axis cannot move onto the input, which has no coil axis.
  All constancy checks use exact equality and skip broadcast copies.
  For complex64 weights each component square is exact in float64.
  Compare both their sum and its rounding error (FastTwoSum) in blocks
  of up to 65,536 entries. This accepts phase changes such as 3+4i to
  5i and detects a change from 1 to 1+2⁻⁴⁰i even though both magnitudes
  round to one. The solve then uses finite float32 magnitudes and scales
  one coil at a time. Simultaneous variation of |D| and C on any FFT
  axis is outside this rule. All Fourier rules preserve CG settings and
  check the full original equation.
- A [verified direct NUFFT pair](auto-cg-probe.md), optionally with
  coil maps, uses CG. Its automatic preconditioner needs a scale
  `top` already available for this same normal. Without the estimate
  or if setup is declined, CG uses no preconditioner and the result
  explains why. A stored Toeplitz approximation is outside the check.

The method rule is structural. It gives no timing guarantee. This
interface requires a positive normal-range FP32 shift, fixed CPU
inputs, a finite nonzero complex64 right side matching the input shape,
and a relative tolerance strictly between zero and one. It covers
neither derivatives nor finite-step algorithm equivalence.

Every returned solution passes the same original-system check, even
if the solver stopped earlier. Apply A and Aᴴ separately, form the
residual in image precision and accumulate both Euclidean norms in
double precision. Require ‖Aᴴ(Ax) + λx − b‖ / ‖b‖ ≤ tol. This adds
a forward and adjoint application and can hold a full encoded image.
A failed check raises with the chosen route and error. The caller
gets no silently relaxed tolerance, different shift or second attempt.
A small residual alone does not bound solution error without a
conditioning estimate.

```sh
python -m pytest -q src/tests/test_shifted.py src/tests/test_shifted_fft.py src/tests/test_cg_plan.py \
    src/tests/test_diagonal_shift.py src/tests/test_mix_solve.py src/tests/test_auto_cg_probe.py
```

For rectangular MRI data see [matrix-free LSQR and LSMR](least-squares.md).
