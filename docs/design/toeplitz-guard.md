# A conditional accuracy check for shifted Toeplitz solves (#254)

At shift 0.1 all 18 block-scaled INT8 trials reached a relative image
error bound of 0.001 after one or two corrections. At shift 0.01 the
precheck rejected all 18 before the first INT8 solve. They restarted
with FP32 storage and met the same bound. The shift belongs to the
problem and stays fixed throughout each run.

**This experiment gives no reason to switch storage automatically.**
At 0.1 the FP32 control took 40 CG steps and one residual check. INT8
took 80 or 120 steps and two or three checks, and each check needed the
original coefficients. The [unshifted study](toeplitz-int8.md) also
found negative curvature. Nothing here changes a solver or its defaults.

## Which solution the check targets

Use the [same six CPU fixtures](toeplitz-int8.md) with the same stored
FP32 coefficients. Write H for the cropped normal defined by those
coefficients in exact arithmetic, Q for the normal after narrowing and
decoding, and A for the independent direct NUDFT with the temporal basis.
The target is x* solving (H + λI)x* = b with b = Aᴴy. Only inner solves
use Q. This experiment builds b in complex128 and uses a dense complex128
solution of the target as an independent diagnostic. The oracle's image
error never enters the decision.

### Before a narrow solve

1. AᴴA is positive semidefinite. Therefore α = λ − ‖H − AᴴA‖F is a
   lower bound on the smallest eigenvalue of H + λI. This particular
   check needs tiny dense matrices. A larger problem would need an
   independently justified lower bound. Using λ alone would ignore
   error already present in the stored FP32 normal.
2. At every doubled-grid frequency, subtract the two decoded symmetric
   coefficient blocks. Let δ be the largest absolute row sum over all
   those differences. On each symmetric block the spectral norm is at
   most that row sum maximum. The padded FFT can be written as an
   isometry with the inverse scaling canceled on return. Cropping is
   the adjoint of padding, so ‖Q − H‖₂ ≤ δ. Individual frequency blocks
   need not be positive. The bound can be accumulated one frequency
   at a time.
3. Require finite values and 0 ≤ δ < α/2. Then Q + λI has eigenvalue
   floor α − δ > 0. An exact correction obtained by solving against
   Q + λI with the original residual contracts the error by at most
   δ/(α − δ) < 1. This sufficient condition can reject a useful
   approximation. It does not imply contraction for finite CG steps.

### After each solve

Start at zero. Solve for a correction using 40 unpreconditioned
complex64 CG steps with a unit-norm right-hand side. Restore its
magnitude and update the iterate in complex128. Recompute
r = b − (H + λI)x in complex128 using the FP32 stored coefficients.
In exact arithmetic ‖x − x*‖ ≤ ‖r‖/α. By the reverse triangle
inequality the following is an upper bound on relative solution error
when the denominator is positive and α > 0.

    ‖r‖ / (α ‖x‖ − ‖r‖)

Accept only if that bound is finite and at most 0.001. The tolerance
is illustrative. Permit at most two further corrections. A failed
precheck, numerical breakdown or exhausted correction budget triggers
a restart from zero with the FP32 coefficients. The restart has the
same limit and stopping test. Report an unverified outcome if it too
fails. For a nonpositive reference floor this bound cannot authorize
any result.

## Measurements

[Raw histories](data/toeplitz-guard.jsonl) cover seeds 254–256 at 80
and 20 samples per frame, six storage formats and two fixed shifts.
Each table entry covers all six fixtures. Counts are total 40-step
inner solves, each followed by one check. The last two columns give
the worst final relative error against the dense oracle. A fallback
cell reports the error of the FP32 restart.

| Storage | δ range | Solves at 0.01 | Solves at 0.1 | Error at 0.01 | Error at 0.1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 0 | 10 | 6 | 5.51e-6 | 6.35e-7 |
| BF16 | 0.0123–0.0240 | 10 fallback | 12 | 5.51e-6 | 3.30e-5 |
| FP16 | 0.00174–0.00246 | 12 | 12 | 3.25e-5 | 5.43e-7 |
| INT8 256 | 0.0259–0.0448 | 10 fallback | 17 | 5.51e-6 | 1.45e-4 |
| INT8 64 | 0.0224–0.0448 | 10 fallback | 15 | 5.51e-6 | 5.17e-4 |
| INT8 16 | 0.0200–0.0398 | 10 fallback | 12 | 5.51e-6 | 4.44e-4 |

The observed spectral error of each cropped matrix stayed within δ.
All 136 residual checks bounded the observed image errors. Four of
six FP32 controls at 0.01 needed a correction. Unconditionally
accepting the first FP32 restart would have bypassed that check.

These are floating-point observations of exact-arithmetic inequalities.
The norms, Fourier transforms and residuals do not use outward rounding.
There is no machine certificate, guarantee on gradients or performance
measurement. For example, an INT8 16 candidate needs 3,200 packed bytes
including scales alongside the original 10,240 bytes if both are kept.
The benchmark also holds expanded grids, dense matrices and solver
state. No peak-memory reduction follows from the narrower array.

## Reproduction

Use the CPU setup from the [storage experiment](toeplitz-int8.md).
The measurements used main dc9b70d5, torch 2.16.0+cpu and one worker.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m bench.toeplitz_guard
python -m unittest bench.test_toeplitz_guard bench.test_toeplitz_int8
```
