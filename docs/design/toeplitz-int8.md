# Block-scaled INT8 Toeplitz storage on CPU (#254 M2)

**The rounded normal lost positive semidefiniteness in the undersampled
case.** All nine INT8 runs encountered nonpositive curvature after
24–33 CG steps. The FP32 controls completed 40 steps. Adding 0.1 times
the identity allowed all runs to finish, but changes the problem. Keep
that choice with the caller. These results rule out unconditional use
of this storage scheme for unregularized CG.

This is a numerical feasibility experiment using the actual FP32
Toeplitz coefficients from main 262cde15. It changes no kernels,
precision policy or solver. The [six fixtures](data/toeplitz-int8.jsonl)
are deliberately small enough for a direct Fourier reference and the
full eigenspectrum. They do not measure clinical accuracy, deployment
memory or speed.

## What was rounded

Each fixture has eight frames, an orthonormal real rank-four basis
drawn by QR, uniform random non-Cartesian points in [−4,4)², and an
8×8 image per coefficient. The operator has 256 complex unknowns.
Use seeds 254, 255 and 256 at each of 80 and 20 samples per frame.
The independent complex128 matrix A evaluates centered Fourier waves
at those points with normalization 1/8, then mixes the coefficients
by the basis. Data are the transform of a random complex image plus
complex Gaussian noise scaled by 0.01.

Build `mr.NUFFT` with `toeplitz="grid"`, FP32 storage, PSF tolerance
1e-6 and PSF upsampling 2. Extract its normal's packed `Mix` tensor,
ten triangular entries on a doubled 16×16 grid. Round once and widen
to FP32. For INT8 split each entry in contiguous spatial order into
blocks of 256, 64 or 16 values. Divide by the block's FP32 absolute
maximum over 127, round to nearest with ties to even, clamp to
[−127,127] and store signed bytes. Use unit scale on all-zero blocks.

For every format mirror the same ten entries into both triangles.
The benchmark applies the decoded normal as a complex64 padded FFT,
pointwise 4×4 mix, inverse FFT and crop in PyTorch. It also applies
the same construction to every coordinate vector in complex128 to
measure the stored operator independently of FP32 solver arithmetic.
The FP32 normal agreed with AᴴA within 4.9e-7 relative Frobenius
error across all fixtures.

## Solver and gradient results

Use zero-start unpreconditioned CG for 40 steps on Hx = Aᴴy and again
on (H + 0.1 I)x = Aᴴy. Only H changes between storage formats. Stop
before dividing by nonpositive or nonfinite curvature. Differentiate
the regularized iterations with respect to the complex data y for
the real scalar Re⟨p,x⟩ with a fixed random probe p. The FP32 gradients
agreed with the direct complex128 result A(AᴴA + 0.1 I)⁻¹p within
1.5e-6 relative norm.

Values are medians over three seeds. Normal is relative Frobenius
error against the FP32 stored normal. CG image, ridge image and ridge
gradient are relative norm differences against the corresponding
FP32-storage iterations. CG residual uses the original FP32 stored
normal and the direct right-hand side, evaluated in complex128 and
divided by the right-hand side norm. Bytes count only packed payload
plus scales.

### 80 samples per frame

| Storage | Bytes | Normal | CG residual | CG image | Ridge image | Ridge gradient |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 10240 | 0 | 2.23e-6 | 0 | 0 | 0 |
| BF16 | 5120 | 0.117% | 0.00126 | 0.387% | 0.242% | 0.250% |
| FP16 | 5120 | 0.0143% | 0.000144 | 0.0396% | 0.0266% | 0.0296% |
| INT8 256 | 2600 | 0.482% | 0.00478 | 2.13% | 1.19% | 1.38% |
| INT8 64 | 2720 | 0.411% | 0.00408 | 1.81% | 0.962% | 1.26% |
| INT8 16 | 3200 | 0.315% | 0.00329 | 1.37% | 0.780% | 0.904% |

All runs completed 40 steps. The median residual against INT8 16's
own rounded operator was about 2.3e-6. Checking only that residual
would miss the much larger residual against the original problem.

### 20 samples per frame

Here A has only 160 rows. Its exact Gram matrix must have a nullspace
of dimension at least 96. Count eigenvalues of the **cropped normal**
below −1e-5 to distinguish appreciable negative directions from the
small FP32 reference discrepancy. The INT8 unregularized runs stopped
early, so their last iterates are excluded from the image comparison.

| Storage | Normal | Minimum eigenvalue | Count | CG completed | Ridge image | Ridge gradient |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 0 | −2.94e-7 | 0 | 3/3 | 0 | 0 |
| BF16 | 0.137% | −0.000705 | 45 | 3/3 | 0.448% | 0.372% |
| FP16 | 0.0175% | −0.000127 | 41 | 3/3 | 0.0558% | 0.0479% |
| INT8 256 | 0.806% | −0.00762 | 53 | 0/3 | 2.70% | 2.56% |
| INT8 64 | 0.618% | −0.00519 | 51 | 0/3 | 2.16% | 2.02% |
| INT8 16 | 0.449% | −0.00389 | 54 | 0/3 | 1.66% | 1.52% |

Every stored normal remained Hermitian to relative error below 2e-16.
Symmetry alone gives no positivity guarantee. Even BF16 and FP16
introduced negative directions despite finishing these CG runs. Their
median unregularized image differences were 23.4% and 1.73%.

The doubled grid itself already had negative eigenvalues below −1
in every FP32 fixture. The unused lags in the embedding are zeroed
by `_toeplitz_made`. Enforcing positivity at every grid point could
therefore change the original convolution before any quantization.

## Scope and reproduction

INT8 payload is 2,560 bytes. FP32 scales add 40, 160 or 640 bytes.
The 16-value blocks save 37.5% relative to BF16 for this array.
The experiment simultaneously retains references, decoded weights,
a full grid, dense matrices and autograd state. No peak or bandwidth
saving follows from the packed byte counts. Larger 3D trajectories,
complex bases and gradients of other objectives remain untested.

With a CPU build including NUFFT and rewrite support, run from the
repository root. These records used torch 2.16.0+cpu with one worker.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m bench.toeplitz_int8
python -m unittest bench.test_toeplitz_int8
```
