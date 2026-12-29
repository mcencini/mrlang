# Direct shifted diagonal solve (#259, #289)

[`_diagonal.shifted`](../../src/mrlang/_diagonal.py) is a private,
explicit reduction for one fixed CPU system. Call
`shifted(A, b, lam=lam)` with a pointwise **encoding** A and right side
b of the normal equation. There is no dispatch from CG. A request
for a finite sequence of iterations would have a different contract.

For pointwise multiplication by d, the adjoint multiplies by its
conjugate. The system (AᴴA + λI)x = b therefore separates by coordinate,
with eigenvalues |dᵢ|² + λ ≥ λ > 0. Its unique solution is

```text
xᵢ = bᵢ / (Re(dᵢ)² + Im(dᵢ)² + λ).
```

This applies to signed masks and complex phases. At an unsampled
coordinate it gives bᵢ/λ. Applying it to a once-weighted system with
diagonal d would square the wrong quantity. No diagonal inference is
made across transforms, finite differences or an operator of unknown
structure. See the [normal facts](weighted-normal-facts.md).

The guard admits Diagonal, Sampling, shape-preserving Multiply
and Coils with exactly one extra output axis. It requires fixed real or
complex single-precision CPU tensors, the exact image shape and a
positive Python numeric shift in the FP32 normal range.
It rejects live, reduced-storage or mutable
rewritten weights. An unsupported request raises. There is no floor,
new shift or fallback. Nonfinite denominators and nonfinite solutions
raise, as does a nonzero right-side component divided down to zero.
The reduction is exact in algebra. The single-precision calculation can
round differently from two multiplications or an iterative solve.

The implementation reuses the operator's compact broadcast view. The
real denominator takes 4 bytes per compact image position, with
no dense matrix. Complex inputs use real componentwise division.
Output, temporary validity masks and resolving a conjugate view can
still take image-sized storage. Peak allocation was not measured.

## One-worker CPU check

The [probe](../../src/tests/bench_diagonal_shift.py) uses n × n images,
a complex diagonal broadcast from n × 1, a seeded complex right side
and λ = 0.125. Compare plain CG with up to 100 iterations and tolerance
1e-5. Warm each method once. Alternate order for six pairs, including
fresh encoding and normal or denominator construction in the times.
Check ‖Aᴴ(Ax) + λx − b‖ / ‖b‖ outside the timer on every run.

| n | CG median ms | Direct median ms | Denominator bytes | Worst relative residual, either method |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 4.06 | 0.85 | 512 | 5.14e-6 |
| 256 | 10.48 | 2.08 | 1024 | 5.67e-6 |
| 512 | 39.87 | 7.55 | 2048 | 6.04e-6 |

[Samples](data/diagonal-shift.jsonl) used the Cloud CPU modules with
Python at 99c9d8e8 plus this change, one worker pinned to CPU 3.
Shared-host timings have outliers and cover one broadcast pattern.
The [tests](../../src/tests/test_diagonal_shift.py) independently solve
a tiny dense complex128 system and check both Aᴴ(Ax) and A.N(x).

```sh
MRLANG_WISDOM=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 3 python src/tests/bench_diagonal_shift.py
python -m pytest -q src/tests/test_diagonal_shift.py src/tests/test_cg_plan.py
```

## Stacked coil maps

For `A = mr.Coils(maps, b.shape)`, entry i gives one sample per coil
c, `maps[c, i] * x[i]`. The adjoint multiplies by the conjugate of each sensitivity
and sums over c. Thus

```text
x[i] = b[i] / (λ + sum_c |maps[c, i]|²).
```

Even identical maps contribute once per coil. A zero across all coils
again gives bᵢ/λ. An FFT, undersampling or another operation after
the maps falls outside this check. In particular a SENSE normal can
couple several voxels.

The reduction shares the [operator norm code](../../src/mrlang/_norms.py)
for summing squared components into one real image, coil by coil.
It keeps shared frame and spatial axes compact while retaining the
whole coil axis. With C maps of size n × n shared across T frames,
the denominator uses 4n² bytes regardless of C and T. Neither C × T
coil images nor a dense normal are formed in the direct solve. As
above, this storage count excludes the inputs, result and validity
checks. Overflow of the sum fails the solve.

Tests include real and complex maps, one or several coils, maps
varying by frame, shared axes and absent signal. They compare with a
dense complex128 solve for a stack of individual diagonal matrices
and check the residual using both operator paths.

The [coil measurements](data/coil-shift.jsonl) use the same timing
procedure, with eight random complex maps shared by four frames, on
6f5092b7 plus this change. Reproduce with the command above and
`--coils`.

| n | CG median ms | Direct median ms | Denominator KiB | Worst relative residual, either method |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 10.42 | 3.58 | 64 | 1.70e-6 |
| 256 | 38.99 | 14.79 | 256 | 7.11e-6 |
| 512 | 162.33 | 36.20 | 1024 | 8.72e-6 |
