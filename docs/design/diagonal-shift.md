# Direct shifted diagonal solve (#259, #289)

[`_diagonal.shifted`](../../src/mrlang/_diagonal.py) is a private,
explicit reduction for one fixed CPU system. Call
`shifted(A, b, lam=lam)` with a diagonal **encoding** A and right side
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

The guard admits exactly Diagonal, Sampling and shape-preserving
Multiply. It requires fixed real or complex single-precision CPU
tensors, the exact image shape and a positive Python numeric shift in
the FP32 normal range. It rejects live, reduced-storage or mutable
rewritten weights. An unsupported request raises. There is no floor,
new shift or fallback. Nonfinite denominators and nonfinite solutions
raise, as does a nonzero right-side component divided down to zero.
The reduction is exact in algebra. The single-precision calculation can
round differently from two multiplications or an iterative solve.

The implementation reuses the operator's compact broadcast view. The
real denominator takes 4 bytes per distinct stored position, with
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
