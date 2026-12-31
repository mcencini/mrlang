# Estimate image error after BF16-map compression (#254 M3)

The [residual study](cg-map-budget.md) found that a small original
residual can hide a large reconstruction error. Here the budget instead
limits the relative image error against the original shifted system
with the same RHS. The estimate uses the same 4,384-byte map payload.
The solver never consults the dense reference.

## Conditional bound

Use the previous notation with E = A − Q, A the original encoding and Q
the compressed one. For x the current iterate and x★ the original shifted
solution, set e = x★ − x and r = b − QᴴQx − λx. Then

    (AᴴA + λI)e = r − AᴴEx − EᴴQx.

Let d upper-bound the map error norm per site across coils. Set
α = ‖d ⊙ x‖ ≥ ‖Ex‖. Let β bound ‖r − EᴴQx‖. Taking the real inner
product with e and completing the square gives

    λ ‖e‖² ≤ β ‖e‖ + α ‖Ae‖ − ‖Ae‖² ≤ β ‖e‖ + α²/4.

For λ > 0, D = (β + √(β² + λα²)) / (2λ) bounds ‖e‖. Report
D / (‖x‖ − D) if the denominator is positive and the inputs finite.
Otherwise refuse. This bounds ‖e‖ / ‖x★‖ in real arithmetic.

* **Residual only** uses the prior original residual estimate divided
  by λ as D.
* **Energy** uses β = ‖r‖ + δ ‖Qx‖, with δ the maximum map error.
* **Spatial** computes z by inverse transforming the already binary-masked
  Qx one coil at a time. At each site let u be the norm of z across coils.
  Cauchy–Schwarz bounds the adjoint error by ‖d ⊙ u‖, giving
  β = ‖r‖ + ‖d ⊙ u‖.

## Development evidence

[All 24 cases](data/cg-image.jsonl) use the previous Cartesian fixtures.
Columns count accepted images. Every accepted case met its threshold in
the dense complex128 audit. The analysis does not bound machine roundoff.

| Relative image budget | Residual only | Energy | Spatial | Actually within budget |
|---|---:|---:|---:|---:|
| 1% | 0 | 0 | 6 | 18 |
| 2% | 0 | 10 | 12 | 18 |
| 5% | 12 | 12 | 12 | 18 |

At 2% the spatial test rejected all weakly shifted cases. This catches
the large errors but also rejects six good images. It requires four
additional inverse FFTs on these fixtures. Median extra check time by
group ranged from 0.57 to 0.68 ms, included in total warm solve times
of 2.56 to 7.01 ms. Setup took 7.89 ms at the median. Linux process peak
RSS including FFT workspace and dense verification reached 312,932 KiB.

After #639 a construction recipe may retain small source tensors for
future updates. The two immutable map-budget benchmarks now keep the
Cartesian factors and release the original recipe. The tests verify
source release on those fixtures and directly on an ordinary 64×64
four-coil BF16 SENSE construction. No production lifetime policy changes.

Run with CPU solver and encoding support from 87f4190b plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_budget --image
python -m unittest bench.test_cg_map_budget bench.test_cg_refinement bench.test_cg_stream bench.test_toeplitz_guard
```
