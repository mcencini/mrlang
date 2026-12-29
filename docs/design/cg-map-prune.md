# Skipping compact SENSE solves before CG (#254 M4)

At 1% and 8,192 bytes, a pre-solve check skipped 60 of 84 compact
solves on the [selector's development cases](cg-map-choice.md).
The 12 FP16 and 12 FP32 results were unchanged. Discarded normal
products fell from 2,757 to 588. Each compact attempt still pays
for regeneration, packing, the original RHS and one extra adjoint.

## Necessary tolerance

Let $Q$ be the rounded encoding with binary mask and unitary FFT,
$y$ the masked data, $b$ the original RHS and $\lambda>0$ the shift.
For any iterate $x$, write $r=b-Q^*Qx-\lambda x$. With the site's
map-error envelope $d$ and coil norm $u$ of the inverse FFT of $Qx$,
the [spatial estimate](cg-image.md) uses

$$
\alpha=\|dx\|,\quad \beta=\|r\|+\|du\|,\quad
D=\frac{\beta+\sqrt{\beta^2+\lambda\alpha^2}}{2\lambda}.
$$

The exact shifted solution for $Q,b$ has norm at most
$U=\|y\|/(2\sqrt\lambda)+\|b-Q^*y\|/\lambda$ by splitting the RHS
and maximizing $s/(s^2+\lambda)$ over singular values $s$.
Thus $\|x\|\le U+\|r\|/\lambda\le U+D$. Acceptance at tolerance $t$
requires $D\le t(\|x\|-D)\le tU$.

Take $q$ as the larger of the maximum rounded coil-vector norm and
$\max d$. Applying sitewise Cauchy-Schwarz to the adjoint, then
bounding the weighted residual, gives
$\|db\|\le\lambda\alpha+q\beta$. For $D>0$, substitute
$\beta=\lambda D-\alpha^2/(4D)$. Maximizing
$a+q(1-a^2/(4\lambda))$ for $a=\alpha/D$ between zero and
$2\sqrt\lambda$ gives $F=q+\lambda/q$ if $q\ge\sqrt\lambda$ and
$F=2\sqrt\lambda$ otherwise. Consequently acceptance requires

$$
\|db\|\le\lambda DF\le tU\lambda F.
$$

This also holds for $D=0$. The test concerns the estimate alone.
A rejected format could still produce an accurate image. The
[opt-in check](../../bench/cg_map_choice.py) skips CG only for finite
$\|db\|/(U\lambda F)>1.0001t$ with finite positive $U$. The margin
is empirical. The proof assumes exact arithmetic.

## CPU replay

[Raw rows](data/cg-map-prune.jsonl) cover 24 systems per budget.
Counts include failed attempts. Times include setup and retries.
Each time column takes the median across systems of three per-system
times, alternating order within each pair of methods across repeats.
The history and total_ms reflect the first pruned run. All three
pairs agreed on decisions and audited image errors across all 96 rows.
Dense audits run after selection and outside the timings.

| Bytes | Target | Skipped / extra adjoints | Normal products before → after | Median ms before → after | Faster systems |
|---:|---:|---:|---:|---:|---:|
| 4,400 | 5% | 12 / 24 | 791 → 203 | 14.35 → 8.21 | 17 |
| 4,896 | 3% | 24 / 47 | 1,564 → 387 | 29.29 → 13.56 | 16 |
| 6,432 | 1% | 60 / 84 | 2,958 → 789 | 50.24 → 24.38 | 23 |
| 8,192 | 1% | 60 / 84 | 3,455 → 1,286 | 48.90 → 27.23 | 23 |

The check can add time when few formats fail. These small, warm CPU
fixtures establish no general speed guarantee. The map cap still
excludes setup, signals (including masked data and adjoint output),
diagnostic copies and solver workspaces. No production policy changes.

Run with native CPU CG and encoding support from 1d8dd50b plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_prune
python -m unittest bench.test_cg_map_prune bench.test_cg_map_choice bench.test_cg_map_formats bench.test_cg_map_budget bench.test_cg_refinement bench.test_cg_stream bench.test_toeplitz_guard
```
