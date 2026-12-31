# Estimating compact SENSE risk before CG (#254 M4)

At the [0.1% image target](cg-map-correction.md), a screen based on
map error and sampling density avoided all 59 failed compact starts.
It also skipped four of the 85 compact solutions that would have passed.
Median CPU time fell from 34.67 to 24.95 ms. Uniform FP32 was faster
at 15.30 ms. The tradeoff is selected map storage.

## A cheap prediction

Let $d$ be the per-site map error envelope and $p$ the measured
fraction of sampled sites in the binary mask. For unit-normalized
coil vectors, approximate the image as having uniform spatial energy
and the encoded data as having uniform spectral energy. For a unit
image, approximate $\alpha$ in the [spatial estimate](cg-image.md)
by the root mean square of $d$. Approximate $\beta$ by
$\alpha\sqrt{p}$, ignoring the solve residual and spatial correlation
with the map error. Compute

$$D=(\beta+\sqrt{\beta^2+\lambda\alpha^2})/(2\lambda).$$

Attempt the compact solve only for $D<1$ and $D/(1-D)$ within the
target. Otherwise release the packed storage and go straight to
the [checked FP32 fallback](cg-map-correction.md). This heuristic
can discard an accurate compact candidate. Use it only when the
8,192-byte fallback fits. No output is accepted on this prediction.
The actual post-solve checks remain mandatory.

For comparison, a second predictor uses the original right-hand side
as an approximate image in the spatial estimate, with zero residual.
This costs an extra forward transform and inverse transforms for
the spatial check. In offline replay it skipped seven admissible
compact solutions while avoiding the same 59 failures.

## Native CPU comparison

[Raw rows](data/cg-map-probe.jsonl) cover twelve shifts on each of
twelve development fixtures. The [driver](../../bench/cg_map_probe.py)
runs three policies on each system in rotating order after warmup.
The first-format estimate picks fitted INT16 blocks for every system
at this target. All 432 returned images passed subsequent dense audits.
The fourth policy, recorded as rhs, is replay only.

| Policy | Compact outputs | Normal products | Screening adjoints | Mean map bytes | Max error | Median ms |
|---|---:|---:|---:|---:|---:|---:|
| Compact first | 85 | 7,019 | 144 | 6,022 | 0.01885% | 34.67 |
| Density screen | 81 | 4,309 | 81 | 6,124 | 0.01373% | 24.95 |
| Always FP32 | 0 | 4,309 | 0 | 8,192 | 0.00261% | 15.30 |

The density screen was faster on 107 of 144 systems versus compact
first and on 25 versus FP32. On the 59 prior failures the median
fell from 48.22 to 24.62 ms. Times include input regeneration, packing,
original RHS setup, solves, correction and verification. They exclude
dense audits and the separate predictor replay. Each policy has one
timing per system. Treat the results as exploratory.

The screen still needs packed maps and original RHS setup. Skipping
CG does not recover this cost. The mean bytes count only the selected
map representation. All policies still need enough capacity for FP32
fallback and setup. No production policy changes.

Run with native CPU CG and encoding support from 83c0d704 plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_probe
python -m unittest bench.test_cg_map_probe bench.test_cg_map_correction
```
