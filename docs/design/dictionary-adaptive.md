# Adaptive dictionary rescoring on CPU (#254 M1)

The [fixed-prefix experiment](dictionary-rescore.md) missed eight real decay
labels at width 16 with BF16 storage, all without a cutoff tie. A bound on the
best possible score outside the prefix sent all eight to exhaustive matching.
**The price was 177 fallbacks out of 256 real decay signals.** Raising the cap
to 63 reduced this to 58. One fixed-width miss remained at 63. Keep original
FP32 rows and an exhaustive path available.

## A stopping test

Use the same normalized FP32 tables as the native scorer, one prepared from
original atoms and one from atoms rounded to half storage. Normalize these
directions again in double for the bound only. Store two scalars per table
pair, the largest chord d between corresponding unit directions and an
absolute score allowance e. This avoids per-row error metadata at the cost of
applying the worst row's bound everywhere.

For a unit voxel and a decoded direction with absolute correlation at most c,
the angle between their complex lines is at least acos(c). The original
direction is at most θ = 2 asin(d/2) away because the magnitude of the inner
product is at least its real part, which is at least 1 − d²/2. Hence the
largest possible original correlation is bounded by

    U(c) = 1                                      if c ≥ cos θ
           c cos θ + sqrt(1 − c²) sin θ          otherwise.

Divide the square root of the native score by the norm of the power-of-two
scaled signal. If the best original score among the first k exceeds
U(next rounded score + e) + e, stop. The first allowance covers the decoded
ranking and the second covers the original scorer. U is monotone, so this
tests every omitted row. Equality continues the search to preserve original
ID ties. Try widths 1, 2, 4, 8, 16, 32, 63 up to the cap, then call native
exhaustive FP32 matching for unresolved voxels.

The allowance uses the standard dot-product model for normal round-to-nearest
FP32 arithmetic. For m real components per row and u = 2⁻²⁴, take
g = m u / (1 − m u), multiplied by √2 for the two real accumulators of a
complex score. Cauchy–Schwarz bounds the sum of absolute products for each
accumulator by the product of the norms. Add 2u relative allowance for
forming the squared magnitude and account for the measured maximum departure
of FP32 row norms from one. Both scalars receive 1e-12 extra for double
calculations. This is a conservative model for the fixtures. It does not
certify floating-point behavior across compilers, underflow modes, extreme
inputs or devices.

## Results and work

[Driver](../../bench/dictionary_adaptive.py) and [36 records](data/dictionary-adaptive.jsonl).
Each count is per 256 signals. All final IDs matched the independent native
exhaustive reference. The driver also checks that every fixed-cap miss was
routed to fallback. Only BF16 real decays had fixed-cap misses at these widths.

| Decays | Storage | Fallback at 16 | At 32 | At 63 | Prefix rows at 63 | Fallback rows at 63 |
|---|---|---:|---:|---:|---:|---:|
| Real | FP16 | 22 | 10 | 2 | 2,641 | 32,768 |
| Real | BF16 | 177 | 122 | 58 | 10,472 | 950,272 |
| Complex | FP16 | 0 | 0 | 0 | 364 | 0 |
| Complex | BF16 | 2 | 0 | 0 | 1,269 | 0 |

For BF16 real decays, fixed caps 16, 32 and 63 missed 8, 5 and 1 labels.
At cap 63, 79 signals stopped by width 16, 55 at 32 and 64 at 63. All
random controls stopped at width one and all clustered signals at 16,
the fixture's cluster size. These repeated caps share inputs.

Every screen still scores 4,194,304 decoded rows. Prefix counts model
incremental rescoring with earlier scores reused, including a full prefix
before each fallback. Each actual fallback scores all 16,384 original rows.
The offline helper computes all 63 original scores up front and uses one
64-lane group per voxel to replay the smaller caps. Per voxel it returns
64 int32 IDs and 127 FP32 scores, 191 KiB across 256 signals. This comparison
measures row counts and label recovery. It gives no speedup or peak memory
estimate.

Run with the same CPU formula module, test dependencies and compiler as
the fixed-prefix experiment. Recorded on 2758b61d with one worker.

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests python -m bench.dictionary_adaptive
python -m unittest bench.test_dictionary_adaptive bench.test_dictionary_rescore bench.test_dictionary_half
```
