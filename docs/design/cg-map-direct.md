# Choosing the first CPU SENSE map trial (#254 M4)

Under the [4,516-byte map cap](cg-map-byte.md) and 1% relative
image target, a simple FP16 error estimate eliminated retries on all
24 development systems. Normal products fell from 1,513 to 774.
This traded 29 more selected map bytes on average for less work.
The smallest-first search remains the default in this benchmark.

## Ordering only

The [experiment](../../bench/cg_map_direct.py) assumes normalized
maps whose coil vector has norm one per site. With $C$ coils, take
$\delta=2^{-11}+\sqrt{2C}\,2^{-25}$ for componentwise FP16 rounding
including subnormals. The rounded encoding norm is at most
$q=1+\delta$ for a binary mask and unitary FFT. For an exact solve
of the rounded system, substitute $\alpha\le\delta\|x\|$ and
$\beta\le q\delta\|x\|$ into the [spatial estimate](cg-image.md).
Prefer FP16 when

$$
\frac{\delta(q+\sqrt{q^2+\lambda})}{2\lambda}
\le \frac{t}{1+t}
$$

for shift $\lambda$ and target $t$. Otherwise prefer fitted INT16
blocks with byte scales. This estimate omits solve residual and
arithmetic error. It changes only the first trial. The actual solver
still screens formats by storage, applies the pre-solve check,
measures the residual and checks image admission. If the preferred
format is unavailable or fails, remaining candidates run in increasing
storage order. If none qualify, the selector refuses.

## Three-way CPU replay

[Raw rows](data/cg-map-direct.jsonl). Each policy ran three times
per system after warmup, rotating the order so each ran once in
each position. Times are medians across the 24 per-system medians.
They include regeneration, packing, selection, solves and verification.
The scalar preference calculation and subsequent dense audit run
outside the timer. Histories and total_ms reflect the first run.

| First trial | Mean selected bytes | Normal products | Screening adjoints | Maximum measured error | Median ms |
|---|---:|---:|---:|---:|---:|
| Smallest | 4,421 | 1,513 | 102 | 0.192% | 69.12 |
| Fitted block | 4,516 | 774 | 24 | 0.118% | 39.18 |
| FP16 estimate | 4,450 | 774 | 24 | 0.118% | 31.25 |

The estimate preferred FP16 for all 12 systems at shift 0.1 and
fitted blocks for all 12 at 0.001. Always trying fitted blocks first
also avoided retries. The estimate had lower median time on 24 of
24 systems versus smallest-first and 18 of 24 versus block-first.
At 0.001 both alternatives executed the same first trial yet their
group medians differed (57.64 vs 54.67 ms), showing timing noise.
These two shifts and small development fixtures give limited evidence
for other inputs. No production policy changes.

Run with native CPU CG and encoding support from a98c476f plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_direct
python -m unittest bench.test_cg_map_direct bench.test_cg_map_byte bench.test_cg_map_int16 bench.test_cg_map_three bench.test_cg_map_reuse bench.test_cg_map_prune bench.test_cg_map_choice bench.test_cg_map_formats bench.test_cg_map_budget bench.test_cg_refinement bench.test_cg_stream bench.test_toeplitz_guard bench.test_toeplitz_int8
```
