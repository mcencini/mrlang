# Sharing compact SENSE maps across right-hand sides (#254)

For four measurements of one encoding, grouping two original
right-hand sides reduced the median time per compact batch from
205 to 166 ms. Keeping four reduced it to 147 ms but used more
map and right-hand-side storage than streaming FP32. Uniform
FP32 was faster in every compact batch.

## What stays live

The [CPU driver](../../bench/cg_map_batch.py) runs the
[density screen](cg-map-probe.md) once per group. It depends only
on the maps, mask and shift. If it rejects, stop packing and stream
the remaining measurements through FP32. Otherwise form the original
FP32 right-hand sides while the original maps are available. Drop
those maps, then reuse the compact operator for sequential CG solves.
The original [post-solve check](cg-image.md) applies independently to
each result. Only rejected measurements require checked FP32 fallback.

Storage references verify that original maps expire before compact
CG and that packed arrays and right-hand sides expire between groups
and before FP32 fallback. For each 16 × 16 complex64 right-hand side
the driver checks 2,048 storage bytes. The table counts only the map
representation and queued right-hand sides during solves on compact
batches, with streaming FP32 on those same batches for comparison.

| Route | Map bytes | Queued RHS bytes | Combined bytes |
|---|---:|---:|---:|
| Compact, one | 4,516 | 2,048 | 6,564 |
| Compact, two | 4,516 | 4,096 | 8,612 |
| Compact, four | 4,516 | 8,192 | 12,708 |
| Streaming FP32 | 8,192 | 2,048 | 10,240 |

Setup still needs source maps alongside packing temporaries. All
routes retain four input measurements and outputs. Neither these
nor solver vectors, mask, FFT workspaces and diagnostics enter the
table. All policies must accommodate the FP32 fallback.

## Matched development results

[Raw rows](data/cg-map-batch.jsonl) cover 36 systems with four
measurements each. Use the same six seeds and two sampling rates as
before, at shifts 0.005, 0.01 and 0.04. Each group uses the original
measurement and three further deterministic draws. All 576 returned
images passed the 0.1% target against the dense original Gram system
with the same FP32 right-hand sides. All three group widths produced
bitwise identical images, matching bounds and product counts.

The density screen chose compact on 21 systems (84 images) and
streamed FP32 on 15 (60 images). No compact image needed a retry.
Packing calls include failed screens. Times are medians per batch
of **four** images, with one warm measurement per policy per system
and rotating order. The timer includes regenerating maps, packing,
original adjoints, CG and verification. It excludes drawing the four
inputs and the dense audit.

| Policy | Packs | Normal products | All 36 systems, ms | 21 compact systems, ms |
|---|---:|---:|---:|---:|
| One RHS per pack | 99 | 4,237 | 158.50 | 205.02 |
| Two per pack | 57 | 4,237 | 125.17 | 166.43 |
| Four per pack | 36 | 4,237 | 109.10 | 146.62 |
| Streaming FP32 | 0 | 4,236 | 40.07 | 33.80 |

Two per pack beat one on 16 of 21 compact systems. Four beat one
on 20. These small fixtures support amortizing setup but show a
substantial remaining cost for compact decode and verification.
No production behavior changes.

Run with native CPU CG and encoding support from ae333aa0 plus this change.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python -m bench.cg_map_batch
python -m unittest bench.test_cg_map_batch bench.test_cg_map_probe
```
