# Tiled INT8 dictionary screening and native reranking (#254 M1)

At 16,384 atoms the [angular screen](dictionary-int8.md) returned to exhaustive
matching for 252 of 256 real decay signals and 106 of 256 complex ones. Even
on random rows where screening kept almost one candidate per signal, the
screen alone took longer than exhaustive native matching. Keep this experiment
in the bench. A useful next test would fuse scoring and selection and gather
from existing prepared FP32 rows by original ID, avoiding per-batch dictionary
construction. The dense decay results also call for a tighter machine bound
or an early exit when too many rows overlap.

## One pass over compact tiles

[The driver](../../bench/dictionary_tiles.py) stores signed codes, FP32
scales per eight real components and one FP32 error radius per row.
It decodes and normalizes only the current tile. The same empirical slack
and exact-arithmetic limitations as the earlier experiment apply.

For each voxel track the maximum lower endpoint seen so far and the largest
nine upper endpoints with original IDs. Merge the best nine of each new tile
with the running nine. No discarded endpoint can outrank the ninth, so if
that ninth endpoint reaches the final maximum lower bound, at least nine rows
survive and the eight-row cap requires fallback. Otherwise all survivors fit
and ties at the threshold are included. Top-k tie ordering cannot select a
subset of equal eligible rows. A local overflow can clear after a later tile
raises the lower bound. Zero or invalid screening arithmetic requests fallback.

For each batch form one sorted union of the accepted lists and run
`Dictionary.match` on those original atoms. Remap the indices, preserving
original tie order. Run remaining signals on the full dictionary. An
independent exhaustive reference checks that each accepted list itself
contains the winner before taking credit for correct output on the union.
The benchmark aborts on a missing winner or any index or scale difference.
All 12 configurations passed every repetition.

## Space

With 32 coefficients, compact storage totals 851,968 bytes real or
1,638,400 bytes complex, including scales and radii. Original rows and native
layouts remain available for reranking. At 1,024 rows per tile and batch 128
the largest FP32 score array has 131,072 entries (512 KiB), compared with
16 MiB for all 16,384 × 256 scores. The persistent reduction per batch takes
14,464 bytes for nine FP32 endpoints with int64 IDs, a FP32 lower endpoint
and a bool flag per voxel. At batch 32 both figures divide by four.
Temporary masks, interval arithmetic, complex products, decode buffers,
top-k merges, tensor overhead and native caches add space. These are logical
bounds on individual arrays. Peak RSS was not measured. The union contains
at most eight times the batch size in rows, independent of dictionary size.

## Timing

[Raw samples](data/dictionary-tiles.jsonl) on 21625ab7, single worker on
CPU 3 of a shared Xeon Platinum 8573C VM, PyTorch 2.16.0+cpu. The same GCC
14.2.0 formula module as the earlier experiment used unchanged CPU formula
sources. With native modules, test dependencies and an available CPU ID, run

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests taskset -c 3 python -m bench.dictionary_tiles
python -m unittest bench.test_dictionary_tiles bench.test_dictionary_int8 bench.test_toeplitz_int8 bench.test_toeplitz_guard
```

The seeded synthetic noisy random and decay cases use matched real or
complex dtypes. Clusters use noiseless signals from groups of 16 nearly
identical rows as in the earlier experiment. Both batch sizes use the same
inputs. The baseline uses one prepared native exhaustive match on all
256 signals. All native calls force `Nearest.whole = 1`. Baseline order
alternates around the tiled run. One warmup precedes five measured rounds.
Medians below are milliseconds per 256 signals. Shared VM scheduling
varied, so use the raw spread for close comparisons.

| Rows | Batch | Fallback | Full | Screen | Rerank | Repeat |
|---|---:|---:|---:|---:|---:|---:|
| Real random | 128 | 0 | 17.19 | 127.55 | 20.09 | 0.86 |
| Real random | 32 | 0 | 18.53 | 187.93 | 127.39 | 2.96 |
| Real decay | 128 | 252 | 17.11 | 128.21 | 71.80 | 1.04 |
| Real decay | 32 | 252 | 19.76 | 171.96 | 104.16 | 1.09 |
| Real cluster | 128 | 256 | 16.05 | 148.93 | 19.64 | — |
| Real cluster | 32 | 256 | 16.98 | 217.02 | 27.72 | — |
| Complex random | 128 | 0 | 74.72 | 225.60 | 32.21 | 1.37 |
| Complex random | 32 | 0 | 86.54 | 388.00 | 183.84 | 4.37 |
| Complex decay | 128 | 106 | 50.80 | 152.09 | 57.38 | 1.56 |
| Complex decay | 32 | 106 | 44.55 | 185.44 | 108.19 | 2.83 |
| Complex cluster | 128 | 256 | 51.28 | 112.82 | 50.47 | — |
| Complex cluster | 32 | 256 | 50.19 | 230.87 | 60.79 | — |

Screen includes decode, PyTorch floating-point products and selection.
Packing is recorded separately as `setup_ms`. Rerank includes union creation,
new dictionary preparation, matching, remapping and full fallback. Repeat is
a separate diagnostic timing of an immediate second match on each prepared
union with contiguous accepted inputs only. It excludes fallback and assumes
exact reuse of the union. Verification is outside the timings.

On real random data 260 candidates generated 33,024 union comparisons at
batch 128 and 8,256 at batch 32. The smaller batch needed eight new native
dictionaries instead of two. Cutting dot products left more work preparing
and dispatching dictionaries. This result measures a Python prototype with
FP32 scoring on decoded rows. It cannot predict fused integer kernel timing.
