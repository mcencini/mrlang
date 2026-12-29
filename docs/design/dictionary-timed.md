# Timing adaptive dictionary matching on one CPU worker (#254 M1)

**Try batching the exact FP32 search across voxels first.** On these
fixtures, an exhaustive FP32 control that reuses each group across 256
signals had the lowest median in all 12 comparisons. It beat the native
exhaustive baseline in 60 of 60 paired rounds and the adaptive cap of 16
in 55 of 60. The packed path also benefits from this traversal, so its
advantage over native exhaustive matching alone cannot establish a benefit
from half storage. This measures forced exhaustive search. The default
cone search and other CPU sizes or worker counts remain open.

## Warm time per 256 signals in ms

Medians of five shuffled rounds after one warmup. Each pair of storage rows
repeats the two FP32 controls on the same inputs. Batch is 256 except the
last column. The fallback column counts signals at caps 16 and 63.

| Atoms | Storage | Native FP32 | Grouped FP32 | Cap 16 | Cap 63 | Fallback | Cap 63 batch 32 |
|---|---|---:|---:|---:|---:|---:|---:|
| Real random | FP16 | 13.12 | 4.38 | 10.83 | 15.41 | 0 / 0 | 20.22 |
| Real random | BF16 | 19.78 | 5.13 | 10.18 | 17.91 | 0 / 0 | 20.03 |
| Real decay | FP16 | 16.13 | 6.04 | 13.63 | 14.91 | 22 / 2 | 22.49 |
| Real decay | BF16 | 17.01 | 7.14 | 33.53 | 37.75 | 177 / 58 | 43.07 |
| Real cluster | FP16 | 14.23 | 5.88 | 10.61 | 13.90 | 0 / 0 | 18.97 |
| Real cluster | BF16 | 13.74 | 4.91 | 10.32 | 14.51 | 0 / 0 | 18.46 |
| Complex random | FP16 | 46.42 | 11.61 | 15.78 | 27.95 | 0 / 0 | 31.49 |
| Complex random | BF16 | 52.23 | 11.83 | 19.09 | 21.42 | 0 / 0 | 32.03 |
| Complex decay | FP16 | 47.16 | 13.04 | 16.21 | 25.61 | 0 / 0 | 32.95 |
| Complex decay | BF16 | 61.46 | 15.49 | 28.04 | 23.66 | 2 / 0 | 32.14 |
| Complex cluster | FP16 | 62.72 | 14.41 | 21.21 | 28.98 | 0 / 0 | 41.51 |
| Complex cluster | BF16 | 63.65 | 16.84 | 19.74 | 28.87 | 0 / 0 | 35.17 |

[Raw samples](data/dictionary-timed.jsonl) include the fallback check and
actual call as a subset of adaptive time. On real BF16 decays its median
fell from 18.44 to 7.02 ms as the cap rose, yet ranking more candidates
offset that reduction. Repeating decode for eight smaller batches increased
median time in all 12 comparisons. Shared VM scheduling varied. Close
differences need longer runs on dedicated hardware.

## What runs

The [driver](../../bench/dictionary_timed.py) reuses the [adaptive
fixtures](dictionary-adaptive.md) of 16,384 atoms and 32 coefficients,
the same global angle and FP32 error allowances, and the same strict
stopping test. It forces `Nearest.whole = 1` on native `Dictionary.match`
for both baseline and fallback. The [bench helper](../../bench/dictionary_timed.cpp)
loads 64 raw half-precision rows, divides by their stored norms, and scores
the resulting FP32 unit rows across a batch before advancing to the next
group. Each voxel retains the best cap plus one entries in stable order.
Each successive prefix fetches only newly needed original rows and scores a
padded 64-lane group. Equal scores prefer the lower original ID. Unresolved
voxels from all batches enter one exhaustive call.

The grouped FP32 control uses the same native-header scoring loop and
batch ordering, a prepared FP32 layout in original ID order, and a running
maximum with no shortlist. It also differs from the native path in dispatch,
layout, reduction and scale calculation. Both bench paths time input
packing, selection, fallback if needed, and fitted scales from original
rows in PyTorch. Validation runs outside the timers. All labels matched,
all adaptive stop histograms reproduced #506, and the largest absolute
scale difference was 7.16e-7. The checks cover finite fixture inputs on this
build. The earlier limitations of the floating-point bound still apply.

## Memory and setup

Raw half storage takes 1 MiB real or 2 MiB complex, plus 128 KiB of double
norms and two scalar bounds. The adaptive path also retains 2 or 4 MiB of
original FP32 unit rows for rescoring and the prepared native dictionary
for fallback. The grouped FP32 control uses 2 or 4 MiB of grouped unit
rows. All paths share the original dictionary for scale or reference
work. The adaptive shortlist uses 8 bytes per entry, 34 KiB at cap 16 or
128 KiB at cap 63 for batch 256. Scaled signals add 32 or 64 KiB, their
norms 2 KiB and one group another 8 or 16 KiB plus 256 bytes of scores.
These are logical buffers. Peak RSS, PyTorch temporaries and allocator
overhead are outside this accounting. The warm comparison excludes
preparation. Recorded one-time adaptive preparation, including bounds and
the original unit copy, took 18–155 ms.

Reproduce with test dependencies, the CPU formula module, and a g++
supporting `_Float16`. Recorded on b7104630, PyTorch 2.16.0+cpu, GCC 14.2.0
(`-O3 -march=native` helper, x86-64-v4 formula module), Xeon Platinum 8573C
VM, one thread pinned to CPU 3.

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests taskset -c 3 python -m bench.dictionary_timed
python -m unittest bench.test_dictionary_timed bench.test_dictionary_adaptive bench.test_dictionary_rescore bench.test_dictionary_half
```
