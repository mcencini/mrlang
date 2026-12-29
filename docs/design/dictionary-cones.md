# When does the CPU cone search pay for itself? (#254 M1)

The default native cone search was faster than grouped exhaustive FP32 in
47 of 48 paired warm rounds on decay and clustered signals. On random rows
grouped FP32 won all 24 warm pairs. It also won all 18 fresh-dictionary
comparisons with the default. Keep the default for repeated matching on
structured dictionaries. A grouped exact path merits further testing for
one-off calls and data where few groups can be excluded.

The [earlier timing](dictionary-timed.md) forced exhaustive search. Its
grouped FP32 control again beat that baseline in all 72 warm pairs here.
The extra comparison with the default changes which path looks useful.

## Medians in milliseconds per 256 signals

Fresh includes creating a dictionary from existing atoms, layout preparation
and the first match, after priming the process. Warm uses a prepared table.
All paths return both integer labels and complex or real fitted scales.

| Atoms | Warm default | Warm forced | Warm grouped | Fresh default | Fresh forced | Fresh grouped |
|---|---:|---:|---:|---:|---:|---:|
| Real random | 8.78 | 14.58 | 5.05 | 36.2 | 61.9 | 12.1 |
| Real decay | 1.36 | 12.45 | 5.09 | 53.5 | 53.6 | 12.0 |
| Real cluster | 2.66 | 14.21 | 4.87 | 26.6 | 44.4 | 9.1 |
| Complex random | 50.47 | 72.50 | 20.24 | 114.3 | 152.2 | 41.7 |
| Complex decay | 3.08 | 47.33 | 11.32 | 66.3 | 106.1 | 29.1 |
| Complex cluster | 5.28 | 46.49 | 12.05 | 74.7 | 98.5 | 28.5 |

For example, real decays cost about 41.5 ms more to start with cones, then
save 3.73 ms per further match. Adding the first-use median to repeated warm
medians puts the crossover around 13 calls for real decay and 6 for complex
decay. These are rough estimates on a shared VM. The benchmark did not time
those sequences or measure the fraction of groups pruned.

## Checks and reproducibility

[Driver](../../bench/dictionary_cones.py) and [raw samples](data/dictionary-cones.jsonl).
Reuse the 16,384 × 32 synthetic fixtures and the grouped FP32 helper from
the earlier timing. The helper scores all 256 signals against each group of
64 rows in original ID order. It computes scales in PyTorch. The two native
paths call `Dictionary.match` on a shared dictionary for warm timings.
The driver checks the value sent by `_formula._told` for the nearest-row
table. With the default, `turns_row = 0` selects cones in
`runtime/cpu/formula.cpp`. Setting `Nearest.whole = 1` sends 1 to force
every group. Both native paths pay for cone preparation on fresh objects.

For each fixture the three fresh rounds rotate which path goes first.
After a separate warmup, the 12 warm rounds use every ordering twice,
shuffled with seed 519. Validation is outside the timers. All labels matched
forced exhaustive FP32. The native scales agreed exactly. Maximum absolute
grouped scale difference was below 7.16e-7.

One prepared native table uses 2,206,208 bytes real or 4,344,320 complex.
The grouped table alone uses 2 or 4 MiB. The helper also retains a separate
FP32 unit copy of the same size, in addition to the dictionary's atoms,
double unit rows and reciprocal norms. These figures describe individual
buffers. No peak memory or device claim.

Recorded on b730c0be, CPU 3 on the same Xeon Platinum 8573C VM, one
worker, GCC 14.2.0 and PyTorch 2.16.0+cpu. With CPU formula support and
the test dependencies available, run

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests taskset -c 3 python -m bench.dictionary_cones
python -m unittest bench.test_dictionary_cones bench.test_dictionary_timed bench.test_dictionary_adaptive
```
