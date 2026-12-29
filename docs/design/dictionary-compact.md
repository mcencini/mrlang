# A one-table CPU dictionary under a retained storage budget (#254 M1)

**FP32 fits in 2.125 MiB for real rows and 4.125 MiB for complex rows**
on the existing 16,384 × 32 fixtures. The compact object keeps one copy
of the raw components plus a double norm per row. It needs no original
tensor after construction. All 1,536 FP32 labels matched native exhaustive
search. The largest relative norm errors across the six fixtures were
below 1.8e-7 for both fitted scales and projections.

## What fits

| Atoms | Stored components | Grouped raw bytes | Norm bytes | Total MiB |
|---|---|---:|---:|---:|
| Real | FP32 | 2,097,152 | 131,072 | 2.125 |
| Real | FP16 or BF16 | 1,048,576 | 131,072 | 1.125 |
| Complex | FP32 | 4,194,304 | 131,072 | 4.125 |
| Complex | FP16 or BF16 | 2,097,152 | 131,072 | 2.125 |

For comparison the [previous grouped helper](dictionary-cones.md) held
two FP32 copies in addition to the dictionary's atoms, double unit rows
and reciprocal norms. Those tensors alone took 10.125 MiB real or 20.125
MiB complex. The new object prepares one group at a time. It checks the
budget before allocating and never silently switches precision. For N
rows, C real components per row and S bytes per component, the two tensor
storages use exactly

    ceil(N / 64) × 64 × (C × S + 8) bytes.

The final partial group repeats the last row, mapped back to its original
ID. Tests inspect actual tensor storage, release the caller's tensor, and
reject a budget short by one byte.

The budget covers retained table tensors only. During construction the
source is still live alongside the new table and group conversion buffers.
The caller must release the source to realize the saving. During a match
the C++ helper holds a group of 64 normalized FP32 rows, 64 scores, one
best score per voxel and one scaled copy of the input. For 256 voxels that
is 42,240 bytes real or 83,200 complex. Python also holds the signal layout,
returned IDs, selected rows, norms, high-precision normalization temporaries
and the scale and projection outputs. These scale with batch size. The
verification process separately retains native dictionaries and references.
This accounting excludes allocator overhead and gives no peak RSS estimate.

## Accuracy and tradeoff

[Driver](../../bench/dictionary_compact.py), [CPU helper](../../bench/dictionary_compact.cpp)
and [raw results](data/dictionary-compact.jsonl). Each signal sees every row.
Decode and normalize one group in double, convert to FP32 and use the native
CPU scoring function. Keep the first original ID at equal scores. Gather
only the chosen rows for the complex amplitude and projection in PyTorch.
The driver checks all 18 cases against exhaustive native matching on the
same stored components. IDs agreed and scales and projections passed
absolute and relative tolerances of 2e-6.

Half storage changes the dictionary. Against the original FP32 inputs it
reproduced the [earlier label losses](dictionary-half.md), including 59
FP16 and 169 BF16 changes among 256 real decays. No full-precision
fallback is available once the original atoms are gone. Use the FP32
layout to avoid those losses. These fixtures provide numerical evidence,
without a guarantee for other inputs or builds.

The archive includes preparation time and three calls after warmup for
matching and projection together. The design trades repeated group
normalization for less storage and omits the native cone search. These
short samples do not establish a speed advantage. This is inference-only
bench code for 32 coefficients, finite inputs and up to 256 signals.

Run with CPU formula support, test dependencies and g++ supporting
`_Float16`. Recorded on 718dced6 with GCC 14.2.0, PyTorch 2.16.0+cpu,
one worker on CPU 3 of the Xeon Platinum 8573C VM.

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests taskset -c 3 python -m bench.dictionary_compact
python -m unittest bench.test_dictionary_compact bench.test_dictionary_timed bench.test_dictionary_half
```
