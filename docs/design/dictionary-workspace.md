# A workspace budget for CPU matching and projection (#254 M1)

The [compact table](dictionary-compact.md) now supports a second, independent
limit for application scratch in the bench. **24 KiB sufficed for 513 real or
complex signals** at length 32. Both tested budgets produced identical IDs,
scales and projections in all 18 cases. The smaller budget requires more
passes over the table, especially for complex inputs.

## Explicit storage

Let C count the real components of a signal, 32 real or 64 complex, and
T be the number of voxels processed together. The [driver](../../bench/dictionary_workspace.py)
allocates one reusable FP32 workspace with

    bytes = 4 × (64 + T) × (C + 1).

The [CPU loop](../../bench/dictionary_compact.cpp) decodes 64 rows, keeps
64 scores, and stores T scaled signals with their best scores. After a search
it reuses decoded row space to reconstruct the chosen direction. It reads
the original signal directly to calculate the amplitude and phase and writes
the scale and projection into their output slots. The inner loop makes no
heap allocations. It uses the same FP32 scoring function as the smaller
compact benchmark.

| Signals | Budget | Tile | Scratch bytes | Table scans | Output bytes |
|---|---:|---:|---:|---:|---:|
| Real | 24 KiB | 122 | 24,552 | 5 | 69,768 |
| Real | 128 KiB | 513 | 76,164 | 1 | 69,768 |
| Complex | 24 KiB | 30 | 24,440 | 18 | 137,484 |
| Complex | 128 KiB | 440 | 131,040 | 2 | 137,484 |

The driver chooses the largest tile that fits, capped at the signal count
and 65,536. Minimum scratch is 8,580 bytes real or 16,900 bytes complex.
The workspace excludes the input, the retained dictionary, output tensors,
compiler stack and allocator overhead. Full output storage still grows
with signal count. Construction and separate validation have their own
memory costs. These limits apply to explicit data buffers during inference,
not process RSS.

## Checks

[Recorded data](data/dictionary-workspace.jsonl) cover the 16,384-row
Gaussian, decay and clustered fixtures in FP32, FP16 and BF16. Each input
concatenates the previous 256 signals with 257 new signals from seed 2.
Reference matching scores all rows after decoding the same storage format.
All labels matched that reference. Maximum absolute differences were below
1.32e-6 for scales and 1.99e-6 for projection components. The half-width
formats retain their [known label risk](dictionary-half.md) relative to
the original FP32 data.

Tests check the exact minimum and a one-byte shortfall, guard values on
both sides of the buffer, a partial row group, a partial signal tile, ties,
a zero voxel and a nonfinite input. The fixtures use contiguous CPU inputs
and the benchmark records no derivatives. The archive includes three warm
application times per configuration after a priming call. The timer includes
output allocation and excludes reusable scratch allocation.

Recorded on ef9d347e with GCC 14.2.0, PyTorch 2.16.0+cpu, one worker
pinned to CPU 3 on the Xeon Platinum 8573C VM. Run with CPU formula
support, the test dependencies and a g++ supporting `_Float16`.

```sh
OMP_NUM_THREADS=1 PYTHONPATH=src:src/tests taskset -c 3 python -m bench.dictionary_workspace
python -m unittest bench.test_dictionary_workspace bench.test_dictionary_compact bench.test_dictionary_timed
```
