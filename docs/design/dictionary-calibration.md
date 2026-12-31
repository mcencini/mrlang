# CPU memory during public dictionary calibration

When a full dictionary is already too large to keep, `mr.tune_dictionary`
can compare against the original labels without preparing that dictionary.
On the [rotating decay example](dictionary-memory.md), this cut peak
resident memory by **94.65 MiB** and observed peak live tensor storage
by **79.2%** under the compact-only retained budget. The uncapped
control still timed ordinary matching and showed no comparable reduction.

## What changes during selection

The [tuner](../../src/mrlang/_tune_dictionary.py) first computes a lower
bound on ordinary retained storage. Include the backing allocation of the
source atoms, a private double-precision copy, one double reciprocal per
row and any separate storage for values. Count shared storage once.
If the bound fits, still build and measure the ordinary candidate.
Its native tables can exceed the remaining room.

If that lower bound exceeds the retained budget, skip timing ordinary
matching whenever possible. A required label or parameter comparison
still uses the ordinary scoring rule. If no other candidate can fit,
skip scoring altogether. Otherwise, when the tiled reference succeeds,
`plan.rejected["ordinary"]` reports the lower bound and tiled reference.
There is no ordinary timing in `plan.trials`. Reference work is charged
to `plan.tuning_ns`. Existing explicit error limits, projection-only
requests and no-comparison permission at `max_label_change=1` still apply.

For each batch of up to 1,024 voxels, visit the original atoms in
512-row tiles. Normalize a private conversion in double precision,
round the unit directions once to the native single-precision input,
and call the existing exhaustive CPU NEAREST scorer. Use its squared
winning scores across tiles. Only a strictly better score replaces
the incumbent, so equal scores retain the first row and zeros select
row zero. Save an int32 label per voxel for comparing the candidates.
Never score the reference against the rounded FP16 codes. No array
of all row-by-voxel correlations is needed.

This route covers contiguous float32 or complex64 CPU atoms with 32
through 2²⁴ rows and up to 64 coefficients. The example may have a
different coefficient axis or strided layout. A contiguous copy of
that example may be needed. Validation of contiguous inputs and outputs
runs in blocks of at most 65,536 elements.

Short or unsupported tables, strided atom rows, older libraries and
extreme magnitudes use full ordinary comparison. In particular,
let B be the square root of the largest finite float32. Require signal
magnitudes at most B / (8 K) and atom lengths at least 1 / B. This
leaves headroom for K-term complex dot products and for multiplying
by the reciprocal atom length or by a unit direction. Outside those
bounds the ordinary trial still checks the actual scales and projections
for overflow. A zero atom raises. A retained budget gives **no guarantee**
on calibration peak, future predictions or accuracy away from the example.

## Fresh-process comparison

The [measurement driver](../../bench/dictionary_calibration.py) uses
16,384 complex64 decays of length 32 and 4,096 noisy complex64 queries.
Call `tune_dictionary` with one match, one projection and
`max_label_change=0.25`. The two input arrays occupy 5,242,880 bytes.
The tight cap is 2,162,688 retained bytes. These measurements isolate
the change in reference preparation with the ordinary and compact
candidates from revision `38c2b550`, before additional refinement
candidates. Every uninstrumented run selected the compact table and
its labels differed from the ordinary reference at two voxels.

| Reference | Cap | Live tensor bytes | Initial / peak RSS MiB | Calibration ms |
|---|---|---:|---:|---:|
| Previous | None | 48,839,384 | 173.85 / 295.32 | 4,016 |
| Tiled enabled | None | 48,839,384 | 173.81 / 295.16 | 6,394 |
| Previous | Tight | 48,839,384 | 173.84 / 295.32 | 3,538 |
| Tiled enabled | Tight | 10,158,336 | 173.69 / 200.66 | 2,082 |

[Raw records](data/dictionary-calibration.jsonl) cover separate fresh
Linux children forked after fixture creation and allocator trimming.
One child measures elapsed time and process high-water RSS through
calibration, with the selected plan live. Another tracks unique CPU
tensor storage at PyTorch operation boundaries by weak storage reference,
including the inputs and excluding symbolic equation placeholders.
This excludes library scratch and allocations internal to a single
operation. Instrumentation can alter selection timings, including which
candidate wins. RSS includes the interpreter, native modules, allocator
caches and first-use overhead. These one-thread observations on a shared
host support a memory comparison. They cannot establish a speedup.

[Tests](../../src/tests/test_dictionary_calibration.py) check every label
against full matching for real, complex, zero, duplicate and near-tied
inputs, including partial tiles. They check simultaneous and independent
parameter and label thresholds, projection-only use, fallback and
preservation of caller storage. The [ownership test](../../src/tests/test_dictionary_storage.py)
separately exercises an ordinary dictionary that passes the lower bound
and exceeds the cap only after native tables are prepared.

Use the CPU formula library with the grouped nearest-row entry points.
From the repository root in Bash, choose an available core.

```bash
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' MRLANG_JIT=0 MRLANG_WISDOM=0
taskset -c 4 python -m bench.dictionary_calibration
python -m pytest -q src/tests/test_{tune_dictionary,dictionary_calibration,dictionary_taken,dictionary_storage,compact_dictionary}.py
```

For the previous measurement, use the same driver by absolute path
from a clean `38c2b550` worktree, setting the three Python paths to that
worktree before starting Python.
