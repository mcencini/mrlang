# Lossless host retention of dictionary search rows (#254)

For a 300,000-row, five-coefficient real dictionary, retained CPU
table storage after matching and projection fell from 54,136,960 to
48,136,960 bytes. This changes the **host source of the search table**.
The scoring arithmetic, native table layout and application kernels
are unchanged. No accuracy policy or new kernel entry is required.

## Why the conversion is exact

The formula reader represents row coefficients as doubles. The native
cone builder reads doubles even when it emits a single-precision table.
In a single-precision dictionary match the normalized atoms have
already been cast to the image precision before the reader widens them.
The reader also handles equations with genuinely wider coefficients.

After the first native build, [Nearest](../../src/mrlang/_equation.py)
tries retaining its source as FP32 for single-precision scoring only.
Compare every bit of each original double to the widened candidate,
in chunks of about 65,536 components. Keep the original on any
difference, if a candidate is subnormal in FP32, or if the optional
copy runs out of memory. This protects signed zeros and avoids relying
on a future denormal mode. A different device or layout still gets
a contiguous double array at the existing builder interface. A cache
hit needs no conversion. Double-precision scoring keeps the wide rows.

The dictionary's atoms, normalized wide rows, inverse norms, selected
row tables and packed search structures retain their existing formats.
Matching, projection and differentiation still share equivalent tables
through the existing formula cache. Lossy input storage, such as the
[FP16 reconstruction experiment](dictionary-reconstruction.md), needs
separate opt-in semantics and numerical validation.

## CPU measurements

[Raw rows](data/dictionary-storage.jsonl) cover random real and complex
atoms and 64 complex signals. The [driver](../../src/tests/bench_dictionary_storage.py)
alternates the original and compact representations in ABBA order.
Each run constructs a fresh dictionary and measures one match and
projection, then repeats the pair. Every index, scale and projected
value matched exactly. Times below are means of the two runs per mode.

| Atoms × coefficients | Retained bytes before → after | First pair ms | Warm pair ms |
|---|---:|---:|---:|
| 37,000 × 5 real | 6,681,056 → 5,941,056 | 467 → 343 | 3.90 → 8.49 |
| 37,000 × 10 complex | 27,742,656 → 24,782,656 | 1,128 → 876 | 17.09 → 19.68 |
| 300,000 × 5 real | 54,136,960 → 48,136,960 | 4,772 → 3,358 | 7.80 → 4.62 |

Count unique tensor storage for the input atoms, normalized rows,
inverse norms and all source and prepared tables reached by both
equations. This excludes signals, results, formula programs and
temporary buffers. The optional conversion itself needs the new FP32
copy alongside the old source and verification scratch. Preparing an
additional layout widens the source temporarily. Linux process peak
RSS reached 374,496 KiB across both modes, including setup and caches.
The timings vary widely. No latency or peak RSS improvement is claimed.

[Tests](../../src/tests/test_dictionary_storage.py) cover signed zero,
underflow, overflow, inexact values in a final partial chunk, simulated
allocation failure, real and complex rows, tied labels, double scoring
and a second layout prepared by the same CPU builder.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 2 python src/tests/bench_dictionary_storage.py
python -m pytest -q src/tests/test_dictionary_storage.py src/tests/test_dictionary.py -k 'not card and not cuda'
```
