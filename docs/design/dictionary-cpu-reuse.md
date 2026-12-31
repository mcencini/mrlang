# Reusing decoded compact dictionary rows on CPU

An earlier [native scorer](dictionary-cpu-native.md) is faster, but its
different FP32 reduction can switch labels and change an iterative fit.
The default [compact PyTorch scorer](dictionary-cpu-storage.md) now
decodes each row tile once for a group of voxel blocks. It retains the
same per-coefficient `addcmul_`, magnitude, first-maximum and strict
cross-tile comparisons. A single block uses views. Multiple blocks share
a contiguous conjugate transpose of the decoded tile. This affects the
internal compact dictionary only. Ordinary matching and the separate
`native=True` option are unchanged.

## Reconstruction replay

Run `taskset -c 2 python -m bench.dictionary_cpu_reuse` with CPU modules.
[Records](data/dictionary-cpu-reuse.jsonl) cover the two development seeds,
real and complex dictionaries, and clean, 40 and 20 dB data. Each case
uses 400 atoms with four coefficients and 576 voxels. The control restores
the PyTorch scoring loop and batch size at d5961715.

After eight shared CG iterations, run each implementation separately
through matching, 40 FISTA iterations with the dictionary prior and
another match. The instrumented runs compare bytes for every chosen index
and projected image, both fitted scale maps and the reconstructed image.
All **297,216 labels and 492 projection images** agreed, as did all scales
and final images. This tests each trajectory independently, including
the extra projection in the solver. It makes no claim of equivalence
to unrounded atoms or to different PyTorch builds.

For timings, repeat without instrumentation in old, new, new, old order,
including dictionary construction. Check each timed result against the
recorded initial and final matches and reconstruction. Average the two
times for each case, then take medians of times and paired ratios over
the six cases per row. Timings on this shared CPU are indicative.

| Atoms | Earlier ms | Reused ms | Median speedup | Range |
|---|---:|---:|---:|---:|
| Real | 283.3 | 197.1 | 1.36× | 1.21–1.70× |
| Complex | 313.0 | 203.5 | 1.62× | 1.35–1.69× |

## Working storage

Persistent bytes stay unchanged. The score block cap remains 32,768
entries. The group holds whole blocks up to 1,024 voxels and 32,768
signal coefficients. If even one block exceeds the coefficient limit,
use one original block. The experiment groups four blocks (163, 163,
163 and 87 voxels). Searching 200 rows at a time takes two row decodes
per projection, down from eight. At most one packed transpose is needed,
3,200 bytes real or 6,400 complex here. Each complex64 signal buffer now
holds up to 18,432 bytes in this case, previously 5,216. Selected rows,
scale factors and indices also grow with the batch. These are individual
buffer counts. No allocator or process peak saving is implied. The audit
alone saves additional images and labels outside the timed implementation.
