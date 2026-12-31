# Merging compact dictionary scores across CPU tiles

The opt-in `CompactDictionary(..., native=True)` now uses the existing
[voxel-lane scorer](dictionary-cpu-lanes.md) for short signals with more
than 512 atoms. The original index-only entry point remains available.
A second binding returns the same traversal's winning FP32 squared scores
along with indices. Python combines the results, replacing the winner
only for a strictly better score. Power-of-two scaling depends only on
the query, so scores from different tiles are comparable. Row order is
preserved for ties and a zero voxel takes row zero.

Signals longer than eight coefficients and native modules without the
score-returning entry point continue to use grouped search for large
tables. A single tile still uses the original binding. Ordinary
`mr.Dictionary` and the compact PyTorch scorer are unchanged.

## Storage

One query batch holds at most 1,024 voxels. Decode at most 512 search rows
at a time (32 KiB at eight complex coefficients). The input, selected
directions and projection buffers are separate, each at most 64 KiB for
that shape. Keeping tile and running winners takes two int64 indices
and two FP32 scores per voxel, at most 24 KiB plus a comparison mask.
The native traversal retains its fixed 64-voxel block. No voxel-by-atom
score matrix, packed cone table or persistent table of decoded directions
is needed. The projection gathers and decodes the final selected rows.
Large tables keep only FP16 components, original reciprocal norms in
FP32 and optional parameter values. These counts describe the main buffers,
excluding allocator overhead, inputs, outputs and audit snapshots.

## CPU replay

Rebuild the CPU formula module, then run
`MRLANG_WISDOM=0 taskset -c 2 python -m bench.dictionary_cpu_large`.
The [records](data/dictionary-cpu-large.jsonl) used one thread and GCC
14.2 targeting x86-64-v4 on a shared host.

The first eight cases replay 24 × 24 SENSE at 40 dB, two seeds, four
coefficients and two dictionary sizes. In separate instrumented runs,
198,144 labels, 328 projected images, initial and final scale maps and
the reconstructed images matched grouped native compact search byte for
byte. These comparisons cover the same rounded atoms. They establish
neither equivalence to original atoms nor cross-platform bitwise equality.

After eight common CG steps, time dictionary creation, initial matching,
40 FISTA steps and final matching. Rotate the three methods over three
timed runs. Within each case take each method's median. The median of
the four grouped-to-new ratios was **2.07× real and 1.70× complex**.
Ordinary matching was faster in seven of the eight cases. These are
small-sample measurements on a shared CPU.

| Rows | Atoms | Grouped / new, seeds 254 and 255 | Either compact path, bytes | Ordinary bytes |
|---:|---|---:|---:|---:|
| 1,025 | Real | 1.83×, 2.25× | 20,500 | 180,632 |
| 1,025 | Complex | 1.72×, 1.59× | 28,700 | 314,888 |
| 4,096 | Real | 1.89×, 2.27× | 81,920 | 707,584 |
| 4,096 | Complex | 1.69×, 1.76× | 114,688 | 1,233,920 |

The last six cases measure warm matching plus projection on 37,000
random rows of width five, with six alternating trials after warmup.
Every fit and projection matched exactly. Both compact paths retained
518,000 bytes real and 888,000 bytes complex without parameter values.
Gains were small at nine complex queries.

| Voxels | Real grouped / new ms | Complex grouped / new ms |
|---:|---:|---:|
| 9 | 9.21 / 7.33 | 40.76 / 37.42 |
| 576 | 48.27 / 22.15 | 86.74 / 57.63 |
| 1,537 | 131.90 / 58.49 | 206.62 / 139.72 |

For large tables with similar adjacent rows, see the [ordered compact
search](dictionary-cpu-ordered.md) for a bounded alternative that spends
additional storage on row lengths and group bounds.
