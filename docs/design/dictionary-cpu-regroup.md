# Regrouping shuffled compact dictionaries on CPU (#254 M1)

Use `CompactDictionary(atoms, values, native=True, regroup=True)` from
`mrlang._compact_dictionary` when similar atoms need not be adjacent.
For adjacent similar rows, [ordered search](dictionary-cpu-ordered.md)
avoids the permutation. Both are opt-in. The existing exhaustive native
path remains available for one-off matches and diffuse dictionaries.

## What changes

For more than 512 rows of up to eight coefficients, recursively split
the row indices at a median along the widest real component of the
normalized FP16 codes. Align the split with 64-row groups. This reads
individual half components and rearranges only an int32 index. The
grouping heuristic can miss neighbours with different signs or phases.
Its quality affects how much work the cone test can skip.

Sort each leaf by original row number. Choose a representative that
maximizes its real dot product with the sum of the group's decoded
directions. Since these are unit vectors up to rounding, this picks
a row close to the group mean. Bound angular distance using the
magnitude of the complex inner product for complex rows. Keep the
same outward margins, decoder validation and CPU NEAREST score as
ordered search. The representative's score is a lower bound because
it comes from an actual row.

Inside a group the first maximum has the smallest original index.
Across groups and panels compare equal scores by original index,
even when the earliest input row is visited last. A zero query still
returns row zero. Original indices address the codes, normalization
lengths, scales and parameter values, including in projection derivatives.
An older module lacking the indexed entry points uses exhaustive native
search. No user ordering or atom values are changed.

The index adds four bytes per row and a float32 representative offset
per group beyond ordered search. The additional retained storage over
exhaustive compact is therefore `8N + 12 ceil(N/64)` bytes. Setup gathers
at most 512 codes at a time for validation. The query scratch and
active masks have the same limits as ordered search. The table counts
retained tensor storage, including values, and excludes construction
temporaries, audit snapshots, allocator overhead and query workspace.

| Rows | Atoms | Ordinary bytes | Exhaustive compact bytes | Regrouped bytes |
|---:|---|---:|---:|---:|
| 1,025 | Real | 180,632 | 20,500 | 28,904 |
| 1,025 | Complex | 314,888 | 28,700 | 37,104 |
| 4,096 | Real | 707,584 | 81,920 | 115,456 |
| 4,096 | Complex | 1,233,920 | 114,688 | 148,224 |

## CPU development replay

Run `MRLANG_WISDOM=0 taskset -c 2 python -m bench.dictionary_cpu_ordered --shuffle`
with the rebuilt CPU formula module. [Recorded trials](data/dictionary-cpu-regroup.jsonl)
combine two runs of nine rotated trials per case after warmup. The
host was a shared Xeon Platinum 8573C, one thread, GCC 14.2 x86-64-v4.
Each method sees the same seeded permutation of the atom and parameter
rows of the 24 × 24 SENSE fixture with four coefficients and 40 dB noise.
Shuffle and the common eight CG steps precede timing. Timings include
construction, regrouping where selected, initial matching, 40 FISTA
iterations and final matching. Entries are median milliseconds.

| Rows | Atoms | Seed | Ordinary | Exhaustive compact | Regrouped |
|---:|---|---:|---:|---:|---:|
| 1,025 | Real | 254 | 31.20 | 36.95 | 25.21 |
| 1,025 | Real | 255 | 32.71 | 37.18 | 24.61 |
| 1,025 | Complex | 254 | 32.47 | 67.14 | 30.24 |
| 1,025 | Complex | 255 | 34.28 | 70.15 | 30.76 |
| 4,096 | Real | 254 | 34.25 | 73.52 | 28.54 |
| 4,096 | Real | 255 | 33.41 | 76.86 | 28.53 |
| 4,096 | Complex | 254 | 37.57 | 158.82 | 35.01 |
| 4,096 | Complex | 255 | 40.14 | 154.23 | 33.43 |

Median per-case speedup over ordinary matching was 1.22× real and
1.09× complex. Over exhaustive compact the ratios were 2.04× and
3.41×. Each replay matched exhaustive compact byte for byte on
198,144 labels, 328 projected images, initial and final parameter and
scale maps, and final images. These are shuffled versions of smooth
dictionaries. The small timing margins in some cases warrant measuring
on the target CPU. No equivalence to unrounded FP32 atoms is implied.
