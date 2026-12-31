# Ordered compact dictionary search on CPU (#254 M1)

For dictionaries whose adjacent rows have similar directions, try
`CompactDictionary(atoms, values, native=True, ordered=True)` from
`mrlang._compact_dictionary`. Keep the original row order and values.
This experimental option uses more memory than the [exhaustive compact
path](dictionary-cpu-large.md). It can lose time on shuffled rows,
broad groups, small query batches or one-off fits. The default stays
unchanged.

## How it works

The exhaustive path normalizes each decoded tile for every query batch
and scores every row. The ordered path saves each rounded row's FP32
length at construction. For each group of 64 consecutive rows, the
middle row serves as a representative. Its absolute real dot product
with each normalized member bounds the magnitude of the complex inner
product from below. Using the smallest of these values as the cosine
gives a conservative angular radius. Setup uses double precision for
these angles and the same outward margins as `enclosed` in
`runtime/cones_maker.h`.

Each representative is itself a candidate. Its score gives a lower
bound on the winning score. The CPU NEAREST cone test (`Search::needed`)
compares this bound and the previous panels' best score against the
reachable scores of each group. A bit mask records which voxels still
need that group. Only groups with work are widened from FP16 and
normalized. NEAREST scores their members in original order, updating
the winner only for a strict improvement. A zero query takes row zero.

The implementation checks the native decoder against each FP32 direction
produced by PyTorch during setup. If a direction differs, the unit check
fails, or the formula module lacks the new entry points, the existing
native path remains in use. The ordered option applies to more than
512 rows and at most eight coefficients. Near ties can still change
relative to the original atoms or to a different score reduction order.
The checks below compare against exhaustive native scoring on the same
rounded atoms. They give empirical evidence for these builds and inputs.

## Memory

Additional retained storage is `4N + 8 ceil(N/64)` bytes for N rows.
No full decoded copy, permutation or voxel-by-atom score array is kept.
Setup validates at most 512 rows at once. Search processes up to 1,024
voxels and 64 groups per panel. Scratch for scaled queries is at most
64 KiB. The native mask uses 8 KiB, query norms and best scores another
8 KiB, and a decoded group at most 4 KiB. These are separate from
projection buffers, inputs, outputs, allocator overhead and audit traces.

| Rows | Atoms | Ordinary bytes | Exhaustive compact bytes | Ordered compact bytes |
|---:|---|---:|---:|---:|
| 1,025 | Real | 180,632 | 20,500 | 24,736 |
| 1,025 | Complex | 314,888 | 28,700 | 32,936 |
| 4,096 | Real | 707,584 | 81,920 | 98,816 |
| 4,096 | Complex | 1,233,920 | 114,688 | 131,584 |

## CPU development replay

With a rebuilt formula module, run
`MRLANG_WISDOM=0 taskset -c 2 python -m bench.dictionary_cpu_ordered`.
The [records](data/dictionary-cpu-ordered.jsonl) concatenate the timing
lists of two runs, each with a warmup and nine rotated trials per
method. The host was a shared Xeon Platinum 8573C with one thread and
GCC 14.2 targeting x86-64-v4. These are the same eight 24 × 24 SENSE
development cases with four coefficients and 40 dB noise as the large
dictionary study. The common eight CG steps are outside the timer.
Construction, initial matching, 40 FISTA steps and final matching are
inside it. Each cell below is the median of 18 timings in milliseconds.

| Rows | Atoms | Seed | Ordinary | Exhaustive compact | Ordered compact |
|---:|---|---:|---:|---:|---:|
| 1,025 | Real | 254 | 32.95 | 39.65 | 24.39 |
| 1,025 | Real | 255 | 32.65 | 39.31 | 24.96 |
| 1,025 | Complex | 254 | 34.91 | 68.59 | 29.61 |
| 1,025 | Complex | 255 | 37.78 | 70.08 | 32.44 |
| 4,096 | Real | 254 | 34.05 | 77.95 | 27.73 |
| 4,096 | Real | 255 | 37.16 | 80.29 | 27.18 |
| 4,096 | Complex | 254 | 42.47 | 163.62 | 32.23 |
| 4,096 | Complex | 255 | 44.76 | 171.08 | 35.31 |

The median per-case speedup over ordinary matching was 1.33× real and
1.22× complex. Against exhaustive compact it was 2.22× and 3.58×.
In each replay all 198,144 labels, 328 projected images, initial and
final scales and reconstructed images matched exhaustive compact byte
for byte. The results are specific to these ordered dictionaries and CPU.

For shuffled inputs, [regrouping](dictionary-cpu-regroup.md) builds a
row index and preserves the original choice among equal scores.
