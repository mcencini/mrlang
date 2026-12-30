# Compact CPU search across voxels

`CompactDictionary(atoms, values, native=True)` uses the CPU formula
module's NEAREST scorer. For **one tile of up to 512 atoms with one
to eight coefficients**, the scorer can put voxels in adjacent SIMD
lanes. Larger tables can now [merge tile scores](dictionary-cpu-large.md).
Longer signals and earlier native modules keep the [grouped search](dictionary-cpu-native.md). The default PyTorch
scorer and ordinary `mr.Dictionary` are unchanged.

## Why this helps

Grouping atoms requires a reduction across lanes to find a voxel's
winner. A short exhaustive search has enough independent voxels to
transpose that work. The CPU binding passes contiguous decoded rows
and voxel batches to the same score calculation. Each lane tracks its
own best value and index as it scans rows in order. A strict comparison
keeps the first equal row and gives a zero signal label zero. Signals
use the same power-of-two scaling and order of complex products as the
grouped native search.

Decode a tile once per call. Gather the winning directions from it
for scaling and projection, even when the image needs multiple batches.
This removes a second normalization of each selected row and avoids
packing and padding the dictionary. Normalizing complex rows was
particularly costly, so keep their FP32 lengths after rounding in
addition to the original inverse lengths used for scale. This costs
at most 2 KiB. No FP32 directions persist between calls.

The largest decoded complex tile is 32 KiB. A query batch holds at most
1,024 voxels. The scorer works on 64 voxels at a time with a fixed
4 KiB input block, per-lane scores and indices, and short vector
temporaries. Matching and differentiable projection still retain labels.
An in-place projection only needs the current batch's indices.

## Paired CPU measurement

Rebuild the CPU formula module, then run
`MRLANG_WISDOM=0 taskset -c 3 python -m bench.dictionary_cpu_lanes`.
The [driver](../../bench/dictionary_cpu_lanes.py) uses one CPU thread,
400 four-coefficient atoms, 576 voxels, two development seeds and
clean, 40 dB and 20 dB data. Start from the same eight-step CG image.
Include construction, matching, 40 steps of SENSE/FISTA with a dictionary
prior and final matching. Rotate the order of the three methods across
nine runs. Take each case's median time per method, then the median of
the six paired ratios for each atom type. Retained bytes include rate
values and layouts reached by these calls. They exclude caller-owned
inputs, temporary buffers and audit snapshots.

[Measured runs](data/dictionary-cpu-lanes.jsonl) used GCC 14.2 and
x86-64-v4 on a shared Xeon Platinum 8573C. The new path was faster
than ordinary matching in all twelve paired case medians. A second
run with other CPU tests active also favored it, by 1.36× real and
1.35× complex. Absolute times varied with load.

| Atoms | Ordinary ms | Grouped ms | Voxel lanes ms | Ordinary / lanes | Grouped / lanes | Ordinary bytes | Grouped bytes | Voxel lanes bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real | 29.68 | 44.94 | 20.80 | 1.37× | 2.22× | 72,832 | 8,000 | 8,000 |
| Complex | 31.38 | 63.98 | 20.95 | 1.55× | 3.00× | 126,848 | 11,200 | 12,800 |

## Numerical scope

Separate instrumented runs compared all 297,216 labels, 492 projected
images, initial and final scale maps, and reconstructed images byte
for byte with the previous **native compact** path. Every comparison
passed. Each timed compact reconstruction also reproduced its control's
initial and final matches and fitted image. These are measurements on
this build, with no cross-platform bitwise guarantee.

The [feedback audit](dictionary-cpu-feedback.md) still gives 820 real
and 221 complex final label differences versus compact PyTorch, out of
3,456 per type. Neither FP16 rounding nor the different native scoring
order is removed by faster execution. This remains an explicit opt-in
for workloads that tolerate those changes. The small-table results do
not establish a speedup for large dictionaries or GPU execution.
