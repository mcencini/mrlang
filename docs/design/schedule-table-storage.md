# Storage of sample offsets in #448

At 86b0dbc9, an acquired-lines volume at 192³ stores **28,311,556 bytes**
of offsets for a list whose indexed grid needs 147,460 bytes. The factor
of about 192 comes from counting the readout length twice. This replay
uses the original code at that revision, with no sizing fix applied.

## Development replay

The probe walks `bench.groups.lines` with eight coils and the same forms
as `bench.schedule_times`. It enables CPU construction of the new table
inside the probe, leaving the minimum trailing length of 16 unchanged.
It calls the real `_records` and `_begins` functions. Each row counts
distinct tensor storage across the given product and any stand-in, keeping
the tensors alive until both have been inspected. The 20 directions at
each measured size had only the given form on this host.

Each cell gives allocated storage / indexed grid storage in bytes, per
direction. Both sampling percentages in each family gave the same sizes.

| Family | Direction | Tables | 128 measured | 192 measured | 256 inferred |
|---|---|---:|---:|---:|---:|
| Acquired lines or shot, volume | A or AH | 1 | 8,388,612 / 65,540 | 28,311,556 / 147,460 | 67,108,868 / 262,148 |
| Acquired lines, slab of 32 | A or AH | 1 | 2,097,156 / 16,388 | 4,718,596 / 24,580 | 8,388,612 / 32,772 |
| Shot, volume | N | 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Shot, slab of 32 with matrix | A or AH | 1 | 65,540 / 516 | 147,460 / 772 | 262,148 / 1,028 |
| Shot, slab of 32 with matrix | N | 2 | 131,080 / 1,032 | 294,920 / 1,544 | 524,296 / 2,056 |

At this revision `_composed._gathered` passes the product of all
`f.spatial` dimensions to `_begins`. In `_sampled.py`, `f.spatial[:f.d]`
is the grid of places and the remaining dimensions form `f.rest`.
With G indexed places and n trailing values per place the allocation is
4(Gn + 1) bytes. One int32 per indexed place plus the sentinel needs
4(G + 1). The probe checks the offsets on every reached place and the
sentinel at G. The 256 column extrapolates these formulas using the same
factor layouts. This check covers table indexing only.

## Scope of the peak

`schedule_times.Ways` constructs forms before `_peak` takes its baseline.
The factor cache keeps the offsets alive, so execution peak deltas exclude
that storage. Report persistent plan storage separately. Adding all
enumerated tables to each plan could charge duplicates or unused tables.
The probe excludes temporary construction allocations, other sample lists,
maps, allocator overhead and native workspace. It measures no GPU peak
or performance. Table creation alone does not establish that a transform
used it. The `<` and `>` name markers also occur on fully covered grids.

## Reproduce

From the checkout containing the probe, point WAY at a checkout of
86b0dbc9. Use a configured processor environment with PyTorch and run in
a separate process so the temporary CPU setting stays local.

```sh
export PYTHONPATH="$WAY/src:$WAY/src/tests:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 128 192; do python -m bench.schedule_table_storage "$n"; done
MRLANG_TEST_TABLE_STORAGE=1 python -m unittest bench.test_schedule_table_storage
```
