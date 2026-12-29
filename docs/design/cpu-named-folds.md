# CPU ways through six folded Sense products

For the shifted 66×128×128 normal, the fastest named plan took **141.17 ms**
against the first listed plan's **291.30 ms**. Its declared workspace rose
from 2,112 to 14,080 KiB. A third way used 5,632 KiB for 141.79 ms.
These are development measurements with one CPU worker.

## Results

The [six records](data/cpu-named-folds.jsonl) include each full name,
refusal reason, image error, workspace and sample. The table abbreviates
names to the CPU execution method. Gap divides the selected median by
the minimum median and subtracts one. The paired column takes the median
of best/selected within each round and gives the median absolute deviation
in parentheses. Workspace is the plan's complex64 work array in KiB.
It excludes other live tensors, FFT allocations and runtime caches.

| Product | Runnable + refused | Selected ms | Best ms | Gap | Paired (MAD) | Work KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| split | 8 + 5 | strips 291.30 | parts 141.17 | 106.4% | 0.500 (0.003) | 2112 → 14080 |
| together | 5 + 7 | passes 55.89 | passes 55.89 | 0.0% | 1.000 (0.000) | 0 → 0 |
| pf48 | 9 + 4 | strips 28.25 | slabs 25.04 | 12.8% | 0.847 (0.042) | 288 → 288 |
| pf96 | 9 + 4 | strips 161.12 | strips 152.97 | 5.3% | 0.963 (0.017) | 800 → 800 |
| plane256 | 3 + 3 | folds 21.26 | passes 20.35 | 4.5% | 0.975 (0.125) | 128 → 128 |
| plane512 | 3 + 3 | folds 74.51 | folds 74.51 | 0.0% | 1.000 (0.000) | 512 → 512 |

The split product can combine its middle reduction and expansion into
one `fold` or retain two `pick` passes. With `strips` fixed, retaining
both took 165.66 ms versus 291.30 ms. With the combined middle fixed,
changing just the CPU method to `folds` took 155.62 ms. The two-pick
version with `parts` had the lowest median, closely followed by the
same passes with `passes`. Keep both the order of work and the way
workers traverse it in the comparison. The [earlier stage trace](cpu-split.md)
studied a single implementation and cannot assign these differences to
a particular stage.

The explicit control's single `fold` won with no declared work array.
Both PF products selected `round1 / strips`. PF48 kept `round1` and
used `slabs` for its lowest median. PF96 instead kept `strips` and
separated the transforms into two line passes. On the planes all three
runnable ways use the same pass sequence. At 256² the paired difference
was smaller than its scatter. At 512² the first name had the lowest median.

## Repeat with a different order

A [second process](data/cpu-named-folds-repeat.jsonl) with shuffle seed
913 confirmed the large gap on the shifted normal. The first listed
way took 267.62 ms. The lowest median was again for `parts`, this time
with the combined middle, at 142.31 ms (88.1% gap, paired ratio 0.567,
MAD 0.035). The initial winner took 155.87 ms and the two-pick version
with `passes` took 150.48 ms. These observations support testing a
different traversal before settling on a middle pass sequence.

For all six products and the repeat, the unnamed native plan matched the
first runnable name on parts, passes, estimated launches, moved bytes and
workspace. These fields uniquely distinguish the first plan among the
listed ways on the four normals. On both planes, `folds` and `passes`
share them. Selected here always means the first runnable name. The
unnamed handle was not timed, so agreement of these fields alone cannot
verify identical internal grouping or timing.

## Reproduction and limits

Use the processor test library built from 772e5a5e and the matching
Python sources with a CPU runtime. The archived runs used torch
2.16.0+cpu, oneMKL and eight coils. Set `LIB` to the test library path.

```sh
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MRLANG_JIT=0 MRLANG_WISDOM=0 MRLANG_SHORT=1
for key in plane256 split pf48 pf96 together plane512; do
  python -m bench.schedule_named_folds "$key" --library "$LIB"
done
python -m bench.schedule_named_folds split --library "$LIB" --order-seed 913
python -m unittest bench.test_schedule_named_folds
```

The two 66×128×128 grids acquire 1,408 samples each. The shifted grid
lowers to factors [3, 2] and [2, 3], the explicit control to [6] both
ways. Each is a different operator with its own reference. The other
four products fold by four both ways. PF48 and PF96 are normals with
explicit masks retaining the first three quarters of the second axis.
The planes are adjoints with explicit masks.

Each case uses a fresh process. The independent complex128 reference
computes the centered full FFTs coil by coil. Each enumerated and
individually requested plan runs with both overwrite and addition to
nonzero output. Across 37 runnable plans the maximum absolute difference
divided by the maximum absolute reference value stayed below 2.32e-7.
The API returned reasons for 26 unavailable names.
Timing covers overwrite on the enumerated native plans
after two warmup rounds. Seven rounds shuffle their order with seed
412. Other single-worker jobs could overlap. No listed kernel was timed
in these rounds. The comparison covers choices exposed by this library
and does not establish a production timing or peak memory guarantee.
