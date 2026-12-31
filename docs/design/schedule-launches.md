# Launch resources and scratch memory in the development tables

The passes use a higher reported peak than the handwritten route on
12 of 88 matched products once library scratch is included. Eight of
those twelve have faster passes in all three recorded timing turns.
The original PyTorch peaks alone flag none of the twelve.

Reproduce from the repository root with the five files in 7f440321.

```sh
folder=$(mktemp -d)
for name in groups-192 groups-256 launches-192 launches-256 launches-256-first
do
    git show "7f440321:bench/schedule_data/$name.jsonl" > "$folder/$name.jsonl"
done
python -m bench.schedule_launches "$folder"
```

These are development data for eight coils on an A40, libraries 8a35ccca
plus #422 at cb0e8b53. The groups headers report driver 580.196.07. The
launch headers omit the driver. Match library, card, coils, size, case,
direction and route. Normalize spacing around percentages and grid
dimensions and the article in labels such as “a volume”. Reject duplicate
keys. No forced execution IDs or numerical checks establish equivalence.

## Memory and time

The original groups peaks cover PyTorch allocations. The main launch
tables report peaks including scratch. The 256 supplement separates
PyTorch peak and retained library scratch, so add its `peak` and `lib`
once. That supplement contains nine data rows plus a header, despite the
README's count of ten. Both sizes have eleven groups without passes.
At 192 both routes also lack launch rows for partial Fourier 2 × 2
forward and adjoint. The README equates them to the regular cases.
Leave them unpaired.

| Size | Matched | PyTorch lower / equal / higher | Including scratch lower / equal / higher | Faster with higher peak |
| --- | ---: | ---: | ---: | ---: |
| 192 | 43 | 14 / 29 / 0 | 21 / 15 / 7 | 4 |
| 256 | 45 | 13 / 32 / 0 | 30 / 10 / 5 | 4 |

Lower and higher compare passes against hand at reported precision.
A faster verdict requires the slowest passes turn below the fastest
handwritten turn in the groups table. Timings and launch traces come
from separate observations. The launch table's whole time excludes
profiling, while kernel times include profiling and sum repeated
launches. Do not combine these clocks or infer exact scratch size by
subtracting measurements across tables. For example, the 192 plane
forward hand peak is 9.875 MiB in groups and 9 MiB in launches.

Five reported passes savings become penalties. On acquired lines,
slab of 32 at 25%, forward and adjoint cost an extra 45 and 29 MiB
at 192 and 40 and 12 MiB at 256. Plane forward at 192 costs an extra
9 MiB. All five have faster passes under the separated-range test.
For the opposite tradeoff, regular 2 × 2 forward and adjoint at 256
each save 192 MiB with slower passes.

## Resource coverage

Count one entry per recorded kernel and launch shape in a route row.
Positive means at least one reported spill load or store. The last three
columns count entries with unknown fields.

| Size | Route | Entries | Kernel launches | Positive | Missing spill | Missing dynamic shared | Missing blocks at once |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 192 | Hand | 212 | 1627 | 11 | 110 | 144 | 11 |
| 192 | Passes | 149 | 1904 | 9 | 0 | 0 | 1 |
| 256 | Hand | 214 | 1621 | 11 | 113 | 142 | 13 |
| 256 | Passes | 154 | 2235 | 11 | 1 | 0 | 3 |

Launch totals also include copies and clears. Keep these separate from
the kernel counts. The main tables omit static shared memory. The
supplement gives it for 22 entries but omits stack size. Retain nulls
as unknown, including the supplement's zero blocks at once for 69,760
dynamic bytes. The suggested one resident block is an interpretation.
Resource maxima in the JSON are independent observations and can come
from different kernels. They cannot establish a device limit, dynamic
spill traffic, or a cause for any timing difference.
