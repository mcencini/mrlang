# Sensitivity to overlapping activity in 168 development starts

Offline CPU check of the c00 archive in #412 comment 8210967555,
using the rank argument from 8199099074. Keep every observed record.
This diagnostic does not change any score or excuse a peak violation.

## Reconstruct the recorded flags

For each route intersect the recorded windows of other activity with
the whole timing interval (start plus measured milliseconds) and
each peak interval. Treat an open window as extending to the end of
the record. All 28,917 timing and 9,639 peak flags across 3,213 public
route records agree with this reconstruction. Using only the starting
timestamp misses 14 timing overlaps. These checks use the recorded
windows and cannot detect activity absent from the log.

All 168 records also pass [the cold peak checks](schedule-poll-control.md).
The watched driver peak exceeds the first reading in 43 starts. The
recorded cold peak phase begins at least 85 ms after the final public
timing timestamp.

## How much can the ordinary call's median move?

Keep unflagged readings fixed and let each flagged reading range from
zero to arbitrarily large. For a median of nine with k flagged samples,
the bounds are ranks 5−k and 5 of the sorted unflagged values when
k < 5. For three peaks use 2−k and 2 when k < 2. Otherwise the interval
is unbounded above. Apply the median to the three lower and three upper
endpoints separately to describe a **median of start medians** for C.

| Ordinary call C | Starts unbounded above | Rows unbounded above | Rows with equal endpoints |
|---|---:|---:|---:|
| Time | 8 of 168 | 0 of 56 | 39 of 56 |
| Peak | 7 of 168 | 1 of 56 | 55 of 56 |

Holding route choices fixed, the largest timing upper/lower ratio is
1.00520 (c00-27). Only c00-19 lacks an upper bound on the peak median.
These are bounds on C alone. The comparison routes and the requirement
on individual peaks are outside this calculation.

A second control also allows any start with a flagged choice to vary
freely (14 starts). This leaves four unbounded timing medians (c00-01,
09, 13, 43) and four unbounded peak medians (c00-09, 13, 19, 49).
In c00-49 all three C peak readings in start 2 were flagged and start 3
has a choice flag. The observed 450 MiB start-2 peak remains recorded.
A timing or peak flag shows an overlap, without attributing its cause.

## Reproduce

From the repository root with Git and Python only.

```sh
git fetch origin 7e2db801ace6769ebebe1b11750149f9fade3fa6
python -m bench.schedule_touch_bounds > bounds.jsonl
python -m unittest bench.test_schedule_touch_bounds
```

Each row reports three starts and their combined intervals in ms and
bytes. A null upper endpoint denotes no finite upper bound.
`with_choice` includes the second control. `late` counts timing overlaps
missed by a start-only check across all public routes.
