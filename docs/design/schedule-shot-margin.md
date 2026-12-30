# Does #719's choice transfer across motion placements?

Offline CPU analysis of the x-01 and x-02 development controls. For
each start, compare the kernel route with every forced alternative in
that record. Positive gaps favor kernels. Compare whole calls separately
from the trial of a single shot. No score or timing rule is changed.

## Stress the whole-call ranking

The trial at d5a3d192 selects kernels in both starts of both rows.
The ten entries per route are measurements under different allocation
pads. Each `call` entry is a median of nine waited whole calls. Use
three comparisons, all within a start.

* **Matched** subtracts kernel time from the fastest alternative for
  the same pad, then takes the smallest lead across pads.
* **Crossed** allows the kernel and alternative pads to differ. For
  each kernel pad compare with the fastest alternative on each of ten
  pads. These 100 comparisons reuse samples.
* **Five** gives the smallest possible median lead when each route
  keeps any five placements independently. The worst kernel median
  is its eighth ordered value and the best alternative median is the
  least third ordered value among alternatives.

| Row | Start | Single-shot trial gap, µs | Matched min, µs | Crossed min, µs | Five min, µs |
|---|---:|---:|---:|---:|---:|
| x-01 | 1 | 220.5 | 194.4 | 194.3 | 599.3 |
| x-01 | 2 | 224.9 | 220.3 | 203.3 | 627.2 |
| x-02 | 1 | 25.9 | 148.2 | 114.8 | 147.6 |
| x-02 | 2 | 25.6 | 34.0 | −30.1 | 150.2 |

Kernels win 40/40 matched and 399/400 crossed comparisons. For the
archive's `queued` field (a separate estimate combining queued and
waited calls), they win 40/40 and 400/400. The small x-02 trial
lead survives the five-placement check in both starts. In contrast,
the earlier ccdce316 trial selected passes in both x-02 starts even
though the five-placement comparison favored kernels by at least
145 µs there. The 5ba226b9 archive covers only x-01, with passes
selected twice and kernels ahead by at least 211 µs on that check.

## Address evidence

The ten output probes at d5a3d192 give only two distinct addresses per
start, split 6/4 for x-01 and 9/1 for x-02. The sequence agrees across
forced routes within each start. Even within a single probe address,
x-01's `line0 line1>` call medians span up to 0.616 and 1.731 ms in
the two starts. The placement script obtains `out_at` on an additional
call after the timed series. This label does not isolate a speed level.
To test a placement cause, record actual timed output and scratch
pointers. No addresses are compared across processes.

## Reproduce

From the repository root with Git and Python only.

```sh
git fetch origin 823d8c6a1012cc7bd5a18d3e92b72104fd611c66
python -m bench.schedule_shot_margin
python -m unittest bench.test_schedule_shot_margin
```

All program durations are milliseconds. Starts are numbered within
each archive and row in file order.
