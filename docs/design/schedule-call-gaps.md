# What remains after #503 on the A40 development runs

The [replay](../../bench/schedule_call_gaps.py) matches the reported change
in warm plain calls within 5% of the fastest observed route. Seven cases
crossed at 192 and two at 256, with no crossings the other way. One trial
per arm leaves run-to-run effects unresolved.

| First obstacle | 192 before | 192 after | 256 before | 256 after |
|---|---:|---:|---:|---:|
| Pass | 31 | 38 | 34 | 36 |
| Plain peak over cap | 2 | 2 | 4 | 4 |
| Chosen route passes when forced | 10 | 4 | 6 | 4 |
| Another tried route passes | 2 | 1 | 0 | 0 |
| Only untried shortlist member passes | 0 | 0 | 0 | 0 |
| Hand reference fastest, shortlist misses | 10 | 10 | 7 | 7 |
| Generated reference fastest, shortlist misses | 1 | 1 | 5 | 5 |

For each row use the larger of measured hand and rules peaks as the strict
cap. Compare plain with the fastest eligible measured named, separate-kernel
or hand route inside that cap. Check the plain peak first, then time, then
the stages above in order. All times are medians of nine independent
evaluation turns, separate from trial values. The [archive](data/schedule-call-gaps.jsonl)
retains the original instability flags. Dropping each turn in turn and
recomputing every median and the reference changes none of the eight call
or six generated coverage failures after #503 to passes. This sensitivity
check says nothing about variation across fresh processes.

The hand category after #503 consists entirely of shots. I count ten at
192 (zero-based 32, 34–41, 43), one more than in the issue summary.
Even the fastest observed in-budget alternative to hand misses 5% on all
ten. These compare the plain product in the experiment, which can differ
from a deployed shot call.

## Time available to the call path

For the selected route by name, the allowed increment is 1.05 times the
best time minus the selected time. The required reduction is the plain time
minus 1.05 times the best. These are elapsed-time gaps in microseconds.
Separate encodings and asynchronous overlap preclude identifying the whole
difference as CPU dispatch time.

| Size | Operation | Allowed increment (µs) | Required reduction (µs) |
|---|---|---:|---:|
| 192 | plane A | 6.88 | 4.58 |
| 192 | off-grid plane A | 8.86 | 5.08 |
| 192 | off-grid plane AH | 10.49 | 8.49 |
| 192 | off-grid plane N | 8.90 | 14.37 |
| 256 | plane N | 13.13 | 3.17 |
| 256 | plane A | 9.92 | 3.02 |
| 256 | off-grid plane A | 12.91 | 1.52 |
| 256 | off-grid plane N | 3.73 | 21.47 |

A 10 µs reduction would cross six of these thresholds at fixed route and
reference. Both off-grid normals would still miss. At 192, plane N is a
different problem. The trial picked separate kernels (265 µs by name)
over the tried four-plane route (249 µs), already outside 5% before the
plain call's extra 22 µs.

## Distinguishing admission from ordering

All six missed generated winners after #503 were eligible with no production
prediction recorded, despite having a forced score. This alone does not
identify which gate excluded them. Five have **zero** measured headroom.
At 256, regular 2×2 A, partial Fourier A, regular 3×2 AH and 25% acquired
volume A rank first by forced score after filtering generated routes by
actual peak. The last has 65,372,160 bytes spare. Check admission and
trial inclusion separately in the memory change.

Partial Fourier N at both sizes ranks **fifth**. Four launch counts of
the same folded sequence precede the winner with picks around the round
trip. Best shortlisted versus observed best is 3.54 versus 2.83 ms at 192
and 7.01 versus 6.65 ms at 256. Simply admitting the winner and taking
the first two generated scores could still miss it.

As an offline diagnostic, reserve the separate-kernels slot wherever it
was present. Fill the existing generated slots from measured in-budget
routes by forced score, ties by name. A second replay takes one per
sequence (everything before the last slash) first, then backfills in score
order. Count a shortlist if any member meets the target. The 45 nonempty
shortlists per arm are defined by the trace, independently of any published
45-case subset.

| Size and arm | Recorded | Score | Distinct sequences |
|---|---:|---:|---:|
| 192 before | 33 | 33 | 33 |
| 192 after | 33 | 33 | 33 |
| 256 before | 30 | 36 | 37 |
| 256 after | 30 | 34 | 35 |

Distinct sequences recover partial Fourier N at both sizes but lose plane N
at 192 by displacing the profitable alternative traversal of one sequence.
Keep both as controls for any change to slot allocation. Actual peaks
are hindsight information. This tests coverage at bounded shortlist width,
without predicting selection, cold costs or end-to-end gains.

## Reproduce

Only four pinned development files are read, without a checkout of the
source archive. No device or third-party runtime is needed.

```sh
git fetch origin bbd3c2c69e1df08401d64e05f377c63962efb04a
python -m bench.schedule_call_gaps > /tmp/gaps.jsonl
cmp /tmp/gaps.jsonl docs/design/data/schedule-call-gaps.jsonl
python -m unittest bench.test_schedule_call_gaps
```
