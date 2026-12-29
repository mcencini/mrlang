# Workspace and peak memory in the A40 development runs

Run `python -m bench.schedule_work_caps` with each gzipped export from
a7a5eec6 on standard input. The digest check pins the source records.
Exclude rows with incomplete comparisons or any measured peak below the
declared work. The three exports overlap and belong to different runs.

For each row count one miss if any eligible plan passes the workspace
screen and exceeds the larger measured peak of hand and rules. Repeat
with a 1% allowance on that peak. The first screen admits up to the
rules workspace W. The second admits up to W + max(32 MiB, floor(W/100)).
It isolates the padding term of #457 at 59923815. Available memory,
separate kernel estimates, shortlisting, wisdom and cold trials are
outside this comparison. These counts describe possible admissions,
not winners or a measurement of the new branch.

| Export | Usable rows | W strict | W +1% | Padded strict | Padded +1% |
|---|---:|---:|---:|---:|---:|
| #448 192 | 44 | 0 | 0 | 7 | 6 |
| #440 256 | 44 | 0 | 0 | 8 | 8 |
| #448 256 partial | 32 | 2 | 2 | 9 | 9 |

Both misses at W had exactly the same declared work as the rules.
In slices with basis 4 N, two 64 MiB plans peaked at 130 and 370 MiB.
In alike readout last N, two 128 MiB plans peaked at 258 and 498 MiB
(hand 260 MiB). A workspace threshold alone cannot separate either
pair. Record actual peaks separately from the estimate. The common
240 MiB difference does not identify which allocation caused it.

## What the 240 MiB difference measures

Run `python -m bench.schedule_peak_parts` on each of the same three
compressed exports. In each usable row compare an eligible plan with the
lowest peak at **the same declared work**. Ignore singletons. Three plans
exceeded their peers by more than 32 MiB. The neighboring columns use
each neighbor's own equal-work peers. Units are MiB, in eligible export
order, which need not be the order of timed rounds.

| Export and normal | Previous excess | Excess | Next excess |
|---|---:|---:|---:|
| #440 256 alike, last, basis of 4 | 14.3125 | 252.0625 | 0 |
| #448 256 partial slices, basis of 4 | 14.3125 | 240 | 0 |
| #448 256 partial alike, readout last | 14.3125 | 240 | 0 |

The previous plans used launches 4, 8 and 8 respectively. The affected
plans used launches 8, images and launches 1. In readout last the same
printed sequence of passes with launches 1 had peaks of 498 and 258 MiB
in the short and given forms. The preceding 14.3125 MiB also occurred
without a large spike in readout first. These observations motivate
varying the preceding plan in a repeat. They do not prove carryover.

The archive has no source commit in the run record or per-allocator
measurements. For comparison, at 12dc1d1c the named non-plane paths in
`runtime/cuda/lines/any.cu` request scratch from slot zero using
`held(keep)`. For ordinary calls without accumulation, this corresponds
to the non-plane estimate in `takes()`. The support library also allocates
transform tables, which the scratch counter excludes. The inspected
source cannot be identified as the exact historical binary.

In `bench/schedule_times.py`, the reported peak is the incremental PyTorch
high-water mark plus the positive part of the drop in **device-wide** free
memory after subtracting the change in PyTorch reservations. A driver or
another process can change the second term. Conversely, scratch released
before the end snapshot can be invisible. Neither plan attribution nor
the simultaneous peak of all allocations can be recovered from this sum.

For a separate diagnostic on one isolated development card, call
`y, reading = bench.schedule_peak_parts.measure(made._apply_native, x)`
on each member of a pair and verify each output. Repeat in both orders
and with the preceding plan omitted. Retain all readings. Compare
`torch_peak`, `line_delta`, and `cached_delta` first. The signed
`unexplained` remainder includes untracked library and device activity.
If only that term jumps, a process-level allocation trace is needed to
identify its owner. The diagnostic has CPU simulation tests only. It
does not adjust any historical peak, runner or admission decision.

## Comparing matching names on two builds

Run `python -m bench.schedule_peak_pairs first.gz second.gz` with the
#440 256 and #448 partial 256 archives from a7a5eec6, respectively.
Match the case, label, run metadata except build, exact plan name and
declared work. As above, omit invalid and uncertain rows. A common name
does not establish that the generated binary or the card state was identical.

Of 304 matches, 292 have identical peaks. Only two absolute differences
exceed 32 MiB. Both have the same eligible predecessor name across builds.

| Normal | Work MiB | #440 peak MiB | #448 peak MiB |
|---|---:|---:|---:|
| Alike readout last, short, launches 1 | 128 | 258 | 498 |
| Alike last with basis 4, given, launches 8 | 4096 | 4862.0625 | 4610 |

The 240 MiB change and the 252.0625 MiB change go in opposite directions.
The other 240 MiB event (slices, images) has no exact match in #440.
This evidence rules out an invariant surcharge for the two matched
printed names across these runs. It cannot establish which allocation
changed. The first-call planning issue in #504 concerns a separate path.
These records were for named ways after a warmup.

For a separate development experiment on a single isolated card, use
`replay(event, runs, x, reference)` from the same module. Pass one
reported event, a mapping from its two exact names to prepared
`_apply_native` methods, the input and the handwritten output from that
case. The three pairs are predecessor then target, target then predecessor,
and target twice. Their positions rotate over three rounds. Keep the
per-call readings and build identifier. Compare the second target of
the control pair to the target immediately after its predecessor.
The warmup in each meter call remains part of this test. Any missing
name or incorrect image stops the comparison. The ordering was tested
on CPU with a simulated meter only. No new card readings enter this table.

## Separating process usage from device-wide readings

For a separate diagnostic repeat with `nvidia-ml-py` available, a single
visible whole GPU and matching process IDs in Python and the driver:

```python
from bench.schedule_peak_pairs import replay
from bench.schedule_process_meter import process_meter

with process_meter() as meter:
    readings = replay(event, runs, x, reference, meter=meter)
```

The device is selected by UUID. The snapshots retain aggregate bytes
for the caller and for other compute processes. No PID list is recorded.
The existing peak formula and the signed driver and allocator deltas
are unchanged. When the driver supplies both snapshots, the signed
remainder from #500 splits into three quantities.

* `own_unexplained` is this process's memory change less its PyTorch
  reservation, line scratch and native cache changes.
* `other_compute_delta` is the net change among other compute processes.
* `device_unexplained` is the driver change less both process totals.

A missing caller PID or unavailable byte count leaves the corresponding
quantity unknown. Driver query errors stop the diagnostic. Snapshot reads
are sequential and may be stale. Changes between reads, graphics contexts,
shared allocations and driver accounting can all affect the remainder.
These are endpoint differences. A transient allocation can disappear
before the second snapshot. An allocation trace is still needed for
ownership of short-lived peaks. The process split was tested with
simulated counters, including three distinct sources of the same apparent
240 MiB increase. No historical reading was reclassified.

## Preparing the matched 240 MiB pair

From the repository root, extract the two development exports and check the
event on CPU. This reads the pinned archives without preparing any operator.

```sh
git show a7a5eec6:bench/schedule_data/schedules-256.jsonl.gz > first.gz
git show a7a5eec6:bench/schedule_data/schedules-256-chosen.jsonl.gz > second.gz
python -m bench.schedule_peak_run first.gz second.gz
```

For the separate isolated A40 measurement only, add `--measure` in a fresh
process with wisdom disabled and one visible A40. Save standard output as
JSON. The runner constructs the original development group, checks its
ordinal, label, two plan names and target workspace, and compares against
the handwritten result. A renamed or missing plan stops the run. The report
contains the current native build identifier, all 18 observations, and
three paired differences. These are measurements of the current build.
Even unchanged plan names and workspace sizes cannot identify a historical
allocation without its original counters.

## Can a workspace limit also retain fast feasible plans?

Run `python -m bench.schedule_headroom < export.jsonl.gz` for each of the
three pinned development exports above. Exclude the same uncertain and
invalid rows. Use the larger measured peak of hand and rules as cap.
The time of each generated plan is its median of nine recorded rounds.

Each cell gives **misses / over-budget admissions** in rows. A miss means
the workspace screen excludes *every* feasible generated plan within 5%
of the fastest feasible generated plan. An admission means at least one
plan with measured peak above cap passes the screen. A plan admitted to
a pool need not win. The exports overlap and are reported separately.

| Export | Rows | W | W + card padding | W + old padding | W + measured spare |
|---|---:|---:|---:|---:|---:|
| #448 192 | 44 | 3 / 0 | 3 / 1 | 3 / 7 | 0 / 0 |
| #440 256 | 44 | 7 / 0 | 7 / 0 | 5 / 8 | 0 / 0 |
| #448 256 partial | 32 | 1 / 2 | 1 / 2 | 1 / 9 | 0 / 2 |

W is declared workspace of the rules plan. Padding is the greater of
floor(W/100) and 2 MiB for the card at ef9d347e or 32 MiB for the older
screen. This isolates the rules term. The exports do not tell us the
separate-kernel workspace estimate or available device memory, so these
counts cannot be read as actual runtime exclusions.

Measured spare is cap minus the observed rules peak. This retrospective
comparison assumes each additional byte of work costs one byte of peak.
It recovers coverage here, without the broad admissions of the old pad.
For acquired lines at 25%, forward, #440 256, the rules plan declares
167,555,072 bytes. Near-best coverage needs 335,110,144. The historical
spare gives a limit of 400,699,392, below the first over-budget plan at
670,220,288. Compare a same-call estimate of the separate kernels' live
buffers with these intervals before changing the planner.

The two remaining admissions are exactly the two 240 MiB anomalies.
For slices with basis 4 the minimum near-best work and minimum unsafe
work both equal 64 MiB (peaks 130 and 370 MiB). **No single workspace
threshold can meet both objectives on this row.** For alike readout last,
2 MiB suffices for near-best coverage, but keeping the rules plan requires
128 MiB. At 128 MiB the two observed peaks include 258 and 498 MiB against
a 260 MiB cap. Keeping the rules plan makes a threshold insufficient here
too. These observations identify where to measure individual plan peaks.
They do not identify the allocation responsible for either spike.

## When to read kernel scratch

Run `python -m bench.schedule_probe_gate < export.jsonl.gz` for one pinned
development export. This isolates the score condition proposed in #555.
Assume a separate implementation is available and enough free device
memory. Start at the rules work with the card pad from the previous
section. Trigger if the first scored candidate is outside that limit.
The alternative triggers if any of the top three names is outside, or
if either of the best two distinct pass sequences has its highest ranked
width outside. Group by the printed name before the final slash.
Ties keep archive order.

On a trigger only, allow the larger of the initial limit and W plus
measured spare. This uses historical reference and rules peaks as a
proxy. The archives do not include the separate-kernel liveness estimate,
the bytes actually returned by release_scratch or the current scores.

Cells give **probes / missed rows / rows admitting an over-budget plan**.
Misses and admissions have the definitions above. Counts concern pool
coverage, before a shortlist or timing trial.

| Export | Rows | First | Top three names | Two sequences | Any excluded |
|---|---:|---:|---:|---:|---:|
| #448 192 | 44 | 29 / 1 / 1 | 31 / 1 / 1 | 35 / 0 / 1 | 38 / 0 / 1 |
| #440 256 | 44 | 28 / 0 / 0 | 31 / 0 / 0 | 37 / 0 / 0 | 39 / 0 / 0 |
| #448 256 partial | 32 | 18 / 0 / 2 | 24 / 0 / 2 | 24 / 0 / 2 | 27 / 0 / 2 |

At 192, regular 2 × 2 partial Fourier N, four widths of a zero-work plan
lead the score. Its fastest recorded time is 3.571 ms. The next sequence
has an eight-launch way at 2.834 ms over the cap and a four-launch way
at 3.254 ms under it. The latter is recovered by the second sequence
trigger. That costs six extra probes across this export. The extra probes
buy no additional coverage in the two 256 exports. Measure first-call
cost before broadening the trigger.

Both 240 MiB anomalies are already admitted before a probe. The first
score triggers for slices with basis 4 and skips alike readout last.
Neither probe outcome can separate equal work with different peaks.
Keep individual peak checks separate from the decision to read scratch.

## The separate slices anomaly

The [A40 repeat](https://github.com/mcencini/mrlang/issues/412#issuecomment-8193219950)
of the matched readout-last event reported 258 MiB in every order on
both tested builds. The other repeated event was the 252 MiB difference
for readout last with basis 4. Neither establishes the cause of the
historical spikes.

For the other 240 MiB observation, run the CPU audit above with
`--slices`. The images plan is absent from the older export. The
baseline is therefore a **different plan in the same #448 row**,
identified by `peer` in the output. It has the same pass sequence and
64 MiB of work, one launch and a 130 MiB peak. The images plan recorded
370 MiB. The optional isolated `--slices --measure` run uses the actual
predecessor of the images plan (eight launches), and compares against
repeated images calls. The peer supplies only a historical reference
for the reported differences. No old-build observation is imputed.

Recomputing the four development `peak-pairs-*.jsonl.gz` files at
0ece3ce1 with `differences`, `account` and `report` reproduced every stored
component and report across 72 observations. The 24 target calls for
readout last each measured 128 MiB PyTorch peak plus 128 MiB line scratch
and 2 MiB caller remainder. The 24 basis target calls each measured
512 + 4096 + 2 MiB. Other compute usage and device remainder deltas were
zero for these target calls. The new measurements cannot tell whether a
peer process changed memory during the original outlier readings.
