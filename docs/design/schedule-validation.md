# Schedule validation for #412

The [six proposed criteria](https://github.com/mcencini/mrlang/issues/412#issuecomment-8183513002)
put the schedule search before kernel deletions. The
[empirical rule inventory](empirical-rules.md) lists preferences that can hide
alternatives, and constraints the search still has to respect.

## Keep the validation suite out of development

The [published split](https://github.com/mcencini/mrlang/issues/412#issuecomment-8183740337)
precedes the fitted score below. Use the exact
[generator snapshot](https://github.com/mcencini/mrlang/blob/3dddc787d80a2c304b5f0e80ff77a1f80bfc6ed4/bench/groups.py).
The metadata tool checks identities without importing MRLang, constructing
operators or drawing data. Use the development examples below for testing.
Keep the RTX 4060 transfer experiment separate.

| Pair index | Size | Coils | Base seed |
| ---: | ---: | ---: | ---: |
| 0 | 120 | 7 | 4127301 |
| 1 | 168 | 5 | 4127401 |
| 2 | 216 | 6 | 4127501 |

For each pair count all 56 directions. Fourier contributes 8, folds 12,
alike 4, acquired lines including shots 20, maps from kernels 5, off-grid
6 and the real filter 1. Preserve every yield in source order. Ordinals
start at zero within a group. Use identical inputs for every plan and
its reference. The real filter ignores coil count. For 3×2 retain the
generator's divisible dimension. Each backend gets 168 cases, including
failures. Never substitute cases after seeing a refusal or a timing.

Only after freezing the scorer, build, selection policy, budget and
calibration protocol, use `schedule_holdout.seeded_source(source_bytes, i)`
on the pinned file for each pair. The helper verifies the digest and
returns text. It adds the base to the seed of each local generator,
including the input, and uses base + 4 for the basis. It preserves all
shared draws. Use the resulting group definitions for the workloads.
The original comparison routine picks the best observed alternative,
so it cannot stand in for the automatic selection or independent timing.

## Evaluation contract

Use one run file per target. Include the CPU model, FFT and thread count
or device and driver in device identity. Include compiler, flags and
library hashes in the build identity. Use immutable identifiers for the
score, calibration procedure and policy. The manifest binds these to each
case. The following example illustrates the file format only.

```json
{"target":"cpu","device":"fixture","build":"fixture","score":"fixture",
 "calibration":"fixture","policy":"fixture","precision":"complex64",
 "workspace_bytes":33554432}
```

```sh
python -m bench.schedule_holdout frozen-run.json > manifest.json
python -m bench.schedule_evaluation manifest.json < decisions.jsonl
```

Use one [plan decision](schedule-audit.md) for each manifest case.
Copy its case object exactly. Use a constant parent for this suite.
Capture the real automatic decision with cold wisdom, then force all
eligible alternatives in shuffled rounds. Synchronize before reading
the timer. Supply `wrong_results` even if empty. Keep independent
`evaluation_ms` separate from `trial_ms`. Missing or incorrect plans
cannot certify the suite. Point 3 requires at least 95% of cases within
5% of the best eligible median, and every case within 20%. The report
separately lists decisions that timed over three candidates.

For point 4 add a `reference` object to each row as specified in
`bench/schedule_evaluation.py`. Check single precision against the
handwritten implementation and measure both peaks with the same scope.
Estimated scratch and placeholder zeroes cannot establish parity.
Time the reference interleaved with the plans in at least three matched
rounds. The proposed scatter allowance is one median absolute deviation
of picked/reference ratios around their median. Show the raw ratio and
spread as well. This allowance has no fixed percentage floor. Report
outliers and recheck unstable runs before making a deletion decision.
The reference must really be the historical implementation. If missing,
leave that comparison incomplete. No fallback counts as a reference by
default.

## Development evidence
### A CPU score fitted to forced plans

Run `python -m bench.schedule_score`. Fit only [run 1](data/cpu-plan-trials-1.jsonl)
and freeze the coefficients before [run 2](data/cpu-plan-trials-2.jsonl).
These are the same 128 development products and 352 eligible plans on
one thread. Two products have a single plan, 77 have two, 49 have four.
The second run checks repetition only. The held-out list remains unused.

For logical traffic B in KiB from `compose::moved`, total passes P and
ROUND passes R across all parts, the fitted score in microseconds is

```text
7.301 + 0.672 B + 3.839 P + 4.613 R
```

A ROUND counts once in P and once in R. The additional term represents
the return transform within that pass. The reader expands repetitions in
`compose::name_of`. A native scorer can count directly from the plan.
The coefficients minimize squared relative error against plan medians,
with nonnegative coefficients and equal total weight per product.
The intercept cancels in ranking. This fit cannot transfer a calibration
across processors, thread counts, build flags or FFT implementations.

| Choice | Within 5%, fit | Within 5%, repeat | Worst loss, repeat |
|---|---:|---:|---:|
| Native default | 113/128 | 112/128 | 139.28% |
| Fewest logical bytes | 113/128 | 112/128 | 139.28% |
| Fitted score | 103/128 | 100/128 | 139.28% |
| Best of two by bytes | 123/128 | 123/128 | 26.74% |
| Best of two by score | 124/128 | 126/128 | 26.74% |
| Best of three by either | 128/128 | 128/128 | 0% |

**Reject this score as a standalone picker.** It loses to the default
even on its fit products. Best-of-two and best-of-three measure shortlist
coverage with perfect selection inside the shortlist. At seed 41266 the
first two by score were both ROUND variants, leaving out the fastest
LINE plan on the repeat (149.8 µs versus 189.9 µs). At seed 41212 the
worst single-choice gap comes from noisy timings, with one LINE sample
above 1 ms against a 52.5 µs median. Recheck these before attributing the
gaps to the planner. The three-plan coverage result leaves trial noise,
memory, policy choices, unseen transfer and comparisons to handwritten
kernels open.
