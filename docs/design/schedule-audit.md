# Auditing choices for one scan

Part of #412, #151 and #297. Start by comparing legal plans for the **same**
scan. A comparison of different masks can reveal missing transformations but
cannot tell us how fast another implementation of a fixed mask would run.

## Boundaries and order

At revision 347547b8, `runtime/common/compose.h` makes a general plan with
fixed choices such as trips, cancellation and join. `_composed._faster`
compares an implementation using passes with other implementations.
`_choices.pick` can time those alternatives. This does not imply it can time
two different arrangements of the passes. `runtime/common/schedules.h::found`
already enumerates some convolution choices. That is a separate decision.
Block tuning via Climb is another. Keep each decision local to its parent.

1. The native planner owns legality, bounded enumeration, stable names and
   forcing. First expose choices that already exist in the binary. Record the
   current default too. Preserve a legal fallback, including on an empty beam.
2. Run numerical guards before accepting measurements, including adjoint and
   precision checks where applicable. Independent forced evaluation can then
   separate missing alternatives from poor selection.
3. Compare predicted and measured rankings. Track workspace, peak memory and
   trial omissions. Compare packaging policies only after alternative plans
   have actually been evaluated.

The benchmark modules build no kernels and have no runtime imports. They read
decisions. They do not determine legality, change calibration or update wisdom.

## Proposed interchange with the native producer

One JSON record per decision, captured when planning. Use ordered pass kinds,
axes, retention and plane batching for names. Include every additional choice
needed for uniqueness. Keep problem dimensions and addresses out of names.
Bind the case key to workload, layout, precision, memory cap, build, hardware,
policy and calibration. Give repeated occurrences distinct parent paths.
The following example is synthetic.

```json
{
  "level": "plan",
  "case": "fixture",
  "parent": "passes",
  "candidates": [
    {"name": "round-none", "state": "eligible", "peak_bytes": 128},
    {"name": "round-sum", "state": "eligible", "peak_bytes": 64},
    {"name": "round-both", "state": "over_budget", "reason": "workspace"}
  ],
  "shortlist": ["round-none", "round-sum"],
  "trial_ms": {"round-none": 1.0, "round-sum": 1.04},
  "selected": "round-sum",
  "decision": "memory"
}
```

Levels are operator, plan and blocks. Other refusals are illegal,
not_representable and not_compiled. Provide a reason for each refusal.
Candidate observations include moved_bytes, work_bytes, peak_bytes, launches
and predicted_s. Absent or null means unknown. Keep measured peaks separate
from predicted scratch. Include pass sequence, plane grouping, retained
values, threads, group storage and residency when available.

Record the decision as only, formula, memory, trial, wisdom, forced or none.
If nothing was timed supply skip_reason, e.g. cache hit, multi-process,
trial disabled, unavailable implementation, forecast exceeds trial budget.
Do not infer a shortlist from a cached winner. Forcing must be exact, keep
all safety and numerical guards, and bypass wisdom reads and writes.

```sh
python -m bench.schedule_trace decision.json --evaluation evaluation.json
python -m bench.schedule_trace wisdom.json KEY
python -m bench.schedule_features
python -m bench.schedule_replay --device A40 --commit e304bf58 plain callbacks
python -m unittest discover -s bench -p "test_schedule*.py"
```

For the example above an independent evaluation file could contain

```json
{"case":"fixture","level":"plan","parent":"passes",
 "evaluation_ms":{"round-none":[1.01,1.0,1.02],"round-sum":[1.04,1.05,1.03]}}
```

A memory-policy choice has a time gap but no inferred timing error. The
legacy wisdom reader has no pre-shipping evidence or policy reason. Its
winner_vs_timed is descriptive only. Rounded trial values are never used as
independent measurements.

## Reproducible comparison

Use `schedule_experiment.evaluate_native` with a prepare(name) callback that
returns the forced decision and a callable bound to that plan. It rejects
fallbacks and changes of context. The callback reasserts the forced schedule
before every run outside the timer. Collect peaks separately per candidate.
Set retained to true for an incumbent kept by a switching threshold.
Paired ratios use only fresh aligned rounds and divide by the selected time
within each round. They are separate from the ratios of medians.
Provide check(name, output) that raises on failure and synchronize() for
the actual device streams. Use fixed representative nonzero inputs, warmup
and seeded shuffled rounds. Save raw times. Measure first use separately.

`compare` takes the observed legal space on tractable problems, retained
generated candidates, shipped candidates, shortlist and winner. For stage
minima T, each fractional loss is T_after / T_before - 1. Multiply ratios
to compose losses. Never add search_loss to generation_vs_reference, which
already includes it. An observed subset cannot prove exhaustive coverage.
Use `schedule_regret.audit` for incomplete samples. Use the native reader
for memory decisions or skipped trials.

`native_candidates` consumes native rows directly. The generic search is
for small offline comparisons with externally supplied legality and prefix
scores. An oracle that knows its completions tests enumeration, not forecast
accuracy. The native test needs a C++17 compiler and the repository headers.
It probes the existing convolution table, not the new general-plan producer.

## Resource evidence and budgets

Use the existing host and card models. The evidence adapter records units,
origin and scope. HIP wave size and Metal SIMD width are device facts. A
missing diagnostic cannot exclude a plan. The #414 parser defaults omitted
counters to zero, so its zeroes remain unknown. Compiler spill counts are
static. Shared instructions do not measure group storage. Compare actual
hot loops when multiple execution paths share one binary.

For the first experiment allow **zero additional shipped forms**. Compare
library bytes, cold build time and planning latency with 347547b8 on the same
host, toolchain, flags, targets, cache state and case set. Use baseline size
as the cap, paired medians for build and median and p95 for planning. Retain
the current trial count and time ceilings. Report spread and repeat noisy
regressions. A missing baseline is an open measurement. No absolute limits
or production speedups have been measured by this audit.

The portfolio experiment assumes additive incremental sizes and build costs.
It requires a known feasible fallback on every profile. Compare greedy
selection with the exact small-space optimum and report incomplete profiles.
Historical replay accepts explicitly marked fit rows only. Freeze a commit,
budget and workload generator before drawing new transfer cases. Keep normal
local calibration. Report previous exposure, runtime spread, tail losses,
memory, selection overhead and numerical checks separately per platform.
CPU, CUDA, HIP and Metal fixtures do not establish device support.

## What the historical cases show

- [Four masks](https://github.com/mcencini/mrlang/issues/412#issuecomment-8181732658)
  all count 7,040 MiB. Line stages outside plane batching separate the slow
  case from the other three. Three pairwise ties remain. The same direction
  holds when [switching planes](https://github.com/mcencini/mrlang/pull/371#issuecomment-8173832356)
  for one scan. This cannot predict a missing readout-last kernel.
- [Coil retention](https://github.com/mcencini/mrlang/pull/372#issuecomment-8173832592)
  saves logical traffic. Choosing the minimum traffic loses 12.65% at 192
  cubed, despite winning at 128 and 256. Keep both retention options.
- [Shelving](https://github.com/mcencini/mrlang/pull/375#issuecomment-8174319611)
  reduces group residency in one affected pass. A sensitivity sweep reports
  the required traffic savings. Actual pass traffic is missing. Do not mix
  per-pass residency with whole-operator bytes.
- [Low rank](https://github.com/mcencini/mrlang/pull/378#issuecomment-8181015175)
  gives a counterexample to relying on equal occupancy and fewer registers.
  Preserve local trials for uncertain rankings.
