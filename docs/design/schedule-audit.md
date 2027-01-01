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
One test probes the convolution table. Another probes general plans directly.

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

## Bounded coverage of general plans

`schedule_search.retention` compares subsets of one native enumeration.
Keep the eligible fallback in every subset. Rank other choices by a supplied
score. The greedy policy instead takes the largest number of newly covered
features at each step, using the score to break ties. Exact search checks
all subsets of the same size containing the fallback, up to 100,000 subsets.
Keep hard memory guards in the producer. A pressure threshold here only
marks the closest available observations on either side for comparison.

At 3e99c94c the C++17 probe in `test_schedule_native` got 261 eligible plans
for 56 products of FFT, real weights and inverse FFT on an 8 × 12 × 10 grid.
It varies the transformed axes and axes along which weights are broadcast
under permissive synthetic limits. Each distinct axes count and pass
kind/axis pair earns one point per product. The smallest scratch size and
smallest strictly positive scratch size each count once if present, with
duplicates counted once. Scratch is eight bytes per entry of the largest
part, independent of how many parts run concurrently.

| Slots including default | Products with more plans | Subsets checked | Ranked by moved bytes | Greedy | Exact | Available |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 48 | 197 | 224 | 295 | 295 | 351 |
| 3 | 39 | 377 | 235 | 286 | 286 | 291 |
| 4 | 24 | 488 | 162 | 191 | 191 | 191 |
| 5 | 18 | 470 | 126 | 136 | 136 | 136 |

At three slots the byte ranking missed maximum coverage in 28 of 39 products.
Greedy matched exact coverage on this sample. The unit test also includes
a synthetic counterexample where greedy misses. These are counts of features.
The probe neither validates nor times kernel execution. It measures pruning
after enumeration and says nothing about reducing native planning latency.

To repeat from the repository root with a C++17 compiler available, run

```python
from bench.test_schedule_native import _products, _study

cases = _products()
for width in (2, 3, 4, 5):
    rows = [_study(c, width) for c in cases.values() if len(c) > width]
    print(width, len(rows), sum(s["exact"]["subsets"] for s in rows),
          *(sum(s[p]["covered"] for s in rows) for p in ("rank", "greedy", "exact")),
          sum(s["exact"]["available"] for s in rows))
```

## Measuring planner overhead

```sh
python -m bench.schedule_budget 347547b8 HEAD > default.json
python -m bench.schedule_budget HEAD HEAD --enumerate > list.json
```

The first command compares the default planner across two commits. The
second holds the revision fixed and varies only whether the probe calls
`compose::plan` or `compose::plans`. It reuses the 56 descriptors above with
default `Limits{}` on both sides. Use trusted commits, a direct compiler
(`CXX` or `c++`) and a quiet host. Each pair builds both probes from
scratch with no object reuse, alternating order across pairs. OS file
caches remain warm. Build seconds include linking. Binary bytes refer to
the unstripped probe executable. Neither metric covers a shipped library.

Each executable warms each case once then measures ten planner calls in
a batch. The per-round median and nearest-rank p95 describe the distribution
of case means. Compare the median paired ratio and its range across rounds.
A smoke test with two pairs on a busy Cloud host (GCC 14.2, 347547b8 versus
3e99c94c) gave 141,968 and 150,464 executable bytes in both pairs. The
planning p95 ratios ranged from 0.41 to 2.40. That run does not resolve a
latency change or isolate the effect of #419. Repeat on an idle host before
drawing conclusions. Library size and end-to-end cold build budgets remain open.

## A conditional bound on input reuse

The [#375 forward pass](https://github.com/mcencini/mrlang/blob/1da93494/runtime/cuda/lines/any.cuh#L297-L330)
reads the image through `Shelf`. The [weighting step](https://github.com/mcencini/mrlang/blob/1da93494/runtime/cuda/lines/any.cuh#L657-L684)
still reads each coil's own map. Consider eight coils, one 8-byte image load
per coil and one distinct map load of b bytes per coil. Sharing only the image
can save at most 56 / (64 + 8b) of **that pass's logical bytes**. Counting
unchanged stores or index tables would lower the bound. Effective DRAM traffic
can differ due to caching, transaction sizes and padding.

- With 8-byte maps the upper bound is 43.75%. At elasticity 0.5 the
  [7 to 2 resident groups](https://github.com/mcencini/mrlang/pull/375#issuecomment-8174319611)
  would require a 46.55% reduction to break even. In the illustrative model
  this input reuse alone cannot pay. The same elasticity correctly orders all
  three #372 retention options at 256 on the single-launch trace.
- With 4-byte maps the bound rises to 58.33%, so this test is inconclusive.
  The historical map width, actual per-pass byte counts and timings are
  needed to validate a ranking. The adjoint also changes pass boundaries,
  so this bound does not apply to it.

The calculation in `python -m bench.schedule_features` uses neither
whole-operator time nor whole-operator bytes to price an individual pass.
It does not establish a fitted elasticity or justify removing a trial.

## Forcing CPU plans during development

At 8a35ccca the planner supports forcing by name but the operator binding
still asks only for the default. The optional Linux diagnostic in
`bench/schedule_forced.py` compiles a temporary copy of the processor test
library with just that call redirected to the named overload. It uses
the original limits, workspace setup and execution. Remove this test hook
once the native binding exposes the list and the requested name. Run from
the audit tree with a matching CPU build and its test helpers.

```sh
export PYTHONPATH="$target/src:$target/src/tests"
export MRLANG_JIT=0 MRLANG_WISDOM=0 OMP_NUM_THREADS=1
python -m bench.schedule_forced --count 1000 > checks.jsonl
python -m bench.schedule_forced --count 128 --repeats 11 > plans.jsonl
python -m bench.schedule_trials --width 2 --trials 3 < plans.jsonl
```

Seeds 41200–42199 are development cases. Odd seeds use the existing phase
generator. Even seeds combine a random complex matrix row with one to
three axes of Fourier transforms and spatially varying phases, forward,
adjoint or normal. Check every eligible name on the same input against
the factor-by-factor complex128 reference for overwrite and accumulation.
On the Cloud CPU, 2,649 eligible plans across 1,000 products passed both
checks. Two additional candidates were unavailable in this build. The
narrow-row example from #420 also passed all four eligible names in a
separate run (uncentred FFT, complex weights).

A trace may include `wrong_results`, a map from eligible names to numerical
failure reasons. Keep the planner decision and historical trials intact.
Exclude those names from evaluation, all stage minima and future timings.
A wrong winner sets `selected_wrong` and has no timing gap or paired ratios.
A refusal with no representable plan can have an empty name and a reason.

For paired timing, bind the exact named plan before every execution.
Setup and correctness checks are outside the timer. Use a single Python
thread. Output includes the processor runtime and test library digests,
FFT backend and raw shuffled rounds. The replay simulates an equal trial
budget. It preserves the default, fills remaining slots by byte ranking
or by diversity of pass kinds, axes and scratch, and breaks ties by byte
count then native order. The exact policy maximizes feature coverage.
The first three rounds pick a winner by median, the other eight evaluate
every plan independently of that choice. Pruning compares the fastest
retained median to the fastest eligible median. Selection compares the
chosen median to the fastest retained median. All gaps are fractional.

### What the trial budget bought

[Run 1](data/cpu-plan-trials-1.jsonl) and [run 2](data/cpu-plan-trials-2.jsonl)
cover the same 128 products and 352 eligible plans apiece at 8a35ccca. Each
uses one thread, the processor test build (GCC 14.2, -O2), and the CPU
runtime in [this manifest](data/cpu-main.json). These are two repeated
development runs on the same Cloud host. Restrict both to the same 49
products with exactly four eligible plans, so a two-plan budget always
prunes two. Entries below are means of per-case gaps in percent.

| Policy | Pruning, runs 1 / 2 | Selection, runs 1 / 2 | Total, runs 1 / 2 |
| --- | ---: | ---: | ---: |
| Default alone | 2.92 / 5.58 | 0 / 0 | 2.92 / 5.58 |
| Default and next by bytes | 0.81 / 1.60 | 4.73 / 6.82 | 5.58 / 8.77 |
| Default and greedy coverage | 0.44 / 0.12 | 3.76 / 7.49 | 4.20 / 7.66 |
| All four | 0 / 0 | 5.66 / 7.66 | 5.66 / 7.66 |

The diversity rule lost less to pruning in both runs. Three timing rounds
still selected poorly enough to lose to keeping the default, even with
all four plans. The trial and evaluation rounds are disjoint, but short
calls can be noisy and the best observed median itself favors noise.
No change to the runtime's trial policy follows from this experiment.

### After the CPU passes merged

At 4b62956a, another 1,000 products (`--start 42200 --count 1000`) gave
2,682 eligible plans, all correct, and two unavailable candidates. The
native inputs matched 64d2a379, so the [#404 libraries](data/cpu-404.json)
were reused with the merged Python sources. The
[seven fixed products](data/cpu-sense-plans.jsonl) use `--sense --threads 4
--repeats 7` with MRLANG_SHORT=1 and four OpenMP and MKL threads. They
check the lattice, both lowered fold directions and the full-grid complex128
reference before measuring. All twelve eligible plans passed. Only one
was available for each plane adjoint. Both partial Fourier sizes offered
a round or two lines, and the shifted fold-six case offered two different
inner fold sequences. The test binary uses different build flags from
the [direct CPU routes](cpu-boundaries.md). Compare alternatives within
each test build only.

### Residency evidence

Replaying the [eight A40 observations](https://github.com/mcencini/mrlang/issues/412#issuecomment-8183606501)
through the existing `fitted.h` on CPU yields one discrepancy. The block
using 12,288 bytes and 64 registers per thread gets eight blocks per SM
in the estimate and seven in the profile. A hypothetical additional
1,024 bytes per block fits all eight rows. So would any whole-byte charge
from 513 to 1,792. The test checks the endpoints and their neighbors.
Keep the charge unknown pending a driver query, and keep measured
residency distinct from the estimate. No new device measurement was made.

### Which trial supplied a remembered choice (#412 S1)

A measured pick gets a fresh `trial_id` after timing. The saved winner
and the trace of the measurement carry the same ID. In
`_composed.told(op, device)`, `origin.wisdom_key` locates the winner in
the wisdom file and `origin.trial_id` identifies that measurement even
when two trials overwrite the same key in one second. A cache hit reports
the same origin but leaves `trial_ms` empty. The plan must still fit the
current budget. A rejected cached plan does not supply the new origin.

An older winner has a null trial ID. A formula or forced decision with
no trial has a null origin. Archive the wisdom file with the trace to
retain the original times. When auditing a new winner with
`bench.schedule_trace.trace`, carry the ID in the evaluation identity.
A different trial of the same case cannot supply the evaluation.

### Which pass candidates reached the final comparison

For a measured pass decision, `shortlist` is the input order to the timer.
When there are more than four candidates, `preliminary_ms` holds the
first timing of each candidate reached before the screen ended, including
the repeat for brief calls. For a direct comparison it is empty.
`finalists` lists the actual first-turn participants in comparison order.
A deadline can stop either stage early. `trial_ms` retains its existing
meaning. A finalist has its best final time there. A candidate that left
after screening has only its preliminary time there. Use only `finalists`
for the memory-aware choice and keep their order for ties.

The saved pass entry carries both ordered lists and preliminary timings
rounded to four decimal places in milliseconds. Use unrounded timings
from the measured report for exact replay. Cache hits and forced choices
leave these fields null. An older archive cannot supply missing fields.

### Which kernels the selected plan ran (#412 S1)

`told` reports the shortlist handed to the timer. The trial budget can
expire before all of those plans run. A forced decision or a cache hit
has no trial shortlist. The new winner's `origin.libraries` is the
library identity already used to build the wisdom key.

To inspect one development input in an otherwise idle process, use the
same device and complex64 shape as the plan. Run correctness checks and
timings separately. The observer makes an extra call on CUDA after the
choice, with a contiguous copy of the input. It profiles the isolated
plan, including any component kernels, without timing the public solver.

```python
from bench.schedule_kernel_records import observe
from mrlang import _composed

report = _composed.told(op, x.device, observe=observe(x))
winner = next(c for c in report["candidates"] if c["name"] == report["selected"])
kernels = winner.get("kernels")
```

Only this report gets the observations. For a different legal plan,
force its name on a fresh operator before calling `told`. No observer
means no profiling, tool invocations or extra launches. On CPU the
CUDA fields are unknown.

* Each launch carries the profiler's full kernel name, registers per
  thread and shared bytes per block, when supplied. Repeated launches
  stay separate. Use the specified device without concurrent workloads.
* `compiled` identifies the library by SHA-256, architecture and full
  symbol. `cuobjdump` reports static shared bytes independently. Do not
  add them to the profiler's shared bytes. `stack_bytes` is the compiled
  frame size per thread. An explicit zero is meaningful.
* For PTX-only libraries the reader compiles just the matching units
  offline with `ptxas` for the target architecture. The record labels
  this source and version. The driver's JIT may allocate differently.
  A register mismatch, ambiguous or missing symbol, missing tools or
  absent stack counter leaves the frame unknown. No single library is
  assumed for the separate kernels of the parts.
* The optional toolkit test compiles a synthetic program on the host
  and checks both embedded cubin and PTX-only inputs. It needs no GPU.
  Run `python -m pytest bench/test_schedule_kernel_records.py` with
  `cuobjdump`, `ptxas`, `fatbinary` and `c++filt` on PATH.

### CUDA launch attribution and calibration (#412 S1, S2, S6)

Line launch and plane scoring now query per-SM capacity, resident block
limits, per-block opt-in memory and driver reservation. Rebuild line support
and all line objects together after the private limits structure changes.
The estimates guide choices. The launch still needs the actual kernel's
occupancy and dynamic shared memory check. Rebuild the native call module
for the matching compiler estimates. It accepts both the original twelve
rate/profile values for offline estimates and five extra live limits
for cooperative planes, columns, cube cuts and stencil tiles. Hardware
capacities come from the selected device after calibration. They are
never multiplied by fitted rate factors.

Run on a build host with MRLang's compiler, LLVM 18 and CUDA tools on PATH.
These checks also work with no device. They compile a sampling operator,
extract its compressed PTX and assemble it for sm_86, exercise both native
and mixed fatbins, round-trip a stripped build note through library packing,
and exercise the driver query fallback with stand-ins.

```sh
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests
CUDA_VISIBLE_DEVICES='' MRLANG_JIT=0 MRLANG_OPT=$PWD/build/compiler/mrlang-opt \
  python -m pytest -q -rs src/tests/test_cuda_{runtime,target}.py bench/test_schedule_kernel_records.py
python -m bench.schedule_kernel_records --arch sm_86 --library "$LIB" --kernel "$SYMBOL"
```

For the second command supply the unpacked library and the full mangled or
demangled name. Repeat either argument for multiple names or libraries.
Duplicate or unavailable matches stay unknown. A mixed library can supply
exact-architecture cubins for some names and offline PTX for others.
Only the device can show which code actually ran. New native CUDA libraries
record the toolchain, static runtime and flags. MLIR libraries record the
compiler and pipeline digest. Older libraries can have unknown build facts.

Use an otherwise idle CUDA host with the installed CUDA artifacts, profiler
support and CUDA tools. Start two processes using the same fresh wisdom file.

```sh
python -m pytest -q -rs src/tests/test_cuda_target.py::test_device_limits
dir=$(mktemp -d)
MRLANG_JIT=0 MRLANG_WISDOM="$dir/wisdom.json" \
  python -m bench.schedule_kernel_records --device 0 --calibrate > "$dir/run-1.json" || exit 1
MRLANG_JIT=0 MRLANG_WISDOM="$dir/wisdom.json" \
  python -m bench.schedule_kernel_records --device 0 > "$dir/run-2.json" || exit 1
python - "$dir" <<'CHECK'
import json, pathlib, sys
a, b = [json.loads((pathlib.Path(sys.argv[1]) / f"run-{i}.json").read_text()) for i in (1, 2)]
assert a["calibration"] and a["launches"] and b["launches"]
for key in ("machine", "rates", "calibration", "arithmetic"):
    assert a[key] == b[key], key
CHECK
```

The first invocation refreshes local rates even for a model with shipped
estimates. Allow at least 270 MiB plus library scratch for calibration.
An ordinary plan without that room can use initial rate estimates and
retry later. It cannot inherit cache capacity from a shipped profile.
Trial records depend on the active arithmetic policy. If neither driver
nor PyTorch can identify the visible instance by UUID, wisdom is local to
that process and ordinal. In that case the cross-process check fails by
design and reuse remains unverified.

This fixed 16 × 24 × 32 four-coil weighted Cartesian normal is independent
of the schedule-search experiments. Require relative L2 error ≤ 2e-5 against
the CPU complex128 FFT and a valid decision with actual launches. Inspect
the build hashes, stream, correlation, dimensions, registers, stack and
shared bytes for each kernel. Preserve every unknown including vendor
kernels. Verify the selected plan and trial origin across starts when a
winner was cached. A single legal plan need not produce a trial. Check the
reported device capacities against the driver. New measurements, planner
or CUDA artifacts, or changed device, runtime or launch settings invalidate
the corresponding cache entries. The allocation granularity in fitted.h
is an estimate. Missing live attributes use the capability fallback for
launch heuristics only and stay unknown in the query report.

Timing is the median of seven CUDA-event batches of 32 warm applications.
The peak is additional PyTorch-allocator memory only. Neither substitutes
for the end-to-end memory budget or independent performance criteria of
#412. No schedule-search protocol or candidate is exercised here.

## AMD image validation (#590)

Use LLVM 18 with the AMDGPU target, LLD, the current optimizer and
`PYTHONPATH=$PWD:$PWD/src`. A fixed complex diagonal goes through
the shared MRI and Linalg passes, GPU outlining, ROCDL conversion and
code object linking. The supplied chip must exist in the local LLVM
build. Each destination is new.

```bash
python -m pytest -q bench/test_hip_image.py
python -m bench.hip_image /tmp/mrlang-gfx90a --chip gfx90a
python -m bench.hip_image /tmp/mrlang-gfx1100 --chip gfx1100 --threads 128 --n 1025
```

On a physical AMD machine with ROCm PyTorch, use the matching target
and add `--device`. Compare group sizes 64, 128 and 256 in separate
processes with the same input. Check target and subgroup identity, LDS
and group limits, residency where exposed, two guard words, both
unchanged inputs and relative L2 below 2e-6 against CPU complex128.
Record the first synchronized call and nine warm samples, observed
tensor peaks, image hashes and tool versions. Tensor peaks exclude
module and driver memory. Do not select or claim a speedup from this
control. Register counts and spills are per compiled variant. HIP
does not give a portable hard VGPR or SGPR pool limit through these
queries. Keep missing limits unknown.

LLVM 18.1.8 linked both images, 527 entries on gfx90a and 1,025 on
gfx1100. With a 256-thread group the gfx90a object reported 9 VGPRs,
12 SGPRs, wave size 64 and zero static LDS. The host checks substitute
only the block and lane identities in device LLVM IR and execute every
lane, including the tail. This verifies a standalone pointwise image.
FFT/library dispatch, arbitrary programs, integrated target calibration
and an installed ROCm runtime remain outside this control. It does not
establish HIP support or change the #412 candidate.
