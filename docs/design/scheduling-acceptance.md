# Scheduling acceptance on development data

[Issue #412](https://github.com/mcencini/mrlang/issues/412) has S0 and S3–S5 checked.
The remaining stages need more evidence. The first independent
[campaign judgment](https://github.com/mcencini/mrlang/issues/412#issuecomment-8252435771)
was a failure with 238 of 248 hits. The
[proposal for a second campaign](https://github.com/mcencini/mrlang/issues/412#issuecomment-8253148210)
leaves that judgment intact. This review uses CPU tests and
read-only replay of all three published development starts. It does
not change the selection policy, scorer, budgets or campaign.

## CPU review

Accept 412.01–07 for the measured host configurations. Keep #412 open.
The coverage table below separates the device obligations. These results
authorize no change to the frozen candidate, scoring rules or acceptance data.

* **412.01–03.** The [observer](#production-trace-integration) and
  [host context](cpu-serial-admission.md#which-cpu-can-reuse-a-trial)
  connect named plans, launch evidence and calibration to their build.
  Unknown device costs remain unknown. Compiled resource counts cannot
  establish live memory traffic.
* **412.04–05.** [Bounded search](cpu-serial-admission.md#executable-search-space)
  and [matched CPU trials](#cpu-coverage-at-equal-trial-budgets) support
  the legal alternatives and refusals under the stated budgets. The
  [1,000-solve comparison](#measuring-1000-additional-solves) does not
  justify a universal trial threshold.
* **412.06–07.** [Independent host evaluation](host-solve-audit.md)
  verified the isolated CPU bundle, forward and adjoint, first use,
  high-water marks and 429 timed solves. All six fastest plans reached
  the finalists. Four won selection, with zero median and 25.66% worst
  loss. The shortlists contained every eligible plan. This gives no
  guarantee under stronger pruning or different hardware.

At `a96d4b87` three slab tests exposed a singleton-axis rewrite when
a flat kernel was installed. [#990](https://github.com/mcencini/mrlang/pull/990)
keeps the scheduled axes through binding. The commands below passed 49
tests plus five subtests with that repair, including singleton tails,
retained normals after alias writes and independent complex128 solves.
Use Python 3.12, PyTorch 2.16 CPU and x86-64-v4 libraries with the 2D
and 3D SENSE forms. [Host guard tests](cpu-guard-correspondence.md)
and [loopback checks](stencil-halos.md#cpu-checks) have separate scope.
This is single-host scheduling without any device synchronization claim.

```bash
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests CUDA_VISIBLE_DEVICES=''
export MRLANG_JIT=0 MRLANG_HALVES=0 MRLANG_WISDOM=0 MRLANG_CG_REUSE_CHECK=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -rs bench/test_{host_solve_audit,schedule_{cpu_coverage,cg_reuse,cpu_target}}.py src/tests/test_{cpu_target,sense_slabs,retained_normal}.py
```

## Coverage

Test names below refer to `bench/test_schedule_*.py`.

| Stage | Reproducible evidence | Missing evidence |
|---|---|---|
| S0 Loss attribution | `regret` checks losses, exclusions and ties. The producer and independent evaluation are recorded in #431 and #436. | Continue checking actual identity at each call in #618. |
| S1 Planner trace | `trace` checks wisdom records. [Reference replay](schedule-history.md#enumeration-and-execution-checks) checks #332, #372 and #402 through native enumeration, named restoration and CPU execution. [The integrated observer](#production-trace-integration) adds shortlist and optional resource reporting. [Cache reconciliation](#which-trial-supplied-a-cache-hit) checks archived measurements offline. [Device replay](#public-launch-resources-on-the-development-archive) matches public plans and observed resources. [Decision replay](#replay-of-refusals-and-trial-choices) checks exclusions, shortlists and choices. [Finalist replay](#replay-the-actual-finalists) checks the CPU producer. | Verify live device launches and compiled stack evidence against the selected plan. |
| S2 Target facts | `cpu_target` checks CPU topology and ISA. `resources` distinguishes measured and unknown facts. | [CPU target checks](cpu-serial-admission.md#which-cpu-can-reuse-a-trial) qualify calibration and cache reuse. Device integration remains separate. See #590 for AMD and Metal. |
| S3 Compiler diagnostics | `resources` tests CUDA assembler facts and limits. #414 and #417 describe comparisons. | [CUDA 12.6 block dimensions](#cuda-126-block-dimensions) and [build comparisons](#compile-only-build-feedback) cover CPU and offline CUDA. Other device backends belong to #590. Static spill counts do not measure traffic. |
| S4 Search | `runtime/common/compose.h` enumerates named ways. `search` checks small offline spaces and retention. [CPU coverage](#cpu-coverage-at-equal-trial-budgets) checks all runnable names on six grids. | [Mixed CPU slabs and compiler search](cpu-serial-admission.md#executable-search-space) cover storage and recomputation. New transformations require their own legality checks. |
| S5 Portfolio | `portfolio` and `budget_replay` exercise synthetic pruning, calibration and budgets. [Matched shortlists](#cpu-coverage-at-equal-trial-budgets) compare three policies in one installed CPU build. | [Matched CPU trials](cpu-serial-admission.md) cover build, initialization, workspace and trial cost across two compilers. A simulated choice gives no speed guarantee. |
| S6 Integration | CPU public normal checks below exercise reused operators. The three device archives record one target and toolchain. | Complete backend-specific lowering, numerical and performance checks. CPU emulation cannot validate device synchronization. |
| S7 Experiments | The replay below tests manifest order and per-start coverage. [Independent CPU solves](host-solve-audit.md) cover the small exhaustive subset, peaks, timing distribution, packaging and first use. | Keep device evaluation separate and preserve the campaign result. No transfer to a second card established. |

## CPU checks

With CPU libraries and the repository and source tree on the import path, run

```bash
export CUDA_VISIBLE_DEVICES='' MRLANG_WISDOM=0 OMP_NUM_THREADS=1
export PYTHONPATH=$PWD:$PWD/src:$PWD/src/tests
python -m pytest -q bench/test_schedule_{regret,portfolio,trace,resources,cpu_target,search,budget_replay}.py
python -m pytest -q src/tests/test_{retained_normal,retained_temporal,tune_toeplitz,operator_precision}.py
```

At b8147966 the latter group passed 83 checks. In a separate checkout of
[#633](https://github.com/mcencini/mrlang/pull/633) at 4e274777, run
`python bench/check_schedule_basis.py` and `python bench/check_schedule_maps.py`
with the matching CPU libraries. These exercised retained public handles
and changed basis and map weights, including 1,040 forced basis checks
and 480 forced map checks. A successful CPU replay does not establish that
all device handles refresh.

## Reproduce the development replay

Use the scorer in a checkout of [#618](https://github.com/mcencini/mrlang/pull/618)
at a738c358 with archive commit 910a8087 available locally.
The device argument selects existing rows. No runner is involved.

```bash
dir=$(mktemp -d)
src=910a8087:bench/schedule_data
git show "$src/frozen_v2/dev.json" > "$dir/dev.json"
for i in 1 2 3; do
    git show "$src/runner-campaign-e74adb02-start-$i.jsonl.xz" | xz -dc > "$dir/r$i.jsonl"
done
python -m unittest discover -s bench -p 'test_schedule_v2*.py'
python bench/schedule_v2_score.py "$dir/dev.json" "$dir/r1.jsonl" "$dir/r2.jsonl" "$dir/r3.jsonl" --device A40 > "$dir/result.json"
```

The expected nonzero exit indicates no acceptance verdict. The development
manifest SHA256 is `652b8672f8f2f385b81970a3235bf6eeba3c71e6d9a6c9f8acf63aadceb19199`.
All 744 identifiers match the manifest in order. With Python 3.12.14
the unpacked inputs in order have combined SHA256
`7e8ae4aebae4ed3db15bb015d82c86958bfaea6d39937fc8f87b4c2477c43f71`.
Discovery passed 28 tests including the 26 scorer tests. Its JSON output has SHA256
`6fe1eb1635d0839d5b0014930ba67dc70e51890a9ba271f0d71041bbe11f1d54`,
matching the producer's JSON line byte for byte. Public mode recorded
no diagnostics. Development data always give `passed=false`.

| Development start | Primary hits | Zero allowance | 1% sensitivity | Largest primary C/B |
|---|---:|---:|---:|---:|
| 1 | 248 | 185 | 246 | 1.04582 |
| 2 | 247 | 185 | 245 | 1.05097 |
| 3 | 247 | 186 | 245 | 1.05292 |
| Three-start decision | 247 | 184 | 245 | 1.05292 |

Each denominator is 248 cases. Count per-start hits from each row's
`starts` and use the scorer's aggregate for the three-start decision.
At zero allowance only `c10-36` (hit, miss, hit) and `c11-16` (miss,
hit, hit) changed status. Both hit on start 3. The aggregate fails
the zero-allowance thresholds. Primary and 1% sensitivity meet their
numerical thresholds. Primary covers 223/224 core cases, including
179/180 legacy cases, and 24/24 compositions. See the
[independent CPU replay](https://github.com/mcencini/mrlang/issues/412#issuecomment-8237709095).

Between starts 1 and 2 of `c11-16` the four-launch to eight-launch trial ratio moved from
1.05161 to 1.04916, crossing the 1.05 threshold in
`runtime/common/machines.h`. Both fit the primary cap. The four-launch
choice saved 84 MiB but independent evaluation measured 7.03454 versus
6.69341, just beyond 5%. The same case missed on start 3 at 1.05292.
The selected route fit the primary cap on all three starts. These
observations alone cannot establish systematic timing bias or justify
changing a threshold.

The separate [A40 test report](https://github.com/mcencini/mrlang/issues/412#issuecomment-8237732308)
records 164 passes, zero failures and one skip on e74adb02. These are
the runner's results. The replay here performed no device tests.

## Server activity during the development runs

After the replay above, run these commands from a checkout containing
`bench.schedule_contention`. The inputs are pinned by digest. This check
uses the outer limits of uncertain event times and half-open intervals.
It recomputes the fastest eligible public comparator B under the primary
peak cap and checks its name, median and C/B against all 744 score records.

```sh
for suffix in events.json overlaps.txt; do
    git show "bcac0184:bench/schedule_data/runner-campaign-e74adb02.$suffix" > "$dir/$suffix"
done
python -m bench.schedule_contention "$dir"
```

All 30 nonroutine event-row matches agree with the reported windows,
identities, call counts and first-call flags. The 460 regular looks
overlap 485 row windows and potentially 6,828 public timings. Using
the first-call phase start and measured duration gives 56 matches.
Extending to the warm-call marker gives 59. Individual trials lack
timestamps. The wider window includes bookkeeping.

For extraction, scoring, packing and copying, count each public timing
once across all concurrent activities. C and B columns give percent
change from the mean of that case's other two starts. The last two
columns show overlap with the choice window and the entire separate
process for measuring the cold peak.

| Case | Start | Calls | C and B calls each | Peak checks | C % | B % | C/B | Choice | Watched |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| x-14 | 2 | 117/117 | 9 | 21 | +0.0621 | −0.0023 | 1.001352 | no | yes |
| c01-40 | 2 | 135/135 | 9 | 45 | −0.0980 | −0.1932 | 1.001184 | yes | yes |
| c00-42 | 2 | 243/243 | 9 | 81 | +0.3354 | +0.3354 | 1.000000 | yes | yes |
| c01-30 | 2 | 171/171 | 9 | 57 | +0.0034 | +0.0031 | 1.003354 | yes | yes |
| c01-12 | 3 | 416/423 | 8 | 141 | −0.0580 | −0.0549 | 1.001868 | no | yes |
| x-12 | 3 | 27/27 | 9 | 9 | −0.1043 | −0.0257 | 1.000509 | yes | yes |
| c00-09 | 3 | 0/333 | 0 | 0 | −0.0168 | +0.0761 | 1.000000 | yes | no |

All 21 starts hit. First plans, selected values, trial name sets and cold
peak bytes stayed constant within each case. The comparator label changed
across starts for x-14, c01-40 and c00-09. The 30.804 s first call for
x-12 was in start 2. Its packing overlap was in start 3. The largest
deviation rounds to 0.3% at one decimal place and exceeds 0.3% before
rounding. The retrospective ledger cannot rule out interference or
unobserved CPU activity. All records and scoring thresholds stand.

## Which trial supplied a cache hit?

[The offline check](../../bench/schedule_origin.py) requires a measured
pass report, a subsequent cache-hit report and at least one archived
wisdom file. Use the reporting fields from [#737](https://github.com/mcencini/mrlang/pull/737).
A report without a trial ID cannot establish the link. Keep a copy of
the original wisdom file when replacing the winner for the same key.

```sh
python -m bench.schedule_origin measured.json hit.json newer-wisdom.json original-wisdom.json
python -m unittest bench.test_schedule_origin bench.test_schedule_trace bench.test_schedule_search
```

The check matches case, slot, trial ID, library identity and selected
plan. It compares times and predictions at the precision saved by the
writer. It preserves the original shortlist, including names left
untimed, and rejects conflicting copies of a measurement. It cannot
reconstruct missing evidence or prove that a later execution ran the
selected kernel. Device observations are a separate part of S1.

For a development check, combine a9688ff2 with draft 4ab1cd79 locally
(tree 216221f8). In a fresh process with a private `MRLANG_WISDOM` file
and the CPU lines library, save the output of this example. Repeat with
the same file in another process to obtain the hit.

```python
import json
import torch
import mrlang as mr
from mrlang import _composed

torch.set_num_threads(1)
g = torch.Generator().manual_seed(483)
maps = torch.randn(4, 16, 16, 16, dtype=torch.complex64, generator=g)
mask = torch.rand(16, 16, 16, generator=g)
op = mr.Sense(maps, mask=mask).N
print(json.dumps(_composed.told(op, torch.device("cpu"))))
```

At one and four threads each measurement timed six candidates. We
copied each private file, removed just its measured winner from the copy
and repeated the measurement and reload. Both replacements changed the
selected plan. The four fresh-process hits and two additional same-process
reloads all matched their own trials. All eight mismatched joins failed
when given the other trial's hit or only the other archive. These checks
exercise provenance under changing timings. They give no speed ranking.
This measurement used a draft outside the first campaign.

## Public launch resources on the development archive

Run the [resource replay](../../bench/schedule_device_trace.py) with
the same three unpacked development files used above. It verifies
their combined digest before reading records. It uses no device or
compiler. To keep the individual observations, supply a new output
path with `--jsonl`.

```sh
python -m bench.schedule_device_trace "$dir"
python -m unittest bench.test_schedule_device_trace
```

Each output row identifies the start, case, route and ordered plan.
It preserves the full kernel names, grid and block sizes, registers
per thread and shared bytes per block in launch order, including
repeated launches. The archive has one profile per public route.
The separate peak, warm and timed calls record plan identities only.
The replay checks those identities against the expected plan, and
compares each profile with a second copy's kernel names and geometry.
For motion it checks totals from the shot and between-shot counts
instead. The maxima below are separate observations across all routes.

| Development evidence | Count |
|---|---:|
| Case records across three starts | 744 |
| Public route profiles | 16,008 |
| Launches in those profiles | 760,420 |
| Profiles with a runner pass count to check | 13,559 |
| Launches of the ordinary route C | 12,517 |
| Largest reported registers per thread | 219 |
| Largest reported shared bytes per block | 98,992 |

All supplied pass counts agreed with one of the runner's alternatives.
The pass count excludes PyTorch and GEMM launches. The replay retains
them in the public profile. Stack bytes remain unknown throughout.
Missing compiled frame information cannot be inferred from register use.

**Nominal counts.** In 383 records C selected a pass plan with a nominal
count. The matching generated route agreed with C on its full launch
profile in all 383. Twelve nominal counts differed from the profile,
all for turned planes. Six went from 12 to 28 launches and six from
24 to 56. The latter profiles had 42 turns and 14 plane kernels.
The [slab path](../../runtime/cuda/lines/any.cu) chooses its slab size
at execution. A nominal pass count cannot stand in for the resulting
launch count. The runner supplied no fixed alternative for these rows.

**Named versus public calls.** The separate-kernel comparator K had
48 profiles that differed from its named call. In 36 the public call
used slabs and the launch count doubled. The other 12 had different
symbols at equal counts. Keep the public profile attached to the
public call even when the route labels match.

**Repeated observations.** Grouping by case, route and plan gave 5,342
keys. Only three keys changed across starts, all for `c11-48` on C, H
and K. Each route had the same 96 launches in the same order. Only
register counts changed, on 48 launches per route in start 3. For
example, 24 `strung_kernel` launches reported 40 registers in starts
1 and 2 and 36 in start 3. The records alone cannot identify the cause.
Keep the start in the observation key even when the plan agrees.
These observations do not validate the live observer in draft #737.

## Replay of refusals and trial choices

Use the three unpacked development starts [above](#reproduce-the-development-replay)
with the matching CPU extension. The [replay](../../bench/schedule_decisions.py)
checks their combined digest before reading any decisions. No device or
timing run is required.

```sh
PYTHONPATH=src MRLANG_WISDOM=0 python -m bench.schedule_decisions "$dir"
python -m pytest -q bench/test_schedule_decisions.py
```

Of 744 records, 141 had no pass decision. Eighteen shot records had trial
times but no recorded shortlist or workspace limit. The runner read the
shot decision separately, bypassing the lookup that supplied those fields.
These rows contribute only to the winner comparison below.

For the other 585, match the planner's given and short forms to the
separate enumeration. Check the names, movements, workspace, nominal
launch counts and structural refusal reasons. Then run
[`leading`](../../src/mrlang/_choices.py) on the raw predictions within
the pass workspace limit. Use the planner's adjusted predictions in
recorded shortlist order for [`near`](../../runtime/common/machines.h).

| Observation across 585 records | Count |
|---|---:|
| Matching structural refusal reasons | 16,266 |
| Passes excluded by workspace | 6,726 |
| Remaining passes excluded by ranking | 4,344 |
| Extra runnable names with identical short-form plan fingerprints and costs in bytes | 132 |
| Shortlisted candidates excluded by `near` | 24 |
| Matches for pass shortlist and initial trial order | 585 |

The separate kernels can acquire a private workspace charge after the
pass limit is set. In all three starts of `c10-29` and `c10-30`, that
charge brought the kernels above the recorded pass limit. Both calls
selected a pass. This comparison concerns estimated work buffers.
The hard device limit and measured peak have different scopes.

For all 603 measured decisions, apply [`taken`](../../runtime/common/machines.h)
to the complete recorded time table with each candidate's trial workspace.
Every result agreed with the stored choice. Fourteen chose a leaner
candidate over the fastest time. In 378 decisions the table held more
than four entries. The preliminary screen can leave entries in that
table even when they never reach the final comparison. Its overwrite of
the original times makes the exact finalist list unrecoverable from
these records. A future trace should retain both the preliminary samples
and the final ordered names from `_in_turns`. The comparison establishes
agreement on these inputs only.

## Replay the actual finalists

[Draft #737](https://github.com/mcencini/mrlang/pull/737) at 164d727c
records the short preliminary timings before overwriting them and the
ordered list of candidates that entered the final comparison. Use the
[cache example](#which-trial-supplied-a-cache-hit) in two separate processes
with this producer, then check the reports in a checkout with the matching
CPU selection rules and extension.

```sh
PYTHONPATH=src python -m bench.schedule_origin measured.json hit.json wisdom.json --replay
```

The check compares both ordered lists and the saved preliminary times
against the original report at the precision written to disk. It replays
the screen from unrounded measurements in shortlist order. A deadline
can shorten either stage. The native memory preference sees only the
finalists and their trial workspace. In independent evaluations,
`screening_loss` compares the best finalist with the best timed candidate.
`selection_loss` then compares a trial winner with the best finalist.
Memory preferences remain separate from timing errors. Without recorded
finalists the older combined comparison is retained and screening loss
is unknown. Exact replay rejects such a record.

With one and four CPU workers, each synthetic 16³ four-coil call screened
six candidates, compared four and reloaded the same trial ID after a
restart. The replay matched the separate kernels with one worker and a
pass plan with four. With the updated draft at 0c1b86f8, which filters
unavailable candidates before recording the shortlist, another run
matched the separate kernels with both worker counts. Each replay
matched its own original trial. The runs establish provenance only.
They cannot recover the missing lists from historical records.

### Production trace integration

[#737](https://github.com/mcencini/mrlang/pull/737) merged at `8e183ea3`
after the first judgment. The campaign baseline remains separate.
With the `0c1b86f8` change on `592dc9bd`, fresh CPU processes using
the [16³ example](#which-trial-supplied-a-cache-hit) screened six choices
and recorded four finalists on one worker and three on four workers.
The offline replay matched both orders, choices, cache slots, trial IDs
and library identities on reload. These counts describe the observations.
Deadlines and timings can change them.

The same change on `9c8cf3eb` passed the trial, provenance and retained
normal checks. Run `python -m pytest -q src/tests/test_choices.py
src/tests/test_retained_{normal,temporal}.py bench/test_schedule_{origin,trace,kernel_records}.py`
with the CPU environment above. The callback remains optional. Actual
launch records and stack evidence still need a development device.

## CUDA 12.6 block dimensions

The [offline checker](../../bench/schedule_launch_limits.py) reads
one cubin's ELF dump for the requested architecture and full symbol.
The [fixture](../../bench/fixtures/launch_bounds_sm86_cuda126.txt)
contains the ELF header and function metadata from
[three PTX entries](../../bench/fixtures/launch_bounds.ptx) compiled
for sm_86 by ptxas 12.6.85 and read by cuobjdump 12.6.77. Recheck
the parsed requirements without a GPU using the toolkit directory.

```sh
MRLANG_CUDA126_BIN=/path/to/cuda-12.6/bin python -m pytest -q bench/test_schedule_launch_limits.py
python -m bench.schedule_launch_limits bench/fixtures/launch_bounds_sm86_cuda126.txt sm_86 fixed 32 8 1
```

The example fails the required 16 × 8 × 2 shape even at the same
thread count. The maximum in the bounded entry limits the product
to 128 threads. The third entry supplies neither constraint. Its
limit stays unknown. Multiple images, duplicate names and malformed
dimensions are rejected. Meeting a compiled bound leaves device limits,
shared memory, occupancy and execution unverified. These synthetic
fixtures have no role in selecting or running a schedule.

## Compile-only build feedback

[Compare builds](../../bench/schedule_build_feedback.py) of the same unit
on an x86 host. These diagnostics complement the production library
comparisons in #414 and #417. The tests use saved text by default.
Regeneration requires only compilers. It runs no kernels.

```sh
export MRLANG_CUDA126_BIN=/path/to/cuda-12.6/bin
export MRLANG_X86_CXX="g++ clang++"
python -m bench.schedule_build_feedback bench/fixtures/stack.cpp x86 g++ clang++
python -m bench.schedule_build_feedback bench/fixtures/pressure.ptx cuda "$MRLANG_CUDA126_BIN" --arch sm_80 sm_86 --caps 52 51 32
python -m pytest -q bench/test_schedule_{build_feedback,launch_limits,resources,cpu_target}.py
```

With the same 64-float volatile array and red zone disabled, GCC 14.2
reported 272 bytes and Clang 18.1.8 reported 264 bytes of static stack.
Keep the original function names. GCC emits signatures and Clang emits
symbols. An unbounded dynamic frame has no known upper bound.

The synthetic PTX input keeps 48 volatile loads live. Both sm_80 and
sm_86 gave these results with ptxas 12.6.85 and cuobjdump 12.6.77.

| Requested register cap | Registers per thread | Stack bytes | Static spill stores (bytes) | Static spill loads (bytes) |
|---|---:|---:|---:|---:|
| Unset | 54 | 0 | 0 | 0 |
| 52 | 52 | 0 | 0 | 0 |
| 51 | 51 | 16 | 12 | 12 |
| 32 | 32 | 168 | 164 | 164 |

In all eight builds, LOCAL stayed at zero and static shared storage at
1,024 bytes. LOCAL alone misses the first spill at 51 registers. The
[51-register fixture](../../bench/fixtures/pressure_cuda126_sm86.txt)
combines the assembler log, resource usage and ELF function metadata
from one image. Join them by full name. Reuse the production diagnostic
patterns on each function's own properties row so missing counters stay
unknown and explicit zeros survive. Keep stack frame and image STACK
separate. The [launch fixture](../../bench/fixtures/launch_bounds.ptx)
also passes through this path since the pressure input has no declared
thread bounds.

These results describe a particular input and toolchain. They give no
execution count, dynamic shared allocation, occupancy or timing estimate.
Do not use the register threshold as a scheduling rule.

## CPU coverage at equal trial budgets

The [CPU probe](../../bench/schedule_cpu_coverage.py) compares six synthetic
four-coil SENSE normals on 2D and 3D grids in two fresh processes per
worker count. The [archive](data/cpu-coverage.jsonl) fixes the runtime,
lines library, Torch version, FFT backend, seeds and wait policy.
From the CPU environment above, reproduce in this order.

```sh
for repeat in 0 1; do
  for t in 1 4; do
    OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t \
      python -m bench.schedule_cpu_coverage --threads "$t"
  done
done
python -m pytest -q bench/test_schedule_cpu_coverage.py
```

With wisdom off, the probe enables trial timing and observes the
ordered shortlist and actual finalists of the existing CPU policy.
The full trace lists separate kernels last. The live order put them
second among equal predicted times. Preserve that order for ties.
The probe checks executable names against a second enumeration without
refusal records, forces each, and compares repeated public calls to
an independent complex128 centered Fourier reference. The maximum
absolute error divided by the maximum reference magnitude was 2.90e−7
or less across 156 forced choices. The other 216 of 372 reported
entries carry refusal reasons. No speed is assigned to those entries.
This covers all runnable ways in this build for these inputs. It cannot
establish which unimplemented transformations are legal or profitable.

Every live shortlist included all six or seven executable choices.
All 24 runs kept the fastest observed choice among the four finalists.
The live winner matched the fastest public median on all 12 one-worker
runs. With four workers, eight of twelve choices were within 5%.
On the 32 × 48 grid both processes chose passes over coils, losing
18% and 26%. The worst loss, 80% on 24 × 24 × 32, did not repeat.
The planner times its internal calls and evaluation measures warmed
public calls. Host load, timing noise and call scope can all affect
that gap. These observations locate the losses after screening without
establishing a general winner.

### Three-name comparison

Replay three names per policy with the same rule-based fallback. Charge
the intermediate bytes reported by the planner. Compare caps at the
fallback's charge and the largest reported charge. Both choices use
the same binaries. Three shuffled rounds supply the selection medians
and eleven separate rounds the evaluation medians. These calls are
shared across offline replays. The live trial above has its own budget.

Rank uses the reported cost. Greedy and exact also cover pass sequence,
thread ownership and the nearest workspace values around zero. Exact
enumerates all subsets containing the fallback, 408 across 48 budgets.
Greedy matched its retained names in all 48. Each cell below counts
cases that retained the fastest name, then cases that selected within
5% of the fastest feasible median, out of twelve.

| Workers | Workspace cap | Rank | Greedy | Exact |
|---:|---|---:|---:|---:|
| 1 | Fallback | 12 / 11 | 12 / 11 | 12 / 11 |
| 1 | Largest | 12 / 11 | 12 / 11 | 12 / 11 |
| 4 | Fallback | 11 / 11 | 9 / 9 | 9 / 9 |
| 4 | Largest | 9 / 7 | 9 / 9 | 9 / 9 |

The larger cap changes which three alternatives compete. Greater
structural coverage did not consistently improve the chosen time.
Keep the selection policy unchanged. Separate binary portfolios,
startup costs, new native transformations and peak memory beyond
the reported workspace still need independent comparisons.

## Four-worker call timing

The [timing probe](../../bench/schedule_cpu_call_scope.py) reuses the four
finalists per grid and process in #915. It checks the binary fingerprints,
FFT, Torch and wait policy from that archive. Each pair of fresh processes
covers the same six development grids twice. The second process reverses
the order of the four conditions. Two pairs overlapped compiler work.
The last pair ran after those builds. Host load was observed informally,
so differences across pairs cannot be attributed to load alone.

Replay the [recorded samples](data/cpu-call-scope.jsonl) or capture a
new pair in the same CPU environment as the coverage experiment.

```sh
python -m bench.schedule_cpu_call_scope
export MRLANG_WISDOM=0 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for repeat in 0 1; do
  python -m bench.schedule_cpu_call_scope --repeat "$repeat" || exit 1
done > /tmp/cpu-calls.jsonl
python -m bench.schedule_cpu_call_scope --archive /tmp/cpu-calls.jsonl
```

For each name the public operator and internal entry point use the same
input. For composed passes the probe also checks retained handle identity.
Before and after timing, all paths matched direct complex128 calculations
within 2.90e−7 relative maximum error. No input changed.

Choose the lowest median time per call from 25 singles or five groups
of five calls per name. Shuffle names each turn. Evaluate on separate
warmed public calls, 21 singles and seven groups of five. Each cell gives
the counts within 5% of the fastest finalist on **single / grouped**
evaluation. The last row rescores the original selections on fresh data.
It does not rerun the production adaptive timer, which takes the best of
up to three turns with a 5 ms timing target.

| Selection | Pair 1 of 12 | Pair 2 of 12 | Pair 3 of 12 | Total of 36 |
|---|---:|---:|---:|---:|
| Internal, singles | 10 / 7 | 11 / 12 | 11 / 7 | 32 / 26 |
| Internal, grouped | 7 / 10 | 10 / 12 | 10 / 8 | 27 / 30 |
| Public, singles | 8 / 5 | 11 / 11 | 11 / 8 | 30 / 24 |
| Public, grouped | 9 / 8 | 9 / 11 | 8 / 9 | 26 / 28 |
| Original #915 | 7 / 5 | 8 / 11 | 9 / 9 | 24 / 25 |

Changing the call path changed the selected name in 17 of 72 paired
comparisons. Changing the grouping changed it in 20 of 72. In the last
32 × 48 run the original passes choice took 105.3 µs against 87.5 µs for
coils in single calls, yet won the grouped evaluation. On 24 × 24 × 32
the original choice was within 5% in four of six single-call evaluations.
The earlier 80% loss did not recur at that magnitude on those singles.

Grouping can reverse the preferred schedule even when both evaluations
use public calls. Moving trials to the public entry point did not improve
the pooled counts at either grouping. Keep the planner unchanged. These
are repeated observations on six grids in one build. The separate cost
of the adaptive stop rule and portability across binaries remain open.

## Adaptive trials across CPU builds

The [timer probe](../../bench/schedule_cpu_timer.py) runs the existing
CPU `_in_turns` and `_best` on the same four finalists as #921.
The only timer parameter varied is the sizing target for each group,
5 ms as shipped and 1 ms as a comparison. The target is approximate.
A warm call and a sizing call precede each group. A wrapper counts
calls without reading a clock inside the timed loop. The trial clock
includes all three turns, sizing, warmup and scratch release, and
excludes candidate generation, binding and the earlier screening stage.

Both CPU builds use the same source, x86-64-v4 target, runtime, four
workers, FFT and workspace per name. The probe checks the fallback and
pass workspace against #915, and verifies the forced results and retained
handles before and after timing. The maximum absolute error relative to
the largest complex128 reference magnitude was 2.90e−7. Every trial
completed all three turns. These grids have less than 32 MiB workspace
spread, so the lean-memory preference cannot change the fastest pick.

### Results and payback

The [second capture](data/cpu-timer.jsonl) ran after the concurrent
compiler builds. Each build has two processes and six development grids.
The timer order alternates by grid and reverses in the paired process.
Counts compare the selected public median with the fastest finalist on
separate randomized **single / grouped** measurements, as in #921.
Minimum and median use identical samples. The last column estimates how
often the minimum selector recovers the measured trial cost against
the untimed first rule in 1,000 applications. This is a linear projection
of per-call savings, excluding any earlier startup costs.

| Compiler | Target | Median trial ms | Median calls | Minimum within 5% | Median within 5% | Recovered by 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| Clang 18.1.8 | 1 ms | 27.4 | 88.5 | 10 / 9 | 9 / 9 | 1 / 3 |
| Clang 18.1.8 | 5 ms | 111.3 | 299.5 | 12 / 9 | 11 / 8 | 0 / 0 |
| GCC 14.2 | 1 ms | 29.7 | 89.5 | 11 / 10 | 8 / 9 | 2 / 4 |
| GCC 14.2 | 5 ms | 90.4 | 303 | 10 / 9 | 9 / 11 | 0 / 0 |

For each build the untimed rule was within 5% in 9 / 6 cases.
Neither budget recovered trial time in 100 applications. The 1 ms
target cut setup but included a 277% grouped loss with Clang. Fastest
public names differed across builds in four of twelve comparisons for
each evaluation mode. The same names can also vary between fresh starts.

The [first capture](data/cpu-timer-busy.jsonl) overlapped other CPU
work. With a 1 ms target, the minimum selector was within 5% on 12 / 12
of 24 single / grouped comparisons across both builds, versus 17 / 17
at 5 ms. Load was uncontrolled and these figures provide no causal
estimate for the compiler or background work. Retain the production
timer. Anticipated reuse and the cost of the untimed fallback matter
when deciding whether a trial is worth running.

### Reproduce the timer comparison

```sh
python -m bench.schedule_cpu_timer
python -m bench.schedule_cpu_timer --archive docs/design/data/cpu-timer-busy.jsonl
python -m pytest -q bench/test_schedule_{cpu_timer,cpu_call_scope}.py
```

For a fresh Linux capture, start with the matching CPU environment
from #915 and an absolute `MRLANG_KERNELS` directory. Only the CPU
support and general-pass units are rebuilt. The two stripped libraries
were 700,600 bytes with Clang and 1,236,392 with GCC. One shared-host
build took 56 and 120 seconds respectively. Clang reported missed
vectorizations. The two builds share source and flags and differ in
binary size and build cost. This does not close the equal-binary-budget
portfolio comparison.

Keep launch settings and the compiled pass in the same loaded library.
In a preliminary probe, overriding only the plan library crashed at
launch construction. The public launcher queries capabilities with
null operands after setting a flag in the library. A separate library
does not receive that flag. The benchmark now checks this binding before
any forced call. Only consistent builds are in the archives.

```bash
set -e
work=$(mktemp -d)
for cxx in g++ clang++; do
  mkdir "$work/$cxx"
  for file in "$MRLANG_KERNELS"/*.so; do
    [[ $(basename "$file") == lines_cpu_* ]] || ln -s "$file" "$work/$cxx/"
  done
  "$cxx" -std=c++17 -O3 -march=x86-64-v4 -DMRLANG_LINES_LIBRARY \
    -ffp-contract=fast -fno-math-errno -Wno-psabi -fopenmp-simd \
    -fPIC -shared -s -x c++ runtime/cuda/lines/{support,any}.cu \
    -o "$work/$cxx/lines_cpu_x86-64-v4.so"
done
export MRLANG_WISDOM=0 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for spec in clang++:0 g++:0 g++:1 clang++:1; do
  dir="$work/${spec%:*}"
  MRLANG_KERNELS="$dir" python -m bench.schedule_cpu_timer \
    --library "$dir/lines_cpu_x86-64-v4.so" --repeat "${spec#*:}"
done > "$work/capture.jsonl"
python -m bench.schedule_cpu_timer --archive "$work/capture.jsonl"
```

The first capture used the opposite build order. The row format records
each turn as timed calls, microseconds per timed call and total group
wall time in microseconds, including warmup and sizing. Compare only
complete pairs of processes per build.

## Trial payback in repeated CPU solves

The [reuse probe](../../bench/schedule_cpu_reuse.py) measures complete
eight-step CG solves with a four-coil SENSE normal, two alternating
right-hand sides and a 0.05 diagonal shift. Four useful solves run with
the untimed rule. After those four, the available choices are to retain
the normal or construct a replacement with 1 or 5 ms timing groups.
The first replacement solve pays for operator construction, screening,
the adaptive trial, binding and execution. All three paths then reuse
their own operator. This addresses switching an already running workload
with no saved wisdom. It does not measure a persistent cache hit.

Each of the six #915 grids runs twice per library on four workers.
The [first capture](data/cpu-reuse-concurrent.jsonl) overlapped builds.
The [second](data/cpu-reuse-reversed.jsonl) reversed compiler order
and overlapped tests. The [third](data/cpu-reuse.jsonl) followed the
compiler work. These are 72 repeated observations of six development
grids on one shared host. Each observation has four initial solves and
100 more per alternative, interleaved in a seeded random order. All
21,888 solves took eight iterations. The largest relative image error
against a separate complex128 iteration using direct centered FFTs was
2.36e−7 or less. This checks a finite trace, without assuming convergence.

### Deciding before a trial

Use the median time T of initial solves two through four, excluding
first use. With R solves left and target B milliseconds, admit a trial
only if a hypothetical 5% saving covers its nominal cost.

```text
0.05 R T ≥ 3 × 4 × (B + 2 T / 8)
```

Each of three turns sizes and warms a group for each of four finalists.
T/8 includes solver overhead. The estimate omits screening and binding
and does not guarantee a saving. The decision uses only those completed
solves and requested reuse. Separate later times score the decision.
All timings include the four common solves. A win means a strictly
smaller total than keeping the rule. The last column sums elapsed time
over all 72 observations.

| Additional solves | Policy | Trials | Wins | Within 5% of best | Seconds |
|---:|---|---:|---:|---:|---:|
| 10 | Keep rule | 0 | 0 | 72 | 13.60 |
| 10 | Always 1 ms | 72 | 0 | 4 | 19.96 |
| 10 | Always 5 ms | 72 | 0 | 0 | 25.84 |
| 100 | Keep rule | 0 | 0 | 56 | 45.79 |
| 100 | Always 1 ms | 72 | 23 | 23 | 49.52 |
| 100 | Admit 1 ms by reuse | 22 | 9 | 48 | 47.80 |
| 100 | Always 5 ms | 72 | 10 | 6 | 55.41 |
| 100 | Admit 5 ms by reuse | 0 | 0 | 56 | 45.79 |

Both admission rules skipped every trial at ten additional solves.
At 100, the 1 ms rule avoided 50 trials but missed 14 of the 23 observed
wins. Only four of its nine wins used a different plan name. Variation
between runs of the same plan can look like a benefit. The estimated
cost alone cannot establish that an alternative plan will be faster.

The replay also projects 1,000 additional solves by extending the
measured sequence with its median after the first timed solve. At
that horizon the 1 ms rule admits all trials. Its projected total
was 282.36 seconds against 284.99 seconds for retaining the rule.
This small projected difference varied by build and process. Keep the
production policy unchanged. A useful next test would compare measured
long workloads with different eligible alternatives at matched memory
and build costs.

### Reproduce the reuse comparison

Run the following from the repository root to reproduce the table.
Each file also supports `python -m bench.schedule_cpu_reuse --archive PATH`
for separate library results.

```python
import json
from bench.schedule_cpu_reuse import DATA, report

results = []
for name in ("cpu-reuse-concurrent", "cpu-reuse-reversed", "cpu-reuse"):
    rows = (DATA / (name + ".jsonl")).read_text().splitlines()
    results.extend(report(list(map(json.loads, rows))))
for remaining in (10, 100, 1000):
    runs = [r["stats"] for r in results if r["remaining"] == remaining]
    for policy in runs[0]:
        print(remaining, policy, [
            sum(r[policy][k] for r in runs)
            for k in ("trials", "paid", "near_best", "total_ms")
        ])
```

To collect a fresh file, use the two matching kernel directories from
[the adaptive trial build](#reproduce-the-timer-comparison). Disable
wisdom for the entire process. The probe temporarily enables trial timing
on the trial arms only and records all twelve final groups per trial.
The public operator and launch settings must use the same library.

```bash
set -e
export MRLANG_WISDOM=0 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for spec in g++:0 clang++:0 clang++:1 g++:1; do
  MRLANG_KERNELS="$work/${spec%:*}" python -m bench.schedule_cpu_reuse \
    --repeat "${spec#*:}"
done > "$work/solves.jsonl"
python -m bench.schedule_cpu_reuse --archive "$work/solves.jsonl"
python -m pytest -q bench/test_schedule_cpu_reuse.py
```

## Measuring 1,000 additional solves

The previous projection assumed that the median of solves 2–100 would
persist. To check this assumption, the [reuse probe](../../bench/schedule_cpu_reuse.py)
now supports a 1,000-solve capture. It still makes the admission decision
from the four original solves. The forecast below uses just the first
100 observations per arm of the **new** capture. The remaining 900
are measured separately. No forecast drives a scheduling decision.

On the same six development grids, two fresh processes per build gave
24 observations and 72,096 complete eight-step CG solves. Every result
was checked against the independent complex128 iterations with maximum
relative image error below 2.36e-7. The public normal stayed bound
throughout each arm. The [GCC](data/cpu-horizon-gcc.jsonl) and
[Clang](data/cpu-horizon-clang.jsonl) captures used the two builds
above and the Python selection path at `592dc9bd`. Other compilation
and tests shared the CPU. The first Clang process overlapped heavy
contention. Do not rank the two compilers from these data.

| Policy | Total seconds at 10 | At 100 | At 1,000 | Forecast at 1,000 | Wins at 1,000 | Changed plan | Wins ≥5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Keep rule | 8.05 | 33.35 | 224.65 | 247.89 | 0 | 0 | 0 |
| Always 1 ms | 9.94 | 27.47 | 191.57 | 154.12 | 14 | 13 | 11 |
| Admit 1 ms by reuse | 8.05 | 27.53 | 191.57 | 154.12 | 14 | 13 | 11 |
| Always 5 ms | 12.18 | 30.09 | 194.68 | 167.01 | 12 | 11 | 9 |
| Admit 5 ms by reuse | 8.05 | 27.40 | 194.67 | 166.97 | 12 | 11 | 9 |

Totals include the four useful solves and all replacement setup. At
1,000 additional solves, the 1 ms forecast predicted 15 wins. Two of
those lost and one predicted loss won. At 5 ms the corresponding counts
were 11, one and two. The shorter horizon at 100 solves also reversed
the previous aggregate result. Timing and system load matter.

For 1 ms groups, every saving of at least 5% coincided with a different
selected plan. Ten came from the twelve 2D observations and one from
the twelve 3D observations. The median ratios of trial cost to rule cost
were 0.629 and 1.024 respectively. The worst regression was 41% on a
3D grid. Omitting the first Clang process as a sensitivity check leaves
98.11 seconds against 105.24 seconds for keeping the rule. The median
ratio in that subset was 0.995. A few costly observations account for
much of the total saving. These results warrant a separate controlled
comparison of the different work distributions. They do not establish
a production threshold by dimension or reuse count.

### Reproduce the measured comparison

Run the following from the repository root. Archive validation requires
two complete builds, original case order within each build and exactly
1,000 subsequent solves per arm. The shorter files from #931 retain
their explicit projection at this horizon.

```python
import json
from statistics import median
from bench.schedule_cpu_reuse import DATA, LONG, PREFIX, replay, report, source

rows = [json.loads(line) for name in ("gcc", "clang")
        for line in (DATA / f"cpu-horizon-{name}.jsonl").read_text().splitlines()]
results = list(report(rows, observed=LONG))
for n in (10, 100, LONG):
    runs = [r["stats"] for r in results if r["remaining"] == n]
    for policy in runs[0]:
        print(n, policy, {k: (max if k == "worst_vs_rule" else sum)(
            r[policy][k] for r in runs) for k in runs[0][policy]})

cases = source()
for dim in (2, 3):
    ratios = []
    for i, row in enumerate(rows):
        base = cases[i % len(cases)]
        if len(base["shape"]) == dim:
            _, cost = replay(row, base, row["repeat"], PREFIX + LONG, observed=LONG)
            ratios.append(cost["1"] / cost["rule"])
    print(dim, median(ratios), sum(x <= 0.95 for x in ratios))
```

For a new capture add `--observed 1000` to **both** the collection
and archive commands in [the previous procedure](#reproduce-the-reuse-comparison).
The full output can stay in one file. Run
`python -m pytest -q bench/test_schedule_cpu_{reuse,horizon}.py`.

## CPU work distribution on matched graphs

Can we predict which problems benefit from changing only how workers
divide a fixed transform? Compare two eligible schedules with the same
transform order, fusions, launch count and modeled bytes moved. In the
formula choice each worker takes a coil through the passes and waits
its turn to add to the output. The alternative shares work within each
pass and requires no more intermediate workspace than the formula choice.
Both already exist in each binary. This measures a choice within that
budget. The workspace check excludes plan metadata and simultaneous
residency of both handles.

The [CPU driver](../../bench/schedule_cpu_distribution.py) uses four
matched 2D and 3D volumes with four or eight coils, continuous masks,
two right-hand sides, GCC and Clang and two fresh processes per build
and worker count. Reverse grid order in the second process. Randomize
the two schedules' order for each solve. Charge common discovery once,
then force a fresh normal on first use and retain it across all 36 solves.
Check every eight-step CG result against a separate complex128 Fourier
implementation. Verify the plan, handle identity and unmodified inputs.

Compare the following policies using the same measurements.

* Always distribute by coil or always share each pass.
* Share if there are at most three launches per coil. This tests the
  observation in #938. Here this exactly separates 2D from 3D, so
  neither depth nor dimension can be identified as the cause.
* Measure both candidates on four paired solves. Switch only after
  three warm wins of at least 5% and projected savings sufficient to
  cover the additional four solves over the next 32. Charge both
  prefixes even if the trial keeps the formula choice. Later times
  never participate in the decision.

In [192 observations](data/cpu-distribution.jsonl) the matched
formula arm cost 78.63 s. Always sharing cost 118.23 s. The depth
rule cost 76.51 s but stayed within 5% of the faster arm only 148 times,
against 150 for the formula. The paid trial cost 88.51 s and switched
18 times. Even a good prediction has little time to repay its cost here.

| Workers | Grid | Median shared / coil time | Wins ≥5% | Losses >5% |
|---:|---|---:|---:|---:|
| 1 | 2D | 1.149 | 7 | 21 |
| 1 | 3D | 1.320 | 2 | 28 |
| 2 | 2D | 1.051 | 12 | 16 |
| 2 | 3D | 2.068 | 0 | 32 |
| 4 | 2D | 0.775 | 21 | 5 |
| 4 | 3D | 2.557 | 0 | 32 |

### Four-worker recheck

Repeat with [eight different synthetic shapes and fresh inputs](data/cpu-distribution-recheck.jsonl)
on four workers. On the 32 new 3D pairs sharing lost by more than
5% every time (median ratio 2.709). On the 32 new 2D pairs sharing
won 18 and lost nine by that margin (median 0.922). The depth rule
cost 27.76 s against 28.49 s for the formula and 34.40 s for the paid
trial. Across both archives the largest relative error in 18,432
solves was below 2.63e-7.

The 2D effect is unstable. In the first recheck process for each build
the ratios of total shared to total coil time were 1.227 (Clang) and
1.068 (GCC). In reverse order they were 0.760 and 0.713 respectively.
These were shared-host runs with concurrent builds and tests. Neither
host load nor startup position is isolated. Keep the existing default.
The strongest observation is the cost of sharing on deeper graphs.
Check intermediate traffic and worker waits separately before using
a structural rule for shallow graphs.

After #737 the CPU coverage tool now reads ordered finalists directly.
When preliminary times are present the native selection loss covers
only finalists. The tool preserves that loss and reports combined loss
against the best timed candidate separately. If screening and final
selection each lose 10%, the combined loss is 21%.

### Reproduce the work distribution comparison

Run the build portion of [the timer procedure](#reproduce-the-timer-comparison)
to prepare both libraries. Use the same CPU runtime with attached workers
and the Torch FFT backend. The checked-in files retain process order
within each build and worker count. To regenerate in a scratch directory
and replay from the repository root, use Bash.

```bash
export CUDA_VISIBLE_DEVICES='' MRLANG_WISDOM=0 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
for tag in g++:4:0 clang++:2:0 clang++:4:0 g++:2:0 g++:2:1 clang++:4:1 clang++:2:1 g++:4:1 \
           g++:1:0 clang++:1:0 clang++:1:1 g++:1:1; do
  IFS=: read -r cxx t rep <<< "$tag"
  MRLANG_KERNELS="$work/$cxx" OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t \
    python -m bench.schedule_cpu_distribution --threads "$t" --repeat "$rep" > "$work/grid-$tag.jsonl"
done
for tag in clang++:0 g++:0 g++:1 clang++:1; do
  MRLANG_KERNELS="$work/${tag%:*}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    python -m bench.schedule_cpu_distribution --threads 4 --repeat "${tag#*:}" --recheck > "$work/recheck-$tag.jsonl"
done
cat "$work"/grid-*.jsonl > "$work/cpu-distribution.jsonl"
cat "$work"/recheck-*.jsonl > "$work/cpu-distribution-recheck.jsonl"
python -m bench.schedule_cpu_distribution --archive "$work/cpu-distribution.jsonl"
python -m bench.schedule_cpu_distribution --recheck --archive "$work/cpu-distribution-recheck.jsonl"
```

Omit `--archive PATH` to replay the checked-in files. Run
`python -m pytest -q bench/test_schedule_{cpu_distribution,cpu_coverage}.py`.

## Worker waits and FFT buffer visits

The [earlier comparison](#cpu-work-distribution-on-matched-graphs)
matched transform graphs, planner traffic and launch count. It left
open how the CPU executes the graph. The [new probe](../../bench/schedule_cpu_waits.py)
checks the same pair selection on retained public SENSE normals.
It separates waiting for an earlier coil to write a group of rows
from the work the two schedules send through the FFT library.

The four grids each use four and eight coils with continuous masks.
Run four workers with affinity to either four or two logical CPUs.
Each GCC and Clang build has two fresh processes per affinity and
instrumentation setting. Reverse grid order and the order of control
and probe processes for the second repeat. Randomize the two schedules
within each block. Exclude one warm block and record three blocks of
six applications for each schedule. Check the last result of every
block against a separate complex128 Fourier calculation, including
warmup. Check the retained plan and inputs too. The maximum relative
infinity error was below 3.0e-7 across [128 observations](data/cpu-waits.jsonl).

### What each schedule actually did

These counts were stable in every measured instrumented block.
FFT traffic is the logical buffer size at each CPU FFT call, charged
once for input and once for output. One complex64 value takes eight
bytes. Scratch is the sum of requests to `mrlang_take` from the lines
library. It includes reused buffers. Neither counter measures DRAM
traffic, cache misses, library-internal work or peak resident memory.

| Grid | FFT calls per coil, coils / passes | FFT bytes per voxel per coil | Scratch bytes requested per voxel per coil |
|---|---:|---:|---:|
| 64 × 64 | 2 / 4 | 32 / 64 | 8 / 16 |
| 96 × 128 | 2 / 4 | 32 / 64 | 8.5 / 16 |
| 16 × 16 × 16 | 2 / 64 | 32 / 64 | 8 / 20 |
| 12 × 32 × 32 | 2 / 88 | 32 / 64 | 8 / 24 |

The coil schedule packs the transformed axes into a multidimensional
FFT in each direction and runs a single outer work region. The pass
schedule instead makes three outer regions per coil. On these 2D
grids each of those regions ran just one callback. The 3D grids
also split the transforms into many smaller calls. Matching the
abstract pass count and modeled bytes missed this difference in
lowering. A cost model should count the actual FFT batches, their
extents and their work regions before ranking by graph traffic alone.

### Timing sensitivity

The control ratio is the median across 16 observations of the median
pass block time divided by the median coil block time. The same
calculation on the separately instrumented processes is shown for
comparison. A win or loss requires a difference greater than 5%.
Wait share is the median fraction of summed coil callback wall time
between a first failed acquisition and return from the turn wait.
It includes descheduling. Summed callback time can exceed elapsed time.
The pass schedule made no turn checks.

| CPUs available | Grid | Control ratio | Pass wins / losses | Probe ratio | Coil wait share |
|---:|---|---:|---:|---:|---:|
| 2 | 2D | 0.817 | 9 / 6 | 1.523 | 0% |
| 2 | 3D | 2.376 | 0 / 16 | 2.444 | 0% |
| 4 | 2D | 0.480 | 9 / 6 | 1.211 | 22.9% |
| 4 | 3D | 3.342 | 4 / 11 | 4.173 | 21.2% |

Zero median wait does not imply good utilization. On two CPUs the
median summed coil callback time occupied only about 24% of four
workers times outer region duration. That denominator also includes
dispatch, idle workers and join time. It does not isolate a barrier.

On four CPUs the first and reversed 2D control ratios were 0.130 and
1.609. Even the 3D controls included four pass wins here. This measures
warm standalone products, whereas #941 measured repeated complete
solves. Host load changed during the experiment and the probes add
overhead. The between-process timing differences cannot establish a
causal effect of affinity or estimate the speedup from removing waits.
Keep the production default. Next compare transform batching and work
distribution independently with equivalent output ordering.

### Reproduce the worker comparison

```bash
python -m bench.schedule_cpu_waits
python -m pytest -q bench/test_schedule_cpu_{waits,distribution,coverage}.py
```

For a new Linux run use the [timer build procedure](#reproduce-the-timer-comparison)
to prepare the two clean directories under `$work`. Use a matching
runtime with a four-worker Torch FFT backend and logical CPUs 0–3
available. The [probe builder](../../bench/schedule_cpu_waits_build.py)
copies the runtime sources to a temporary directory, checks four
insertion sites and wraps two calls at link time. It never replaces
the production library. Run a single caller and read counters between
synchronous operations. The probe has space for 128 distinct worker
threads over the process lifetime. Its nested serial scopes are
excluded from the outer callback totals.

```bash
set -e
export CUDA_VISIBLE_DEVICES='' MRLANG_WISDOM=0 OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
for cxx in g++ clang++; do
  python -m bench.schedule_cpu_waits_build "$work/probe-$cxx" --compiler "$cxx"
done
for tag in clang++:0:3 g++:0:1 g++:0:3 clang++:0:1 clang++:1:1 g++:1:3 g++:1:1 clang++:1:3; do
  IFS=: read -r cxx rep last <<< "$tag"
  order=("$cxx" "probe-$cxx")
  if [[ $rep == 1 ]]; then order=("probe-$cxx" "$cxx"); fi
  for build in "${order[@]}"; do
    MRLANG_KERNELS="$work/$build" taskset -c "0-$last" python -m bench.schedule_cpu_waits \
      --compiler "$cxx" --repeat "$rep" > "$work/profile-$build-$tag.jsonl"
  done
done
cat "$work"/profile-*.jsonl > "$work/cpu-waits.jsonl"
python -m bench.schedule_cpu_waits --archive "$work/cpu-waits.jsonl"
```

## FFT batching and ordered CPU writes

Keep the multidimensional FFT. Consider serial coil traversal in the
small-problem trial set. Retain the current production rule pending
independent CPU shapes, setup and selection costs. The
[experiment](../../bench/schedule_cpu_batch.py) runs on synthetic data.
It applies [three controls](../../bench/schedule_cpu_batch.patch) to
temporary CPU builds only. The shipped planner, shortlist and runtime
are unchanged.

- `axiswise` calls the same strided FFT for each active axis, innermost
  first, under the usual parallel coil ownership and ordered writes.
- `parked` keeps those workers and the multidimensional FFT. If a
  preceding coil has yet to publish its row group, a worker waits on a
  condition variable. Publication and cancellation take the same lock
  and notify all groups. The acquire check still avoids the lock for
  ready reads. Notification costs and the lock on publication are part
  of this comparison.
- `serial` sends the coil loop to one worker. It keeps the FFT, row
  checks and addition order. This removes team work and simultaneous
  producers together. It cannot isolate the cost of the atomic checks.
- The controls use the same graph as the formula's `coils` plan and
  the earlier `passes` comparison. Only whole parts without preceding
  passes qualify. No new FFT kernel or solver is involved.

The [160 observations](data/cpu-batch.jsonl) cover four shapes, four
and eight coils, both process orders and two clean compiler builds.
Every forced handle stayed bound. Each normal block's last output
agreed with a complex128 reference within 3.0e-7 relative infinity
error. The serial and parked outputs also matched the ordinary coil
output exactly. On the instrumented build the three multidimensional
paths made two FFT calls per coil. Splitting raised that to four in
2D and six in 3D, doubling or tripling the 32 logical bytes per
coil-voxel. Scratch requests and row checks stayed equal. These counts
measure ABI visits, not physical memory traffic or peak use.

Times below are medians of paired block-median ratios to `coils`.
Lower is faster. Each cell covers eight pairs across two shapes, two
coil counts and two orders. Each pair uses one warm block and three
timed blocks per method in shuffled order. Four workers were attached
even with affinity restricted to two CPUs. The probe did not vote.

| CPUs | Build | Calls per block | Rank | Serial | Parked | Axiswise | Passes |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | GCC | 6 | 2 | 0.804 | 1.135 | 1.171 | 1.425 |
| 2 | GCC | 6 | 3 | 0.756 | 1.041 | 1.299 | 3.387 |
| 2 | Clang | 6 | 2 | 1.035 | 1.220 | 1.211 | 1.558 |
| 2 | Clang | 6 | 3 | 0.877 | 1.142 | 1.601 | 3.464 |
| 4 | GCC | 6 | 2 | 0.650 | 1.255 | 1.194 | 1.808 |
| 4 | GCC | 6 | 3 | 0.949 | 1.114 | 1.291 | 5.669 |
| 4 | Clang | 6 | 2 | 0.810 | 1.241 | 1.106 | 1.258 |
| 4 | Clang | 6 | 3 | 1.022 | 1.226 | 1.493 | 5.042 |
| 4 | GCC | 48 | 2 | 0.743 | 1.197 | 1.152 | 1.732 |
| 4 | GCC | 48 | 3 | 1.101 | 1.202 | 1.348 | 6.111 |
| 4 | Clang | 48 | 2 | 0.875 | 1.195 | 1.154 | 1.596 |
| 4 | Clang | 48 | 3 | 1.101 | 1.184 | 1.411 | 5.296 |

For six calls serial won 46/64 pairs, parked 19/64 and axiswise
9/64. At four CPUs the instrumented median fraction of summed callback
time waiting in 3D fell from 43.2% to 26.6% with parking. In 2D it
rose from 31.5% to 32.6%. Serial had no stalls. Shared host load,
preemption and instrumentation affect these observations. The parked
wait fraction excludes the publisher lock. Lower waiting alone did
not make parking faster.

### Retained CG comparison

Repeat the four-CPU comparison with two alternating right-hand sides,
eight CG steps and the same public normal retained across 36 solves.
The first four include binding and warmup. Compare sums over the
following 32. All 2,304 solves across the two paths agreed with
independent complex128 iterates within 1.92e-7 relative L2 error.

| Rank | Serial wins, 48 normal calls | Serial wins, CG | Median serial / parallel CG |
|---|---:|---:|---:|
| 2D | 12/16 | 13/16 | 0.869 |
| 3D | 6/16 | 9/16 | 0.970 |

The split by volume is sharper. Serial won all 16 CG comparisons on
64 × 64 and 16³. It won five of eight on 96 × 128 and one of eight
on 12 × 32 × 32. The serial plan reported one quarter of parallel
workspace here. This is a retrospective observation on eight synthetic
problems. Recheck it on new CPU shapes and include trial costs before
using it to choose a schedule.

### Reproduce the batching controls

Use the environment of the [worker comparison](#reproduce-the-worker-comparison)
and a new temporary directory. The private builder checks the source
digest before applying the zero-context patch. Use the revision of
this report if the runtime has since changed. GCC and Clang clean
libraries were 1,236,424 and 700,632 bytes. Concurrent builds took
109 and 50 seconds respectively. All compared ways share one build
per compiler. These are whole-library costs, not incremental costs of
an individual way.

```bash
set -e
work=$(mktemp -d)
export CUDA_VISIBLE_DEVICES='' MRLANG_WISDOM=0 OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
for cxx in g++ clang++; do
  python -m bench.schedule_cpu_waits_build "$work/$cxx" --batch --clean --compiler "$cxx"
done
python -m bench.schedule_cpu_waits_build "$work/probe" --batch --compiler clang++
for build in probe clang++ g++; do
  cxx=$build
  if [[ $build == probe ]]; then cxx=clang++; fi
  for rep in 0 1; do
    for last in 1 3; do
      MRLANG_KERNELS="$work/$build" taskset -c "0-$last" python -m bench.schedule_cpu_batch \
        --compiler "$cxx" --repeat "$rep" > "$work/$build-$rep-$last.jsonl"
    done
    if [[ $build != probe ]]; then
      for mode in long cg; do
        MRLANG_KERNELS="$work/$build" taskset -c 0-3 python -m bench.schedule_cpu_batch \
          --compiler "$cxx" --repeat "$rep" "--$mode" > "$work/$build-$rep-$mode.jsonl"
      done
    fi
  done
done
cat "$work"/*.jsonl > "$work/archive"
python -m bench.schedule_cpu_batch --archive "$work/archive"
python -m pytest -q bench/test_schedule_cpu_{batch,waits,distribution,coverage}.py
```

## Repaired choice on one development start

[Claude's A40 development archive](https://github.com/mcencini/mrlang/commit/0912a19caf)
contains one nine-round start of commit f7cb4664. Independently replaying
the raw public records with the same scorer a738c358 gave **248/248**
primary hits, 184 with zero allowance and 246 at 1% sensitivity.
The largest primary time ratio was 1.043885. Dropping any one of the
nine rounds changed the fastest eligible comparator for 73 cases, but
never changed a primary hit. The previous miss c11-16 measured 1.002032
in this run. One start cannot establish repeatability or replace the
independent evaluation.

The archive contains exactly the first A40 block in manifest order.
The uncompressed SHA256 is
`851577ff5bd4b7a17ec5c34909336f08c78a7a4de174fe61eea8f4466d6715f1`.
With the development manifest and the scorer from the reproduction
above and archive commit 0912a19caf available, run

```bash
git show 0912a19caf:bench/schedule_data/after_final/choice-development.jsonl.xz | xz -dc > "$dir/one.jsonl"
python bench/schedule_v2_score.py "$dir/dev.json" "$dir/one.jsonl" --device A40 > "$dir/one.json"
```

Read each row's `starts[0]` and count `hit` under `strict`,
`zero_allowance` and `sensitivity`. The unmodified scorer reports
the overall membership mismatch and 496 missing rows for starts two
and three. Its nonzero exit is expected. No records are duplicated to
complete the aggregate.
