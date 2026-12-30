# Scheduling acceptance on development data

[Issue #412](https://github.com/mcencini/mrlang/issues/412) has S0 checked.
The remaining stages need more evidence. This review uses CPU tests and
read-only replay of all three published development starts. It does
not change the selection policy, scorer, budgets or campaign.

## Coverage

Test names below refer to `bench/test_schedule_*.py`.

| Stage | Reproducible evidence | Missing evidence |
|---|---|---|
| S0 Loss attribution | `regret` checks losses, exclusions and ties. The producer and independent evaluation are recorded in #431 and #436. | Continue checking actual identity at each call in #618. |
| S1 Planner trace | `trace` checks wisdom records. [Reference replay](schedule-history.md#enumeration-and-execution-checks) checks #332, #372 and #402 through native enumeration, named restoration and CPU execution. [Draft #737](https://github.com/mcencini/mrlang/pull/737) adds shortlist and per-launch resources. | Reconcile identity, transformations, rejection, resources and provenance with actual device launches. Confirm kernel behavior on the device. |
| S2 Target facts | `cpu_target` checks CPU topology and ISA. `resources` distinguishes measured and unknown facts. | Complete target queries, cost integration and cache invalidation across architectures, flags and drivers. See #590 for AMD and Metal. |
| S3 Compiler diagnostics | `resources` tests CUDA assembler facts and limits. #414 and #417 describe comparisons. | Complete versioned fixtures and launch limits across toolchains. Static spill counts do not measure traffic. |
| S4 Search | `runtime/common/compose.h` enumerates named ways. `search` checks small offline spaces and retention. | Cover combinations by slab, storage versus recomputation and general legality and coverage of new transformations. |
| S5 Portfolio | `portfolio` and `budget_replay` exercise synthetic pruning, calibration and budgets. | Match build, startup, workspace and trial costs on hardware. A simulated choice gives no speed guarantee. |
| S6 Integration | CPU public normal checks below exercise reused operators. The three device archives record one target and toolchain. | Complete backend-specific lowering, numerical and performance checks. CPU emulation cannot validate device synchronization. |
| S7 Experiments | The replay below tests manifest order and per-start coverage. | Complete independent evaluation, end-to-end solves, peak memory, exhaustive subset and timing distribution, build and startup costs. No transfer to a second card established. |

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
python -m unittest bench.test_schedule_v2_score
python bench/schedule_v2_score.py "$dir/dev.json" "$dir/r1.jsonl" "$dir/r2.jsonl" "$dir/r3.jsonl" --device A40 > "$dir/result.json"
```

The expected nonzero exit indicates no acceptance verdict. The development
manifest SHA256 is `652b8672f8f2f385b81970a3235bf6eeba3c71e6d9a6c9f8acf63aadceb19199`.
All 744 identifiers match the manifest in order. With Python 3.12.14
the unpacked inputs in order have combined SHA256
`7e8ae4aebae4ed3db15bb015d82c86958bfaea6d39937fc8f87b4c2477c43f71`.
The scorer passed 26 tests. Its JSON output has SHA256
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
