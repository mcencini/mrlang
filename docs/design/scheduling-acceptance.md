# Scheduling acceptance on development data

[Issue #412](https://github.com/mcencini/mrlang/issues/412) has S0 checked.
The remaining stages need more evidence. This review uses CPU tests and
read-only replay of two previously published development starts. It does
not change the selection policy, scorer, budgets or campaign.

## Coverage

Test names below refer to `bench/test_schedule_*.py`.

| Stage | Reproducible evidence | Missing evidence |
|---|---|---|
| S0 Loss attribution | `regret` checks losses, exclusions and ties. The producer and independent evaluation are recorded in #431 and #436. | Continue checking actual identity at each call in #618. |
| S1 Planner trace | `trace` checks wisdom records. [Draft #737](https://github.com/mcencini/mrlang/pull/737) adds shortlist and per-launch resources. | Reconcile identity, transformations, rejection, resources and provenance with actual device launches. Demonstrate reference strategies #332, #372 and #402 through general planner rules. |
| S2 Target facts | `cpu_target` checks CPU topology and ISA. `resources` distinguishes measured and unknown facts. | Complete target queries, cost integration and cache invalidation across architectures, flags and drivers. See #590 for AMD and Metal. |
| S3 Compiler diagnostics | `resources` tests CUDA assembler facts and limits. #414 and #417 describe comparisons. | Complete versioned fixtures and launch limits across toolchains. Static spill counts do not measure traffic. |
| S4 Search | `runtime/common/compose.h` enumerates named ways. `search` checks small offline spaces and retention. | Cover combinations by slab, storage versus recomputation and general legality and coverage of new transformations. |
| S5 Portfolio | `portfolio` and `budget_replay` exercise synthetic pruning, calibration and budgets. | Match build, startup, workspace and trial costs on hardware. A simulated choice gives no speed guarantee. |
| S6 Integration | CPU public normal checks below exercise reused operators. The two device archives record one target and toolchain. | Complete backend-specific lowering, numerical and performance checks. CPU emulation cannot validate device synchronization. |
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

## Reproduce the two-start snapshot

Use the scorer in a checkout of [#618](https://github.com/mcencini/mrlang/pull/618)
at a738c358 with archive commit df2e0b0a available locally.
The device argument selects existing rows. No runner is involved.

```bash
dir=$(mktemp -d)
src=df2e0b0a:bench/schedule_data
git show "$src/frozen_v2/dev.json" > "$dir/dev.json"
for i in 1 2; do
    git show "$src/runner-campaign-e74adb02-start-$i.jsonl.xz" | xz -dc > "$dir/r$i.jsonl"
done
python -m unittest bench.test_schedule_v2_score
python bench/schedule_v2_score.py "$dir/dev.json" "$dir/r1.jsonl" "$dir/r2.jsonl" --device A40 > "$dir/result.json"
```

The expected nonzero exit indicates no acceptance verdict. The development
manifest SHA256 is `652b8672f8f2f385b81970a3235bf6eeba3c71e6d9a6c9f8acf63aadceb19199`.
Both starts match their 248 identifiers in order. The only diagnostics were
the membership flag and 248 missing third-start rows. Count hits per start,
without inventing measurements for missing rows.

| Development start | Primary hits | Zero allowance | 1% sensitivity | Largest C/B |
|---|---:|---:|---:|---:|
| 1 | 248 | 185 | 246 | 1.04582 |
| 2 | 247 | 185 | 245 | 1.05097 |

For `c11-16` the four-launch to eight-launch trial ratio moved from
1.05161 to 1.04916, crossing the 1.05 threshold in
`runtime/common/machines.h`. Both fit the primary cap. The four-launch
choice saved 84 MiB but independent evaluation measured 7.03454 versus
6.69341, just beyond 5%. This explains the one primary miss in the
snapshot. Two starts cannot establish a systematic timing bias or justify
changing a threshold.
