"""Measure the CPU adaptive timer on the #915 development finalists.

Pass --library to capture one process. With no arguments replay the archive.
No wisdom, planner, candidate or runtime files change.
"""

import argparse
import json
import time
from pathlib import Path
from statistics import median
from unittest.mock import patch

from bench.schedule_cpu_call_scope import DATA, evaluate, finalists, source, times
from bench.schedule_regret import _median
from bench.schedule_resources import integer


def trial(runs, target_ms):
    """Observe _in_turns after screening, including calibration and scratch release."""
    import torch
    from mrlang import _choices

    names = list(runs)
    if len(names) != _choices.MANY:
        raise ValueError("need exactly one full final round")
    best = _choices._best
    turns = {n: [] for n in names}
    observed = []

    def measure(run, device, *, least, times, alone):
        if (least, times, alone) != (0.005, 1, True):
            raise RuntimeError("timer protocol changed")
        name = names[len(observed) % len(names)]
        if runs[name] is not run:
            raise RuntimeError("unexpected trial order")
        observed.append(name)
        calls = 0

        def counted():
            nonlocal calls
            calls += 1
            return run()

        start = time.perf_counter()
        seconds = best(
            counted, device, least=target_ms / 1000, times=times, alone=alone
        )
        wall = time.perf_counter() - start
        # CPU _best warms once, sizes the group with another call, then
        # measures one group. Count the calls without a clock inside it.
        turns[name].append([calls - 2, seconds * 1e6, wall * 1e6])
        return seconds

    with patch.object(_choices, "_best", measure):
        begin = time.perf_counter()
        took, timed = _choices._in_turns(
            runs, names, torch.device("cpu"), lambda: time.perf_counter() - begin
        )
        wall = time.perf_counter() - begin
    if timed != names or observed != names * 3:
        raise RuntimeError("incomplete trial, check patience and host load")
    if any(
        abs(took[n] - min(v[1] for v in group) * 1e-3) > 1e-9
        for n, group in turns.items()
    ):
        raise RuntimeError("timer no longer uses minimum")
    return dict(turns=turns, elapsed_us=wall * 1e6)


def capture(base, build, size, repeat):
    import torch
    from mrlang import _composed

    row = dict(base, library=build)
    public, bound, errors, check = finalists(row)
    device = torch.device("cpu")
    ways = _composed.ways(next(iter(public.values())).func, device, lacking=False)
    if next(iter(ways)) != base["executable"][0]:
        raise ValueError("rule fallback changed")
    workspace = {r["name"]: r["work_bytes"] for r in base["native"]["candidates"]}
    for name in bound:
        if name != _composed.PARTS and 8 * ways[name].work != workspace[name]:
            raise ValueError("workspace changed")
    del ways
    trials = {}
    for target in (1, 5) if (repeat + row["seed"]) % 2 else (5, 1):
        trials[str(target)] = trial(bound, target)
        check()
    evaluation = evaluate(public, repeat, row["seed"] + 10000 * repeat)
    check()
    return dict(
        seed=row["seed"],
        repeat=repeat,
        library=build,
        bytes=size,
        trials=trials,
        evaluation_us=evaluation,
        errors=errors,
    )


def collect(path, repeat):
    import torch
    from mrlang import _packed, _runtime

    torch.set_num_threads(4)
    installed = _runtime.cpu_lines()
    if installed is None or not path.samefile(installed._name):
        raise ValueError("use MRLANG_KERNELS to select the requested lines library")
    build = _packed.content(path)
    cases = source()
    width = len(cases) // 2
    for base in cases[repeat * width :][:width]:
        result = capture(base, build, path.stat().st_size, repeat)
        print(json.dumps(result, allow_nan=False), flush=True)


def decisions(trial, names):
    """Compare selectors on exactly the same three groups per finalist."""
    groups = trial["turns"]
    if set(groups) != set(names) or any(len(g) != 3 for g in groups.values()):
        raise ValueError("incomplete trial")
    total = 0
    elapsed = trial["elapsed_us"]
    _median([elapsed])
    values = {}
    for name in names:
        samples = []
        for count, us, wall in groups[name]:
            _median([us, wall])
            if not integer(count) or not 1 <= count <= 1000 or count * us > wall:
                raise ValueError("invalid timed group")
            total += wall
            samples.append(us)
        values[name] = samples
    if total > elapsed:
        raise ValueError("invalid trial wall time")
    return {
        method: min(names, key=lambda n: statistic(values[n]))
        for method, statistic in (("minimum", min), ("median", median))
    }


def replay(row, base, repeat):
    if (row["seed"], row["repeat"]) != (base["seed"], repeat):
        raise ValueError("unexpected development case")
    names = base["observed_finalists"]
    errors = row["errors"]
    if set(errors) != set(names) or any(
        type(e) not in (int, float) or not 0 <= e < 2e-5 for e in errors.values()
    ):
        raise ValueError("unchecked output")
    if set(row["trials"]) != {"1", "5"}:
        raise ValueError("missing or unexpected budget")
    selected = {target: decisions(t, names) for target, t in row["trials"].items()}
    public = row["evaluation_us"]
    if set(public) != {"1", "5"}:
        raise ValueError("missing or unexpected evaluation")
    costs = [times(public[k], set(names), n) for k, n in (("1", 21), ("5", 7))]
    return selected, costs


def report(rows):
    cases = source()
    builds = {}
    for row in rows:
        builds.setdefault(row["library"], []).append(row)
    if len(builds) != 2:
        raise ValueError("expected two distinct builds")
    winners = []
    for digest, batch in builds.items():
        sizes = {r["bytes"] for r in batch}
        if len(sizes) != 1 or not integer(batch[0]["bytes"]) or batch[0]["bytes"] <= 0:
            raise ValueError("inconsistent library size")
        runs = [
            replay(row, base, i // (len(cases) // 2))
            for i, (row, base) in enumerate(zip(batch, cases, strict=True))
        ]
        winners.append([[min(c, key=c.get) for c in costs] for _, costs in runs])
        fallback = [base["executable"][0] for base in cases]
        stats = dict(
            fallback=[
                sum(
                    costs[i][name] <= 1.05 * min(costs[i].values())
                    for name, (_, costs) in zip(fallback, runs, strict=True)
                )
                for i in range(2)
            ]
        )
        for budget in ("1", "5"):
            trials = [r["trials"][budget] for r in batch]
            setup = [t["elapsed_us"] for t in trials]
            stats[budget] = dict(
                median_ms=median(setup) / 1000,
                max_ms=max(setup) / 1000,
                median_calls=median(
                    sum(n + 2 for g in t["turns"].values() for n, _, _ in g)
                    for t in trials
                ),
            )
            for method in ("minimum", "median"):
                losses = [
                    [c[picks[budget][method]] / min(c.values()) - 1 for c in costs]
                    for picks, costs in runs
                ]
                # Number of runs recovering the measured trial cost vs.
                # the untimed rule fallback after 100 and 1000 applications.
                savings = [
                    [c[name] - c[picks[budget][method]] for c in costs]
                    for name, (picks, costs) in zip(fallback, runs, strict=True)
                ]
                stats[budget][method] = [
                    dict(
                        within=sum(loss <= 0.05 for loss in group),
                        worst=max(group),
                        recovered=[
                            sum(
                                n * saved[i] > spent
                                for spent, saved in zip(setup, savings, strict=True)
                            )
                            for n in (100, 1000)
                        ],
                    )
                    for i, group in enumerate(zip(*losses, strict=True))
                ]
        yield dict(library=digest, bytes=batch[0]["bytes"], stats=stats)
    yield dict(
        different_winners=[
            sum(a[i] != b[i] for a, b in zip(*winners, strict=True)) for i in range(2)
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--repeat", type=int, choices=(0, 1))
    parser.add_argument("--archive", type=Path, default=DATA / "cpu-timer.jsonl")
    args = parser.parse_args()
    if args.library is not None and args.repeat is not None:
        collect(args.library, args.repeat)
    elif args.library is None and args.repeat is None:
        for record in report(
            [json.loads(line) for line in args.archive.read_text().splitlines()]
        ):
            print(json.dumps(record))
    else:
        parser.error("capture needs both --library and --repeat")
