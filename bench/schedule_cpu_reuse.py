"""When should a repeated CPU solve pay for local scheduling trials?

The first four useful solves use the rule plan. Decide on a trial before
seeing any of its samples or any later solve. Measure all alternatives for
development replay in a dedicated four-worker process with wisdom off.
"""

import argparse
import json
import os
import random
import time
from pathlib import Path
from statistics import median
from unittest.mock import patch

from bench.schedule_cpu_call_scope import check_library, source
from bench.schedule_regret import _median
from bench.schedule_resources import integer
from bench.schedule_score import DATA

STEPS = 8
PREFIX = 4
OBSERVED = 100
LONG = 1000
ARMS = ("rule", "1", "5")


def admit(prefix_ms, solves, target_ms):
    """Would a 5% improvement pay for the nominal four-finalist timer?"""
    if not integer(solves) or solves < PREFIX:
        raise ValueError("need a workload including the four completed solves")
    if len(prefix_ms) != PREFIX or not integer(target_ms) or target_ms not in (1, 5):
        raise ValueError("expected a full prefix and a 1 or 5 ms target")
    _median(prefix_ms)
    prior = median(prefix_ms[1:])  # exclude the first bind
    # Three turns, each with a warm call and a sizing call per finalist.
    # Whole solve time per step overestimates the price of just the normal.
    charge = 3 * 4 * (target_ms + 2 * prior / STEPS)
    return 0.05 * (solves - PREFIX) * prior >= charge


def capture(base, repeat, observed):
    import mrlang as mr
    import torch
    from mrlang import _choices, _composed, _native

    from bench.schedule_cg_reuse import SHIFT, reference, relative
    from bench.schedule_cpu_routes import _reference

    shape, seed = base["shape"], base["seed"]
    g = torch.Generator().manual_seed(seed)
    maps = torch.randn(4, *shape, generator=g, dtype=torch.complex64)
    mask = torch.rand(shape, generator=g)
    rhs = [torch.randn(shape, generator=g, dtype=torch.complex64) for _ in range(2)]
    before = [t.clone() for t in (maps, mask, *rhs)]
    coils, weights = maps.cdouble(), mask.double()

    def system(x):
        return _reference("normal", coils, weights, x) + SHIFT * x

    want = [reference(system, b.cdouble(), STEPS) for b in rhs]
    ops, held, errors, calls = {}, {}, {}, {}
    samples = {arm: [] for arm in ARMS}
    original = _choices._best

    def solve(arm, index):
        fresh = arm not in ops
        target = 0 if arm == "rule" else int(arm)

        def timer(run, device, **kwargs):
            if kwargs.get("least") == 0.005:
                calls[arm] = calls.get(arm, 0) + 1
                kwargs["least"] = target * 1e-3
            return original(run, device, **kwargs)

        with (
            patch.object(_choices, "tries", lambda: bool(target)),
            patch.object(_choices, "_best", timer),
        ):
            start = time.perf_counter_ns()
            if fresh:
                ops[arm] = mr.Sense(maps, mask=mask).N
            op = ops[arm]
            y = mr.cg(op, rhs[index], lam=SHIFT, iters=STEPS, tol=0.0)
            elapsed = (time.perf_counter_ns() - start) / 1e6
        stats = _native.solves(y)[0]
        if (stats.count, stats.steps) != (1, STEPS):
            raise RuntimeError("unexpected solve length")
        handle = op._kept["composed", y.device]
        if fresh:
            held[arm] = handle
        if handle is not held[arm]:
            raise RuntimeError("normal plan changed")
        err = relative(y.cdouble(), want[index])
        if not err < 2e-5:
            raise ArithmeticError((shape, arm, err))
        errors[arm] = max(err, errors.get(arm, 0))
        return elapsed

    prefix = [solve("rule", i % 2) for i in range(PREFIX)]
    rng = random.Random(seed + 10000 * repeat)
    for i in range(observed):
        for arm in rng.sample(ARMS, len(ARMS)):
            samples[arm].append(solve(arm, i % 2))
    names = {}
    for arm, op in ops.items():
        told = _composed.told(op, rhs[0].device)
        names[arm] = told["selected"]
        if arm == "rule":
            if told["decision"] != "formula" or names[arm] != base["executable"][0]:
                raise RuntimeError("unexpected fallback")
        elif told["decision"] != "trial" or calls.get(arm) != 12:
            raise RuntimeError((arm, told["decision"], calls))
    if any(
        not torch.equal(a, b) for a, b in zip(before, (maps, mask, *rhs), strict=True)
    ):
        raise RuntimeError("solver changed input")
    return dict(
        seed=seed,
        repeat=repeat,
        prefix_ms=prefix,
        solves_ms=samples,
        choices=names,
        errors=errors,
        groups=calls,
    )


def collect(repeat, observed):
    import torch
    from mrlang import _composed, _packed, _runtime, _wisdom

    torch.set_num_threads(4)
    if _wisdom.on() or torch.get_num_threads() != 4 or not _runtime.threads_attached():
        raise ValueError("use four CPU workers with wisdom disabled")
    lib = _runtime.cpu_lines()
    check_library(_composed._library(torch.device("cpu")), lib)
    build = _packed.content(Path(lib._name))
    base = source()
    if any(
        base[0][key] != actual
        for key, actual in (
            ("runtime", _packed.content(Path(_runtime.runtime("cpu")._name))),
            ("fft", _runtime.fft_library()),
            ("torch_version", str(torch.__version__)),
            ("wait_policy", os.getenv("OMP_WAIT_POLICY")),
        )
    ):
        raise ValueError("development runtime changed")
    with torch.no_grad():
        for row in base[repeat * (len(base) // 2) :][: len(base) // 2]:
            result = capture(row, repeat, observed)
            print(json.dumps(dict(result, library=build), allow_nan=False), flush=True)


def replay(row, base, repeat, solves, *, observed=OBSERVED):
    """Decide on the prefix alone. Account for the switch and all planned calls."""
    if not integer(observed) or observed not in (OBSERVED, LONG):
        raise ValueError("unexpected capture length")
    if (row["seed"], row["repeat"]) != (base["seed"], repeat):
        raise ValueError("unexpected grid or repeat")
    prefix = row["prefix_ms"]
    actions = {"rule": "rule"}
    for target in ARMS[1:]:
        actions[target] = target
        actions["gate_" + target] = (
            target if admit(prefix, solves, int(target)) else "rule"
        )
    choices = row["choices"]
    errors = row["errors"]
    samples = row["solves_ms"]
    if any(set(group) != set(ARMS) for group in (choices, errors, samples)):
        raise ValueError("missing or unexpected arm")
    if choices["rule"] != base["executable"][0] or not set(choices.values()) <= set(
        base["executable"]
    ):
        raise ValueError("unknown plan or fallback")
    if row["groups"] != {"1": 12, "5": 12}:
        raise ValueError("incomplete trial")
    if any(type(e) not in (int, float) or not 0 <= e < 2e-5 for e in errors.values()):
        raise ValueError("unchecked solve")
    remaining = solves - PREFIX
    totals = {}
    for arm, values in samples.items():
        _median(values)
        if len(values) != observed:
            raise ValueError("incomplete sequence")
        totals[arm] = sum(prefix) + sum(values[:remaining])
        if remaining > observed:
            # Extrapolate only steady solves, never repeat the first bind.
            totals[arm] += (remaining - observed) * median(values[1:])
    return actions, totals


def forecast(row, base, repeat):
    """Extend the first 100 measurements using only the early steady median."""
    early = dict(
        row,
        solves_ms={
            arm: samples[:OBSERVED] for arm, samples in row["solves_ms"].items()
        },
    )
    return replay(early, base, repeat, PREFIX + LONG)[1]


def report(rows, *, observed=OBSERVED):
    cases = source()
    builds = {}
    for row in rows:
        if not isinstance(row["library"], str) or not row["library"]:
            raise ValueError("missing build identity")
        builds.setdefault(row["library"], []).append(row)
    if len(builds) != 2:
        raise ValueError("expected two builds")
    for library, batch in builds.items():
        paired = [
            (row, base, i // (len(cases) // 2))
            for i, (row, base) in enumerate(zip(batch, cases, strict=True))
        ]
        for remaining in (10, OBSERVED, LONG):
            runs = [
                replay(*pair, PREFIX + remaining, observed=observed) for pair in paired
            ]
            compare = remaining == observed == LONG
            if compare:
                forecasts = [forecast(*pair) for pair in paired]
            stats = {}
            for policy in runs[0][0]:
                taken = [p[policy] for p, _ in runs]
                totals = [cost[p[policy]] for p, cost in runs]
                kept = [cost["rule"] for _, cost in runs]
                best = [min(cost.values()) for _, cost in runs]
                changed = [
                    row["choices"][arm] != row["choices"]["rule"]
                    for arm, row in zip(taken, batch, strict=True)
                ]
                stats[policy] = dict(
                    changed=sum(changed),
                    paid_changed=sum(
                        diff and t < r
                        for diff, t, r in zip(changed, totals, kept, strict=True)
                    ),
                    trials=sum(arm != "rule" for arm in taken),
                    paid=sum(t < r for t, r in zip(totals, kept, strict=True)),
                    near_best=sum(
                        t <= 1.05 * b for t, b in zip(totals, best, strict=True)
                    ),
                    total_ms=sum(totals),
                    net_ms=sum(kept) - sum(totals),
                    worst_vs_rule=max(
                        t / r - 1 for t, r in zip(totals, kept, strict=True)
                    ),
                )
                if compare:
                    # Diagnose timing variation even when the trial picks
                    # the same plan. No later sample influences admission.
                    estimates = [f[a] for f, a in zip(forecasts, taken, strict=True)]
                    predicted = [
                        t < f["rule"] for t, f in zip(estimates, forecasts, strict=True)
                    ]
                    realized = [t < r for t, r in zip(totals, kept, strict=True)]
                    stats[policy].update(
                        projected_ms=sum(estimates),
                        predicted_wins=sum(predicted),
                        false_wins=sum(
                            p and not w
                            for p, w in zip(predicted, realized, strict=True)
                        ),
                        missed_wins=sum(
                            w and not p
                            for p, w in zip(predicted, realized, strict=True)
                        ),
                        wins_5pct_changed=sum(
                            diff and t <= 0.95 * r
                            for diff, t, r in zip(changed, totals, kept, strict=True)
                        ),
                        wins_5pct_same=sum(
                            not diff and a != "rule" and t <= 0.95 * r
                            for diff, a, t, r in zip(
                                changed, taken, totals, kept, strict=True
                            )
                        ),
                    )
            yield dict(
                library=library,
                remaining=remaining,
                projected=remaining > observed,
                stats=stats,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--observed", type=int, choices=(OBSERVED, LONG), default=OBSERVED
    )
    parser.add_argument("--repeat", type=int, choices=(0, 1))
    parser.add_argument("--archive", type=Path, default=DATA / "cpu-reuse.jsonl")
    args = parser.parse_args()
    if args.repeat is None:
        rows = [json.loads(line) for line in args.archive.read_text().splitlines()]
        for result in report(rows, observed=args.observed):
            print(json.dumps(result, allow_nan=False))
    else:
        collect(args.repeat, args.observed)
