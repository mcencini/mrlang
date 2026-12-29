"""Measure three named CPU trials alone or among all eligible names.

See docs/design/cpu-trial-order.md for independent cross-process evaluation.
"""

import argparse
import json
import random
import time
from statistics import median

from bench.schedule_named import library, metadata
from bench.schedule_regret import _median
from bench.schedule_reliable import choose
from bench.schedule_score import DATA
from bench.schedule_way_score import shortlist


def orders(names, seed, count):
    rng = random.Random(seed)
    names = sorted(names)
    for _ in range(count):
        rng.shuffle(names)
        yield tuple(names)


def block(run, rounds, names):
    # Project the same permutations onto the shortlist. No other plan
    # executes between the calls of an isolated block.
    samples = {name: [] for name in names}
    for i, order in enumerate(rounds):
        for name in order:
            if name in samples:
                t = time.perf_counter_ns()
                run(name)
                elapsed = time.perf_counter_ns() - t
                if i >= 2:
                    samples[name].append(elapsed / 1e6)
    return samples


def record(seed, repeat, context):
    import torch
    from mrlang import _composed

    from bench.schedule_forced import product, ref

    factors = product(seed)
    op = ref._Compose(factors[::-1], simple=True)
    ways = _composed.ways(op, torch.device("cpu"))
    plans = {n: p for n, p in ways.items() if not isinstance(p, str)}
    if len(plans) <= 3:
        return None
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(op.ishape, dtype=torch.complex64, generator=gen)
    out = torch.randn(op.oshape, dtype=x.dtype, generator=gen)
    want = x.cdouble()
    for factor in factors:
        want = ref.applied(factor, want)

    def run(name):
        return plans[name]._apply_native(x, out)

    candidates = {}
    for name, p in plans.items():
        if p.way != name:
            raise ValueError("unexpected plan name")
        out.fill_(float("nan"))
        got = run(name)
        err = float((got - want).abs().max() / want.abs().max())
        if got.data_ptr() != out.data_ptr() or not err < 2e-5:
            raise ArithmeticError((seed, name, err))
        candidates[name] = dict(metadata(p), image_error=err)
    keep = shortlist(next(iter(plans)), sorted(plans, key=lambda n: plans[n].moved))
    order_seed = seed + 1000 * repeat
    rounds = list(orders(plans, order_seed, 5))
    arms = ["isolated", "all"]
    if (seed + repeat) % 2:
        arms.reverse()
    trials = {}
    for arm in arms:
        trials[arm] = block(run, rounds, keep if arm == "isolated" else plans)
    return dict(
        case=dict(
            context,
            seed=seed,
            repeat=repeat,
            input=list(x.shape),
            output=list(out.shape),
        ),
        candidates=candidates,
        shortlist=keep,
        trials=trials,
        evaluation_ms=block(run, orders(plans, order_seed + 2000, 13), plans),
    )


def capture(path, threads, repeat):
    import torch

    torch.set_num_threads(threads)
    with library(path) as context:
        for seed in range(43200, 43328):
            row = record(seed, repeat, context)
            if row is not None:
                print(
                    json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True
                )


def validate(row):
    plans = row["candidates"]
    keep = row["shortlist"]
    if len(plans) <= 3 or keep != shortlist(
        next(iter(plans)), sorted(plans, key=lambda k: plans[k]["moved_bytes"])
    ):
        raise ValueError("unexpected shortlist")
    if any(not 0 <= c["image_error"] < 2e-5 for c in plans.values()):
        raise ValueError("bad output")
    if set(row["trials"]) != {"all", "isolated"}:
        raise ValueError("missing trial arm")
    for samples, names, count in (
        (row["trials"]["isolated"], keep, 3),
        (row["trials"]["all"], plans, 3),
        (row["evaluation_ms"], plans, 11),
    ):
        if set(samples) != set(names) or any(len(v) != count for v in samples.values()):
            raise ValueError("unexpected trial coverage")
        for v in samples.values():
            _median(v)


def compare(first, second, *, extra=None):
    """Match the two runs and score both blocks on the other process."""
    if not first or first.keys() != second.keys():
        raise ValueError("changed products")
    values = {}
    costs = {"isolated": [], "all": []}
    for seed, row in first.items():
        other = second[seed]
        validate(row)
        validate(other)
        case = row["case"]
        if (
            case["seed"] != seed
            or other["case"] != dict(case, repeat=1 - case["repeat"])
            or row["candidates"] != other["candidates"]
            or row["shortlist"] != other["shortlist"]
        ):
            raise ValueError("changed product, build or candidates")
        keep = row["shortlist"]
        times = {k: median(v) for k, v in other["evaluation_ms"].items()}
        best = min(times.values())
        base = times[keep[0]]
        for arm, trials in row["trials"].items():
            pick = choose({k: trials[k] for k in keep})
            if extra is not None:
                pick.update(extra(seed, {k: trials[k] for k in keep}))
            pick["oracle"] = min(keep, key=times.get)
            costs[arm].append(sum(sum(v) for v in trials.values()))
            for rule, name in pick.items():
                values.setdefault(rule, {}).setdefault(arm, []).append(
                    (name, times[name] / best - 1, times[name] / base)
                )

    def metrics(v):
        return dict(
            within=sum(loss <= 0.05 + 1e-14 for _, loss, _ in v),
            harms=sum(ratio > 1.05 for _, _, ratio in v),
            worst=max(loss for _, loss, _ in v),
        )

    return dict(
        products=len(first),
        median_ms={k: median(v) for k, v in costs.items()},
        rules={
            rule: dict(
                isolated=metrics(v["isolated"]),
                all=metrics(v["all"]),
                changed=sum(
                    a[0] != b[0] for a, b in zip(v["isolated"], v["all"], strict=True)
                ),
            )
            for rule, v in values.items()
        },
    )


def read(n, repeat):
    with (DATA / f"cpu-trial-order-{n}-{repeat}.jsonl").open(encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    data = {r["case"]["seed"]: r for r in rows}
    if len(data) != len(rows) or any(
        r["case"]["threads"] != n or r["case"]["repeat"] != repeat for r in rows
    ):
        raise ValueError("unexpected archive")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library")
    parser.add_argument("--threads", type=int, choices=(1, 4))
    parser.add_argument("--repeat", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.library and args.threads and args.repeat is not None:
        capture(args.library, args.threads, args.repeat)
    elif any(vars(args).values()) or args.repeat is not None:
        parser.error("capture requires --library, --threads and --repeat")
    else:
        for n in (1, 4):
            for i in (0, 1):
                print(
                    json.dumps(
                        dict(threads=n, source=i, **compare(read(n, i), read(n, 1 - i)))
                    )
                )
