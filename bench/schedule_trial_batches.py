"""Measure isolated CPU shortlist trials under equal call budgets.

Use the independent all-name evaluation archives from schedule_trial_order.
See docs/design/cpu-trial-batches.md.
"""

import argparse
import json
import random
import time
from statistics import median

from bench.schedule_named import library, metadata
from bench.schedule_regret import _median
from bench.schedule_score import DATA
from bench.schedule_trial_order import orders, read, validate

ARMS = {
    order + "_" + label: (order, rounds, calls)
    for order in ("shuffle", "cycle")
    for label, rounds, calls in (("short", 3, 1), ("batch", 3, 3), ("long", 9, 1))
}


def design(seed, repeat):
    labels = list(ARMS)
    random.Random(seed + 8000).shuffle(labels)
    return labels[::-1] if repeat else labels


def schedule(names, seed, arm):
    order, rounds, calls = ARMS[arm]
    permutations = list(orders(names, seed, rounds))
    for i in range(rounds):
        if order == "cycle":
            base = permutations[i - i % 3]
            shift = i % 3
            yield base[shift:] + base[:shift], calls
        else:
            yield permutations[i], calls


def trial(run, names, seed, arm):
    samples = {name: [] for name in names}
    rounds = list(schedule(names, seed, arm))
    for order in orders(names, seed + 10000, 2):
        for name in order:
            run(name)
    for order, calls in rounds:
        for name in order:
            t = time.perf_counter_ns()
            for _ in range(calls):
                run(name)
            samples[name].append((time.perf_counter_ns() - t) / 1e6)
    return samples


def record(row, context, *, blocks=None):
    import torch
    from mrlang import _composed

    from bench.schedule_forced import product, ref

    validate(row)
    case = row["case"]
    if any(case[k] != v for k, v in context.items()):
        raise ValueError("changed build or workers")
    seed, repeat = case["seed"], case["repeat"]
    factors = product(seed)
    op = ref._Compose(factors[::-1], simple=True)
    plans = {
        n: p
        for n, p in _composed.ways(op, torch.device("cpu")).items()
        if not isinstance(p, str)
    }
    if list(plans) != list(row["candidates"]) or any(
        any(row["candidates"][n][k] != v for k, v in metadata(p).items())
        for n, p in plans.items()
    ):
        raise ValueError("changed enumeration")
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(op.ishape, dtype=torch.complex64, generator=gen)
    out = torch.empty(op.oshape, dtype=x.dtype)
    want = x.cdouble()
    for factor in factors:
        want = ref.applied(factor, want)

    def run(name):
        return plans[name]._apply_native(x, out)

    keep = row["shortlist"]
    errors = {}
    for name in keep:
        out.fill_(float("nan"))
        got = run(name)
        err = float((got - want).abs().max() / want.abs().max())
        if (
            got.data_ptr() != out.data_ptr()
            or not err < 2e-5
            or plans[name].way != name
        ):
            raise ArithmeticError((seed, name, err))
        errors[name] = err
    trials = (
        blocks(run, keep, seed, repeat)
        if blocks is not None
        else {
            arm: trial(run, keep, seed + 4000 + 1000 * repeat, arm)
            for arm in design(seed, repeat)
        }
    )
    return dict(case=case, shortlist=keep, errors=errors, trials=trials)


def capture(path, threads, repeat):
    import torch

    torch.set_num_threads(threads)
    with library(path) as context:
        for row in read(threads, repeat).values():
            print(
                json.dumps(
                    record(row, context), allow_nan=False, separators=(",", ":")
                ),
                flush=True,
            )


def check(row, reference):
    validate(reference)
    case = row["case"]
    keep = row["shortlist"]
    if case != reference["case"] or keep != reference["shortlist"]:
        raise ValueError("unmatched reference")
    if set(row["errors"]) != set(keep) or any(
        not 0 <= e < 2e-5 for e in row["errors"].values()
    ):
        raise ValueError("missing or failed check")
    if list(row["trials"]) != design(case["seed"], case["repeat"]):
        raise ValueError("wrong block sequence")
    for arm, values in row["trials"].items():
        if set(values) != set(keep) or any(
            len(v) != ARMS[arm][1] for v in values.values()
        ):
            raise ValueError("wrong trial coverage")
        for v in values.values():
            _median(v)


def load(n, i):
    reference = read(n, i)
    with (DATA / f"cpu-trial-batches-{n}-{i}.jsonl").open(encoding="utf-8") as file:
        rows = list(map(json.loads, file))
    data = {r["case"]["seed"]: r for r in rows}
    if not data or len(data) != len(rows) or reference.keys() != data.keys():
        raise ValueError("changed product set")
    for seed, row in data.items():
        check(row, reference[seed])
    return data, reference


def winner(row, arm):
    times = row["trials"][arm]
    return min(row["shortlist"], key=lambda k: median(times[k]))


def report(rows, ref, arm):
    loss = []
    harms = 0
    elapsed = []
    scatter = []
    for seed, row in rows.items():
        name = winner(row, arm)
        trials = row["trials"][arm]
        elapsed.append(sum(map(sum, trials.values())))
        for samples in trials.values():
            center = median(samples)
            scatter.append(median(abs(t - center) for t in samples) / center)
        target = {k: median(v) for k, v in ref[seed]["evaluation_ms"].items()}
        loss.append(target[name] / min(target.values()) - 1)
        harms += target[name] > target[row["shortlist"][0]] * 1.05
    return dict(
        within=sum(x <= 0.05 + 1e-14 for x in loss),
        worst=max(loss),
        harms=harms,
        milliseconds=median(elapsed),
        relative_mad=median(scatter),
    )


def study(n):
    a, x = load(n, 0)
    b, y = load(n, 1)
    if a.keys() != b.keys() or any(
        b[s]["case"] != dict(a[s]["case"], repeat=1)
        or a[s]["shortlist"] != b[s]["shortlist"]
        or x[s]["candidates"] != y[s]["candidates"]
        for s in a
    ):
        raise ValueError("changed repeat")
    return {
        arm: dict(
            changed=sum(winner(a[k], arm) != winner(b[k], arm) for k in a),
            runs=[report(a, x, arm), report(b, y, arm)],
            swapped=[report(a, y, arm), report(b, x, arm)],
        )
        for arm in ARMS
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library")
    parser.add_argument("--threads", type=int, choices=(1, 4))
    parser.add_argument("--repeat", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.library and args.threads and args.repeat is not None:
        capture(args.library, args.threads, args.repeat)
    elif any(v is not None for v in vars(args).values()):
        parser.error("capture requires --library, --threads and --repeat")
    else:
        print(json.dumps({n: study(n) for n in (1, 4)}, indent=2))
