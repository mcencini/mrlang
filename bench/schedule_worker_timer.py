"""Cross-check four-worker selectors with the actual _choices._best timer."""

import argparse
import json
import time
from statistics import median

from bench.schedule_named import library
from bench.schedule_regret import _median
from bench.schedule_reliable import choose
from bench.schedule_resources import integer
from bench.schedule_score import DATA
from bench.schedule_trial_batches import record
from bench.schedule_trial_order import compare, read


def blocks(run, keep, seed, repeat):
    import torch
    from mrlang import _choices

    device = torch.device("cpu")
    result = {}
    labels = ["fixed", "cycle"]
    if (seed + repeat) % 2:
        labels.reverse()
    for label in labels:
        samples = {n: [] for n in keep}
        count = 0
        start = time.perf_counter()
        for i in range(3):
            offset = 0 if label == "fixed" else i
            for name in keep[offset:] + keep[:offset]:

                def call(n=name):
                    nonlocal count
                    count += 1
                    return run(n)

                samples[name].append(
                    1000 * _choices._best(call, device, least=1e-3, times=1)
                )
        result[label] = dict(
            wall_ms=(time.perf_counter() - start) * 1000, calls=count, ms=samples
        )
    return result


def capture(path, repeat):
    import torch

    torch.set_num_threads(4)
    with library(path) as context:
        for row in read(4, repeat).values():
            print(
                json.dumps(
                    record(row, context, blocks=blocks),
                    allow_nan=False,
                    separators=(",", ":"),
                ),
                flush=True,
            )


def extra(seed, trials):
    base = next(iter(trials))
    minima = {n: min(v) for n, v in trials.items()}
    pick = min(minima, key=minima.get)
    return dict(
        minimum=pick,
        margin=pick if 1.05 * minima[pick] < minima[base] else base,
        consensus=pick if choose(trials)["median"] == pick else base,
        clear=pick if median(trials[pick]) < minima[base] else base,
    )


def replay(rows, source, target, arm):
    recorded = {}
    wall = []
    calls = []
    for row in rows:
        seed = row["case"]["seed"]
        old = source[seed]
        keep = old["shortlist"]
        if (
            seed in recorded
            or old["case"] != row["case"]
            or row["shortlist"] != keep
            or set(row["errors"]) != set(keep)
            or any(not 0 <= e < 2e-5 for e in row["errors"].values())
        ):
            raise ValueError("unmatched or invalid trial record")
        block = row["trials"][arm]
        wall.append(_median([block["wall_ms"]]))
        calls.append(block["calls"])
        if not integer(calls[-1]) or not 27 <= calls[-1] <= 9018:
            raise ValueError("unexpected timer call count")
        recorded[seed] = dict(old, trials=dict(old["trials"], isolated=block["ms"]))
    result = compare(recorded, target, extra=extra)
    return dict(
        products=result["products"],
        wall_ms=median(wall),
        calls=median(calls),
        rules={k: v["isolated"] for k, v in result["rules"].items()},
    )


def study():
    result = []
    for i in (0, 1):
        with (DATA / f"cpu-worker-timer-{i}.jsonl").open() as f:
            rows = list(map(json.loads, f))
        source, target = read(4, i), read(4, 1 - i)
        result.append(
            {arm: replay(rows, source, target, arm) for arm in ("fixed", "cycle")}
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library")
    p.add_argument("--repeat", type=int, choices=(0, 1))
    args = p.parse_args()
    if args.library and args.repeat is not None:
        capture(args.library, args.repeat)
    elif args.library or args.repeat is not None:
        p.error("capture needs --library and --repeat")
    else:
        print(json.dumps(study(), indent=2, allow_nan=False))
