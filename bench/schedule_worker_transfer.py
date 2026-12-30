"""Fresh CPU development check of the unchanged #792 traversal rule."""

import argparse
import json
import math
import os
from statistics import median

from bench.schedule_evaluation import evaluate
from bench.schedule_named import library, measure
from bench.schedule_score import DATA
from bench.schedule_worker_ties import replay

GRIDS = ((6, 18, 20), (12, 20, 30), (32, 36, 40), (40, 54, 60))


def cases():
    # The IDs label deterministic shapes, not generated products.
    key = 79200
    for grid in GRIDS:
        for axis in range(3):
            for batch in ((4,), (2, 2), (3,)):
                yield key, (*batch, *grid), axis
                key += 1


def product(shape, axis):
    import test_composed as ref
    import torch

    dim = len(shape) - 3 + axis
    # Distinct phases on the last batch axis stop all parts sharing
    # one ramp. For (2, 2) the two outer groups reuse the same pair.
    numbers = torch.arange(3 * shape[-4], dtype=torch.float64).reshape(-1, 3)
    fft = ref.FFT(shape, (dim,), centered=False)
    ramp = ref.Ramp(shape, 0.035 * numbers + 0.05, dim)
    factors = [fft, ramp, fft.H]
    t = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    x = torch.complex(torch.sin(t * 0.37), torch.cos(t * 0.59))
    want = x.cdouble()
    for factor in factors:
        want = ref.applied(factor, want)
    return ref._Compose(factors[::-1], simple=True), x, x.roll(2, dims=-1), want


def capture(path, repeat, *, products=None):
    import torch

    torch.set_num_threads(4)
    affinity = sorted(os.sched_getaffinity(0))
    if affinity != [0, 1, 2, 3]:
        raise RuntimeError("run pinned to CPUs 0-3")
    with library(path) as context:
        for key, shape, axis in list(cases() if products is None else products)[
            :: -1 if repeat else 1
        ]:
            case = dict(
                context,
                affinity=affinity,
                seed=key,
                input=list(shape),
                output=list(shape),
                order_seed=key + 1000 * repeat,
            )
            row = measure(
                *product(shape, axis), case, 11, case["order_seed"], automatic=True
            )
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)


def read(repeat):
    with (DATA / f"cpu-worker-transfer-{repeat}.jsonl").open() as f:
        return list(map(json.loads, f))


def checked(rows, repeat, signatures, *, products=None):
    # #792 only scores strips and parts. Keep the newer thin strips in the
    # oracle too, without fitting or vectorizing any other candidate.
    result = []
    for row, (seed, shape, axis) in zip(
        rows,
        list(cases() if products is None else products)[:: -1 if repeat else 1],
        strict=True,
    ):
        case = row["case"]
        context = {
            k: v
            for k, v in case.items()
            if k not in ("seed", "order_seed", "input", "output")
        }
        first = f"3d {math.prod(shape[:-3])}*[round{axis}] / strips"
        names = {c["name"]: c for c in row["candidates"]}
        if (
            row["parent"] != "cpu"
            or row["decision"] != "formula"
            or evaluate(row)["problems"]
            or row["trial_ms"]
            or case["seed"] != seed
            or case["order_seed"] != seed + repeat * 1000
            or case["input"] != list(shape)
            or case["output"] != list(shape)
            or case["affinity"] != [0, 1, 2, 3]
            or case["precision"] != "complex64"
            or next(iter(names)) != first
            or row["selected"] != first
            or any(
                c["state"] != "eligible" or not 0 <= c["image_error"] < 2e-5
                for c in names.values()
            )
            or not 0 <= row["automatic"]["image_error"] < 2e-5
            or context != signatures.setdefault("context", context)
        ):
            raise ValueError(f"invalid capture for {seed}")
        signature = (row["candidates"], row["refused"])
        if signature != signatures.setdefault(seed, signature):
            raise ValueError(f"changed enumeration for {seed}")
        result.append(dict(row, shortlist=[first], candidates=names))
    return result


def summarize(changes):
    def group(ids):
        return [median(changes[s][k] for s in ids) for k in ("ratio", "vs_automatic")]

    products = [(s, shape[-3:], axis) for s, shape, axis in cases() if s in changes]
    return dict(
        switches=len(changes),
        overall=group(list(changes)),
        by_axis=[group([s for s, g, a in products if axis == a]) for axis in range(3)],
        by_grid=[group([s for s, g, a in products if grid == g]) for grid in GRIDS],
        harms={
            k: sorted(s for s, c in changes.items() if c[k] > 1.05)
            for k in ("ratio", "vs_automatic")
        },
        worst={
            k: max(c[k] for c in changes.values()) for k in ("ratio", "vs_automatic")
        },
        saved_40_ms=40 * sum(c["saved_ms"] for c in changes.values()),
    )


def study(first, second):
    signatures = {}
    runs = []
    teams = {s for s, shape, _ in cases() if math.prod(shape[:-3]) == 4}
    controls = {s for s, _, _ in cases()} - teams
    for repeat, recording in enumerate((first, second)):
        rows = checked(recording, repeat, signatures)
        result = replay(rows)
        switches = result.pop("changed")
        relaxed = replay(rows, match_team=False)["changed"]
        if switches.keys() != teams or relaxed.keys() != teams | controls:
            raise ValueError("unexpected switches")
        runs.append(
            dict(
                before=result["before"],
                within=result["within"],
                team=summarize(switches),
                controls=summarize({s: relaxed[s] for s in sorted(controls)}),
            )
        )
    repeated = {}
    for key in ("team", "controls"):
        a, b = (run[key]["harms"] for run in runs)
        repeated[key] = {k: sorted(set(a[k]) & set(b[k])) for k in a}
    return dict(runs=runs, repeated=repeated)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library")
    p.add_argument("--repeat", type=int, choices=(0, 1))
    args = p.parse_args()
    if args.library is None and args.repeat is None:
        print(json.dumps(study(read(0), read(1)), allow_nan=False))
    elif args.library is None or args.repeat is None:
        p.error("capture requires --library and --repeat")
    else:
        capture(args.library, args.repeat)
