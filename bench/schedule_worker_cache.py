"""Four-worker CPU development check with a per-part footprint guard."""

import argparse
import json
import math
from statistics import median

from bench.schedule_score import DATA
from bench.schedule_worker_ties import replay
from bench.schedule_worker_transfer import capture, checked

# One complex64 spatial volume per part. L1 data capacity of the test host.
L1 = 48 * 1024
GRIDS = ((8, 16, 24), (12, 16, 32), (16, 20, 24), (36, 40, 48))


def cases():
    seed = 80100
    for grid in GRIDS:
        for axis in range(3):
            for batch in ((4,), (2, 2)):
                yield seed, (*batch, *grid), axis
                seed += 1


def fits(shape, capacity):
    return 8 * math.prod(shape[-3:]) <= capacity


def study(first, second):
    signatures = {}
    runs = []
    for repeat, recording in enumerate((first, second)):
        rows = checked(recording, repeat, signatures, products=cases())
        result = replay(rows)
        switches = result["changed"]
        if len(switches) != len(rows):
            raise ValueError("unexpected baseline switches")
        kept = {s for s, shape, _ in cases() if fits(shape, L1)}
        groups = {}
        for label, active in (("team", set(switches)), ("guard", kept)):
            within = 0
            for row in rows:
                first_name = row["shortlist"][0]
                picked = first_name
                if row["case"]["seed"] in active:
                    picked = first_name.removesuffix("strips") + "parts"
                times = {n: median(t) for n, t in row["evaluation_ms"].items()}
                within += times[picked] <= 1.05 * min(times.values())
            chosen = [switches[s] for s in sorted(active)]
            groups[label] = dict(
                switches=len(active),
                within=within,
                median_ratio=median(x["ratio"] for x in chosen),
                saved_40_ms=40 * sum(x["saved_ms"] for x in chosen),
                losses={
                    k: sorted(s for s in active if switches[s][k] > 1.05)
                    for k in ("ratio", "vs_automatic")
                },
            )
        runs.append(dict(before=result["before"], **groups))
    repeated = {}
    for label in ("team", "guard"):
        a, b = (r[label]["losses"] for r in runs)
        repeated[label] = {k: sorted(set(a[k]) & set(b[k])) for k in a}
    return dict(runs=runs, repeated=repeated)


def read(repeat):
    with (DATA / f"cpu-worker-cache-{repeat}.jsonl").open() as f:
        return list(map(json.loads, f))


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
        capture(args.library, args.repeat, products=cases())
