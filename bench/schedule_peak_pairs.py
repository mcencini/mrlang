"""Cross-check 256 development peaks and isolate the preceding plan.

python -m bench.schedule_peak_pairs schedules-256.jsonl.gz partial-256.jsonl.gz
"""

import gzip
import json
import sys
from collections import Counter

from bench.schedule_a40_rounds import archive
from bench.schedule_peak_parts import measure


def plans(data, expected):
    checked = archive(data)
    if checked["export"] != expected:
        raise ValueError(f"expected {expected}")
    result = {}
    for row, case in zip(
        map(json.loads, data.splitlines()), checked["cases"], strict=True
    ):
        if row["case"] != case["case"]:
            raise ValueError("case order changed")
        if "problems" in case or case["uncertain"]:
            continue
        description = row["case"].copy()
        run = description.pop("run").copy()
        build = run.pop("build")
        identity = json.dumps([description, run, row["name"]], sort_keys=True)
        previous = None
        for c in row["candidates"]:
            if c["state"] != "eligible":
                continue
            key = identity, c["name"], c["work_bytes"]
            if key in result:
                raise ValueError("ambiguous plan")
            result[key] = dict(build=build, peak=c["peak_bytes"], previous=previous)
            previous = c["name"]
    return result


def compare(first, second):
    shared = first.keys() & second.keys()
    deltas = Counter()
    events = []
    for key in sorted(shared):
        a, b = first[key], second[key]
        delta = b["peak"] - a["peak"]
        deltas[delta] += 1
        if abs(delta) > 32 << 20:
            identity, name, work = key
            case, run, label = json.loads(identity)
            events.append(
                dict(
                    case=case,
                    run=run,
                    label=label,
                    name=name,
                    work=work,
                    first=a,
                    second=b,
                )
            )
    return dict(
        matched=len(shared),
        first_only=len(first) - len(shared),
        second_only=len(second) - len(shared),
        deltas=dict(sorted(deltas.items())),
        events=events,
    )


def predecessor(event):
    """For a within-export outlier use the target's own preceding plan."""
    name = event["second"]["previous"]
    if (
        not name
        or name == event["name"]
        or ("peer" not in event and name != event["first"]["previous"])
    ):
        raise ValueError("need a common preceding plan")
    return name


def replay(event, runs, x, reference, *, rounds=3, meter=measure):
    """Repeat one matched pair on an isolated development card.

    runs maps names to prepared callables on the same input. reference is
    the handwritten output. Each meter call includes its own warmup.
    """
    case = event["case"]
    if (case["size"], case["coils"], case["way"]) != (256, 8, "N"):
        raise ValueError("expected a 256 development normal with eight coils")
    if rounds < 1:
        raise ValueError("need a positive number of rounds")
    target = event["name"]
    previous = predecessor(event)
    if not {previous, target} <= runs.keys():
        raise ValueError("both named plans must be available")
    import torch

    scale = float(reference.norm())
    if not 0 < scale < float("inf"):
        raise ValueError("invalid reference")
    orders = ((previous, target), (target, previous), (target, target))
    readings = []
    for i in range(rounds):
        for order in orders[i % 3 :] + orders[: i % 3]:
            for j, name in enumerate(order):
                y, reading = meter(runs[name], x)
                if y.shape != reference.shape or y.dtype != reference.dtype:
                    raise ValueError("output shape or dtype mismatch")
                off = float(torch.linalg.vector_norm(y - reference)) / scale
                if not off < 2e-6:
                    raise ArithmeticError(f"{name} disagrees with reference: {off}")
                readings.append(
                    dict(
                        round=i,
                        order=order,
                        index=j,
                        name=name,
                        off=off,
                        reading=reading,
                    )
                )
                del y
    return readings


if __name__ == "__main__":
    with gzip.open(sys.argv[1]) as f, gzip.open(sys.argv[2]) as g:
        print(
            json.dumps(
                compare(plans(f.read(), "#440 256"), plans(g.read(), "#448 256 part")),
                indent=2,
            )
        )
