"""Offline grouped ranking and three-way retention for named CPU executions.

python -m bench.schedule_way_score run1.jsonl run2.jsonl
Run 2 repeats the run 1 products. Both use weights fit outside each spatial
group on run 1. Oracle results measure pruning only.
"""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from bench.schedule_evaluation import evaluate, report
from bench.schedule_rank import Product, cross_fit, features, orders, replay
from bench.schedule_resources import integer
from bench.schedule_score import _PART

WAYS = ("passes", "parts", "strips", "coils", "folds", "slabs")


def vector(candidate, shape):
    plan, _, way = candidate["name"].rpartition(" / ")
    if way not in WAYS:
        raise ValueError("unrecognized CPU way")
    x = features(dict(candidate, name=plan), shape)
    parts, passes, launches = (candidate[k] for k in ("parts", "passes", "launches"))
    if (
        not all(integer(k) and k > 0 for k in (parts, passes, launches))
        or parts != sum(int(m[1] or 1) for m in _PART.finditer(plan))
        or math.log2(passes) != x["log_passes"]
        or launches > passes
    ):
        raise ValueError("inconsistent native counts")
    # launches is the sum of pass counts over group leaders, even on CPU.
    x.update(log_parts=math.log2(parts), log_group_passes=math.log2(launches))
    x.update({f"way_{w}": int(way == w) for w in WAYS if w != "passes"})
    return x


def identity(case):
    return {k: v for k, v in case.items() if k != "order_seed"}


def prepare(rows):
    data = {}
    context = None
    for row in rows:
        case = identity(row["case"])
        shape = case["input"][-3:]
        seed = case["seed"]
        current = {
            k: v for k, v in case.items() if k not in ("seed", "input", "output")
        }
        if (
            row["parent"] != "cpu"
            or row["decision"] != "formula"
            or evaluate(row)["problems"]
            or seed in data
            or len(shape) != 3
            or shape != case["output"][-3:]
            or (context is not None and current != context)
        ):
            raise ValueError("need unique complete CPU decisions in one context")
        context = current
        vectors = {
            c["name"]: vector(c, shape)
            for c in row["candidates"]
            if c["state"] == "eligible"
        }
        data[seed] = Product(row, tuple(sorted(shape)), vectors)
    return data


def shortlist(default, order):
    return [default, *(k for k in order if k != default)][:3]


def compare(data, weights):
    output = replay(data, weights)
    manifest = dict(cases=[p.row["case"] for p in data.values()], handwritten=[])
    rows = {"bytes": [], "pair": []}
    for seed, product in data.items():
        row = product.row
        for method, order in orders(product, weights[seed]).items():
            keep = shortlist(row["selected"], order)
            # Diagnostic lower bound only. No timing enters shortlist creation.
            costs = {k: statistics.median(row["evaluation_ms"][k]) for k in keep}
            rows[method].append(dict(row, selected=min(costs, key=costs.get)))
    for method, choices in rows.items():
        result = report(manifest, choices)
        output[method + "_oracle"] = {
            k: result[k] for k in ("within_5pct", "p95_loss", "max_loss")
        }
        output[method + "_oracle"]["mean_loss"] = statistics.mean(
            c["picked_vs_best"] for c in result["cases"]
        )
    return output


def study(first, second, trials=0):
    data = prepare(first)
    weights = cross_fit(data)
    repeat = prepare(second)
    if repeat.keys() != data.keys() or any(
        identity(p.row["case"]) != identity(repeat[s].row["case"])
        or any(p.row[k] != repeat[s].row[k] for k in ("selected", "candidates"))
        for s, p in data.items()
    ):
        raise ValueError("changed products or enumeration")
    result = dict(
        products=len(data),
        groups=len({p.group for p in data.values()}),
        ways=Counter(n.rsplit(" / ", 1)[1] for p in data.values() for n in p.vectors),
        pruned_products=sum(len(p.vectors) > 3 for p in data.values()),
        retained=sum(min(3, len(p.vectors)) for p in data.values()),
        grouped=compare(data, weights),
        repeat=compare(repeat, weights),
    )
    if trials:
        result.update(
            grouped_split=replay(data, weights, trials),
            repeat_split=replay(repeat, weights, trials),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument(
        "--trials",
        type=int,
        default=0,
        help="reserve this many initial rounds for a separate trial replay",
    )
    args = parser.parse_args()
    with (
        args.first.open(encoding="utf-8") as a,
        args.second.open(encoding="utf-8") as b,
    ):
        print(
            json.dumps(
                study(map(json.loads, a), map(json.loads, b), args.trials), indent=2
            )
        )
