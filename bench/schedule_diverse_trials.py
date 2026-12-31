"""Offline diversity comparison on the development CPU trial-order archives.

python -m bench.schedule_diverse_trials
"""

import json
import re
from collections import Counter
from statistics import mean, median

from bench.schedule_rank import cross_fit
from bench.schedule_score import DATA
from bench.schedule_trial_order import read, validate
from bench.schedule_way_score import prepare, shortlist, vector


def family(plan):
    return frozenset(re.findall(r"[a-z]+", plan.partition(" ")[2]))


def diverse(default, order, mode="balanced"):
    """Keep the baseline and greedily cover new structure in rank order."""
    if mode not in ("sequence", "traversal", "balanced"):
        raise ValueError("invalid diversity mode")
    if default not in order or len(order) != len(set(order)):
        raise ValueError("need unique names including the default")
    labels = {}
    for name in order:
        plan, sep, way = name.rpartition(" / ")
        if not plan or not sep or not way:
            raise ValueError("need named executions")
        labels[name] = dict(sequence=plan, traversal=way, family=family(plan))
    keep = [default]
    while len(keep) < min(3, len(order)):

        def priority(name):
            new = {
                k: all(labels[n][k] != v for n in keep) for k, v in labels[name].items()
            }
            if mode == "balanced":
                return new["family"] + new["traversal"], new["family"], new["sequence"]
            return new[mode]

        keep.append(max((n for n in order if n not in keep), key=priority))
    return keep


def reserve(default, traffic, trained):
    """Preserve two traffic slots and spend the third on a new pass family."""
    kept = shortlist(default, traffic)[:2]
    seen = {family(n.rsplit(" / ", 1)[0]) for n in kept}
    rest = [n for n in trained if n not in kept]
    if rest:
        kept.append(
            next(
                (n for n in rest if family(n.rsplit(" / ", 1)[0]) not in seen), rest[0]
            )
        )
    return kept


def retain(row, beta):
    """No timing or outcome fields enter shortlist construction."""
    plans = row["candidates"]
    default = next(iter(plans))
    shape = row["case"]["input"][-3:]
    features = {name: vector(dict(c, name=name), shape) for name, c in plans.items()}
    cost = {
        name: sum(v[k] * w for k, w in beta.items()) for name, v in features.items()
    }
    traffic = sorted(plans, key=lambda n: plans[n]["moved_bytes"])
    trained = sorted(plans, key=cost.get)
    return dict(
        traffic=shortlist(default, traffic),
        sequence=diverse(default, traffic, "sequence"),
        traversal=diverse(default, traffic, "traversal"),
        balanced=diverse(default, traffic),
        trained=shortlist(default, trained),
        trained_balanced=diverse(default, trained),
        reserve=reserve(default, traffic, trained),
    )


def compare(first, second, training):
    if (
        not first
        or first.keys() != second.keys()
        or not first.keys() <= training.keys()
    ):
        raise ValueError("unmatched recordings")
    weights = cross_fit(training)
    results = {}
    changed = Counter()
    for seed, row in first.items():
        other = second[seed]
        validate(row)
        validate(other)
        case = row["case"]
        if (
            seed != case["seed"]
            or other["case"] != dict(case, repeat=1 - case["repeat"])
            or row["candidates"] != other["candidates"]
            or row["shortlist"] != other["shortlist"]
        ):
            raise ValueError("different product or recording required")
        trained = training[seed]
        if tuple(sorted(case["input"][-3:])) != trained.group or any(
            case[k] != trained.row["case"][k]
            for k in (
                "input",
                "output",
                "threads",
                "precision",
                "fft",
                "runtime",
                "torch",
            )
        ):
            raise ValueError("unmatched training context")
        policies = retain(row, weights[seed])
        source = row["trials"]["all"]
        times = {k: median(v) for k, v in other["evaluation_ms"].items()}
        best = min(times.values())
        for method, keep in policies.items():
            changed[method] += set(keep) != set(row["shortlist"])
            picks = dict(
                median=min(keep, key=lambda n: median(source[n])),
                minimum=min(keep, key=lambda n: min(source[n])),
                oracle=min(keep, key=times.get),
            )
            for rule, pick in picks.items():
                results.setdefault(method, {}).setdefault(rule, []).append(
                    (times[pick] / best - 1, seed)
                )

    def summary(values):
        worst, seed = max(values)
        return dict(
            within=sum(loss <= 0.05 + 1e-14 for loss, _ in values),
            worst=worst,
            worst_seed=seed,
            mean=mean(loss for loss, _ in values),
        )

    return dict(
        products=len(first),
        changed=changed,
        policies={
            method: {rule: summary(v) for rule, v in outcomes.items()}
            for method, outcomes in results.items()
        },
    )


def study(threads):
    label = {1: "named", 4: "four"}[threads]
    with (DATA / f"cpu-{label}-1.jsonl").open(encoding="utf-8") as file:
        training = prepare(map(json.loads, file))
    a, b = read(threads, 0), read(threads, 1)
    return dict(forward=compare(a, b, training), reverse=compare(b, a, training))


if __name__ == "__main__":
    print(json.dumps({n: study(n) for n in (1, 4)}, indent=2))
