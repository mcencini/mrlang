"""Cross-score fixed four-worker CPU trial choices on two independent processes.

python -m bench.schedule_worker_replay
Reads #450 trials and #449 evaluation recordings. No device or fitted rule.
"""

import json
from statistics import median, quantiles

from bench.schedule_trial_batches import ARMS, load


def select(row, arm):
    """Use the same three names and timers for every selection rule."""
    names = row["shortlist"]
    times = row["trials"][arm]

    def pick(stat):
        return min(names, key=lambda n: stat(times[n]))

    return dict(
        median=pick(median),
        minimum=pick(min),
        quartile=pick(lambda v: quantiles(v, n=4, method="inclusive")[0]),
    )


def references(first, second):
    """One raw median per recording and a pooled, round-normalized diagnostic."""
    if not first or first.keys() != second.keys():
        raise ValueError("unmatched evaluation pools")
    relative = {n: [] for n in first}
    for runs in (first, second):
        for row in zip(*(runs[n] for n in first), strict=True):
            scale = median(row)
            for n, t in zip(first, row, strict=True):
                relative[n].append(t / scale)
    return {
        key: {n: median(v) for n, v in values.items()}
        for key, values in (("zero", first), ("one", second), ("pooled", relative))
    }


def loss(times, name):
    return times[name] / min(times.values()) - 1


def summarize(refs, kept, picks=None):
    """An oracle can reselect in each evaluation. All other picks stay fixed."""
    result = {}
    severe = []
    for label in ("zero", "one", "pooled"):
        losses = {}
        harms = 0
        for seed, ref in refs.items():
            t = ref[label]
            name = min(kept[seed], key=t.get) if picks is None else picks[seed]
            losses[seed] = loss(t, name)
            harms += t[name] > 1.05 * t[kept[seed][0]]
        result[label] = dict(
            within=sum(v <= 0.05 + 1e-14 for v in losses.values()),
            harms=harms,
            worst=max(losses.values()),
            worst_seed=max(losses, key=losses.get),
        )
        severe.append({s for s, v in losses.items() if v > 0.2 + 1e-14})
    if picks is not None:
        result.update(
            worst_cross_check={
                s: dict(
                    name=picks[s],
                    loss={k: loss(v, picks[s]) for k, v in refs[s].items()},
                )
                for s in sorted({record["worst_seed"] for record in result.values()})
            },
            severe_both=sorted(severe[0] & severe[1]),
            severe_once=sorted(severe[0] ^ severe[1]),
            severe_pooled=sorted(severe[2]),
        )
    return result


def joint(refs, kept=None):
    """Lower bound on worst regret of a fixed name across two recordings."""
    scores = {}
    for seed, ref in refs.items():
        names = ref["zero"] if kept is None else kept[seed]
        scores[seed] = min(max(loss(ref[k], n) for k in ("zero", "one")) for n in names)
    return dict(
        within=sum(v <= 0.05 + 1e-14 for v in scores.values()),
        worst=max(scores.values()),
        above_20={s: v for s, v in scores.items() if v > 0.2 + 1e-14},
    )


def contrasts(blocks):
    """Count recorded comparisons, without treating repeated products as independent."""
    runs = [run["rules"] for block in blocks.values() for run in block["runs"]]
    result = {}
    for rule in ("median", "minimum", "quartile"):
        pairs = [(r["median"][k], r[rule][k]) for r in runs for k in ("zero", "one")]
        result[rule] = dict(
            comparisons=len(pairs),
            coverage_improved=sum(x["within"] < y["within"] for x, y in pairs),
            harms_reduced=sum(x["harms"] > y["harms"] for x, y in pairs),
            harms_increased=sum(x["harms"] < y["harms"] for x, y in pairs),
            worst_increased=sum(x["worst"] < y["worst"] for x, y in pairs),
            severe_once=sum(len(r[rule]["severe_once"]) for r in runs),
            severe_both=sum(len(r[rule]["severe_both"]) for r in runs),
            severe_pooled=sum(len(r[rule]["severe_pooled"]) for r in runs),
        )
    return result


def study():
    a, x = load(4, 0)
    b, y = load(4, 1)
    if a.keys() != b.keys() or any(
        b[s]["case"] != dict(a[s]["case"], repeat=1)
        or a[s]["shortlist"] != b[s]["shortlist"]
        or x[s]["candidates"] != y[s]["candidates"]
        for s in a
    ):
        raise ValueError("changed products or enumeration")
    refs = {s: references(x[s]["evaluation_ms"], y[s]["evaluation_ms"]) for s in a}
    kept = {s: r["shortlist"] for s, r in a.items()}
    blocks = {}
    for arm, (_, rounds, width) in ARMS.items():
        runs = []
        for data in (a, b):
            picks = {s: select(r, arm) for s, r in data.items()}
            costs = [sum(map(sum, r["trials"][arm].values())) for r in data.values()]
            runs.append(
                dict(
                    timed_ms=median(costs),
                    rules={
                        rule: summarize(
                            refs, kept, {s: p[rule] for s, p in picks.items()}
                        )
                        for rule in next(iter(picks.values()))
                    },
                )
            )
        blocks[arm] = dict(timed_calls=3 * rounds * width, runs=runs)
    return dict(
        products=len(a),
        baseline=summarize(refs, kept, {s: k[0] for s, k in kept.items()}),
        oracle=summarize(refs, kept),
        joint_all=joint(refs),
        joint_shortlist=joint(refs, kept),
        contrasts=contrasts(blocks),
        blocks=blocks,
    )


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
