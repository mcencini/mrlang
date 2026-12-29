"""Cross-run replay of bounded CPU trials on the full named development pools.

python -m bench.schedule_reliable
Choose from at most three names on three paired rounds of one recording.
Use all rounds of a different recording for evaluation, in both directions.
"""

import json
from statistics import mean, median

from bench.schedule_evaluation import report
from bench.schedule_experiment import _mad
from bench.schedule_regret import _median
from bench.schedule_score import DATA
from bench.schedule_way_score import identity, prepare, shortlist


def choose(trials):
    """First entry is the default. Stable ties favor it, then shortlist order."""
    if not 1 <= len(trials) <= 3 or any(len(v) != 3 for v in trials.values()):
        raise ValueError("need up to three names with three paired trials")
    default = next(iter(trials))
    raw = {n: _median(v) for n, v in trials.items()}
    ratios = {
        n: [x / y for x, y in zip(v, trials[default], strict=True)]
        for n, v in trials.items()
    }
    paired = {n: median(v) for n, v in ratios.items()}
    guarded = {n: paired[n] + _mad(v) for n, v in ratios.items()}
    direct = min(raw, key=raw.get)
    safe = min(guarded, key=guarded.get)
    return dict(
        default=default,
        median=direct,
        paired=min(paired, key=paired.get),
        guarded=safe,
        agreement=safe if safe == direct else default,
    )


def picks(product, start=0):
    if start not in (0, 3, 6):
        raise ValueError("use disjoint three-round windows")
    row = product.row
    order = sorted(product.vectors, key=lambda n: product.vectors[n]["log_traffic"])
    keep = shortlist(row["selected"], order)
    trials = {n: row["evaluation_ms"][n][start : start + 3] for n in keep}
    return choose(trials), keep


def compare(source, target, start=0):
    """Freeze choices before consulting target times. Oracle uses target only."""
    if not source or source.keys() != target.keys():
        raise ValueError("changed product set")
    manifest = dict(cases=[p.row["case"] for p in target.values()], handwritten=[])
    rows = {}
    spent = []
    for seed, product in source.items():
        before = product.row
        row = target[seed].row
        if (
            identity(before["case"]) != identity(row["case"])
            or any(before[k] != row[k] for k in ("selected", "candidates"))
            or before["case"]["order_seed"] == row["case"]["order_seed"]
        ):
            raise ValueError("need matching products with distinct timing orders")
        choices, keep = picks(product, start)
        spent.append(
            sum(sum(before["evaluation_ms"][n][start : start + 3]) for n in keep)
        )
        choices["oracle"] = min(keep, key=lambda n: median(row["evaluation_ms"][n]))
        for method, name in choices.items():
            rows.setdefault(method, []).append(dict(row, selected=name))
    results = {}
    audits = {k: report(manifest, v) for k, v in rows.items()}
    baseline = audits["default"]["cases"]
    for method, audit in audits.items():
        cases = audit["cases"]
        results[method] = dict(
            within_5pct=audit["within_5pct"],
            mean_loss=mean(c["picked_vs_best"] for c in cases),
            p95_loss=audit["p95_loss"],
            max_loss=audit["max_loss"],
            switches=sum(
                c["selected"] != b["selected"]
                for c, b in zip(cases, baseline, strict=True)
            ),
            gains=sum(
                c["picked_ms"] * 1.05 < b["picked_ms"]
                for c, b in zip(cases, baseline, strict=True)
            ),
            harms=sum(
                c["picked_ms"] > 1.05 * b["picked_ms"]
                for c, b in zip(cases, baseline, strict=True)
            ),
        )
    return dict(products=len(source), median_trial_ms=median(spent), results=results)


def study(label):
    def read(run):
        with (DATA / f"cpu-{label}-{run}.jsonl").open(encoding="utf-8") as file:
            return prepare(map(json.loads, file))

    one, two = read(1), read(2)
    forward, reverse = compare(one, two), compare(two, one)
    paired = [(picks(one[k])[0], picks(two[k])[0]) for k in one]
    changed = {m: sum(a[m] != b[m] for a, b in paired) for m in paired[0][0]}
    sensitivity = {
        f"{start+1}-{start+3}": dict(
            forward=compare(one, two, start), reverse=compare(two, one, start)
        )
        for start in (3, 6)
    }
    return dict(
        forward=forward,
        reverse=reverse,
        changed_choices=changed,
        sensitivity=sensitivity,
    )


if __name__ == "__main__":
    print(json.dumps({label: study(label) for label in ("named", "four")}, indent=2))
