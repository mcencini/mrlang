"""Cross-product calibration of three CPU trial rounds, offline.

python -m bench.schedule_calibrated_trials
Fit only within the source run, excluding the fold of each product.
Use a separate recording of the full named pool for evaluation.
"""

import json
import math
from statistics import mean, median

from bench.schedule_evaluation import report
from bench.schedule_experiment import _mad
from bench.schedule_rank import Product, cross_fit
from bench.schedule_regret import _median
from bench.schedule_reliable import picks
from bench.schedule_score import DATA
from bench.schedule_way_score import identity, prepare


def trial_vectors(trials):
    """Three paired timings per name. The first entry is the baseline."""
    if not 1 <= len(trials) <= 3 or any(len(v) != 3 for v in trials.values()):
        raise ValueError("need up to three names with three paired trials")
    centers = {k: _median(list(v)) for k, v in trials.items()}
    default = next(iter(trials))
    base = trials[default]
    vectors = {}
    for name, v in trials.items():
        ratios = [math.log(t / b) for t, b in zip(v, base, strict=True)]
        vectors[name] = dict(
            raw=math.log(centers[name] / centers[default]),
            paired=median(ratios),
            scatter=_mad(ratios),
            floor=math.log(min(v) / min(base)),
        )
    return vectors


def example(product, start, structure=True):
    """Trial features from three rounds, training labels from disjoint rounds."""
    _, keep = picks(product, start)
    values = product.row["evaluation_ms"]
    trials = {k: values[k][start : start + 3] for k in keep}
    later = {k: values[k][:start] + values[k][start + 3 :] for k in keep}
    if any(len(v) < 2 for v in later.values()):
        raise ValueError("need independent calibration rounds")
    vectors = trial_vectors(trials)
    if structure:
        for name in keep:
            vectors[name].update(product.vectors[name])
    return Product(dict(evaluation_ms=later), product.group, vectors)


def select(source, start=0):
    """Each training product contributes one unit of total pair weight."""
    selected = {}
    for seed, product in source.items():
        choices, keep = picks(product, start)
        trials = product.row["evaluation_ms"]
        minimum = min(keep, key=lambda n: min(trials[n][start : start + 3]))
        selected[seed] = dict(
            default=keep[0],
            median=choices["median"],
            agreement=choices["agreement"],
            minimum=minimum,
        )
    for method in ("trial_only", "calibrated"):
        examples = {
            s: example(p, start, method == "calibrated") for s, p in source.items()
        }
        weights = cross_fit(examples)
        for seed, ex in examples.items():
            beta = weights[seed]
            scores = {
                name: sum(beta[k] * v for k, v in x.items())
                for name, x in ex.vectors.items()
            }
            selected[seed][method] = min(scores, key=scores.get)
    return selected


def compare(source, target, start=0):
    if source.keys() != target.keys():
        raise ValueError("different product sets")
    choices = select(source, start)
    manifest = dict(cases=[p.row["case"] for p in target.values()], handwritten=[])
    rows = {}
    for s, methods in choices.items():
        a, b = source[s].row, target[s].row
        if (
            identity(a["case"]) != identity(b["case"])
            or a["case"]["order_seed"] == b["case"]["order_seed"]
            or any(a[k] != b[k] for k in ("selected", "candidates"))
        ):
            raise ValueError("need matched runs with distinct timing orders")
        for method, name in methods.items():
            rows.setdefault(method, []).append(dict(b, selected=name))
    baseline = [
        median(target[s].row["evaluation_ms"][c["default"]]) for s, c in choices.items()
    ]
    result = {}
    for method, records in rows.items():
        audit = report(manifest, records)
        cases = audit["cases"]
        result[method] = dict(
            within_5pct=audit["within_5pct"],
            mean_loss=mean(c["picked_vs_best"] for c in cases),
            p95_loss=audit["p95_loss"],
            max_loss=audit["max_loss"],
            harms=sum(
                c["picked_ms"] > 1.05 * t for c, t in zip(cases, baseline, strict=True)
            ),
        )
    return result


def study(label):
    def read(run):
        with (DATA / f"cpu-{label}-{run}.jsonl").open(encoding="utf-8") as file:
            return prepare(map(json.loads, file))

    one, two = read(1), read(2)
    return {
        f"{i+1}-{i+3}": dict(forward=compare(one, two, i), reverse=compare(two, one, i))
        for i in (0, 3, 6)
    }


if __name__ == "__main__":
    print(json.dumps({label: study(label) for label in ("named", "four")}, indent=2))
