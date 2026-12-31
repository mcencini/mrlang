"""Replay paired trials on fresh development draws with a frozen score."""

import json
from statistics import median

from bench.schedule_evaluation import report
from bench.schedule_rank import fit, orders, prepare, replay
from bench.schedule_score import DATA


def choices(times, default):
    """Compare within rounds. A tie stays with the default."""
    ratios = {
        name: [a / b for a, b in zip(values, times[default], strict=True)]
        for name, values in times.items()
    }
    order = sorted(ratios, key=lambda n: (median(ratios[n]), n != default))
    return {
        "paired": order[0],
        "consistent": next((n for n in order if max(ratios[n]) < 1), default),
    }


def compare(training, data):
    if training.keys() & data.keys():
        raise ValueError("development seeds reused")
    weights = fit(training)
    output = replay(data, dict.fromkeys(data, weights), trials=3)
    manifest = dict(cases=[p.row["case"] for p in data.values()], handwritten=[])
    rows = {}
    for product in data.values():
        row = product.row
        default = row["selected"]
        order = orders(product, weights)["pair"]
        keep = [default, *(k for k in order if k != default)][:3]
        samples = row["evaluation_ms"]
        trials = {k: samples[k][:3] for k in keep}
        for method, name in choices(trials, default).items():
            rows.setdefault(method, []).append(
                dict(
                    row,
                    decision="trial",
                    selected=name,
                    trial_ms={k: median(v) for k, v in trials.items()},
                    shortlist=keep,
                    skip_reason=None,
                    evaluation_ms={k: v[3:] for k, v in samples.items()},
                )
            )
    for method, records in rows.items():
        scores = report(manifest, records)
        output[method] = {k: scores[k] for k in ("within_5pct", "p95_loss", "max_loss")}
        output[method]["switches"] = sum(
            r["selected"] != r["shortlist"][0] for r in records
        )
    return output


if __name__ == "__main__":

    def read(name):
        with (DATA / name).open(encoding="utf-8") as file:
            return prepare(map(json.loads, file))

    training = read("cpu-plan-trials-1.jsonl")
    groups = {p.group for p in training.values()}
    for run in (1, 2):
        data = read(f"cpu-confirm-{run}.jsonl")
        fresh = {s: p for s, p in data.items() if p.group not in groups}
        print(
            json.dumps(
                dict(
                    run=run,
                    products=len(data),
                    new_grids=len(fresh),
                    all_draws=compare(training, data),
                    new_grid_draws=compare(training, fresh),
                ),
                indent=2,
            )
        )
