"""Apply calibration from earlier development runs to new isolated trials.

python -m bench.schedule_trial_transfer
"""

import json

from bench.schedule_calibrated_trials import example, trial_vectors
from bench.schedule_rank import cross_fit
from bench.schedule_score import DATA
from bench.schedule_trial_order import compare, read
from bench.schedule_way_score import prepare


def selector(training, cases):
    """Use the spatial fold of each seed, never timings from the new runs."""
    for seed, case in cases.items():
        old = training[seed].row["case"]
        if any(
            case[k] != old[k]
            for k in (
                "seed",
                "threads",
                "input",
                "output",
                "precision",
                "fft",
                "runtime",
            )
        ):
            raise ValueError("unmatched calibration product")
    weights = cross_fit({s: example(p, 0, False) for s, p in training.items()})

    def choose(seed, trials):
        vectors = trial_vectors(trials)
        beta = weights[seed]
        return min(
            vectors, key=lambda n: sum(beta[k] * v for k, v in vectors[n].items())
        )

    return choose


def study(threads):
    first, second = read(threads, 0), read(threads, 1)
    cases = {s: r["case"] for s, r in first.items()}
    models = {}
    label = {1: "named", 4: "four"}[threads]
    for i in (1, 2):
        with (DATA / f"cpu-{label}-{i}.jsonl").open(encoding="utf-8") as file:
            models[f"fit{i}"] = selector(prepare(map(json.loads, file)), cases)

    def extra(seed, trials):
        return {key: pick(seed, trials) for key, pick in models.items()}

    return [compare(a, b, extra=extra) for a, b in ((first, second), (second, first))]


if __name__ == "__main__":
    print(json.dumps({n: study(n) for n in (1, 4)}, indent=2))
