"""Fit an offline score to archived CPU plan timings and replay a second run.

python -m bench.schedule_score
The second run repeats the same development products. Neither run tests
transfer. Use only one fixed runtime, device, thread count and FFT backend.
"""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

from bench.schedule_trace import decision

DATA = Path(__file__).resolve().parents[1] / "docs/design/data"
_PART = re.compile(r" (?:(\d+)\*)?\[([^\]]+)\]")
_PASS = re.compile(
    r"(?:(\d+)\*)?<?\+?(line[012]|round[012]|inner|matrix=?|copy|pick|fold|side|turn)"
    r"\+?>?(?:\(\d+\|\d+\))?"
)


def counts(name):
    """Expand repetition counts from #419 compose::name_of for old traces."""
    if not re.match(r"[123]d ", name):
        raise ValueError("unrecognized plan name")
    total = rounds = 0
    pos = 2
    while pos < len(name):
        part = _PART.match(name, pos)
        if not part:
            raise ValueError("unrecognized part")
        pos = part.end()
        for token in part[2].split(" "):
            item = _PASS.fullmatch(token)
            if not item:
                raise ValueError("unrecognized pass")
            n = int(part[1] or 1) * int(item[1] or 1)
            if n == 0:
                raise ValueError("empty pass")
            total += n
            if item[2].startswith("round"):
                rounds += n
    return total, rounds


def observations(rows):
    """Require one complete forced CPU enumeration per development seed."""
    cases = {}
    context = None
    for row in rows:
        audited = decision(row, row["evaluation_ms"])
        case = row["case"]
        current = {
            k: v
            for k, v in case.items()
            if k not in ("seed", "input", "output", "order_seed")
        }
        if "order_seed" in case:
            current["order_offset"] = case["order_seed"] - case["seed"]
        if context is not None and current != context:
            raise ValueError("mixed calibration contexts")
        context = current
        if (
            row["parent"] != "cpu"
            or row["level"] != "plan"
            or row["decision"] != "formula"
            or audited["missing"]
            or row.get("wrong_results") != {}
            or case["seed"] in cases
        ):
            raise ValueError("need unique complete numerically valid CPU decisions")
        features = {}
        for c in row["candidates"]:
            if c["state"] == "eligible":
                if c.get("moved_bytes") is None:
                    raise ValueError("missing traffic estimate")
                features[c["name"]] = (1, c["moved_bytes"] / 1024, *counts(c["name"]))
        cases[case["seed"]] = (case, row["selected"], features, audited["median_ms"])
    if not cases:
        raise ValueError("empty fit")
    return cases


def fit(cases):
    """Nonnegative least squares, minimizing mean squared relative error.

    Each product gets equal weight divided among its plans. Solve the
    four-variable normal equations by cyclic coordinate minimization.
    """
    gram = [[0.0] * 4 for _ in range(4)]
    rhs = [0.0] * 4
    for _, _, features, times in cases.values():
        for name, row in features.items():
            scaled = [x / times[name] for x in row]
            for i, x in enumerate(scaled):
                rhs[i] += x / len(features)
                for j, y in enumerate(scaled):
                    gram[i][j] += x * y / len(features)
    weights = [0.0] * 4
    for _ in range(10000):
        old = weights.copy()
        for i, row in enumerate(gram):
            if row[i]:
                rest = sum(row[j] * weights[j] for j in range(4) if j != i)
                weights[i] = max(0.0, (rhs[i] - rest) / row[i])
        if math.dist(old, weights) <= 1e-12:
            return weights
    raise ValueError("fit did not converge")


def report(cases, weights):
    """Stable ties follow enumeration order. Losses are fractional."""
    losses = {
        k: []
        for k in (
            "native",
            "bytes",
            "fitted",
            "bytes_two",
            "fitted_two",
            "bytes_three",
            "fitted_three",
        )
    }
    for _, default, features, times in cases.values():

        def score(name, features=features):
            return sum(w * x for w, x in zip(weights, features[name], strict=True))

        ranked = sorted(features, key=score)
        best = min(times.values())
        losses["native"].append(times[default] / best - 1)
        moved = sorted(features, key=lambda n: features[n][1])
        for method, order in (("bytes", moved), ("fitted", ranked)):
            for width, suffix in enumerate(("", "_two", "_three"), start=1):
                losses[method + suffix].append(
                    min(times[n] for n in order[:width]) / best - 1
                )
    return {
        label: dict(
            within_5pct=sum(v <= 1.05 - 1 for v in values),
            mean_loss=statistics.mean(values),
            p95_loss=sorted(values)[math.ceil(0.95 * len(values)) - 1],
            worst_loss=max(values),
        )
        for label, values in losses.items()
    }


def study(folder):
    def read(run):
        with (folder / f"cpu-plan-trials-{run}.jsonl").open(encoding="utf-8") as file:
            return observations(map(json.loads, file))

    training = read(1)
    weights = fit(training)
    repeat = read(2)
    if training.keys() != repeat.keys() or any(
        training[k][:3] != repeat[k][:3] or list(training[k][2]) != list(repeat[k][2])
        for k in training
    ):
        raise ValueError("mismatched repetitions")
    return dict(
        products=len(training),
        ms_weights=weights,
        fit=report(training, weights),
        repeat=report(repeat, weights),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    print(json.dumps(study(parser.parse_args().data), indent=2))
