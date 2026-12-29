"""Pairwise CPU scoring experiment on the two recorded development runs.

python -m bench.schedule_rank
The score orders alternatives of one product, not absolute times. All
training and grouping use run 1 only. Run 2 repeats the same products.
"""

import argparse
import json
import math
import re
import statistics
from dataclasses import dataclass
from itertools import combinations

from bench.schedule_evaluation import report
from bench.schedule_resources import integer
from bench.schedule_score import _PART, _PASS, DATA, counts, observations


def features(candidate, shape, rich=False):
    """Expand #419 names for these 3-D, shape-preserving FFT products only."""
    name = candidate["name"]
    moved, work = candidate["moved_bytes"], candidate["work_bytes"]
    if (
        not name.startswith("3d ")
        or not integer(work)
        or work < 0
        or not integer(moved)
        or moved <= 0
    ):
        raise ValueError("need a 3-D plan with traffic and workspace")
    total, rounds = counts(name)
    inner = last = length = 0
    stride = odd = repeat = boundary = extra = 0
    for part in _PART.finditer(name):
        previous = None
        for token in part[2].split():
            item = _PASS.fullmatch(token)
            n = int(part[1] or 1) * int(item[1] or 1)
            kind = item[2]
            if rich:
                if kind.startswith("round"):
                    axis = int(kind[-1])
                    size = shape[axis]
                    stride += n * math.log2(math.prod(shape[axis + 1 :]))
                    odd += n * math.log2(size // (size & -size))
                    # Adjacent equal ROUND axes inside each part only.
                    repeat += n
                    if previous != kind:
                        repeat -= int(part[1] or 1)
                    boundary += n * token.count("+")
                elif kind.startswith("line"):
                    match = re.search(r"\((\d+)\|(\d+)\)", token)
                    if match:
                        extra += n * max(0, sum(map(int, match.groups())) - 1)
                previous = kind
            if kind == "inner":
                inner += n
                last += n
            elif kind.startswith(("round", "line")):
                axis = int(kind[-1])
                last += n * (axis == 2)
                if kind.startswith("round"):
                    length += n * math.log2(shape[axis])
            elif kind != "copy":
                raise ValueError("unsupported development pass")
    vector = dict(
        log_traffic=math.log2(moved),
        log_workspace=math.log2(1 + work),
        log_passes=math.log2(total),
        round=rounds / total,
        inner=inner / total,
        last=last / total,
        round_log_length=length / total,
        round_log_volume=rounds / total * math.log2(math.prod(shape)),
    )

    if rich:
        vector.update(
            round_log_stride=stride / total,
            round_log_odd=odd / total,
            round_repeat=repeat / total,
            round_row=boundary / total,
            line_extra=extra / total,
        )
    return vector


@dataclass
class Product:
    row: dict
    group: tuple
    vectors: dict


def prepare(rows, rich=False):
    rows = list(rows)
    observations(rows)  # #413 validation, context checks and numerical guards
    result = {}
    for row in rows:
        case = row["case"]
        shape = case["input"][-3:]
        if len(shape) != 3 or shape != case["output"][-3:]:
            raise ValueError("expected unchanged spatial grid")
        rounds = {len(v) for v in row["evaluation_ms"].values()}
        if len(rounds) != 1 or min(rounds) < 2:
            raise ValueError("need paired rounds")
        vectors = {
            c["name"]: features(c, shape, rich)
            for c in row["candidates"]
            if c["state"] == "eligible"
        }
        result[case["seed"]] = Product(row, tuple(sorted(shape)), vectors)
    return result


def fit(data):
    """Ridge on paired log ratios. Each product with a choice gets one vote."""
    if not data:
        raise ValueError("empty training set")
    first = next(iter(data.values()))
    keys = list(next(iter(first.vectors.values())))
    d = len(keys)
    gram = [[0.0] * d for _ in keys]
    rhs = [0.0] * d
    for product in data.values():
        samples = product.row["evaluation_ms"]
        vectors = product.vectors
        pairs = math.comb(len(vectors), 2)
        for a, b in combinations(vectors, 2):
            x = [vectors[a][k] - vectors[b][k] for k in keys]
            y = statistics.median(
                math.log(t / u) for t, u in zip(samples[a], samples[b], strict=True)
            )
            for i, v in enumerate(x):
                rhs[i] += v * y / pairs
                for j, w in enumerate(x):
                    gram[i][j] += v * w / pairs
    # A fixed 10% diagonal penalty scales with training-only squared
    # differences. A feature constant within every product is ignored.
    beta = [0.0] * d
    for _ in range(10000):
        previous = beta.copy()
        for i, row in enumerate(gram):
            if row[i]:
                rest = sum(row[j] * beta[j] for j in range(d) if i != j)
                beta[i] = (rhs[i] - rest) / (1.1 * row[i])
        if math.dist(beta, previous) < 1e-12:
            return dict(zip(keys, beta, strict=True))
    raise ValueError("pairwise fit did not converge")


def cross_fit(data):
    """Keep all permutations of one spatial grid in one of five folds."""
    groups = sorted({p.group for p in data.values()})
    if len(groups) < 5:
        raise ValueError("need five distinct grids")
    out = {}
    for i in range(5):
        test = set(groups[i::5])
        beta = fit({s: p for s, p in data.items() if p.group not in test})
        out.update({s: beta for s, p in data.items() if p.group in test})
    return out


def orders(product, beta):
    def score(name):
        return sum(w * product.vectors[name][k] for k, w in beta.items())

    return {
        "bytes": sorted(
            product.vectors, key=lambda n: product.vectors[n]["log_traffic"]
        ),
        "pair": sorted(product.vectors, key=score),
    }


def replay(data, weights, trials=0):
    """Score only, or additionally replay up to three plans including default."""
    manifest = dict(cases=[p.row["case"] for p in data.values()], handwritten=[])
    rows = {}
    for seed, product in data.items():
        row = product.row
        samples = row["evaluation_ms"]
        if (
            not integer(trials)
            or trials < 0
            or min(map(len, samples.values())) < trials + 2
        ):
            raise ValueError("need independent evaluation rounds")
        evaluation = {k: v[trials:] for k, v in samples.items()}
        default = row["selected"]
        base = dict(row, evaluation_ms=evaluation)
        # Full-run controls and hand peaks describe the original selection.
        for field in ("automatic", "controls", "reference"):
            base.pop(field, None)
        rows.setdefault("native", []).append(base)
        for method, order in orders(product, weights[seed]).items():
            rows.setdefault(method, []).append(dict(base, selected=order[0]))
            if trials:
                keep = [default, *(k for k in order if k != default)][:3]
                costs = {k: statistics.median(samples[k][:trials]) for k in keep}
                pick = dict(
                    base,
                    selected=min(costs, key=costs.get),
                    trial_ms=costs,
                    decision="trial",
                    shortlist=keep,
                    skip_reason=None,
                )
                rows.setdefault(method + "_trial", []).append(pick)
    result = {}
    for method, choices in rows.items():
        scored = report(manifest, choices)
        result[method] = {k: scored[k] for k in ("within_5pct", "p95_loss", "max_loss")}
        result[method]["mean_loss"] = statistics.mean(
            c["picked_vs_best"] for c in scored["cases"]
        )
    return result


def recurring(data, repeat, weights):
    """Describe repeatable native misses only after fitting on run 1."""
    misses = {}
    for seed, product in data.items():
        default = product.row["selected"]
        records = []
        for p in (product, repeat[seed]):
            times = {k: statistics.median(v) for k, v in p.row["evaluation_ms"].items()}
            winner = min(times, key=times.get)
            records.append(dict(best=winner, loss=times[default] / times[winner] - 1))
        if all(r["loss"] > 0.05 for r in records):
            misses[seed] = dict(
                default=default,
                grouped=orders(product, weights[seed])["pair"][0],
                runs=records,
            )
    return misses


def study(rich=False):
    def read(run):
        with (DATA / f"cpu-plan-trials-{run}.jsonl").open(encoding="utf-8") as file:
            return prepare(map(json.loads, file), rich)

    data = read(1)
    out = cross_fit(data)
    beta = fit(data)
    repeat = read(2)
    if data.keys() != repeat.keys() or any(
        data[s].row[k] != repeat[s].row[k]
        for s in data
        for k in ("case", "selected", "candidates")
    ):
        raise ValueError("changed products or enumeration")
    frozen = dict.fromkeys(data, beta)
    return dict(
        products=len(data),
        groups=len({p.group for p in data.values()}),
        weights=beta,
        recurring_native_misses=recurring(data, repeat, out),
        grouped=replay(data, out),
        grouped_split=replay(data, out, 3),
        repeat_grouped=replay(repeat, out),
        repeat=replay(repeat, frozen),
        repeat_split=replay(repeat, frozen, 3),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rich", action="store_true", help="include five extra structural features"
    )
    print(json.dumps(study(parser.parse_args().rich), indent=2))
