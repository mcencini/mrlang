"""Audit predicted seconds on complete #436 development decisions offline.

python -m bench.schedule_prediction manifest.json < development.jsonl

Default means the recorded named choice. Controls and handwritten references
are outside this ranking. The shortlist oracle measures pruning alone. When
there are at least five rounds, the split comparison uses three rounds for
selection and all remaining rounds for every method's evaluation.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from bench.schedule_evaluation import report as validate
from bench.schedule_search import native_candidates


def ranking(row):
    """Require a score for every eligible name. Ties keep enumeration order."""
    eligible = native_candidates(
        row["candidates"], score=lambda c: c.get("predicted_s")
    )
    missing = [c["name"] for c in eligible if c.get("predicted_s") is None]
    if missing:
        return dict(unknown=missing, predicted=None, shortlist=None)
    names = [c["name"] for c in eligible]
    default = row["selected"]
    return dict(
        unknown=[],
        predicted=names[0],
        shortlist=[default, *(k for k in names if k != default)][:3],
    )


def losses(row, rank, split=False):
    """Compute medians from raw samples, ignoring any stored derived fields."""
    start = 3 if split else 0
    samples = row["evaluation_ms"]
    times = {n: statistics.median(v[start:]) for n, v in samples.items()}
    best = min(times.values())
    result = dict(
        rounds=len(next(iter(samples.values()))) - start,
        best=[n for n, t in times.items() if t == best],
        best_ms=best,
        default_loss=times[row["selected"]] / best - 1,
    )
    keep = rank["shortlist"]
    if keep is None:
        return result
    retained = min(times[k] for k in keep)
    result.update(
        predicted_loss=times[rank["predicted"]] / best - 1,
        pruning_loss=retained / best - 1,
    )
    if split:
        trials = {k: statistics.median(samples[k][:start]) for k in keep}
        winner = min(trials, key=trials.get)
        result.update(
            trial_ms=trials,
            trial_pick=winner,
            trial_loss=times[winner] / best - 1,
            selection_loss=times[winner] / retained - 1,
        )
    return result


def summarize(cases, split=False):
    """Keep the original denominator and suppress tails on incomplete methods."""
    field = "split" if split else "all"
    methods = ["default_loss", "predicted_loss", "pruning_loss"]
    if split:
        methods.extend(["trial_loss", "selection_loss"])
    output = {}
    for method in methods:
        values = sorted(c[field][method] for c in cases if method in c.get(field, {}))
        complete = len(values) == len(cases)
        output[method] = dict(
            evaluated=len(values),
            within_5pct=sum(v <= 0.05 + 1e-14 for v in values),
            mean_loss=statistics.mean(values) if complete else None,
            p95_loss=values[math.ceil(0.95 * len(values)) - 1] if complete else None,
            max_loss=values[-1] if complete else None,
        )
    return output


def report(manifest, rows, *, diagnostic=False):
    rows = list(rows)
    checked = validate(manifest, rows)
    if not diagnostic and checked["expected"] != checked["complete"]:
        raise ValueError(
            "need a complete manifest, numerical checks and all forced times"
        )
    cases = []
    for row, check in zip(rows, checked["cases"], strict=True):
        if diagnostic and check["problems"]:
            cases.append(dict(case=row["case"], problems=check["problems"]))
            continue
        if (
            row.get("enumeration_complete") is not True
            or row["decision"] not in ("only", "formula")
            or row["trial_ms"]
            or ("reference" in row and row["reference"].get("image_ok") is not True)
        ):
            raise ValueError("need a complete independent enumeration and default")
        rank = ranking(row)
        case = dict(
            case=row["case"], default=row["selected"], **rank, all=losses(row, rank)
        )
        if case["all"]["rounds"] >= 5:
            case["split"] = losses(row, rank, split=True)
        cases.append(case)
    for missing in checked["missing_cases"]:
        cases.append(dict(case=missing, problems=["missing case"]))
    return dict(
        expected=checked["expected"],
        complete=checked["complete"],
        abstentions=sum(bool(c.get("unknown")) for c in cases),
        all=summarize(cases),
        split=summarize(cases, split=True),
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="list incomplete cases without ranking them or dropping them from totals",
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    print(
        json.dumps(
            report(manifest, map(json.loads, sys.stdin), diagnostic=args.diagnostic),
            allow_nan=False,
            indent=2,
        )
    )
