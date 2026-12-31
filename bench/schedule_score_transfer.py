"""Cross-target control only. Apply #438 card costs to forced CPU pass sequences.

python -m bench.schedule_score_transfer phase-predictions.json
The restricted pool deliberately excludes strips, parts and other CPU traversals.
"""

import argparse
import json
from pathlib import Path

from bench.schedule_prediction import report
from bench.schedule_score import DATA


def restrict(row, plans):
    if (
        row["parent"] != "cpu"
        or row["wrong_results"] != {}
        or row.get("enumeration_complete", True) is not True
        or "no_reference" in row
        or not plans
    ):
        raise ValueError("expected validated CPU products and predictions")
    candidates = []
    for c in row["candidates"]:
        plan, way = c["name"].rsplit(" / ", 1)
        if way != "passes":
            continue
        matches = [
            p
            for p in plans
            if p["name"] == plan
            and all(
                c[k] == p[k] for k in ("parts", "passes", "launches", "moved_bytes")
            )
        ]
        if len(matches) != 1:
            raise ValueError("ambiguous or missing plan signature")
        candidates.append(dict(c, predicted_s=matches[0]["predicted_s"]))
    if not candidates or len(candidates) != len(plans):
        raise ValueError("incomplete pass-only pool")
    names = [c["name"] for c in candidates]
    return dict(
        case=dict(row["case"], pool="passes only"),
        parent="cpu",
        level="plan",
        candidates=candidates,
        enumeration_complete=True,
        selected=names[0],
        decision="formula",
        skip_reason="first pass sequence",
        wrong_results={},
        trial_ms={},
        evaluation_ms={n: row["evaluation_ms"][n] for n in names},
    )


def replay(predictions, label, run):
    with (DATA / f"cpu-{label}-{run}.jsonl").open(encoding="utf-8") as file:
        data = list(map(json.loads, file))
    if {r["case"]["seed"] for r in data} != set(predictions):
        raise ValueError("mismatched seed sets")
    rows = [restrict(r, predictions[r["case"]["seed"]]) for r in data]
    suite = dict(cases=[r["case"] for r in rows], handwritten=[])
    result = report(suite, rows)
    return dict(
        file=label,
        run=run,
        abstentions=result["abstentions"],
        switches=sum(
            c["predicted"] is not None and c["predicted"] != c["default"]
            for c in result["cases"]
        ),
        all=result["all"],
        split=result["split"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    with args.predictions.open(encoding="utf-8") as file:
        predictions = json.load(file)
    for label in ("named", "four"):
        for run in (1, 2):
            print(
                json.dumps(
                    replay({int(k): v for k, v in predictions.items()}, label, run)
                )
            )
