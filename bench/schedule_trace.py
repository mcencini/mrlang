"""Read _choices.pick decisions without changing the planner or user cache.

python -m bench.schedule_trace FILE KEY [--evaluation INDEPENDENT.json]
The optional file contains {"key": "...", "machine": "...", "when": ...,
"evaluation_ms": {"candidate": [1.2, 1.3]}} for the exact saved decision.
"""

import argparse
import json
from pathlib import Path

from bench.schedule_regret import audit


def trace(wisdom, key, evaluation=None):
    """Report only the shipped candidates visible in one pick call."""
    if wisdom.get("format") != 1:
        raise ValueError("unsupported wisdom format")
    entry = wisdom["winners"][key]
    if "predicted_ms" not in entry or "blocks" in entry:
        raise ValueError("no complete pick cost table for this decision")
    identity = {"key": key, "machine": entry["machine"], "when": entry["when"]}
    candidates = sorted(entry["predicted_ms"])
    record = {
        "case": identity,
        "generated": candidates,
        "shipped": candidates,
        "shortlist": sorted(entry["ms"]),
        "selected": entry["pick"],
        "evaluation_ms": {},
    }
    if evaluation is not None:
        if any(evaluation[k] != v for k, v in identity.items()):
            raise ValueError("evaluation belongs to a different decision")
        record["evaluation_ms"] = evaluation["evaluation_ms"]
    result = audit(record)
    # Wisdom contains no observations before the deployed choice set.
    for field in ("best_generated_ms", "portfolio_loss", "generation_vs_reference"):
        del result[field]
    del result["selected_vs_reference"]
    return {
        **result,
        "what": entry["what"],
        "predicted_ms": entry["predicted_ms"],
        "trial_ms": entry["ms"],
        "selected": entry["pick"],
        "scope": "pick",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("key")
    parser.add_argument("--evaluation", type=Path)
    args = parser.parse_args()
    saved = json.loads(args.file.read_text(encoding="utf-8"))
    data = None
    if args.evaluation:
        data = json.loads(args.evaluation.read_text(encoding="utf-8"))
    print(json.dumps(trace(saved, args.key, data), allow_nan=False))
