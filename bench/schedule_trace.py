"""Read native decisions or _choices.pick wisdom without touching the planner.

python -m bench.schedule_trace FILE [KEY] [--evaluation INDEPENDENT.json]
For a native decision omit KEY and match case, level and parent in evaluation.
For saved wisdom supply KEY.
The optional file contains {"key": "...", "machine": "...", "when": ...,
"evaluation_ms": {"candidate": [1.2, 1.3]}} for the exact saved decision.
"""

import argparse
import json
import math
from pathlib import Path

from bench.schedule_regret import _median, audit
from bench.schedule_resources import integer
from bench.schedule_search import native_candidates


def _finalists(row, shortlist, trials):
    """Distinguish a legacy table from a recorded screen (possibly empty)."""
    screen, final = row.get("preliminary_ms"), row.get("finalists")
    if screen is None and final is None:
        return None
    if (
        row["decision"] not in ("trial", "memory")
        or not isinstance(screen, dict)
        or not isinstance(final, list)
        or not all(isinstance(n, str) for n in final)
        or len(set(final)) != len(final)
        or row["selected"] not in final
        or not set(final) <= trials.keys()
        or not shortlist
    ):
        raise ValueError("invalid trial finalists")
    # JSON key ordering can change on save. The explicit shortlist and
    # finalist arrays carry the two orders even in a sorted archive.
    if screen:
        if (
            screen.keys() != trials.keys()
            or set(shortlist[: len(screen)]) != screen.keys()
        ):
            raise ValueError("invalid preliminary timing coverage")
        for n, t in screen.items():
            _median([t])
            if n not in final and trials[n] != t:
                raise ValueError("changed preliminary-only time")
    elif set(final) != trials.keys() or final != shortlist[: len(final)]:
        raise ValueError("invalid unscreened order")
    return final


def decision(row, evaluation_ms=None):
    """Audit one native decision. Never combine operator, plan and block choices."""
    if not row.get("case") or "parent" not in row:
        raise ValueError("missing decision identity")
    level = row["level"]
    if level not in ("operator", "plan", "blocks"):
        raise ValueError("unrecognized decision level")
    why = row["decision"]
    if why not in ("only", "formula", "memory", "trial", "wisdom", "forced", "none"):
        raise ValueError("unknown decision policy")
    candidates = row["candidates"]
    eligible = {c["name"]: c for c in native_candidates(candidates)}
    for candidate in candidates:
        if candidate["state"] != "eligible" and not candidate.get("reason"):
            raise ValueError("a refusal needs its cause")
        for field in ("moved_bytes", "work_bytes", "peak_bytes", "launches"):
            value = candidate.get(field)
            if value is not None and (not integer(value) or value < 0):
                raise ValueError(f"invalid {field}")
        value = candidate.get("predicted_s")
        if value is not None and (
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
        ):
            raise ValueError("invalid prediction")
    selected = row["selected"]
    if why == "none":
        if selected is not None:
            raise ValueError("unexpected winner")
    elif selected not in eligible or (why == "only" and len(eligible) != 1):
        raise ValueError("inconsistent winner")
    trials = row["trial_ms"]
    if not trials.keys() <= eligible.keys():
        raise ValueError("trial of a refused or absent candidate")
    for value in trials.values():
        _median([value])
    if why in ("trial", "memory") and trials and selected not in trials:
        raise ValueError("winner absent from trials")
    if why == "trial" and not trials:
        raise ValueError("trial decision without measurements")
    if why == "forced" and trials:
        raise ValueError("forcing must bypass trials")
    if not trials and not row.get("skip_reason"):
        raise ValueError("explain why trials were skipped")
    shortlist = row.get("shortlist")
    if shortlist is not None and (
        not isinstance(shortlist, list)
        or len(set(shortlist)) != len(shortlist)
        or not trials.keys() <= set(shortlist) <= eligible.keys()
    ):
        raise ValueError("inconsistent shortlist")
    final = _finalists(row, shortlist, trials)
    times = {} if evaluation_ms is None else evaluation_ms
    if not times.keys() <= eligible.keys():
        raise ValueError("evaluation outside eligible set")
    # Legality at planning time and correctness at execution are distinct.
    # Preserve the original decision and trials, even for a wrong winner.
    wrong = row.get("wrong_results", {})
    if (
        not isinstance(wrong, dict)
        or not wrong.keys() <= eligible.keys()
        or any(
            not isinstance(reason, str) or not reason.strip()
            for reason in wrong.values()
        )
    ):
        raise ValueError("expected failure reasons for eligible plans")
    valid = eligible.keys() - wrong.keys()
    times = {name: samples for name, samples in times.items() if name in valid}
    medians = {name: _median(samples) for name, samples in times.items()}

    def gap(subset, baseline):
        subset = valid.intersection(subset or ())
        baseline = valid.intersection(baseline or ())
        if not subset or not baseline or not (subset | baseline) <= medians.keys():
            return None
        return min(medians[n] for n in subset) / min(medians[n] for n in baseline) - 1

    picked = [selected] if selected in medians else []
    return {
        **row,
        "selected_wrong": selected in wrong,
        "missing": sorted(valid - medians.keys()),
        "evaluation_ms": times,
        "median_ms": medians,
        "time_gap": gap(picked, eligible),
        "ranking_loss": gap(shortlist, eligible),
        "trial_coverage_loss": gap(trials, shortlist),
        "screening_loss": gap(final, trials),
        "selection_loss": (
            gap(picked, final if final is not None else trials)
            if why == "trial" and not row.get("retained")
            else None
        ),
    }


def trace(wisdom, key, evaluation=None):
    """Report only the shipped candidates visible in one pick call."""
    if wisdom.get("format") != 1:
        raise ValueError("unsupported wisdom format")
    entry = wisdom["winners"][key]
    if "predicted_ms" not in entry or "blocks" in entry:
        raise ValueError("no complete pick cost table for this decision")
    identity = {"key": key, "machine": entry["machine"], "when": entry["when"]}
    if "trial_id" in entry:
        identity["trial_id"] = entry["trial_id"]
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
        if any(evaluation.get(k) != v for k, v in identity.items()):
            raise ValueError("evaluation belongs to a different decision")
        record["evaluation_ms"] = evaluation["evaluation_ms"]
    result = audit(record)
    # Wisdom contains no observations before the deployed choice set.
    for field in ("best_generated_ms", "portfolio_loss", "generation_vs_reference"):
        del result[field]
    del result["selected_vs_reference"]
    loss = result.pop("selection_loss")
    return {
        **result,
        "winner_vs_timed": loss,
        "what": entry["what"],
        "predicted_ms": entry["predicted_ms"],
        "trial_ms": entry["ms"],
        "selected": entry["pick"],
        "scope": "pick",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("key", nargs="?", help="omit for a native decision")
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument(
        "--jsonl",
        action="store_true",
        help="native rows with independent evaluation_ms",
    )
    args = parser.parse_args()
    if args.jsonl:
        if args.key is not None or args.evaluation is not None:
            parser.error("--jsonl expects self-contained native rows")
        with args.file.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                print(json.dumps(decision(row, row["evaluation_ms"]), allow_nan=False))
        raise SystemExit(0)
    saved = json.loads(args.file.read_text(encoding="utf-8"))
    data = None
    if args.evaluation:
        data = json.loads(args.evaluation.read_text(encoding="utf-8"))
    if args.key is not None:
        result = trace(saved, args.key, data)
    else:
        if data is not None:
            for field in ("case", "level", "parent"):
                if saved[field] != data[field]:
                    parser.error(f"mismatched {field}")
        result = decision(saved, None if data is None else data["evaluation_ms"])
    print(json.dumps(result, allow_nan=False))
