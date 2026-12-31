"""Join a measured pass decision to its archived winner and later cache hit."""

import argparse
import json
import re
from pathlib import Path

from bench.schedule_trace import decision


def _identity(row):
    origin = row.get("origin")
    if not isinstance(origin, dict):
        raise ValueError("missing trial origin")
    for field, size in (("wisdom_key", 24), ("trial_id", 32), ("libraries", 16)):
        value = origin.get(field)
        if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{size}}}", value):
            raise ValueError(f"missing or invalid {field}")
    return origin


def _winner(archives, origin):
    found = None
    for archive in archives:
        if archive.get("format") != 1:
            raise ValueError("unsupported wisdom format")
        entry = archive["winners"].get(origin["wisdom_key"])
        if entry is None or entry.get("trial_id") != origin["trial_id"]:
            continue  # Another measurement may have replaced this slot.
        if found is not None and found != entry:
            raise ValueError("conflicting saved copies of one trial")
        found = entry
    if found is None:
        raise ValueError("measurement missing from archived wisdom")
    if found.get("libraries") != origin["libraries"] or found.get("what") != "passes":
        raise ValueError("wrong library build or decision kind")
    return found


def reconcile(measured, hit, archives):
    """Check all three views. The hit need not enumerate the old shortlist."""
    for row in (measured, hit):
        if row.get("level") != "plan" or row.get("parent") != "passes":
            raise ValueError("expected a pass plan")
        decision(row)
    if measured["decision"] not in ("trial", "memory") or not measured["trial_ms"]:
        raise ValueError("expected a measured choice")
    if not measured.get("shortlist") or measured.get("skip_reason"):
        raise ValueError("missing or skipped original shortlist")
    if (
        hit["decision"] != "wisdom"
        or hit["trial_ms"]
        or hit.get("shortlist") is not None
    ):
        raise ValueError("expected a cache hit without new trials")
    origin = _identity(measured)
    if _identity(hit) != origin or measured["case"] != hit["case"]:
        raise ValueError("different case or trial origin")
    entry = _winner(archives, origin)
    if hit["selected"] != measured["selected"] or entry["pick"] != hit["selected"]:
        raise ValueError("different selected plan")
    # Compare in the serializer's units and precision. An untimed eligible
    # candidate still contributes a prediction, never an invented duration.
    times = {n: round(t, 4) for n, t in measured["trial_ms"].items()}
    costs = {}
    for c in measured["candidates"]:
        if c["state"] == "eligible":
            if c.get("predicted_s") is None:
                raise ValueError("missing prediction at measurement")
            costs[c["name"]] = round(c["predicted_s"] * 1000, 4)
    for field, expected in (("ms", times), ("predicted_ms", costs)):
        saved = entry[field]
        if saved != expected or any(
            type(t) not in (int, float) for t in saved.values()
        ):
            raise ValueError(f"saved {field} differs from measurement")
    return {
        "origin": origin,
        "machine": entry["machine"],
        "when": entry["when"],
        "selected": entry["pick"],
        "policy": measured["decision"],
        "shortlist": measured["shortlist"],
        "timed_ms": measured["trial_ms"],
        "untimed": [n for n in measured["shortlist"] if n not in times],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("hit", type=Path)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    report = reconcile(read(args.measurement), read(args.hit), map(read, args.archives))
    print(json.dumps(report, allow_nan=False, indent=2))
