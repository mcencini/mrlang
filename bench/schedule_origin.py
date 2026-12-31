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


def replay_finalists(row, policy):
    """Replay the native screen and memory choice with unrounded measurements."""
    decision(row)
    screen, final = row.get("preliminary_ms"), row.get("finalists")
    if final is None:
        raise ValueError("no recorded finalists")
    order = row["shortlist"]
    if bool(screen) != (len(order) > policy.MANY):
        raise ValueError("unexpected screening stage")
    if screen:
        if len(screen) < 2:
            raise ValueError("screen stopped before two measurements")
        # A tie in the first look preserves the original shortlist order.
        first = sorted(order[: len(screen)], key=screen.get)[: policy.MANY]
        order = policy.near({n: 1e-3 * screen[n] for n in first})
    if final != order[: len(final)] or len(final) < min(2, len(order)):
        raise ValueError("different final trial order")
    held = {
        c["name"]: c.get("work_bytes")
        for c in row["candidates"]
        if c["name"] in final and c["state"] == "eligible"
    }
    if any(held.get(n) is None for n in final):
        raise ValueError("missing finalist workspace")
    times = tuple(row["trial_ms"][n] for n in final)
    index = policy.extension().taken(times, tuple(held[n] for n in final))
    if final[index] != row["selected"]:
        raise ValueError("different finalist winner")
    if (index != times.index(min(times))) != (row["decision"] == "memory"):
        raise ValueError("different memory decision")
    return final[index]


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
    tables = {"ms": times, "predicted_ms": costs}
    if measured.get("finalists") is not None or any(
        k in entry for k in ("shortlist", "preliminary_ms", "finalists")
    ):
        for field in ("shortlist", "finalists"):
            if not measured.get(field) or measured[field] != entry.get(field):
                raise ValueError(f"saved {field} differs from measurement")
        tables["preliminary_ms"] = {
            n: round(t, 4) for n, t in measured["preliminary_ms"].items()
        }
    for field, expected in tables.items():
        saved = entry.get(field)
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
        "preliminary_ms": measured.get("preliminary_ms"),
        "finalists": measured.get("finalists"),
        "untimed": [n for n in measured["shortlist"] if n not in times],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("hit", type=Path)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="check the finalist order and winner with the matching CPU extension",
    )
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    measured = read(args.measurement)
    report = reconcile(measured, read(args.hit), map(read, args.archives))
    if args.replay:
        from mrlang import _choices

        report["replayed_winner"] = replay_finalists(measured, _choices)
    print(json.dumps(report, allow_nan=False, indent=2))
