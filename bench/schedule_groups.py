"""Audit development-only groups tables, retaining each pair of turns.

python -m bench.schedule_groups groups-192.jsonl groups-256.jsonl
The recorded references do not contain image errors or forced-plan IDs.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from bench.schedule_experiment import _mad
from bench.schedule_regret import _median
from bench.schedule_resources import integer


def _samples(times, turns):
    center = _median(times)
    if len(times) != turns:
        raise ValueError("unmatched turns")
    return center


def _row(row, turns):
    hand, passes = row["hand_ms"], row["passes_ms"]
    peaks = row["mib"]
    if not isinstance(peaks, list) or len(peaks) != 2:
        raise ValueError("expected two peaks")
    if (passes is None) != (peaks[1] is None):
        raise ValueError("inconsistent missing route")
    for value in peaks[:1] if passes is None else peaks:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid peak")
    result = dict(
        case=row["case"],
        way=row["way"],
        hand_ms=_samples(hand, turns),
        hand_mib=peaks[0],
        passes_mib=peaks[1],
    )
    if passes is None:
        return dict(result, status="missing")
    result["passes_ms"] = _samples(passes, turns)
    ratios = [p / h for h, p in zip(hand, passes, strict=True)]
    if not all(math.isfinite(x) for x in ratios):
        raise ValueError("invalid ratio")
    # Require separated ranges for a direction stable even under re-pairing.
    status = "overlap"
    if min(passes) > max(hand):
        status = "slower"
    elif max(passes) < min(hand):
        status = "faster"
    return dict(
        result,
        status=status,
        ratios=ratios,
        median_ratio=median(ratios),
        scatter_mad=_mad(ratios),
        extra_mib=peaks[1] - peaks[0],
    )


def report(records):
    rows = iter(records)
    meta = next(rows, None)
    if not isinstance(meta, dict) or meta.get("tool") != "bench/groups.py":
        raise ValueError("expected groups metadata")
    if meta.get("units") != "ms, MiB" or meta.get("mib") != ["hand", "passes"]:
        raise ValueError("wrong units or peak order")
    for name in ("script", "libraries", "card", "driver"):
        if not isinstance(meta.get(name), str) or not meta[name].strip():
            raise ValueError(f"missing {name}")
    for name in ("size", "coils", "turns"):
        if not integer(meta.get(name)) or meta[name] < (3 if name == "turns" else 1):
            raise ValueError(f"invalid {name}")
    seen, results = set(), []
    for row in rows:
        if (
            not isinstance(row, dict)
            or not {"case", "way", "size", "hand_ms", "passes_ms", "mib"} <= row.keys()
        ):
            raise ValueError("incomplete groups row")
        key = row["case"], row["way"]
        if (
            not isinstance(key[0], str)
            or not key[0].strip()
            or key[1] not in ("A", "AH", "N")
        ):
            raise ValueError("invalid case or direction")
        if not integer(row["size"]) or row["size"] != meta["size"] or key in seen:
            raise ValueError("wrong size or duplicate row")
        seen.add(key)
        results.append(_row(row, meta["turns"]))
    if not results:
        raise ValueError("no measurements")
    peaks = [row["extra_mib"] for row in results if "extra_mib" in row]
    return dict(
        metadata=meta,
        counts=dict(Counter(r["status"] for r in results)),
        lower_peak=sum(p < 0 for p in peaks),
        higher_peak=sum(p > 0 for p in peaks),
        rows=results,
    )


def compare(tables):
    by_size, common, cases = {}, None, None
    for records in tables:
        table = report(records)
        meta = table["metadata"]
        size = meta["size"]
        provenance = {k: v for k, v in meta.items() if k != "size"}
        rows = {(r["case"], r["way"]) for r in table["rows"]}
        if common is not None and (common != provenance or cases != rows):
            raise ValueError("mixed provenance or unmatched cases")
        if size in by_size:
            raise ValueError("duplicate size")
        by_size[size] = table
        common, cases = provenance, rows
    if not by_size:
        raise ValueError("no tables")
    directions = {}
    for table in by_size.values():
        for r in table["rows"]:
            directions.setdefault((r["case"], r["way"]), set()).add(r["status"])
    flips = [
        dict(case=k[0], way=k[1])
        for k, v in directions.items()
        if {"slower", "faster"} <= v
    ]
    return dict(development_only=True, tables=by_size, reversals=flips)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", nargs="+", type=Path)
    args = parser.parse_args()
    tables = (map(json.loads, path.read_text().splitlines()) for path in args.tables)
    print(json.dumps(compare(tables), allow_nan=False))


if __name__ == "__main__":
    main()
