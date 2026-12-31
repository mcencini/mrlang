"""Preflight the raw schedule archives against an independently frozen manifest.

This checks identities, coverage, cold/warm evidence and round integrity before
scoring. Never imports the producer, constructs a case or reports a speed pass.
See docs/design/schedule-validation-v2.md for input and unresolved records.
"""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median

from bench.schedule_resources import integer


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def _identity(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False)


def _distance(value):
    return type(value) in (float, int) and 0 <= value < 2e-6


def _check_times(row):
    every = row["every_way"]
    samples = dict(row["rounds_ms"])
    if not {"plain call", "by hand"} <= samples.keys():
        raise ValueError("missing primary route")
    if samples.keys() & every["evaluation_ms"].keys():
        raise ValueError("name collision between controls and generated plans")
    samples.update(every["evaluation_ms"])
    names = [c["name"] for c in every["candidates"]]
    if len(set(names)) != len(names):
        raise ValueError("duplicate candidate")
    eligible = {c["name"] for c in every["candidates"] if c["state"] == "eligible"}
    if eligible != every["evaluation_ms"].keys() | every["wrong_results"].keys():
        raise ValueError("unaccounted candidate")
    if every["wrong_results"].keys() & samples.keys():
        raise ValueError("failed candidate included in timings")
    if ("kernels" in row) != ("kernels" in samples):
        raise ValueError("inconsistent separate kernel timings")
    if set(samples) != set(row["ms"]):
        raise ValueError("inconsistent timed routes")
    if row["rules_way"] is not None:
        control = every["controls"]["unforced"]
        if "unforced" in samples:
            raise ValueError("reserved control name")
        samples["unforced"] = control["ms"]
    for name, times in samples.items():
        if len(times) != 9 or not all(
            type(x) in (float, int) and math.isfinite(x) and x > 0 for x in times
        ):
            raise ValueError(f"invalid rounds for {name}")
        if name != "unforced" and row["ms"][name] != median(times):
            raise ValueError(f"wrong median for {name}")
    order = row["timing_order"]
    if sorted(order["names"]) != sorted(samples) or len(order["rounds"]) != 9:
        raise ValueError("incomplete timing order")
    indices_expected = list(range(len(samples)))
    for indices in order["rounds"]:
        if not all(map(integer, indices)) or sorted(indices) != indices_expected:
            raise ValueError("round is not a permutation")


def _problems(row):
    if row.get("stopped") or row.get("time_limit"):
        return ["stopped"]
    problems = []
    elapsed = row["elapsed_s"]
    if type(elapsed) not in (int, float) or not 0 <= elapsed <= 180:
        problems.append("elapsed")
    if row["unresolved"] or row.get("over_limit"):
        problems.append("producer flag")
    if row["wisdom_before"] != {"file": False, "winners": 0} or row["used_wisdom"]:
        problems.append("wisdom")
    for phase, data in (("first", row["first"]), ("warm", row)):
        if not _distance(data.get("off")) and not _distance(
            data.get("off_same_encoding")
        ):
            problems.append(f"{phase} distance unresolved or incorrect")
    every = row["every_way"]
    if (
        not every["enumeration_complete"]
        or every["wrong_results"]
        or every.get("missing")
    ):
        problems.append("incomplete or incorrect alternatives")
    peaks = [row["peak_bytes"], row["by_hand_peak_bytes"]]
    if row["rules_way"] != every["selected"]:
        raise ValueError("inconsistent rules identity")
    if row["rules_way"] is not None:
        if row["rules_way"] not in every["evaluation_ms"]:
            problems.append("rules route unavailable")
        peaks.append(row["rules_peak_bytes"])
        control = every["controls"]["unforced"]
        if control.get("peak_bytes") != row["rules_peak_bytes"]:
            problems.append("rules peak mismatch")
    if "kernels" in row:
        peaks.append(row["kernels"]["peak_bytes"])
        if not _distance(row["kernels"]["off"]):
            problems.append("kernel distance")
    for c in every["candidates"]:
        if c["name"] in every["evaluation_ms"]:
            peaks.append(c.get("peak_bytes"))
            if not _distance(every["off"].get(c["name"])):
                problems.append("generated distance")
    if not all(integer(x) and x >= 0 for x in peaks):
        problems.append("missing or invalid peak")
    _check_times(row)
    return problems


def audit(manifest, files):
    """Check each draw in order. Never collapse duplicate IDs into one vote."""
    cases = manifest["cases"]
    draws = manifest["draws"]
    ids = set()
    for case in cases:
        if set(case) != {"group", "ordinal", "way", "subset"}:
            raise ValueError("invalid case fields")
        if not integer(case["ordinal"]) or not isinstance(case["subset"], bool):
            raise ValueError("invalid case metadata")
        ids.add((case["group"], case["ordinal"], case["way"]))
    if not cases or len(ids) != len(cases):
        raise ValueError("empty or duplicate case list")
    for draw in draws:
        if set(draw) != {"size", "coils", "seed"} or not all(
            integer(i) and i > 0 for i in draw.values()
        ):
            raise ValueError("invalid draw")
    if not draws or len({(d["size"], d["coils"]) for d in draws}) != len(draws):
        raise ValueError("empty or duplicate size/coil pairs")
    frozen = manifest["frozen"]
    if frozen.keys() & {"cases", "size", "coils", "seed", "frozen", "about"}:
        raise ValueError("reserved header fields in frozen configuration")
    for key in ("commit", "card", "groups_sha256", "script_sha256", "libraries_sha256"):
        if not frozen.get(key):
            raise ValueError(f"missing frozen {key}")
    flagged = []
    for draw, records in zip(draws, files, strict=True):
        header, *rows, end = records
        expected = frozen | draw | {"cases": cases, "frozen": True, "about": "run"}
        if _identity({k: header[k] for k in expected}) != _identity(expected):
            raise ValueError("file header differs from manifest")
        if end["about"] != "end" or end["rows"] != len(cases) or end["missing"]:
            raise ValueError("incomplete end record")
        for i, (case, row) in enumerate(zip(cases, rows, strict=True), 1):
            identity = draw | case
            if _identity({k: row[k] for k in identity}) != _identity(identity):
                raise ValueError(f"unexpected identity at row {i}")
            if row["run"]["commit"] != frozen["commit"]:
                raise ValueError("mixed row commits")
            if problems := _problems(row):
                flagged.append(dict(draw=draw, row=i, problems=problems))
    return dict(expected=len(cases) * len(draws), flagged=flagged)


def _records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for line in source:
            yield json.loads(line, object_pairs_hook=_unique)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    frozen = json.loads(
        args.manifest.read_text(encoding="utf-8"), object_pairs_hook=_unique
    )
    result = audit(frozen, map(_records, args.archives))
    print(json.dumps(result, allow_nan=False))
    raise SystemExit(int(bool(result["flagged"])))
