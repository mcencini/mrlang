"""Reconcile the archived A40 development traces with public launches (#412 S1)."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from bench.schedule_contention import RAW
from bench.schedule_resources import integer


def _launch(record):
    name = record["kernel"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("missing kernel symbol")
    for field in ("threads", "blocks", "registers", "shared_bytes"):
        value = record[field]
        if value is not None and (
            not integer(value) or value < int(field in ("threads", "blocks"))
        ):
            raise ValueError(f"invalid {field}")
    return dict(
        kernel=name,
        blocks=record["blocks"],
        threads=record["threads"],
        registers_per_thread=record["registers"],
        shared_bytes=record["shared_bytes"],
        stack_bytes=None,
    )


def _signature(launches):
    return [[v["kernel"], v["blocks"], v["threads"]] for v in launches]


def _check_route(row, name, plan, launches):
    public = row["public"]
    if not launches or not plan:
        raise ValueError("missing plan or profile")
    for phase, n in (("peak", 3), ("warm", 2), ("rounds", 9)):
        if public["plans"][name][phase] != [plan] * n:
            raise ValueError(f"different plan during {phase}")
    if "launches_of_shots" in row:
        # The archive has counts per shot, not a second full profile.
        shots = row["launches_of_shots"][name]
        if sum(shots.values()) + row["launches_between_shots"][name] != len(launches):
            raise ValueError("shot total disagrees")
    else:
        copy = public["second_copies"][name]
        if copy["plan"] != plan or copy["signature"] != _signature(launches):
            raise ValueError("second copy disagrees")
    # Same scope as the public runner's pass counter. Retain all launches
    # (including copies and GEMMs) for the actual resource observations.
    allowed = public["launches_said"][name]
    counted = sum(
        "at::native" not in v["kernel"] and "gemm" not in v["kernel"] for v in launches
    )
    if allowed is not None and counted not in allowed:
        raise ValueError("count outside the runner's pass alternatives")
    return allowed


def reconcile(row):
    public = row["public"]
    if public["routes"].keys() != public["ran"].keys():
        raise ValueError("incomplete public profiles")
    if row["selected"] != row["told"].get("selected"):
        raise ValueError("selected name differs from trace")
    if row["first"]["plan"] != row["expected_plans"]["C"]:
        raise ValueError("first plan differs from public plan")
    choices = {c["name"]: c for c in row["told"]["candidates"]}
    ways = {c["name"]: c for c in row["ways"]}
    actual = []
    for name, records in public["ran"].items():
        plan = row["expected_plans"][name]
        launches = [_launch(r) for r in records]
        allowed = _check_route(row, name, plan, launches)
        # K can plan slabs on the public path. Do not copy the resource
        # profile of a named route onto a different public execution.
        named = [_launch(r) for r in row["ran"][name]]
        if _signature(launches) != _signature(named):
            actual.append(name)
        candidate = choices.get(row["selected"]) if name == "C" else ways.get(name)
        if candidate is None and (
            name not in ("C", "K", "H") or (name == "C" and row["selected"] is not None)
        ):
            raise ValueError("missing plan in enumeration")
        yield dict(
            id=row["id"],
            block=row["block"],
            route=name,
            plan=plan,
            selected=row["selected"] if name == "C" else None,
            decision=row["decision"] if name == "C" else None,
            work_bytes=candidate.get("work_bytes") if candidate else None,
            predicted_s=candidate.get("predicted_s") if candidate else None,
            nominal_launches=candidate.get("launches") if candidate else None,
            allowed_pass_counts=allowed,
            same_named_profile=launches == named,
            kernels=launches,
        )
    if sorted(actual) != sorted(public["other_launches_than_named"]):
        raise ValueError("unreported named/public difference")


def rows(folder):
    paths = [folder / f"r{i}.jsonl" for i in range(1, 4)]
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    if digest.hexdigest() != RAW:
        raise ValueError("expected e74adb02 development starts 1-3 in order")
    for block, path in enumerate(paths, 1):
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                if row["block"] != block or row["device"] != "A40":
                    raise ValueError("unexpected archive boundary or device")
                yield row


def audit(records, output=None):
    counts = Counter()
    changed = Counter()
    gaps = Counter()
    maxima = Counter()
    first = {}
    differences = []
    symbols = {}
    for row in records:
        counts["cases"] += 1
        for trace in reconcile(row):
            if output is not None:
                print(json.dumps(trace, allow_nan=False), file=output)
            launches = trace["kernels"]
            name = trace["route"]
            role = name if name in ("C", "H", "K") else "generated"
            # Compare like plans within the same case and role. Intern the
            # long kernel symbols, keeping the launch order and duplicates.
            key = (row["id"], name, tuple(trace["plan"]))
            profile = tuple(
                (
                    symbols.setdefault(k["kernel"], len(symbols)),
                    k["blocks"],
                    k["threads"],
                    k["registers_per_thread"],
                    k["shared_bytes"],
                )
                for k in launches
            )
            previous, baseline = first.setdefault(key, (trace["block"], profile))
            if profile != baseline:
                fields = (
                    "kernel",
                    "blocks",
                    "threads",
                    "registers_per_thread",
                    "shared_bytes",
                )
                edits = Counter(
                    fields[i]
                    for a, b in zip(baseline, profile, strict=False)
                    for i in range(len(fields))
                    if a[i] != b[i]
                )
                differences.append(
                    dict(
                        id=row["id"],
                        route=name,
                        starts=[previous, trace["block"]],
                        lengths=[len(baseline), len(profile)],
                        changes=edits,
                    )
                )
            counts["profiles"] += 1
            counts["launches"] += len(launches)
            if trace["allowed_pass_counts"] is not None:
                counts["counted profiles"] += 1
            if role == "generated" and trace["plan"] == row["expected_plans"]["C"]:
                ordinary = [_launch(k) for k in row["public"]["ran"]["C"]]
                counts[
                    (
                        "matching ordinary profiles"
                        if launches == ordinary
                        else "different ordinary profiles"
                    )
                ] += 1
            if not trace["same_named_profile"]:
                changed[role] += 1
                if len(launches) != len(row["ran"][name]):
                    counts["different named lengths"] += 1
            if name == "C":
                counts["ordinary launches"] += len(launches)
                if trace["nominal_launches"] is not None:
                    counts["ordinary predictions"] += 1
                    if trace["nominal_launches"] != len(launches):
                        kind = (
                            "turned" if " / turned " in trace["selected"] else "other"
                        )
                        gaps[
                            f"{kind} {trace['nominal_launches']} to {len(launches)}"
                        ] += 1
            for v in launches:
                for k in ("registers_per_thread", "shared_bytes", "stack_bytes"):
                    if v[k] is None:
                        counts["unknown " + k] += 1
                    else:
                        maxima[k] = max(maxima[k], v[k])
    return dict(
        counts=counts,
        named_differences=changed,
        ordinary_count_differences=gaps,
        maxima=maxima,
        plan_keys=len(first),
        repeated_plan_changes=differences,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--jsonl", help="write one record per public route to a new file"
    )
    args = parser.parse_args()
    if args.jsonl:
        with open(args.jsonl, "x", encoding="utf-8") as f:
            result = audit(rows(args.directory), f)
    else:
        result = audit(rows(args.directory))
    print(json.dumps(result, indent=2))
