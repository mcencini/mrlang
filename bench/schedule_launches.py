"""Audit the two development profiler tables and the separate 256 supplement."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from bench.schedule_groups import compare
from bench.schedule_resources import integer


def key(row):
    # The same suite uses "a volume", "25%" and "2 x 2" in groups.py.
    case = row["case"].replace(", a ", ", ").replace(" %", "%").replace(" x ", "x")
    return case, row["way"]


def amount(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid measured quantity")
    return value


def supplement(row):
    """Older sequence schema. The original peak excludes library scratch."""
    kernels = []
    for item in row["seq"]:
        if item[0] == "memset":
            continue
        _, launches, _, _, threads, registers, static, dynamic, resident, spill = item
        stores, loads = (None, None) if spill is None else map(int, spill.split("/"))
        kernels.append(
            dict(
                launches=launches,
                threads=threads,
                registers=registers,
                static_shared=static,
                dynamic_shared=dynamic,
                at_once=resident or None,
                spill_stores=stores,
                spill_loads=loads,
            )
        )
    return dict(
        row,
        route="passes",
        peak=amount(row["peak"]) + amount(row["lib"]),
        kernels=kernels,
        launches=sum(i[1] for i in row["seq"]),
    )


def add_resources(stats, row):
    stats["routes"] += 1
    extra = row["launches"]
    for k in row["kernels"]:
        n = k["launches"]
        if not integer(n) or n < 1:
            raise ValueError("bad launch count")
        extra -= n
        stats["entries"] += 1
        stats["kernel_launches"] += n
        for field in (
            "threads",
            "registers",
            "stack",
            "spill_stores",
            "spill_loads",
            "static_shared",
            "dynamic_shared",
            "at_once",
        ):
            v = k.get(field)
            if v is None:
                stats["missing_" + field] += 1
            elif (
                not integer(v) or v < 0 or (v == 0 and field in ("threads", "at_once"))
            ):
                raise ValueError("invalid resource count")
            else:
                stats["max_" + field] = max(v, stats["max_" + field])
        if (k.get("spill_stores") or k.get("spill_loads") or 0) > 0:
            stats["positive_spill_entries"] += 1
            stats["launches_with_positive_spill_entry"] += n
    if not integer(row["launches"]) or extra < 0:
        raise ValueError("inconsistent launch counts")
    stats["other_launches"] += extra


def direction(value):
    return "higher" if value > 0 else "lower" if value < 0 else "equal"


def audit(groups, main, first=None):
    info = groups["metadata"]
    expected = {}
    for row in groups["rows"]:
        pair = key(row)
        if pair in expected:
            raise ValueError("ambiguous case label")
        expected[pair] = row
    resources = {"hand": Counter(), "passes": Counter()}
    records = {}
    for source, early in [(main, False), (first, True)]:
        if source is None:
            continue
        meta, *rows = source
        if (
            any(meta[k] != info[k] for k in ("libraries", "card", "size", "coils"))
            or meta["units"] != "ms, MiB, bytes"
            or (
                early
                and (
                    meta["size"] != 256
                    or meta["route"] != "passes"
                    or meta["tool"] != "cupti trace"
                )
            )
            or (not early and meta["tool"] != "trace of the driver's profiler")
        ):
            raise ValueError("incompatible launch metadata")
        for raw in rows:
            row = supplement(raw) if early else raw
            pair = key(row)
            route = row["route"]
            slot = pair, route
            if (
                pair not in expected
                or slot in records
                or route not in resources
                or (not early and row["size"] != info["size"])
                or expected[pair][route + "_mib"] is None
            ):
                raise ValueError("unexpected or repeated launch row")
            add_resources(resources[route], row)
            records[slot] = amount(row["peak"])
    missing = []
    pairs = []
    for pair, g in expected.items():
        absent = [r for r in resources if (pair, r) not in records]
        if absent:
            missing.append(
                dict(
                    case=g["case"],
                    way=g["way"],
                    routes=absent,
                    groups_status=g["status"],
                )
            )
            continue
        peaks = [records[pair, r] for r in resources]
        old = g["extra_mib"]
        new = peaks[1] - peaks[0]
        pairs.append(
            dict(
                case=g["case"],
                way=g["way"],
                timing=g["status"],
                torch_mib=[g["hand_mib"], g["passes_mib"]],
                inclusive_mib=peaks,
                torch_delta=round(old, 6),
                inclusive_delta=round(new, 6),
                transition=direction(old) + "->" + direction(new),
            )
        )
    return dict(
        resources=resources,
        missing=missing,
        matched=len(pairs),
        transitions=Counter(p["transition"] for p in pairs),
        timing_vs_inclusive=Counter(
            p["timing"] + "_" + direction(p["inclusive_delta"]) for p in pairs
        ),
        pairs=pairs,
    )


def study(folder):
    def read(name):
        return list(
            map(json.loads, (folder / f"{name}.jsonl").read_text().splitlines())
        )

    sizes = (192, 256)
    groups = compare(read(f"groups-{s}") for s in sizes)["tables"]
    if set(groups) != set(sizes):
        raise ValueError("unexpected development sizes")
    return {
        s: audit(
            groups[s],
            read(f"launches-{s}"),
            read("launches-256-first") if s == 256 else None,
        )
        for s in sizes
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(study(parser.parse_args().folder), indent=2, allow_nan=False))
