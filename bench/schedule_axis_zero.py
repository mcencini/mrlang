"""Compare selected routes in one archived A40 development run, offline."""

import hashlib
import json
import lzma
import subprocess
from statistics import median

SOURCE = "2aee1ab87a8d2ca385e0af1a256b190e714fe820"
PATH = "bench/schedule_data/dev-625a25e8.jsonl.xz"
SHA256 = "dfb1a8b780bb948bf0f8cd7d60eb3539af71c78b8ae5e1205050a4fdb62dc519"
AXIS = "any_strided_kernel<mrlang_lines::AnyLine<0>"


def compare(row):
    """Exact selected name and matching ordered launch descriptors only."""
    selected = row["selected"] or ""
    if not selected.endswith(" / launches 1"):
        return None
    label = selected.replace(": ", " / ", 1)
    if not label.startswith(("given / ", "short / ")):
        label = "given / " + label
    names = {label, label.removeprefix("given / ")} & row["routes"].keys()
    if len(names) != 1:
        raise ValueError(f"{row['id']} ambiguous or missing route")
    (name,) = names
    left, right = row["ran"]["C"], row["ran"][name]
    if not any(AXIS in k["kernel"] for k in left + right):
        return None
    trace, axis = [], []
    for a, b in zip(left, right, strict=True):
        if a | {"us": 0} != b | {"us": 0}:
            raise ValueError(f"{row['id']} unlike launches")
        trace.append(a["us"] - b["us"])
        if AXIS in a["kernel"]:
            axis.append(trace[-1])
    c, forced = (row["routes"][k]["ms"] for k in ("C", name))
    if len(c) != 9 or len(forced) != 9:
        raise ValueError("incomplete timing")
    return dict(
        id=row["id"],
        size=row["size"],
        way=row["way"],
        wall_us=1000 * (median(c) - median(forced)),
        paired_us=[1000 * (a - b) for a, b in zip(c, forced, strict=True)],
        trace_us=sum(trace),
        axis_us=axis,
    )


def main():
    raw = subprocess.check_output(["git", "show", f"{SOURCE}:{PATH}"])
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("unexpected archive")
    rows = [json.loads(line) for line in lzma.decompress(raw).splitlines()]
    for row in sorted(rows, key=lambda r: r["id"]):
        if found := compare(row):
            print(json.dumps(found))


if __name__ == "__main__":
    main()
