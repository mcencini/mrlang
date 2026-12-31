"""Audit x-01's repeated shot launches across two development runs."""

import hashlib
import json
import lzma
import subprocess
from statistics import median

from bench.schedule_axis_delta import SIGNATURE
from bench.schedule_touch_bounds import bounds

SOURCE = "563f74d802863bd5148dd239f633fc372976a1d2"
FILES = {
    "dev-j686": ("9cc551a3235003ab9aaff4e5179531cf7597aa82ebe53205f6cfade6e9a13c10"),
    "dev-a98c476f-coil-rest": (
        "4dc122118a2b44a144989d0e9b2da6b5cdb602ee73668d061bfb38ea7af82ba5"
    ),
}
CHOSEN = "3d 4*[line0(1|0) line1>(0|1)] / launches 1"
OTHER = "3d 4*[line1(1|0) line0>(0|1)] / launches 1"


def stages(trace, axis):
    """Three shot groups with four motion launches and four coil pairs each."""
    if len(trace) != 40:
        raise ValueError("unexpected launch count")
    symbols = (
        (
            "strided_many_kernel<mrlang_lines::SeenAll",
            "strided_kernel<mrlang_lines::ToLines",
        )
        if axis is None
        else (
            f"any_strided_kernel<mrlang_lines::AnyLine<{axis}>",
            f"any_strided_kernel<mrlang_lines::AnyGathering<{1-axis},",
        )
    )
    first = []
    second = []
    rest = sum(event["us"] for event in trace[36:])
    for start in (0, 12, 24):
        motion = trace[start : start + 4]
        if not all("round_kernel<" in event["kernel"] for event in motion):
            raise ValueError("unexpected motion prefix")
        rest += sum(event["us"] for event in motion)
        for i, group in enumerate((first, second)):
            calls = trace[start + 4 + i : start + 12 : 2]
            if any(symbols[i] not in t["kernel"] for t in calls):
                raise ValueError("unexpected coil pass")
            group.append(sum(t["us"] for t in calls))
    return dict(first_us=first, second_us=second, rest_us=rest)


def signature(trace):
    return [tuple(event[k] for k in SIGNATURE) for event in trace]


def measure(row):
    if row["shots"] != 3 or row["coils"] != 4 or row["selected"] != "given: " + CHOSEN:
        raise ValueError("unexpected product or selection")
    public = row["public"]
    if signature(public["ran"]["C"]) != signature(public["ran"][CHOSEN]):
        raise ValueError("selected and forced launches differ")
    result = {}
    for name, axis in [("C", 0), ("H", None), (CHOSEN, 0), (OTHER, 1)]:
        route = public["routes"][name]
        touched = row["touched"]["public"].get(name, {}).get("ms", [])
        times = route["ms"]
        result[name] = dict(
            ms=median(times),
            peak=median(route["peak_bytes"]),
            interval=bounds(times, [i in touched for i in range(len(times))]),
            **stages(public["ran"][name], axis),
        )
    return dict(
        routes=result, choice_touched=row["touched"]["choice"], trial=row["trial_ms"]
    )


def load(stem):
    path = f"{SOURCE}:bench/schedule_data/{stem}.jsonl.xz"
    data = subprocess.check_output(["git", "show", path])
    if hashlib.sha256(data).hexdigest() != FILES[stem]:
        raise ValueError("unexpected archive")
    rows = (json.loads(line) for line in lzma.decompress(data).splitlines())
    (row,) = (r for r in rows if r["id"] == "x-01")
    return row


def main():
    before, after = map(load, FILES)
    if before["hashes"] != after["hashes"]:
        raise ValueError("different inputs")
    for name in ("C", "H", CHOSEN, OTHER):
        if signature(before["public"]["ran"][name]) != signature(
            after["public"]["ran"][name]
        ):
            raise ValueError("launch signature changed between runs")
    for name, row in zip(FILES, (before, after), strict=True):
        print(json.dumps(dict(source=name, **measure(row))))


if __name__ == "__main__":
    main()
