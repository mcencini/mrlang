"""Localize named versus public timing changes in three #665 development rows."""

import hashlib
import json
import lzma
import math
import subprocess
from statistics import median

SOURCE = "64a428338aed2fc9f01bc9939239c6f81432b854"
FILES = {
    "dev-e6822e67": "8a09468e780e9db04b04480c35c0ca934564a539473cde38d23b0a399b6e24e9",
    "dev-e6822e67-more": (
        "6ef7d78f8ba39bc46edb41388b8fc1c7a87e49d0837ee1eb813fd6b1a62608de"
    ),
}
AXIS = "any_strided_kernel<mrlang_lines::AnyLine<0>"
SIGNATURE = ("kernel", "blocks", "threads", "shared_bytes", "registers")


def launches(before, after):
    if not before or len(before) != len(after):
        raise ValueError("unmatched launches")
    axis = []
    other = []
    for a, b in zip(before, after, strict=True):
        if any(a[k] != b[k] for k in SIGNATURE):
            raise ValueError("launch signature changed")
        if not all(0 < item["us"] < math.inf for item in (a, b)):
            raise ValueError("invalid duration")
        (axis if AXIS in a["kernel"] else other).append(b["us"] - a["us"])
    return dict(axis_us=axis, other_us=sum(other))


def compare(row, name):
    public = row["public"]
    a, b = (g["routes"][name] for g in (row, public))

    def wall(v):
        if len(v["ms"]) != 9 or len(v["out_at"]) != 9:
            raise ValueError("incomplete rounds")
        return median(v["ms"]) * 1000

    cap = max(median(public["routes"][k]["peak_bytes"]) for k in ("H", row["rules"]))
    return dict(
        id=row["id"],
        block=row["block"],
        route=name,
        peak=median(b["peak_bytes"]),
        cap=cap,
        same_output=len(set(a["out_at"] + b["out_at"])) == 1,
        touched=any(
            row["touched"][k].get(name, {}).get("ms") for k in ("public", "routes")
        ),
        wall_us=wall(b) - wall(a),
        **launches(row["ran"][name], public["ran"][name]),
    )


def main():
    for stem, digest in FILES.items():
        data = subprocess.check_output(
            ["git", "show", f"{SOURCE}:bench/schedule_data/{stem}.jsonl.xz"]
        )
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("unexpected archive")
        for line in lzma.decompress(data).splitlines():
            row = json.loads(line)
            if row["id"] in {"c00-17", "c00-33", "c00-37"}:
                for name in ["C", "K", *row["generated"]]:
                    print(json.dumps(compare(row, name)))


if __name__ == "__main__":
    main()
