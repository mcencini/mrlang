"""Pair whole public calls differing in the final two-axis pick traversal."""

import hashlib
import json
import lzma
import re
import subprocess
from statistics import median

from bench.schedule_axis_delta import SIGNATURE
from bench.schedule_public_transfer import unique

SOURCE = "285c0438e3bb9aa0b9c86fb0c3824948c472745f"
FILES = {
    "dev-03be1884-653-all": (
        "0e91b7525b497f3d255e9a561633aa1160181d50260b010586d10ff8b6d41699"
    ),
    "j684-rows": "af899251260b74d2577b191bb65aa3ace6354114af5ccba50399a2e895254cdb",
}


def calls(a, b):
    if not a or len(a) != len(b):
        raise ValueError("unmatched launches")
    delta = []
    for p, r in zip(a, b, strict=True):
        if "any_fold_kernel<" in p["kernel"] and "any_read_kernel<" in r["kernel"]:
            delta.append(p["us"] - r["us"])
        elif any(p[key] != r[key] for key in SIGNATURE):
            raise ValueError("different surrounding launches")
    if not delta:
        raise ValueError("no traversal change")
    return delta


def pairs(row):
    public = row["public"]
    routes = public["routes"]
    times = unique(row["trial_ms"].items())

    def peak(n):
        return median(routes[n]["peak_bytes"])

    for p in row["generated"]:
        if not (match := re.search(r"pick\(0\|2\)\] / launches (\d+)$", p)):
            continue
        r = p[: match.start()] + "read" + p[match.start() + 4 :]
        if r not in row["generated"]:
            continue
        if peak(p) != peak(r):
            raise ValueError("unequal peaks")
        yield dict(
            id=row["id"],
            block=row["block"],
            route=p,
            width=int(match[1]),
            peak=peak(p),
            cap=max(peak("H"), peak(row["rules"])),
            touched=any(row["touched"]["public"].get(n, {}).get("ms") for n in (p, r)),
            ratio=median(routes[p]["ms"]) / median(routes[r]["ms"]),
            trial=times[p] / times[r] if p in times and r in times else None,
            delta_us=calls(public["ran"][p], public["ran"][r]),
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
            if row.get("generated"):
                for pair in pairs(row):
                    print(json.dumps(dict(source=stem, **pair)))


if __name__ == "__main__":
    main()
