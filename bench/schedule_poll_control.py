"""Offline check of trial margins and peak provenance in five development reruns."""

import hashlib
import json
import lzma
import math
import subprocess
from statistics import median

SOURCE = "f17a9bc4473fdf5c94dc2a0f0df7599687666c5f"
FILES = {
    "dev-j686.jsonl.xz": (
        "9cc551a3235003ab9aaff4e5179531cf7597aa82ebe53205f6cfade6e9a13c10"
    ),
    "runner-repaired-5.jsonl.xz": (
        "7d86e2edf0d8d33755612f40be9c6e757d71e5094585b2adba6a3da4eac5dfa7"
    ),
    "first-call.jsonl": (
        "76ba6b021baf838927d30efc0e2282e2903e951d6f93016cd1760055adb3b83f"
    ),
}


def rows(name):
    path = f"{SOURCE}:bench/schedule_data/{name}"
    data = subprocess.check_output(["git", "show", path])
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise ValueError("unexpected archive")
    if name.endswith(".xz"):
        data = lzma.decompress(data)
    for line in data.splitlines():
        yield json.loads(line)


def provenance(row):
    phases = row["phases"]
    last = max(max(r["ms_at"]) for r in row["public"]["routes"].values())
    if not (
        phases["first call"]
        < phases["warm call"]
        <= phases["public"]
        <= last
        < phases["cold peak"]
        < phases["written"]
    ):
        raise ValueError("unexpected phase order")
    first, watched = (row[k]["driver_peak_bytes"] for k in ("first", "watched"))
    if row["cold_peak_bytes"] != max(first, watched):
        raise ValueError("wrong combined peak")
    return dict(first=first, watched=watched, delay_s=phases["cold peak"] - last)


def compare(old, new, controls):
    if old["id"] != new["id"] or old["hashes"] != new["hashes"]:
        raise ValueError("different inputs")
    winner = new["selected"]

    def gap(times):
        if times.keys() != new["trial_ms"].keys() or any(
            not 0 < x < math.inf for x in times.values()
        ):
            raise ValueError("incomparable trials")
        return 1000 * (min(v for k, v in times.items() if k != winner) - times[winner])

    arms = {}
    if controls:
        for how in ("plain", "two", "look", "both"):
            group = [r for r in controls if r["how"] == how]
            if len(group) != 3 or any(r["id"] != new["id"] for r in group):
                raise ValueError("unmatched control group")
            margins = [gap(r["trial"]) for r in group]
            arms[how] = dict(
                median_us=median(margins),
                min_us=min(margins),
                max_us=max(margins),
                same=sum(r["selected"] == winner for r in group),
            )
    return dict(
        id=new["id"],
        winner=winner,
        old_us=gap(old["trial_ms"]),
        new_us=gap(new["trial_ms"]),
        arms=arms,
        peak=provenance(new),
    )


def main():
    rerun = {r["id"]: r for r in rows("runner-repaired-5.jsonl.xz")}
    controls = list(rows("first-call.jsonl"))
    for old in rows("dev-j686.jsonl.xz"):
        name = old["id"]
        if name in rerun:
            print(
                json.dumps(
                    compare(
                        old, rerun.pop(name), [c for c in controls if c["id"] == name]
                    )
                )
            )
    if rerun:
        raise ValueError("missing baseline")


if __name__ == "__main__":
    main()
