"""Sensitivity of the eight captured c00/01-47 trials to omitted additions."""

import ast
import hashlib
import json
import subprocess
from statistics import median

SOURCE = "1d118cc93a75a514428e19325324a73e86210f13"
PATH = "bench/schedule_data/kernel-maps-ah.txt"
DIGEST = "4763a68c8c37a6d8e62e3f9a5afb271027c765a061895db85a82dff490e14930"


def read(line):
    fields = line.strip().split(maxsplit=18)
    n = {"c00-47": 4, "c01-47": 8}[fields[1]]
    kind = {"cufft": "plain", "lines": "lines"}[fields[7]]
    adds = int(fields[16])
    if adds != (n - 1 if kind == "plain" else 0):
        raise ValueError("unexpected number of additions")
    trial = None
    if fields[18] != "-":
        values, pick = fields[18].rsplit(" ", 1)
        trial = ast.literal_eval(values)
        if pick != kind or min(trial, key=trial.get) != kind:
            raise ValueError("inconsistent trial")
    return dict(
        n=n,
        kind=kind,
        trial=trial,
        wall=1000 * float(fields[2]),
        device=int(fields[9]),
        adds=adds,
        add_us=int(fields[14]),
    )


def report(rows, n):
    group = [r for r in rows if r["n"] == n]
    trials = [r["trial"] for r in group if r["trial"]]
    rates = [r["add_us"] / r["adds"] for r in group if r["adds"]]
    # A sensitivity control, no model of the cost of a fused store.
    extra = [max(0.0, 1000 * n * (t["lines"] - t["plain"]) / (n - 1)) for t in trials]

    def typical(kind, key):
        return median(r[key] for r in group if r["kind"] == kind)

    gap = typical("plain", "wall") - typical("lines", "wall")
    addition = typical("plain", "add_us")
    return dict(
        coils=n,
        calls=len(group),
        trials=len(trials),
        plain_picks=sum(x > 0 for x in extra),
        threshold_us=max(extra),
        observed_us=[min(rates), max(rates)],
        wall_gap_us=gap,
        explicit_us=addition,
        residual_card_us=typical("plain", "device")
        - typical("lines", "device")
        - addition,
    )


def main():
    data = subprocess.check_output(["git", "show", f"{SOURCE}:{PATH}"])
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("unexpected archive")
    rows = [read(line) for line in data.decode().splitlines() if line.startswith("k47")]
    for n in (4, 8):
        print(json.dumps(report(rows, n)))


if __name__ == "__main__":
    main()
