"""What the witness of runner.py costs: rows of one start with it and without
(MRLANG_RUNNER_BARE=1), of the same build and cases, held against each other.

    python witness_cost.py WITH.jsonl[.xz] WITHOUT.jsonl[.xz]
"""

import json
import lzma
import statistics
import sys


def rows(name: str) -> dict:
    read = lzma.open if name.endswith(".xz") else open
    with read(name, "rt") as f:
        out = {(r["id"], r.get("block")): r for r in map(json.loads, f)}
    for r in out.values():  # rows that were not watched keep their rounds under this name
        r.setdefault("public", r.get("public_unwatched"))
    return out


def main() -> None:
    one, two = map(rows, sys.argv[1:3])
    ratios, firsts, other = {"C": [], "H": []}, [], []
    for key in sorted(one.keys() & two.keys()):
        a, b = one[key], two[key]
        if not a.get("public") or not b.get("public"):
            print(key, a.get("public_absent_reason"), b.get("public_absent_reason"))
            continue
        line = [f"{key[0]:7}"]
        for n in "CH":
            r, s = (v["public"]["routes"][n] for v in (a, b))
            ms = [statistics.median(v["ms"]) for v in (r, s)]
            peak = [sorted(v["peak_bytes"])[1] / 2**20 for v in (r, s)]
            ratios[n].append(ms[0] / ms[1])
            line.append(f"{n} {ms[0]:8.3f} {ms[1]:8.3f} ms {peak[0]:7.1f} {peak[1]:7.1f} MiB")
        cold = [v["cold_peak_bytes"] / 2**20 for v in (a, b)]
        firsts.append(a["first_s"] / b["first_s"])
        took = [(v.get("told") or v["first"]).get("selected") for v in (a, b)]
        took = [v.get("selected", t) for v, t in zip((a, b), took, strict=True)]
        if took[0] != took[1]:
            other.append((key[0], *took))
        print(*line, f"cold {cold[0]:.1f} {cold[1]:.1f} MiB", sep=" | ")
    middle = lambda v: f"{statistics.median(v):.4f} ({min(v):.3f} to {max(v):.3f})"  # noqa: E731
    print("with / without, median and range:")
    print("  C", middle(ratios["C"]), " H", middle(ratios["H"]), " first call", middle(firsts))
    print("  another choice in", len(other), "rows", other)


if __name__ == "__main__":
    main()
