"""Every event beside a campaign held against every row: overlaps.py EVENTS.json ALL.jsonl.
A row's window is both of its processes; a timed call is one of the public routes'.  An
event whose start is only bounded counts from the earliest it can have begun."""

import collections
import json
import statistics
import sys


def edge(v, last: bool) -> float:
    return v if isinstance(v, int | float) else v["between"][last]


def main() -> None:
    told = json.load(open(sys.argv[1]))
    rows = [json.loads(line) for line in open(sys.argv[2])]
    events = told["events"]
    windows, ms = [], collections.defaultdict(dict)
    for r in rows:
        a = r["began_at"]
        b = a + r["process_s"] + r["watched"]["process_s"]
        calls = [
            (t, t + m / 1e3)
            for v in r["public"]["routes"].values()
            for t, m in zip(v["ms_at"], v["ms"], strict=True)
        ]
        windows.append((a, b, r["block"], r["id"], calls, r["phases"]["first call"], r["first_s"]))
        ms[r["id"]][r["block"]] = statistics.median(r["public"]["routes"]["C"]["ms"])
    print(f"rows apart: {all(x[1] <= y[0] for x, y in zip(windows, windows[1:], strict=False))}")
    looks, other = collections.Counter(), []
    for e in events:
        a, b = edge(e["start"], False), edge(e["end"], True)
        look = e["what"].startswith("regular look")
        for w in windows:
            if a < w[1] and b > w[0]:
                n = sum(a < t1 and b > t0 for t0, t1 in w[4])
                first = a < w[5] + w[6] and b > w[5]
                if look:
                    looks["row and look"] += 1
                    looks["timed calls touched"] += n
                    looks["first calls touched"] += first
                else:
                    others = [m for k, m in ms[w[3]].items() if k != w[2]]
                    apart = ms[w[3]][w[2]] / statistics.mean(others) - 1
                    other.append((a, b, w[2], w[3], n, len(w[4]), first, apart, e["what"][:70]))
    print(f"{sum(e["what"].startswith("regular look") for e in events)} looks: {dict(looks)}")
    print("start end | round row | timed calls touched | first call | C against other rounds")
    for a, b, k, name, n, of, first, apart, what in other:
        print(f"{a:.1f} {b:.1f} | {k} {name} | {n}/{of} | {first} | {100 * apart:+.1f} % | {what}")
    free = [e for e in events if not e["what"].startswith("regular look")
            and not any(edge(e["start"], False) < w[1] and edge(e["end"], True) > w[0]
                        for w in windows)]  # fmt: skip
    for e in free:
        print(f"beside no row: {e['what'][:90]}")


if __name__ == "__main__":
    main()
