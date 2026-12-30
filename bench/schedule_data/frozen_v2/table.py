"""The misses of a file of runner.py, and why:  table.py [--public] RAW.jsonl[.xz|.gz] ...

``--public``: by the rounds in which every way was an ordinary call as well.

A row's C/B is the ordinary call over the fastest route within the limit of memory, the
larger peak of by hand and the rules' way.  Of the fastest way: whether the choice refused
it, did not try it, or tried it and took another.  Times and peaks that another process may
have touched are bounded by the ranks that the others leave (issue 412, 8199099074)."""

import collections
import gzip
import json
import lzma
import sys
from statistics import median

OPEN = {"xz": lzma.open, "gz": gzip.open}


def read(names) -> list[dict]:
    out = []
    for name in names:
        with OPEN.get(name.rsplit(".", 1)[-1], open)(name, "rt") as f:
            out += [json.loads(line) for line in f]
    return out


def key(name: str) -> str:
    """One form for the names of the choice and those of the routes."""
    if name in ("kernels", "K", "H"):
        return "kernels" if name != "H" else "H"
    for form in ("short", "given"):
        for sep in (": ", " / "):
            if name.startswith(form + sep):
                return f"{form}: {name[len(form + sep):]}"
    return f"given: {name}"


def bounds(values: list, touched: list, middle: int) -> tuple:
    """The least and the most that the middle one of all can be, whatever those are."""
    rest = sorted(v for i, v in enumerate(values) if i not in touched)
    k = len(touched)
    if k >= middle:
        return None, None
    return rest[middle - k - 1], rest[middle - 1]


def as_calls(row: dict) -> dict:
    """The same row with the routes of ``public``; those refused there leave the list."""
    if "public" not in row:
        return row
    routes, touched = row["public"]["routes"], row.get("touched", {})
    if "in_place" in row:  # N of a shot, as a whole ShotSense runs it
        there = row["in_place"]
        routes = {
            n: r | dict(peak_bytes=there[n]["peak_bytes"]) if there.get(n) else r
            for n, r in routes.items()
        }
    # Lines whose places are listed: a call names the ways of their short form as given.
    rules = row["rules"]
    if rules and rules not in routes and rules.startswith("short / "):
        rules = rules.replace("short / ", "given / ", 1)
    return row | dict(
        rules=rules if rules in routes else None,
        routes=routes,
        generated=[n for n in row["generated"] if n in routes],
        touched=touched | dict(routes=touched.get("public", {})),
    )


def judged(row: dict) -> dict:
    routes, hit = row["routes"], row.get("touched", {}).get("routes", {})
    ms = {k: median(r["ms"]) for k, r in routes.items()}
    peak = {k: sorted(r["peak_bytes"])[1] for k, r in routes.items()}
    cap = max(peak["H"], peak.get(row["rules"], 0))
    best = min((k for k in ms if peak[k] <= cap), key=ms.get)
    made = [k for k in row["generated"] if peak[k] <= cap]
    span = {
        k: bounds(r["ms"], hit.get(k, {}).get("ms", []), 5) for k, r in routes.items()
    }
    out = dict(ms=ms, peak=peak, cap=cap, best=best, ratio=ms["C"] / ms[best])
    out["generated"] = min(made, key=ms.get) if made else None
    if any(None in s for s in span.values()):
        out["ratios"] = None
    else:
        fits = [k for k in ms if peak[k] <= cap]
        low, high = (min(span[k][i] for k in fits) for i in (0, 1))
        out["ratios"] = span["C"][0] / high, span["C"][1] / low
    out["fits"] = peak["C"] <= cap
    # Every copy of kernels off the grid rounds in its own way: one more may be as far
    # from the two that were compared as these are from each other, and as much again.
    loose = max(2e-6, 2 * (row.get("copy_error") or 0)) if "public" in row else 2e-6
    out["wrong"] = [
        k for k, r in routes.items() if not max(r["errors"]) < (loose if k == "K" else 2e-6)
    ]
    out["wrong"] += [] if row["first_error"] < 2e-6 else ["first call"]
    out["hit"] = out["ratio"] <= 1.05 and out["fits"] and row["elapsed_s"] <= 180
    return out


def why(row: dict, j: dict) -> str:
    """What the choice did with the fastest route."""
    trial = {key(k): v for k, v in (row["trial_ms"] or {}).items()}
    told = {key(c["name"]): c for c in row["told"]["candidates"]}
    took, best = row["selected"], key(j["best"])
    if row["decision"] is None:
        return "the call makes no choice"
    if not j["fits"]:
        return "over the limit of memory"
    if best == "H":
        return "by hand, which is no choice of the call"
    if took is not None and key(took) == best:
        return "the same way, slower as a plain call"
    if best in trial:
        mine = trial.get(key(took or ""))
        show = lambda v: "-" if v is None else f"{v if type(v) in (int, float) else min(v):.3f}"
        return f"tried: {show(trial[best])} for {show(mine)} of the one taken"
    found = told.get(best, {})
    return f"not tried: {found.get('reason') or found.get('state') or 'unknown to the choice'}"


def by_starts(rows: list[dict]) -> None:
    """Rows with several starts as schedule_v2_score.direction has them: a hit by the
    median of C/B, with each start within the limit of memory and right."""
    found = collections.defaultdict(list)
    for row in rows:
        found[row["id"]].append((row, judged(row) if row["status"] == "ok" else None))
    if max(map(len, found.values())) < 2:
        return
    cells, lines = collections.defaultdict(lambda: [0, 0, 0, 0]), []
    for name, starts in found.items():
        row, some = starts[0][0], [j for _, j in starts]
        good = all(j and j["fits"] and not j["wrong"] for j in some)
        ratios = [j["ratio"] for j in some if j]
        hit = good and median(ratios) <= 1.05
        cell = cells[row["cell"] if row["suite"] == "core" else "composition"]
        for i, n in enumerate((hit, 1, hit and row["legacy"], row["legacy"])):
            cell[i] += n
        if not hit:
            lines.append(f"| {name} {row['name']}, {row['way']} | "
                         + " ".join(f"{v:.3f}" for v in ratios) + f" | {good} |")
    print("\nBy the median of the starts:")
    for cell, (n, m, a, b) in sorted(cells.items()):
        print(f"{cell}: {n} of {m}, of the 45: {a} of {b}")
    print("\n| miss | C/B of each start | all fit and are right |\n|---|---|---|")
    print("\n".join(lines))


def main() -> None:
    rows = read([a for a in sys.argv[1:] if a != "--public"])
    if "--public" in sys.argv:
        rows = [as_calls(row) for row in rows]
    mib = lambda v: f"{v / 2**20:.1f}"
    cells, misses = collections.defaultdict(lambda: [0, 0, 0, 0]), []
    for row in rows:
        cell = cells[row["cell"] if row["suite"] == "core" else "composition"]
        cell[1] += 1
        cell[3] += row["legacy"]
        if row["status"] != "ok":
            misses.append((row, None))
            continue
        j = judged(row)
        cell[0] += j["hit"]
        cell[2] += j["hit"] and row["legacy"]
        if not j["hit"] or j["wrong"]:
            misses.append((row, j))
    for cell, (n, m, a, b) in sorted(cells.items()):
        print(f"{cell}: {n} of {m}, of the 45: {a} of {b}")
    print("\n| row | C | H | best | C/B | way taken | best way | why | MiB C, B, limit |")
    print("|---|---|---|---|---|---|---|---|---|")
    for row, j in sorted(misses, key=lambda m: (m[0]["name"], m[0]["way"], m[0]["id"])):
        what = f"{row['id']} {row['size']}x{row['coils']} {row['name']}, {row['way']}"
        if j is None:
            print(f"| {what} | {row['status']}: {row['reason']} at {row.get('stopped_at')} |")
            continue
        ms, peak = j["ms"], j["peak"]
        span = j["ratios"]
        loose = " (touched)" if span is None or span[0] != span[1] else ""
        wrong = f" WRONG {j['wrong']}" if j["wrong"] else ""
        print(
            f"| {what} | {ms['C']:.3f} | {ms['H']:.3f} | {ms[j['best']]:.3f} | "
            f"{j['ratio']:.3f}{loose} | {row['selected']} | {j['best']} | {why(row, j)}{wrong} | "
            f"{mib(peak['C'])}, {mib(peak[j['best']])}, {mib(j['cap'])} |"
        )
    by_starts(rows)
    seen = [r for r in rows if r.get("contaminated")]
    met = [r for r in seen if r["touched"]["routes"] or r["touched"]["choice"]]
    print(f"\n{len(rows)} rows, {sum(r['process_s'] for r in rows):.0f} s; another process beside")
    print(f"{len(seen)}, at a time, a peak or the choice of {len(met)}")


if __name__ == "__main__":
    main()
