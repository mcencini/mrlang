"""Audit the compact #440 A40 development export without inventing trial data.

python -m bench.schedule_compact < ways-256.jsonl
"""

import json
import math
import sys

from bench.schedule_group_trials import portfolios
from bench.schedule_resources import integer


def metric(x, zero=False):
    if (
        type(x) not in (int, float)
        or not math.isfinite(x)
        or x < 0
        or (not x and not zero)
    ):
        raise ValueError("invalid measured or predicted quantity")
    return x


def bounds(pool, count):
    """Fastest retained median over best and worst orders of a tied cut."""
    key = sorted(p["predicted_ms"] for p in pool)[min(count, len(pool)) - 1]
    fixed = [p["ms"] for p in pool if p["predicted_ms"] < key]
    tied = sorted(p["ms"] for p in pool if p["predicted_ms"] == key)
    slots = min(count, len(pool)) - len(fixed)
    return min(fixed + [tied[0]]), min(fixed + [tied[-slots]])


def pool_stats(pool, rules, hand):
    best = min(p["ms"] for p in pool)
    result = dict(
        count=len(pool),
        best_ms=best,
        rules_loss=rules["ms"] / best - 1,
        vs_hand=best / hand - 1,
    )

    # The export is partly time-sorted. Never break ties by file order.
    def name(p):
        return f'{p["form"]} / {p["plan"]} / {p["kind"]} {p["n"]}'

    index = {name(p): p for p in pool}
    order = sorted(
        index, key=lambda n: (index[n]["predicted_ms"], index[n]["shared"], n)
    )
    result["shared_loss"] = index[order[0]]["ms"] / best - 1
    for method, keep in portfolios(name(rules), order).items():
        result[method] = min(index[n]["ms"] for n in keep) / best - 1
    for k in (1, 3):
        lo, hi = bounds(pool, k)
        result[f"top{k}"] = [lo / best - 1, hi / best - 1]
    return result


def audit(row):
    ways = row["ways"]
    omitted = row["left_out_over_3x"]
    if not ways or not integer(omitted) or omitted < 0:
        raise ValueError("missing plans or invalid omission count")
    for field in ("best", "best_within_cap", "rules"):
        i = row[field]
        if not integer(i) or not 0 <= i < len(ways):
            raise ValueError("invalid plan index")
    if len({(p["form"], p["plan"], p["kind"], p["n"]) for p in ways}) != len(ways):
        raise ValueError("duplicate plan")
    for p in ways:
        metric(p["ms"])
        metric(p["shared"], zero=True)
        metric(p["predicted_ms"])
        metric(p["peak_mib"], zero=True)
    hand = metric(row["hand_ms"])
    rules = ways[row["rules"]]
    cap = max(metric(row["hand_peak_mib"]), metric(rules["peak_mib"]))
    if not math.isclose(cap + 2, metric(row["peak_cap_mib"]), rel_tol=0, abs_tol=1e-8):
        raise ValueError("inconsistent archive allowance")
    full = pool_stats(ways, rules, hand)
    if full["best_ms"] != ways[row["best"]]["ms"]:
        raise ValueError("inconsistent fastest plan")
    result = dict(
        case=[row["case"], row["way"]],
        omitted=omitted,
        unrestricted=full,
        cap_mib=cap,
        unknown_peaks=sum(p["peak_mib"] == 0 for p in ways),
    )
    for label, limit in (("strict", cap), ("plus_two", cap + 2)):
        pool = [p for p in ways if p["peak_mib"] <= limit]
        stats = pool_stats(pool, rules, hand)
        if (
            label == "plus_two"
            and stats["best_ms"] != ways[row["best_within_cap"]]["ms"]
        ):
            raise ValueError("inconsistent archived winner")
        if omitted and stats["best_ms"] > 3 * full["best_ms"]:
            raise ValueError("omitted plans could change capped winner")
        result[label] = stats
    return result


def summary(rows, key):
    pools = [r[key] for r in rows]

    def within(field):
        return sum(p[field] <= 0.05 + 1e-14 for p in pools)

    result = dict(
        rows=len(pools),
        plans=sum(p["count"] for p in pools),
        rules=within("rules_loss"),
        best_vs_hand=within("vs_hand"),
        worst_rules_loss=max((p["rules_loss"] for p in pools), default=None),
    )
    for method in (
        "shared_loss",
        "ranked",
        "reserve",
        "form",
        "sequence",
        "traversal",
        "spill",
    ):
        result[method] = within(method)
    for name in ("top1", "top3"):
        result[name] = [sum(p[name][i] <= 0.05 + 1e-14 for p in pools) for i in (1, 0)]
    return result


def report(header, rows):
    if not (
        header["development"] is True
        and header["card"] == "A40"
        and header["head"] == "#440 at e9143119"
        and header["coils"] == 8
        and header["rounds"] == 9
        and header["images"] == "all right"
    ):
        raise ValueError("unexpected development export")
    rows = list(rows)
    if (
        len(rows) != 45
        or any(r["size"] != 256 for r in rows)
        or len({(r["case"], r["way"]) for r in rows}) != 45
    ):
        raise ValueError("need 45 distinct 256 rows")
    cases = [audit(r) for r in rows]
    missing = sum(c["omitted"] for c in cases)
    if missing != 170 or sum(c["unrestricted"]["count"] for c in cases) != 452:
        raise ValueError("incomplete export")
    valid = [c for c in cases if not c["unknown_peaks"]]

    def columns(data):
        return {
            key: summary(data, key) for key in ("strict", "unrestricted", "plus_two")
        }

    return dict(
        measured=columns(valid),
        complete=columns([c for c in valid if not c["omitted"]]),
        as_printed=columns(cases),
        omitted=missing,
        unknown_peaks=sum(c["unknown_peaks"] for c in cases),
        changed=[
            c["case"]
            for c in valid
            if c["strict"]["best_ms"] != c["plus_two"]["best_ms"]
        ],
        cases=cases,
    )


if __name__ == "__main__":
    data = map(json.loads, sys.stdin)
    print(json.dumps(report(next(data), data), indent=2, allow_nan=False))
