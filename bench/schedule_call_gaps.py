"""Audit only the four #503 development exports, without opening device libraries."""

import gzip
import json
import math
import subprocess
from collections import Counter
from statistics import median

SOURCE = "bbd3c2c69e1df08401d64e05f377c63962efb04a"
PLAIN = "plain call"
HAND = "by hand"


def forced(name):
    if name == "kernels":
        return name
    return name.replace(": ", " / ", 1) if ": " in name else "given / " + name


def replay(order, slots, distinct):
    """Preserve the kernels slot. Spend only existing generated slots."""
    n = len(slots) - ("kernels" in slots)
    result = ["kernels"] if "kernels" in slots else []
    if distinct:
        seen = set()
        first = []
        for name in order:
            seq = name.rsplit(" / ", 1)[0]
            if seq not in seen:
                first.append(name)
                seen.add(seq)
        order = first + [name for name in order if name not in first]
    return result + order[:n]


def audit(row):
    ways = row["every_way"] or {}
    samples = row["rounds_ms"] | ways.get("evaluation_ms", {})
    if (
        row["unresolved"]
        or row["wrong_images"]
        or row["used_wisdom"]
        or ways.get("missing")
        or ways.get("wrong_results")
        or not ways.get("enumeration_complete", True)
        or set(samples) != set(row["ms"])
        or any(
            len(v) != 9
            or not all(math.isfinite(x) and x > 0 for x in v)
            or median(v) != row["ms"][k]
            for k, v in samples.items()
        )
    ):
        raise ValueError("incomplete or invalid #503 evaluation")
    peaks = {HAND: row["by_hand_peak_bytes"]}
    if "kernels" in samples:
        peaks["kernels"] = row["kernels"]["peak_bytes"]
    scores = {}
    for plan in ways.get("candidates", []):
        k = plan["name"]
        if k in samples:
            if (
                k in peaks
                or plan["state"] != "eligible"
                or not plan["predicted_s"]
                or not 0 < plan["predicted_s"] < math.inf
            ):
                raise ValueError("ambiguous or unscored forced plan")
            peaks[k] = plan["peak_bytes"]
            scores[k] = plan["predicted_s"]
    if set(peaks) != set(samples) - {PLAIN} or any(
        not isinstance(p, int) or p < 0 for p in peaks.values()
    ):
        raise ValueError("unmatched route")
    cap = max(peaks[HAND], row["rules_peak_bytes"] or 0)
    legal = {k for k, p in peaks.items() if p <= cap}
    shortlist = list(map(forced, row["shortlist"]))
    tried = set(map(forced, row["trial_ms"]))
    pick = row["chosen_name"]
    if (
        len(set(shortlist)) != len(shortlist)
        or not tried <= set(shortlist) <= peaks.keys()
        or (pick and pick not in peaks)
    ):
        raise ValueError("unknown choice")
    times = row["ms"]
    best = min(legal, key=lambda k: (times[k], k))
    limit = times[best] * 1.05

    def close(names):
        return any(times[k] <= limit for k in legal.intersection(names))

    if row["peak_bytes"] > cap:
        reason = "peak"
    elif times[PLAIN] <= limit:
        reason = "pass"
    elif close([pick]):
        reason = "call"
    elif close(tried):
        reason = "selection"
    elif close(shortlist):
        reason = "untried"
    elif best == HAND:
        reason = "hand"
    else:
        reason = "coverage"
    result = dict(
        name=row["name"], way=row["way"], reason=reason, unstable=row["unstable"]
    )
    if reason != "pass":
        # Re-select the reference too. Dropping one timing turn at a time
        # measures threshold sensitivity, without resampling the trial.
        wins = 0
        for i in range(9):
            med = {k: median(v[:i] + v[i + 1 :]) for k, v in samples.items()}
            wins += (
                row["peak_bytes"] <= cap
                and med[PLAIN] <= min(med[k] for k in legal) * 1.05
            )
        result.update(
            plain_ms=times[PLAIN],
            pick_ms=times.get(pick),
            best_ms=times[best],
            best=best,
            omit_pass=wins,
        )
    if reason == "hand":
        alternatives = legal - {HAND}
        result["alternative_ms"] = min((times[k] for k in alternatives), default=None)
    if reason == "call":
        result.update(
            budget_us=1000 * (limit - times[pick]), cut_us=1000 * (times[PLAIN] - limit)
        )
    if shortlist:
        order = sorted(legal.intersection(scores), key=lambda k: (scores[k], k))
        result["covered"] = [close(shortlist)] + [
            close(replay(order, shortlist, d)) for d in (False, True)
        ]
        result["untried"] = len(set(shortlist) - tried) if tried else None
        if reason == "coverage":
            told = [w for w in row["told"]["candidates"] if forced(w["name"]) == best]
            if len(told) != 1:
                raise ValueError("ambiguous production record")
            result.update(
                rank=order.index(best) + 1,
                production_score=told[0]["predicted_s"],
                state=told[0]["state"],
                headroom_bytes=cap - peaks[best],
                best_short_ms=min(times[k] for k in legal.intersection(shortlist)),
            )
    return result


def load(arm, size):
    if arm not in ("before", "after") or size not in (192, 256):
        raise ValueError("development arms only")
    path = f"bench/schedule_data/plain-503-{arm}-{size}.jsonl.gz"
    data = subprocess.check_output(["git", "show", f"{SOURCE}:{path}"])
    header, *rows, end = map(json.loads, gzip.decompress(data).splitlines())
    if (
        header["size"] != size
        or header["coils"] != 8
        or end["missing"]
        or len(rows) != end["rows"]
        or len(rows) != 56
        or not header["wisdom_was_empty"]
    ):
        raise ValueError("unexpected development export")
    return rows


def compare(before, after):
    transitions = Counter()
    reports = []
    for arm, rows in zip(("before", "after"), (before, after), strict=True):
        results = [audit(r) for r in rows]
        masks = [r["covered"] for r in results if "covered" in r]
        reports.append(
            dict(
                arm=arm,
                counts=dict(Counter(r["reason"] for r in results)),
                shortlists=len(masks),
                covered=[sum(x) for x in zip(*masks, strict=True)],
                gained=[
                    i
                    for i, r in enumerate(results)
                    if "covered" in r and not r["covered"][0] and r["covered"][2]
                ],
                lost=[
                    i
                    for i, r in enumerate(results)
                    if "covered" in r and r["covered"][0] and not r["covered"][2]
                ],
                misses={i: r for i, r in enumerate(results) if r["reason"] != "pass"},
            )
        )
    for i, (a, b) in enumerate(zip(before, after, strict=True)):
        if any(
            a[k] != b[k] for k in ("name", "group", "ordinal", "way", "size", "coils")
        ):
            raise ValueError("unpaired arm")
        transitions[(i in reports[0]["misses"], i in reports[1]["misses"])] += 1
    return dict(
        gained=transitions[True, False], lost=transitions[False, True], arms=reports
    )


if __name__ == "__main__":
    for size in (192, 256):
        print(
            json.dumps(
                dict(size=size, **compare(load("before", size), load("after", size))),
                allow_nan=False,
            )
        )
