"""Recompute the #412 v2 search gates from raw per-start JSONL and a manifest.

    python bench/schedule_v2_score.py MANIFEST ARCHIVE... [--device A40]

Archives (optionally gzipped) are in execution order per device. Each line
describes one id and block (1..3), with device, manifest_sha256 (file bytes),
freeze_sha256, status, contaminated, and reason on timeout/refused/crashed.
Completed starts carry hashes by tensor, elapsed_s, first_s, cold_peak_bytes,
device_limit_bytes, first_error, off-grid copy_error, listed names, generated
names, rules, routes and order. C is ordinary, H hand, K separate kernels.
Provide rules_absent_reason or kernels_absent_reason for absent controls.
Each route has nine ms and errors in round order, three peak_bytes, max_abs
and worst coordinates. Errors are relative L2 against the same encoding
(zero reference requires an exact match). Order has one permutation per round.

This evaluates numerical evidence. Source provenance, producer instrumentation,
the independent reference and any retirement exception require separate review.
"""

import argparse
import gzip
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

IDS = "1 2 3 4 7 8 9 12 15 18 21 22 23 24 29 30 31 32 39 40 41 43 45 46 47 49 50 52"
CORE = set(map(int, IDS.split()))
DEVICES = ("A40", "RTX4060")
ROUNDS = 9


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def number(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def integer(x):
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def names(xs):
    require(isinstance(xs, list), "expected list")
    require(all(isinstance(x, str) and x.strip() for x in xs), "bad name")
    require(len(set(xs)) == len(xs), "duplicate name")
    return set(xs)


def design(manifest):
    """Validate identities against the published design, not producer counts."""
    require(digest(manifest["freeze_sha256"]), "freeze digest")
    cases = manifest["cases"]
    keys = names([r["id"] for r in cases])
    cells = defaultdict(list)
    composition = []
    for r in cases:
        i = r["index"]
        require(integer(i) and i > 0, "direction index")
        if r["suite"] == "core":
            require(r["legacy"] is (i <= 44 or i == 52), "v1 subset")
            cells[r["cell"]].append(i)
        else:
            require(r["suite"] == "composition", "suite")
            composition.append(i)
    require(len(cells) == 4, "expected four cells")
    for order in cells.values():
        require(order == list(range(1, 57)), "core order")
    require(composition == list(range(1, 25)), "composition order")
    small = next(iter(cells))
    transfer = {
        r["id"]
        for r in cases
        if (
            (r["cell"] == small and r["index"] in CORE)
            if r["suite"] == "core"
            else (r["index"] - 1) % 6 < 3
        )
    }
    for device, expected in zip(DEVICES, (keys, transfer), strict=True):
        blocks = manifest["devices"][device]
        require(len(blocks) == 3, "expected three blocks")
        orders = manifest["order_seeds"][device]
        require(len(orders) == 3, "missing order seeds")
        for block, seeds in zip(blocks, orders, strict=True):
            require(names(block) == expected, f"wrong membership for {device}")
            require(seeds.keys() == expected, "wrong order seed membership")
            require(all(integer(s) and s < 2**63 for s in seeds.values()), "bad seed")
    return {r["id"]: r for r in cases}


def correct(error):
    require(number(error) and error < 2e-6, "invalid or incorrect image")


def check_route(r):
    for key, n in (("ms", ROUNDS), ("errors", ROUNDS), ("peak_bytes", 3)):
        require(isinstance(r[key], list) and len(r[key]) == n, f"missing {key}")
    require(all(number(t) and t > 0 for t in r["ms"]), "bad time")
    require(all(integer(p) for p in r["peak_bytes"]), "bad peak")
    require(number(r["max_abs"]), "max absolute error")
    require(isinstance(r["worst"], list) and all(map(integer, r["worst"])), "index")
    for error in r["errors"]:
        correct(error)


def rounds(routes, order):
    require(len(order) == ROUNDS, "missing round")
    for permutation in order:
        require(names(permutation) == routes.keys(), "incomplete round")
    for route in routes.values():
        check_route(route)


def paired(x, y):
    return [a / b for a, b in zip(x, y, strict=True)]


def mad(xs):
    mid = median(xs)
    return median(abs(x - mid) for x in xs)


def retirement(row, best, cap):
    """Independent R vs H runs can screen for retirement, never authorize it."""
    data = row["retirement"]
    pair = {k: data[k] for k in ("R", "H")}
    rounds(pair, data["order"])
    correct(data["first_error"])
    limit = row["device_limit_bytes"]
    require(number(data["elapsed_s"]) and data["elapsed_s"] <= 180, "R elapsed")
    cold = data["cold_peak_bytes"]
    require(integer(cold) and cold <= limit, "R cold peak")
    for r in pair.values():
        require(median(r["peak_bytes"]) <= cap, "R/H peak")
        require(max(r["peak_bytes"]) <= limit, "R/H budget")
    x, y = data["R"]["ms"], data["H"]["ms"]
    ratios = paired(x, y)
    rh, rb = median(x) / median(y), median(x) / best
    bound = sorted(ratios)[-2]
    monolithic = row.get("by_hand_is") == "monolithic"
    return dict(
        R_H=rh,
        R_B=rb,
        paired=ratios,
        bound=bound,
        eligible=max(bound, rh, rb) <= 1.05 and monolithic,
    )


def comparison(routes, peaks, cap, generated, valid):
    # C stays the numerator even when its peak disqualifies it as a benchmark.
    fits = peaks["C"] <= cap
    candidates = sorted(n for n, p in peaks.items() if p <= cap)
    values = {n: r["ms"] for n, r in routes.items()}
    times = {n: median(v) for n, v in values.items()}
    winner = min(candidates, key=times.get)
    best = times[winner]
    ratio = times["C"] / best
    hit = valid and fits and ratio <= 1.05
    ratios = paired(values["C"], values[winner])
    g = min((times[n] for n in generated if n in candidates), default=None)
    changes = []
    for i in range(ROUNDS):
        cut = {n: median(v[:i] + v[i + 1 :]) for n, v in values.items()}
        b = min(candidates, key=cut.get)
        test = valid and fits and cut["C"] / cut[b] <= 1.05
        if b != winner or test != hit:
            changes.append(dict(omit=i + 1, winner=b, hit=test))
    return dict(
        C_B=ratio,
        B_ms=best,
        winner=winner,
        fits=fits,
        hit=hit,
        C_G=times["C"] / g if g else None,
        G_H=g / times["H"] if g else None,
        paired=ratios,
        paired_mad=mad(ratios),
        leave_one_out_changes=changes,
    )


def start(row, case):
    """Score one process. Missing evidence is distinct from a resolved miss."""
    require(row["contaminated"] is False, "contaminated")
    if row["status"] in ("timeout", "refused", "crashed"):
        require(isinstance(row["reason"], str) and row["reason"].strip(), "no reason")
        if "first_error" in row:
            correct(row["first_error"])
        for route in row.get("routes", {}).values():
            for error in route.get("errors", []):
                correct(error)
        return dict(miss=row["status"], reason=row["reason"])
    require(row["status"] == "ok", "unknown status")
    hashes = row["hashes"]
    require(hashes and all(map(digest, hashes.values())), "tensor digest")
    correct(row["first_error"])
    if case["suite"] == "core" and 50 <= case["index"] <= 55:
        require(number(row["copy_error"]), "independent-copy distance")
    routes = row["routes"]
    require({"C", "H"} <= routes.keys(), "missing ordinary or hand route")
    if "K" not in routes:
        require(row["kernels_absent_reason"].strip(), "missing separate kernels")
    generated = names(row["generated"])
    require(generated == routes.keys() - {"C", "H", "K"}, "generated coverage")
    listed = names(row["listed"])
    require(generated <= listed <= routes.keys(), "untimed listed route")
    rounds(routes, row["order"])
    peaks = {k: median(r["peak_bytes"]) for k, r in routes.items()}
    rules = row["rules"]
    if rules is None:
        require(row["rules_absent_reason"].strip(), "missing rules")
    else:
        require(rules in generated, "bad rules route")
    cap = max(peaks["H"], peaks.get(rules, 0))
    limit, cold = row["device_limit_bytes"], row["cold_peak_bytes"]
    require(integer(limit) and limit > 0 and integer(cold), "device budget")
    elapsed, first = row["elapsed_s"], row["first_s"]
    require(number(elapsed) and number(first) and 0 < first <= elapsed, "clock")
    budget = max(cold, *(max(r["peak_bytes"]) for r in routes.values())) <= limit
    valid = elapsed <= 180 and budget
    strict = comparison(routes, peaks, cap, generated, valid)
    secondary = comparison(routes, peaks, cap * 101 // 100, generated, valid)
    out = dict(
        strict=strict,
        sensitivity=secondary,
        cap=cap,
        timed_out=elapsed > 180,
        budget=budget,
        peak_spread=[k for k, r in routes.items() if len(set(r["peak_bytes"])) > 1],
        mad_ms={k: mad(r["ms"]) for k, r in routes.items()},
    )
    if row.get("retirement") is not None:
        try:
            out["retirement"] = retirement(row, strict["B_ms"], cap)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            out["retirement_error"] = str(e)
    return out


def direction(starts, key):
    seen = [s[key] for s in starts if key in s]
    ratios = [s["C_B"] for s in seen]
    complete = len(seen) == 3
    valid = complete and all(not s["timed_out"] and s["budget"] for s in starts)
    fits = valid and all(s["fits"] for s in seen)
    return dict(
        hit=fits and median(ratios) <= 1.05,
        all_three=complete and all(s["hit"] for s in seen),
        C_B=median(ratios) if complete else None,
        worst=max(ratios, default=None),
        best=min(ratios, default=None),
        disagreement=len({x <= 1.05 for x in ratios}) > 1,
    )


def summarize(device, rows, key):
    core, legacy = defaultdict(int), defaultdict(int)
    worst, all_three, compositions, dedup = 0, 0, 0, 0
    sizes = set()
    for r in rows:
        result = r[key]
        worst = max(worst, result["worst"] or 0)
        hit = result["hit"]
        all_three += result["all_three"]
        if r["suite"] == "core":
            core[r["cell"]] += hit
            legacy[r["cell"]] += hit and r["legacy"]
            if r["index"] != 56 or r["size"] not in sizes:
                dedup += hit
            if r["index"] == 56:
                sizes.add(r["size"])
        else:
            compositions += hit
    if device == "A40":
        meets = (
            min(core.values()) >= 54
            and min(legacy.values()) >= 43
            and sum(core.values()) >= 213
            and compositions >= 23
        )
    else:
        meets = sum(core.values()) + compositions >= 38 and compositions >= 11
    return dict(
        hits=sum(core.values()) + compositions,
        denominator=len(rows),
        core=dict(core),
        legacy=dict(legacy),
        compositions=compositions,
        core_deduplicated=dedup,
        all_three=all_three,
        worst=worst or None,
        meets_thresholds=meets and worst <= 1.20,
    )


def device_score(manifest, sha, device, cases, records, hashes):
    blocks = manifest["devices"][device]
    expected = [(i, k) for i, block in enumerate(blocks, 1) for k in block]
    observed = []
    starts = {}
    problems = []
    for row in records:
        i, k = row["block"], row["id"]
        require(integer(i) and isinstance(k, str), "bad start id")
        observed.append((i, k))
        if (i, k) in starts:
            problems.append(f"duplicate {i} {k}")
            continue
        try:
            require(row["manifest_sha256"] == sha, "wrong manifest")
            require(row["freeze_sha256"] == manifest["freeze_sha256"], "wrong freeze")
            result = start(row, cases[k])
            if row["status"] == "ok":
                rng = random.Random(manifest["order_seeds"][device][i - 1][k])
                labels = sorted(row["routes"])
                order = [rng.sample(labels, len(labels)) for _ in range(ROUNDS)]
                require(row["order"] == order, "different round order")
            if "hashes" in row:
                require(hashes.setdefault(k, row["hashes"]) == row["hashes"], "data")
            starts[i, k] = result
        except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as e:
            problems.append(f"{i} {k} {e}")
            starts[i, k] = dict(unresolved=str(e))
    if observed != expected:
        problems.append("start order or membership differs from manifest")
    rows = []
    # Keep the first cell's real-filter instance in the deduplicated diagnostic.
    included = set(blocks[0])
    for k in cases:
        if k not in included:
            continue
        attempts = []
        for i in range(1, 4):
            if (i, k) not in starts:
                problems.append(f"missing {i} {k}")
            attempts.append(starts.get((i, k), dict(unresolved="missing")))
        out = dict(cases[k], starts=attempts)
        for key in ("strict", "sensitivity"):
            out[key] = direction(attempts, key)
        out["retirement_screen"] = "retain"
        if out["strict"]["hit"] and all(
            s.get("retirement", {}).get("eligible") for s in attempts
        ):
            bound = max(s["retirement"]["bound"] for s in attempts)
            out["retirement_screen"] = "routine" if bound <= 1.02 else "needs evidence"
        rows.append(out)
    strict = summarize(device, rows, "strict")
    final = manifest["mode"] == "final"
    return dict(
        strict=strict,
        sensitivity=summarize(device, rows, "sensitivity"),
        problems=problems,
        passed=final and not problems and strict["meets_thresholds"],
        rows=rows,
    )


def score(manifest, sha, records, devices=DEVICES):
    require(digest(sha), "manifest hash")
    require(manifest["mode"] in ("development", "final"), "mode")
    cases = design(manifest)
    by_device = defaultdict(list)
    for rec in records:
        require(rec["device"] in devices, "unexpected device")
        by_device[rec["device"]].append(rec)
    hashes = {}
    return {
        d: device_score(manifest, sha, d, cases, by_device[d], hashes) for d in devices
    }


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def read(paths):
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as file:
            for line in file:
                yield json.loads(line, object_pairs_hook=unique)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--device", choices=DEVICES)
    args = parser.parse_args()
    data = args.manifest.read_bytes()
    result = score(
        json.loads(data, object_pairs_hook=unique),
        hashlib.sha256(data).hexdigest(),
        read(args.archives),
        (args.device,) if args.device else DEVICES,
    )
    print(json.dumps(result, allow_nan=False))
    raise SystemExit(int(not all(d["passed"] for d in result.values())))
