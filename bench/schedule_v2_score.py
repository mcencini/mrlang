"""Recompute the #412 v2 search gates from raw per-start JSONL and a manifest.

    python bench/schedule_v2_score.py MANIFEST ARCHIVE... [--device A40]

Archives (optionally gzipped) are in execution order per device. Each line
describes one id and block (1..3), with device, manifest_sha256 (file bytes),
freeze_sha256, status, contaminated, and reason on timeout/refused/crashed.
Completed starts require the public-call evidence contract in
schedule_v2_score_contract.md. The raw named routes and order are retained.
--named-diagnostic scores archived development-only named measurements with
the old cap; it cannot certify a final campaign.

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
PAGE = 2 << 20
CONTROLS = {"C", "H", "K"}
SCORES = ("strict", "zero_allowance", "sensitivity")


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


def correct(error, limit=2e-6):
    require(number(error) and error < limit, "invalid or incorrect image")


def error_limit(row, case, name):
    if case["suite"] == "core" and 53 <= case["index"] <= 55 and name == "K":
        apart = row["copy_error"]
        require(number(apart) and number(2 * apart), "independent-copy distance")
        return max(2e-6, 2 * apart)
    return 2e-6


def check_route(r, limit=2e-6, *, public=False):
    for key, n in (("ms", ROUNDS), ("errors", ROUNDS + int(public)), ("peak_bytes", 3)):
        require(isinstance(r[key], list) and len(r[key]) == n, f"missing {key}")
    require(all(number(t) and t > 0 for t in r["ms"]), "bad time")
    require(all(integer(p) for p in r["peak_bytes"]), "bad peak")
    require(number(r["max_abs"]), "max absolute error")
    require(isinstance(r["worst"], list) and all(map(integer, r["worst"])), "index")
    for error in r["errors"]:
        correct(error, limit)


def check_order(routes, order):
    require(isinstance(order, list) and len(order) == ROUNDS, "missing round")
    for permutation in order:
        require(names(permutation) == routes.keys(), "incomplete round")


def rounds(routes, order):
    check_order(routes, order)
    for route in routes.values():
        check_route(route)


def plan(value, shots):
    require(isinstance(value, list) and len(value) == shots, "incomplete plan identity")
    require(all(isinstance(x, str) and x.strip() for x in value), "bad plan identity")
    return value


def plan_calls(record, expected, phases):
    require(record.keys() == phases.keys(), "incomplete plan phases")
    for phase, count in phases.items():
        seen = record[phase]
        require(isinstance(seen, list) and len(seen) == count, "incomplete plan calls")
        require(all(p == expected for p in seen), "wrong executed plan")


def public_calls(row, case):
    """Validate the evidence before converting to the public scoring namespace."""
    public = row["public"]  # never fall back to named routes
    named = row["routes"]
    listed, generated = names(row["listed"]), names(row["generated"])
    require(listed == named.keys(), "untimed listed route")
    require(generated == listed - CONTROLS, "generated coverage")
    ways = row["ways"]
    require(isinstance(ways, list), "missing enumerator")
    names([w["name"] for w in ways])
    require(
        all(isinstance(w["state"], str) and w["state"].strip() for w in ways),
        "candidate state",
    )
    require(
        all(
            w["state"] == "eligible"
            or isinstance(w.get("reason"), str)
            and w["reason"].strip()
            for w in ways
        ),
        "missing rejection reason",
    )
    require(
        {w["name"] for w in ways if w["state"] == "eligible"} == generated,
        "eligible comparator omitted",
    )
    check_order(named, row["order"])
    routes = dict(public["routes"])
    require({"C", "H"} <= routes.keys(), "missing ordinary or hand route")
    require(routes.keys() <= listed, "unexpected public route")
    absent = listed - routes.keys()
    aliases = public["aliases"]
    require(
        isinstance(aliases, dict) and aliases.keys() == absent,
        "missing public comparator",
    )
    require(public["refused"].keys() == absent, "unaccounted public refusal")
    for name in absent:
        target = aliases[name]
        require(
            isinstance(public["refused"][name], str)
            and public["refused"][name].strip(),
            "missing alias refusal reason",
        )
        require(
            case["suite"] == "core"
            and 25 <= case["index"] <= 44
            and name.startswith("short / ")
            and target == "given / " + name[8:]
            and target in routes
            and target in generated,
            "invalid public alias",
        )
    expected = row["expected_plans"]
    require(expected.keys() == listed, "missing expected plan identity")
    shots = case.get("shots", 1) if case.get("group") == "motion" else 1
    require(integer(shots) and shots > 0, "shot count")
    for name in listed:
        plan(expected[name], shots)
    for name, target in aliases.items():
        require(expected[name] == expected[target], "alias plan mismatch")
    traces = public["plans"]
    require(traces.keys() == routes.keys(), "missing public plan traces")
    references = public["against"]
    ref_hashes, norms = public["reference_hashes"], public["reference_norms"]
    require(
        ref_hashes.keys() == norms.keys() == {"C", "H"}
        and all(map(digest, ref_hashes.values()))
        and all(map(number, norms.values())),
        "reference evidence",
    )
    if case["suite"] == "composition":
        require(
            ref_hashes["C"] == ref_hashes["H"] and norms["C"] == norms["H"],
            "different independent composition references",
        )
    require(references.keys() == routes.keys(), "missing public references")
    # C operates on the first encoding, all other routes on the second.
    # For compositions both keys point to the same independent reference.
    for name, route in routes.items():
        require(
            references[name] == ("C" if name == "C" else "H"),
            "wrong reference assignment",
        )
        check_route(route, error_limit(row, case, name), public=True)
        if norms[references[name]] == 0:
            require(
                route["max_abs"] == 0 and not any(route["errors"]),
                "nonzero zero-reference output",
            )
        plan_calls(
            traces[name], expected[name], {"peak": 3, "warm": 2, "rounds": ROUNDS}
        )
    check_order(routes, public["order"])
    # Actual operand storage pointers, not merely equal content hashes.
    storage = row["storage"]
    require(
        isinstance(storage, dict)
        and storage
        and all(integer(v) and v > 0 for v in storage.values()),
        "storage identities",
    )
    require(public["storage"].keys() == routes.keys(), "missing route storage")
    require(
        all(v == storage for v in public["storage"].values()), "different route storage"
    )
    require(names(public["setup_order"]) == routes.keys(), "missing setup order")
    require(
        row["addresses_mod_2mib"] == {k: v % PAGE for k, v in storage.items()},
        "storage alignment",
    )
    resident = public["resident_bytes"]
    require(
        resident.keys() == routes.keys() and all(map(integer, resident.values())),
        "resident table evidence",
    )
    require(integer(row["baseline_bytes"]), "missing memory baseline")
    # Single shot normal is scored with its measured whole-normal memory, not
    # the out-of-place diagnostic peak. Whole ShotSense calls already include it.
    shot_normal = case["suite"] == "core" and case["index"] in (35, 38, 41, 44)
    if shot_normal:
        require(isinstance(row["spends"], bool), "missing resolved in-place predicate")
        in_place = row["in_place"]
        require(
            routes.keys() <= in_place.keys() <= listed, "incomplete in-place evidence"
        )
        for name, r in in_place.items():
            require(
                isinstance(r["peak_bytes"], list)
                and len(r["peak_bytes"]) == 3
                and all(map(integer, r["peak_bytes"])),
                "invalid in-place peak",
            )
            require(
                isinstance(r["errors"], list) and len(r["errors"]) == 3,
                "missing in-place output errors",
            )
            for error in r["errors"]:
                correct(error)
            plan_calls(r["plans"], expected[name], {"peak": 3})
        routes = {
            name: r | dict(peak_bytes=in_place[name]["peak_bytes"])
            for name, r in routes.items()
        }
    for name in routes:
        # Resident bytes are disclosed separately, but not subtracted. They
        # must be included in the live peak on the same measurement baseline.
        require(
            resident[name] <= min(routes[name]["peak_bytes"]), "resident exceeds peak"
        )
    rule = row["rules"]
    if rule is not None:
        require(rule in generated, "bad rules route")
        rule = aliases.get(rule, rule)
        require(rule in routes, "lost rules route")
    else:
        require(
            isinstance(row["rules_absent_reason"], str)
            and row["rules_absent_reason"].strip()
            and row["rules_structurally_absent"] is True,
            "missing rules",
        )
    first, watched = row["first"], row["watched"]
    correct(row["warm_error"])
    if norms["C"] == 0:
        require(
            row["first_error"] == row["warm_error"] == 0
            and row["first_max_abs"] == 0
            and row["warm_max_abs"] == 0,
            "nonzero zero-reference ordinary output",
        )
    require(first["plan"] == expected["C"], "first choice changed")
    plan(watched["plan"], shots)  # may differ, never used to replace C
    correct(watched["error"])
    if norms["C"] == 0:
        require(
            watched["error"] == watched["max_abs"] == 0, "nonzero zero-reference replay"
        )
    require(watched["hashes"] == row["hashes"], "different watched input")
    require(
        watched["cold_state"] in ("fresh_process", "equivalent_initial_state")
        and watched["wisdom_empty"] is True,
        "watched replay not cold",
    )
    require(
        first["polled"] is False and watched["polled"] is True, "cold instrumentation"
    )
    require(all(integer(x["driver_peak_bytes"]) for x in (first, watched)), "cold peak")
    require(
        row["cold_peak_bytes"]
        == max(first["driver_peak_bytes"], watched["driver_peak_bytes"]),
        "cold maximum",
    )
    elapsed = row["scored_elapsed_s"]
    require(
        number(public["elapsed_s"])
        and public["elapsed_s"] > 0
        and number(row["first_s"])
        and number(elapsed)
        and elapsed >= row["first_s"] + public["elapsed_s"],
        "public elapsed missing",
    )
    return routes, routes.keys() - CONTROLS, rule, elapsed, resident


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


def public_budget(row):
    """Check producer arithmetic independently; a clean exceedance is a miss."""
    public = row["public"]
    routes = public["routes"]
    require(
        row["instrumented"] is True and row["inputs_unchanged"] is True,
        "missing instrumented immutable operands",
    )
    require(public["contradictions"] == {}, "execution contradiction")
    verified = public["verified"]
    require(verified.keys() == routes.keys(), "missing execution witness")
    for witness in verified.values():
        require(
            witness["by"] in ("a second copy", "each shot alone")
            and isinstance(witness["counted"], bool)
            and integer(witness["launches"])
            and witness["launches"] > 0
            and witness["agrees"] is True,
            "invalid execution witness",
        )
    limit = row["device_limit_bytes"]
    watched = row["watched"]
    require(
        all(
            map(
                integer,
                (
                    row["card_bytes"],
                    row["baseline_bytes"],
                    watched["baseline_bytes"],
                    watched["limit_bytes"],
                ),
            )
        )
        and row["card_bytes"] - row["baseline_bytes"] == limit
        and row["card_bytes"] - watched["baseline_bytes"] == watched["limit_bytes"]
        and watched["limit_bytes"] > 0,
        "inconsistent device capacity",
    )
    terms = [
        row[k]
        for k in ("shared_tables_and_code_bytes", "fft_plans_bytes", "blas_work_bytes")
    ]
    require(all(map(integer, terms)), "invalid shared allocation")
    shared = sum(terms)
    kept = public["kept"]
    require(kept.keys() == routes.keys(), "missing route allocation evidence")
    in_place = row.get("in_place", {})
    account = {}
    raw_peaks = []
    for name in routes:
        own = [kept[name][k] for k in ("beside", "library_work")]
        require(all(map(integer, own)), "invalid route allocation")
        for suffix, record in (("", routes[name]), (", in place", in_place.get(name))):
            if record is None:
                continue
            peak = max(record["peak_bytes"])
            require(integer(peak) and peak >= sum(own), "invalid raw allocation")
            account[name + suffix] = peak - sum(own) + shared
            raw_peaks.append(peak)
    for name in in_place.keys() - routes.keys():
        raw_peaks.append(max(in_place[name]["peak_bytes"]))
    reported = row["account"]
    require(
        reported.keys() == account.keys()
        and all(map(integer, reported.values()))
        and reported == account,
        "inconsistent aggregate allocation",
    )
    highest = row["highest"]
    high = max(account.values())
    first_peak = row["first"]["driver_peak_bytes"]
    require(
        integer(highest["bytes"])
        and highest["bytes"] == high
        and account.get(highest["route"]) == high
        and highest["cold"] == {"first": first_peak},
        "inconsistent highest allocation",
    )
    require(
        row["over_the_hard_limit"] is (max(high, first_peak) > limit),
        "inconsistent producer hard limit flag",
    )
    return (
        max(high, row["cold_peak_bytes"], *raw_peaks) <= limit
        and watched["driver_peak_bytes"] <= watched["limit_bytes"]
    )


def start(row, case, *, named_diagnostic=False):
    """Score one process. Missing evidence is distinct from a resolved miss."""
    require(row["contaminated"] is False, "contaminated")
    if row["status"] in ("timeout", "refused", "crashed"):
        require(isinstance(row["reason"], str) and row["reason"].strip(), "no reason")
        for key in ("first_error", "warm_error"):
            if key in row:
                correct(row[key])
        for route_set in (
            row.get("routes", {}),
            row.get("public", {}).get("routes", {}),
            row.get("in_place", {}),
        ):
            for name, route in route_set.items():
                for error in route.get("errors", []):
                    correct(error, error_limit(row, case, name))
        return dict(miss=row["status"], reason=row["reason"])
    require(row["status"] == "ok", "unknown status")
    hashes = row["hashes"]
    require(hashes and all(map(digest, hashes.values())), "tensor digest")
    correct(row["first_error"])
    if case["suite"] == "core" and 50 <= case["index"] <= 55:
        require(number(row["copy_error"]), "independent-copy distance")
    if named_diagnostic:
        routes = row["routes"]
        generated = names(row["generated"])
        require(generated == routes.keys() - CONTROLS, "generated coverage")
        require(
            generated <= names(row["listed"]) <= routes.keys(), "untimed listed route"
        )
        rounds(routes, row["order"])
        rules, elapsed, resident = row["rules"], row["elapsed_s"], {}
    else:
        routes, generated, rules, elapsed, resident = public_calls(row, case)
    require({"C", "H"} <= routes.keys(), "missing ordinary or hand route")
    if "K" not in routes:
        require(row["kernels_absent_reason"].strip(), "missing separate kernels")
        if not named_diagnostic:
            require(
                row["kernels_structurally_absent"] is True,
                "missing runnable separate kernels",
            )
    peaks = {k: median(r["peak_bytes"]) for k, r in routes.items()}
    if rules is None:
        require(row["rules_absent_reason"].strip(), "missing rules")
    else:
        require(rules in generated, "bad rules route")
    zero_cap = max(peaks["H"], peaks.get(rules, 0))
    cap = zero_cap if named_diagnostic else zero_cap + PAGE
    limit, cold = row["device_limit_bytes"], row["cold_peak_bytes"]
    require(integer(limit) and limit > 0 and integer(cold), "device budget")
    first = row["first_s"]
    require(number(elapsed) and number(first) and 0 < first <= elapsed, "clock")
    budget = (
        max(cold, *(max(r["peak_bytes"]) for r in routes.values())) <= limit
        if named_diagnostic
        else public_budget(row)
    )
    valid = elapsed <= 180 and budget
    strict = comparison(routes, peaks, cap, generated, valid)
    out = dict(
        strict=strict,
        zero_allowance=comparison(routes, peaks, zero_cap, generated, valid),
        sensitivity=comparison(routes, peaks, zero_cap * 101 // 100, generated, valid),
        cap=cap,
        zero_cap=zero_cap,
        resident_bytes=resident,
        scored_elapsed_s=elapsed,
        timed_out=elapsed > 180,
        budget=budget,
        peak_spread=[k for k, r in routes.items() if len(set(r["peak_bytes"])) > 1],
        mad_ms={k: mad(r["ms"]) for k, r in routes.items()},
    )
    if row.get("retirement") is not None:
        try:
            # Do not relax the retirement memory limit.
            out["retirement"] = retirement(row, strict["B_ms"], zero_cap)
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


def device_score(manifest, sha, device, cases, records, hashes, named_diagnostic):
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
            require(1 <= i <= len(blocks) and k in blocks[i - 1], "unexpected start")
            require(row["manifest_sha256"] == sha, "wrong manifest")
            require(row["freeze_sha256"] == manifest["freeze_sha256"], "wrong freeze")
            result = start(row, cases[k], named_diagnostic=named_diagnostic)
            if row["status"] == "ok":
                rng = random.Random(manifest["order_seeds"][device][i - 1][k])
                labels = sorted(row["routes"])
                order = [rng.sample(labels, len(labels)) for _ in range(ROUNDS)]
                require(row["order"] == order, "different round order")
                if not named_diagnostic:
                    rng = random.Random(manifest["order_seeds"][device][i - 1][k] ^ 2)
                    labels = sorted(row["public"]["routes"])
                    order = [rng.sample(labels, len(labels)) for _ in range(ROUNDS)]
                    require(
                        row["public"]["order"] == order, "different public round order"
                    )
            if "hashes" in row:
                require(hashes.setdefault(k, row["hashes"]) == row["hashes"], "data")
            starts[i, k] = result
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            ArithmeticError,
            IndexError,
        ) as e:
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
        for key in SCORES:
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
        zero_allowance=summarize(device, rows, "zero_allowance"),
        sensitivity=summarize(device, rows, "sensitivity"),
        evidence_mode="named-diagnostic" if named_diagnostic else "public",
        problems=problems,
        passed=final and not problems and strict["meets_thresholds"],
        rows=rows,
    )


def score(manifest, sha, records, devices=DEVICES, *, named_diagnostic=False):
    require(digest(sha), "manifest hash")
    require(manifest["mode"] in ("development", "final"), "mode")
    require(
        not named_diagnostic or manifest["mode"] == "development",
        "named diagnostics forbidden for final manifest",
    )
    cases = design(manifest)
    by_device = defaultdict(list)
    for rec in records:
        require(rec["device"] in devices, "unexpected device")
        by_device[rec["device"]].append(rec)
    hashes = {}
    return {
        d: device_score(manifest, sha, d, cases, by_device[d], hashes, named_diagnostic)
        for d in devices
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
    parser.add_argument("--named-diagnostic", action="store_true")
    args = parser.parse_args()
    data = args.manifest.read_bytes()
    result = score(
        json.loads(data, object_pairs_hook=unique),
        hashlib.sha256(data).hexdigest(),
        read(args.archives),
        (args.device,) if args.device else DEVICES,
        named_diagnostic=args.named_diagnostic,
    )
    print(json.dumps(result, allow_nan=False))
    raise SystemExit(int(not all(d["passed"] for d in result.values())))
