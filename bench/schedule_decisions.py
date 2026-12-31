"""Replay candidate filtering and measured choices in the A40 development archive.

This only calls the CPU selection rules. It never binds or executes a plan.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from bench.schedule_device_trace import rows
from bench.schedule_resources import integer
from bench.schedule_trace import decision
from bench.schedule_trial_pairs import key


def _index(entries):
    table = {c["name"]: c for c in entries}
    if len(table) != len(entries):
        raise ValueError("ambiguous candidate name")
    return table


def _passes(row, candidates, policy, counts):
    cap = row["memory_limit_of_the_choice"]
    if not integer(cap) or cap < 0:
        raise ValueError("missing workspace limit")
    ways = _index(row["ways"])
    fields = ("work_bytes", "moved_bytes", "launches")
    seen = set()
    costs = {}
    for name, c in candidates.items():
        if name == "kernels":
            # The separate route can acquire private storage after the
            # pass filter runs. Keep its actual trial charge.
            if c["work_bytes"] > cap:
                counts["kernels above pass limit"] += 1
            continue
        label = key(name)
        if label not in ways or label in seen:
            raise ValueError("unmatched or ambiguous pass")
        seen.add(label)
        w = ways[label]
        if c["state"] == "not_representable":
            if w["state"] != "not_compiled" or w["reason"] != c["reason"]:
                raise ValueError("different enumeration refusal")
            counts["structural refusals"] += 1
            continue
        if w["state"] != "eligible" or any(w[k] != c[k] for k in fields):
            raise ValueError("different pass accounting")
        # Use the raw forced prediction here. The cost in told already
        # includes a preference for a different sequence of passes.
        if w["work_bytes"] <= cap:
            costs[name] = w["predicted_s"]
        elif (c["state"], c["reason"]) != ("refused", "over the limit of memory"):
            raise ValueError("unexplained workspace exclusion")
        else:
            counts["workspace refusals"] += 1

    # _every_way suppresses duplicate forms. Verify each extra runnable
    # name with its full recorded plan fingerprint before discounting it.
    plans = row["expected_plans"]
    for label, w in ways.items():
        if label in seen or w["state"] != "eligible":
            continue
        alias = label.replace("given / ", "short / ", 1)
        if (
            alias not in seen
            or ways[alias]["state"] != "eligible"
            or any(w[k] != ways[alias][k] for k in fields)
            or not plans[label]
            or plans[alias] != plans[label]
        ):
            raise ValueError("independent named route missing from trace")
        counts["duplicate forms"] += 1

    leading = policy.leading(costs)
    if leading != [n for n in row["shortlist"] if n != "kernels"]:
        raise ValueError("different leading plans")
    for n in costs.keys() - set(leading):
        c = candidates[n]
        if (c["state"], c["reason"]) != ("refused", "not among the first"):
            raise ValueError("unexplained ranking exclusion")
        counts["ranking refusals"] += 1


def replay(row, policy):
    told = row["told"]
    if any(told[k] != row[k] for k in ("trial_ms", "decision", "selected")):
        raise ValueError("trace disagrees with runner")
    times = told["trial_ms"]
    order = row["shortlist"]
    if told["decision"] is None:
        # A separate public call can have a list of hypothetical passes.
        if times or order or row["ways"] or row["selected"] is not None:
            raise ValueError("inconsistent absent decision")
        return Counter({"no pass decision": 1})
    if told["decision"] not in ("trial", "memory") or not times:
        raise ValueError("expected measured decision")
    decision(told)
    counts = Counter()
    candidates = _index(told["candidates"])
    if order:
        eligible = {n for n, c in candidates.items() if c["state"] == "eligible"}
        if len(order) != len(eligible) or set(order) != eligible:
            raise ValueError("inconsistent shortlist")
        _passes(row, candidates, policy, counts)
        near = policy.near({n: candidates[n]["predicted_s"] for n in order})
        if near != list(times):
            raise ValueError("different first trial order")
        counts["shortlists replayed"] += 1
        counts["excluded by near"] += len(order) - len(near)
    elif "launches_of_shots" in row and row["memory_limit_of_the_choice"] is None:
        counts["shot shortlist unknown"] += 1
    else:
        raise ValueError("missing shortlist")

    # Above MANY a preliminary timing may survive in trial_ms without
    # entering the final comparison. Replay the full table separately.
    names = list(times)
    held = tuple(candidates[n]["work_bytes"] for n in names)
    win = names[policy.extension().taken(tuple(times.values()), held)]
    if win != row["selected"]:
        raise ValueError("full timing table chose a different winner")
    if (win != min(times, key=times.get)) != (row["decision"] == "memory"):
        raise ValueError("different memory preference")
    counts["full table matches"] += 1
    counts["memory choices"] += int(row["decision"] == "memory")
    if len(times) > policy.MANY:
        counts["final subset unknown"] += 1
    return counts


def audit(records, policy):
    counts = Counter()
    for r in records:
        try:
            counts.update(replay(r, policy))
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{r['id']} start {r['block']}: {exc}") from exc
    return counts


if __name__ == "__main__":
    from mrlang import _choices

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(rows(parser.parse_args().folder), _choices), indent=2))
