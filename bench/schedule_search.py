"""Replay schedule choices offline. Never infer legality or launch kernels here.

Use the same axes and guards for exhaustive and bounded runs. Comparing winners
under independent evaluation then isolates pruning within that declared space.
An absent transformation cannot be recovered by increasing the beam width.
"""

import math
from itertools import combinations

from bench.schedule_resources import integer

NATIVE_STATES = (
    "eligible",
    "illegal",
    "not_representable",
    "not_compiled",
    "refused",  # planner budget or shortlist filter, reason recorded in told
    "over_budget",
)


def native_candidates(candidates, *, force=None, score=None, limit=None):
    """Replay one native case and level, without constructing or running variants.

    Only the producer decides eligibility. Keep native order unless a score
    callback is supplied. Lower scores come first, ties retain native order,
    and unknown scores (None) come last. The optional limit caps the result.
    Force resolves a single eligible name without invoking the score callback.
    """
    if limit is not None and (not integer(limit) or limit < 1):
        raise ValueError("limit must be a positive integer or None")
    eligible = {}
    for row in candidates:
        if not isinstance(row, dict) or row.get("state") not in NATIVE_STATES:
            raise ValueError("invalid native candidate state")
        name = row.get("name")
        if name == "" and row["state"] == "not_representable" and row.get("reason"):
            continue  # compose::plans has no name when no plan can be made
        if not isinstance(name, str) or not name.strip():
            raise ValueError("missing native candidate name")
        if row["state"] == "eligible":
            if name in eligible:
                raise ValueError(f"duplicate eligible name: {name}")
            eligible[name] = row
    if force is not None:
        if not isinstance(force, str) or force not in eligible:
            raise ValueError(f"no eligible candidate named {force!r}")
        return [eligible[force]]
    rows = list(eligible.values())
    if score is not None:

        def rank(row):
            cost = score(row)
            if cost is None:
                return math.inf
            if type(cost) not in (int, float) or not math.isfinite(cost):
                raise ValueError("expected finite score or None")
            return cost

        rows.sort(key=rank)
    return rows[:limit]


def _trim(ranked, width, family, cliffs):
    """Keep the cheapest candidate, then new families, then boundary neighbors."""
    keep = {0}
    if family is not None:
        seen = set()
        for i, choice in enumerate(ranked):
            if len(keep) == width:
                break
            key = family(choice)
            if key not in seen:
                seen.add(key)
                keep.add(i)

    for axis, limits in cliffs.items():
        if axis not in ranked[0] or len(keep) == width:
            continue
        # Re-evaluate the closest available values after legality checks.
        first = {}
        for i, choice in enumerate(ranked):
            first.setdefault(choice[axis], i)
        for limit in limits:
            low = max((x for x in first if x <= limit), default=None)
            high = min((x for x in first if x > limit), default=None)
            for value in (low, high):
                if value is not None and len(keep) < width:
                    keep.add(first[value])

    for i in range(len(ranked)):
        if len(keep) == width:
            break
        keep.add(i)
    return [ranked[i] for i in sorted(keep)]


def search(axes, score, *, legal, width=None, family=None, canonical=None, cliffs=None):
    """Return complete schedules in increasing score order with stable ties.

    axes maps each decision to ordered hashable alternatives. Callbacks see
    nonempty prefixes as dicts. legal must reject only impossible prefixes
    and must verify all constraints at completion. canonical may merge prefixes
    only when their legal continuations and costs are equivalent. family is a
    weaker diversity key that never declares two candidates equivalent.

    width=None enumerates every distinct legal completion. A positive width
    caps retained prefixes per level, so at most width * sum(axis sizes) are
    scored. This heuristic may prune all viable completions. An empty result
    does not establish infeasibility. cliffs maps numeric axes to inclusive
    thresholds, e.g. {"tile": [last_tile_with_two_resident_groups]}.
    """
    if not axes:
        raise ValueError("declare at least one decision")
    if width is not None and (not integer(width) or width < 1):
        raise ValueError("width must be a positive integer or None")
    limits = {name: tuple(values) for name, values in (cliffs or {}).items()}
    if not limits.keys() <= axes.keys():
        raise ValueError("unknown cliff axis")
    beam = [{}]
    for name, values in axes.items():
        choices = tuple(dict.fromkeys(values))
        if name in limits and not all(math.isfinite(x) for x in choices + limits[name]):
            raise ValueError("cliff values and thresholds must be finite")
        layer = []
        seen = set()
        for prefix in beam:
            for value in choices:
                candidate = {**prefix, name: value}
                if not legal(candidate):
                    continue
                if canonical is not None:
                    key = canonical(candidate)
                    if key in seen:
                        continue
                    seen.add(key)
                cost = score(candidate)
                if not math.isfinite(cost):
                    raise ValueError("exclude invalid schedules and use finite costs")
                layer.append((cost, candidate))
        layer.sort(key=lambda pair: pair[0])
        beam = [candidate for _, candidate in layer]
        if not beam:
            break
        if width is not None and len(beam) > width:
            beam = _trim(beam, width, family, limits)
    return beam


def retention(
    candidates,
    *,
    fallback,
    width,
    structure=lambda row: (),
    pressure=None,
    score=None,
    policy="greedy",
):
    """Compare bounded coverage with exact subsets of a native enumeration.

    Keep the eligible fallback. Each hashable feature from structure(row)
    and each distinct pressure value targeted below counts once. Maximize
    coverage greedily or exactly, breaking ties by score then native order.
    Supply integer pressure fields in the same scope and units across plans.
    For each field target the minimum and closest observations on both sides
    of each inclusive threshold. Unknown values earn no coverage but never
    cause rejection. Thresholds are soft boundaries, not feasibility tests.

    This bounds the number retained for evaluation, not native planning cost.
    Use policy="rank" for a score-only baseline. Pass the
    retained names to schedule_experiment.compare with fresh evaluations
    to measure time loss separately from feature coverage.
    """
    if not integer(width) or width < 1:
        raise ValueError("width must be a positive integer")
    rows = native_candidates(candidates, score=score)
    names = [row["name"] for row in rows]
    if fallback not in names:
        raise ValueError("need an eligible fallback")
    features = {
        row["name"]: {("structure", key) for key in structure(row)} for row in rows
    }
    for field, thresholds in (pressure or {}).items():
        by_value = {}
        for row in rows:
            value = row.get(field)
            if value is not None:
                if not integer(value) or value < 0:
                    raise ValueError(f"invalid {field}")
                by_value.setdefault(value, []).append(row["name"])
        targets = {min(by_value, default=None)}
        for bound in thresholds:
            if not integer(bound) or bound < 0:
                raise ValueError("need nonnegative integer thresholds")
            targets.add(max((v for v in by_value if v <= bound), default=None))
            targets.add(min((v for v in by_value if v > bound), default=None))
        for value in targets - {None}:
            for name in by_value[value]:
                features[name].add(("pressure", field, value))

    names.remove(fallback)
    slots = min(width - 1, len(names))
    subsets = math.comb(len(names), slots)

    def covered(extra):
        return features[fallback].union(*(features[name] for name in extra))

    if policy == "rank":
        extra = names[:slots]
    elif policy == "exact":
        if subsets > 100_000:
            raise ValueError("exact coverage restricted to 100000 subsets")
        extra = max(combinations(names, slots), key=lambda s: len(covered(s)))
    elif policy == "greedy":
        extra = []
        seen = features[fallback].copy()
        for _ in range(slots):
            choice = max(names, key=lambda n: len(features[n] - seen))
            names.remove(choice)
            seen.update(features[choice])
            extra.append(choice)
    else:
        raise ValueError("invalid retention policy")
    return {
        "retained": [fallback, *extra],
        "available": len(set().union(*features.values())),
        "covered": len(covered(extra)),
        "subsets": subsets,
    }
