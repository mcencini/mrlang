"""Offline AOT portfolio experiment. No planner, compilation or device queries.

Each row is one equally weighted workload/device profile. Columns identify the
same generated variants across rows. The caller supplies legality-filtered
costs, with None or absent for unknown and +inf for infeasible. A finite value
must be positive. Losses are relative to the best *known* legal variant per
row, including variants too expensive to ship. Missing data can hide winners.
"""

import math
from itertools import combinations

from bench.schedule_resources import integer


def _number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _prepare(costs):
    if not costs:
        raise ValueError("need at least one profile")
    names = set()
    rows = {}
    for profile, row in costs.items():
        rows[profile] = {}
        for name, value in row.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("variant IDs must be nonempty strings")
            names.add(name)
            if value is None or value == math.inf:
                continue
            if not _number(value) or value == 0:
                raise ValueError("expected positive cost, None or +inf")
            rows[profile][name] = value
    return names, rows


def stress(costs, portfolio, *, relative=0.1):
    """Worst loss when each known cost may change by a relative fraction.

    Only an omitted variant can beat the shipped minimum. Raise all shipped
    costs and lower all omitted costs together to attain the bound.
    """
    names, rows = _prepare(costs)
    if not _number(relative) or relative >= 1:
        raise ValueError("relative must be in [0, 1)")
    chosen = set(portfolio)
    if not chosen <= names:
        raise ValueError("unknown variant")
    losses = {}
    for profile, row in rows.items():
        inside = chosen & row.keys()
        if not inside:
            raise ValueError(f"no known eligible variant for {profile}")
        kept = min(row[key] for key in inside)
        outside = min((row[key] for key in row.keys() - chosen), default=math.inf)
        ratio = kept / outside * ((1 + relative) / (1 - relative))
        losses[profile] = max(0.0, ratio - 1)
    return losses


def select(
    costs,
    *,
    fallback,
    max_variants,
    sizes=None,
    max_bytes=None,
    builds=None,
    max_build_ms=None,
    tail=0.25,
    exhaustive=False,
):
    """Minimize mean fractional loss + tail times worst fractional loss.

    Always include the fallback. Greedy forward selection is deterministic
    but can miss complementary variants. Use exhaustive=True for small oracles.
    Budgets count additive incremental costs, including the fallback. Omitted
    accounting tables give unknown totals and cannot enforce a corresponding cap.
    """
    names, rows = _prepare(costs)
    if not integer(max_variants) or max_variants < 1 or not _number(tail):
        raise ValueError("need a positive integer variant limit and nonnegative tail")
    if any(fallback not in row for row in rows.values()):
        raise ValueError("fallback must be known and feasible for every profile")
    for table, cap in ((sizes, max_bytes), (builds, max_build_ms)):
        if cap is not None and (table is None or not _number(cap)):
            raise ValueError("need a resource table and a nonnegative budget")
        if table is not None and any(not _number(table.get(key)) for key in names):
            raise ValueError("resource costs must be complete, finite and nonnegative")
    if sizes is not None and any(not integer(sizes[key]) for key in names):
        raise ValueError("sizes must be integer bytes")

    oracle = {profile: min(row.values()) for profile, row in rows.items()}
    options = sorted(names - {fallback})
    limit = min(max_variants - 1, len(options))
    if exhaustive:
        count = 0
        for k in range(limit + 1):
            count += math.comb(len(options), k)
            if count > 100_000:
                raise ValueError("exhaustive search restricted to 100000 portfolios")

    def evaluate(chosen):
        size = None if sizes is None else sum(sizes[key] for key in chosen)
        build = None if builds is None else math.fsum(builds[key] for key in chosen)
        if max_bytes is not None and size > max_bytes:
            return None
        if max_build_ms is not None and build > max_build_ms:
            return None
        losses = {
            p: min(row.get(key, math.inf) for key in chosen) / oracle[p] - 1
            for p, row in rows.items()
        }
        mean = math.fsum(losses.values()) / len(losses)
        worst = max(losses.values())
        return {
            "portfolio": chosen,
            "losses": losses,
            "mean_loss": mean,
            "worst_loss": worst,
            "objective": mean + tail * worst,
            "bytes": size,
            "build_ms": build,
        }

    def rank(result):
        return (
            result["objective"],
            result["bytes"],
            result["build_ms"],
            len(result["portfolio"]),
            result["portfolio"],
        )

    best = evaluate([fallback])
    if best is None:
        raise ValueError("fallback exceeds budget")
    for k in range(1, limit + 1):
        previous = best
        if exhaustive:
            candidates = ([fallback, *extra] for extra in combinations(options, k))
        else:
            fixed = previous["portfolio"]
            candidates = (fixed + [key] for key in options if key not in fixed)
        for candidate in candidates:
            result = evaluate(candidate)
            if result is not None and rank(result) < rank(best):
                best = result
        if not exhaustive and best is previous:
            break
    best["unknown"] = {
        p: sorted(k for k in names if row.get(k) is None) for p, row in costs.items()
    }
    return best
