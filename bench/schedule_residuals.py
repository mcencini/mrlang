"""Diagnose score bias on the compact #412 development archives.

python -m bench.schedule_residuals bench/schedule_data/schedules-192.jsonl.gz

Each candidate contributes log2(median observed ms / predicted ms). A positive
contrast means the first group is slower relative to its prediction than the
second. Within each matched stratum take the difference of the group medians,
then the median across strata in a row, then across rows. The reported factors
are powers of two of those final log values. A wide enumeration gets one vote.

All timed, correct generated routes qualify regardless of peak. These are
descriptive associations. Traversal widths, work and launch counts may differ.
No inference about registers, spills or cache hits from names or logical bytes.
Keep the overlapping whole and partial exports separate.
"""

import argparse
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from statistics import median


def _positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def _error(c, wrong, skipped):
    estimate = c.get("predicted_s")
    rounds = c.get("round_ms")
    off = c.get("off")
    if c["state"] != "eligible":
        skipped["unavailable"] += 1
    elif c["name"] in wrong or type(off) not in (int, float) or not 0 <= off < 2e-6:
        skipped["wrong_or_unverified"] += 1
    elif "predicted_by" in c:  # The older 256 export includes cross-build scores.
        skipped["external_score"] += 1
    elif not _positive(estimate):
        skipped["no_score"] += 1
    elif not isinstance(rounds, list) or not rounds or not all(map(_positive, rounds)):
        skipped["bad_samples"] += 1
    else:
        return math.log2(median(rounds)) - math.log2(estimate) - math.log2(1000)
    return None


def _contrasts(errors, skipped):
    # compose.h name_of encodes the pass sequence. The last field describes
    # the traversal and width. Keep form and sequence fixed across traversals.
    plans = defaultdict(lambda: defaultdict(list))
    picks = defaultdict(lambda: defaultdict(list))
    for name, error in errors.items():
        match = re.fullmatch(
            r"(given|short) / (.+) / (launches|planes|images)(?: ([1-9]\d*))?", name
        )
        if not match or (match[3] != "images" and match[4] is None):
            skipped["unparsed_for_contrasts"] += 1
            continue
        form, plan, manner, width = match.groups()
        plans[form, plan][manner].append((int(width) if width else None, error))
        # Compare separate picks with table loads/stores only at equal form,
        # traversal, width and ordered non-pick kinds/axes. The printing
        # compresses repeats and this does not control weight placement.
        separate = "pick" in plan
        attached = "<" in plan or ">" in plan
        kinds = tuple(
            re.findall(r"line\d+|round\d+|inner\d*|matrix|side|turn|fold|copy", plan)
        )
        if kinds and separate != attached:
            picks[form, manner, width, kinds][separate].append(error)

    gaps = defaultdict(list)
    for group in plans.values():
        if "launches" not in group:
            continue
        launches = group["launches"]
        if len(launches) > 1:
            gaps["widest_vs_narrowest_launches"].append(
                max(launches)[1] - min(launches)[1]
            )
        for manner in ("planes", "images"):
            if manner in group:
                gaps[manner + "_vs_launches"].append(
                    median(x for _, x in group[manner]) - median(x for _, x in launches)
                )
    for group in picks.values():
        if len(group) == 2:
            gaps["separate_vs_attached_pick"].append(
                median(group[True]) - median(group[False])
            )
    return {key: median(values) for key, values in gaps.items()}


def report(rows):
    """One file, one run identity and workload size. Never pool across builds."""
    identity = None
    seen = set()
    skipped = Counter()
    values = defaultdict(list)
    used = 0
    for row in rows:
        case = row["case"]
        here = {k: case[k] for k in ("run", "generator", "seed", "size", "coils")}
        if not here["run"].get("build") or (identity is not None and here != identity):
            raise ValueError("missing build or mixed archive")
        identity = here
        key = case["group"], case["ordinal"], case["way"]
        if key in seen:
            raise ValueError(f"duplicate row {key}")
        seen.add(key)
        errors = {}
        for candidate in row["candidates"]:
            error = _error(candidate, row["wrong_results"], skipped)
            if error is not None:
                name = candidate["name"]
                if name in errors:
                    raise ValueError(f"duplicate timed candidate in {key}")
                errors[name] = error
        if errors:
            used += len(errors)
            values["observed_vs_predicted"].append(median(errors.values()))
            for label, gap in _contrasts(errors, skipped).items():
                values[label].append(gap)
        else:
            skipped["empty_rows"] += 1
    return {
        "identity": identity,
        "rows": len(seen),
        "used_candidates": used,
        "skipped": dict(skipped),
        "factors": {
            label: {
                "rows": len(xs),
                "median_factor": 2 ** median(xs),
                "above_one": sum(x > 0 for x in xs),
                "below_one": sum(x < 0 for x in xs),
            }
            for label, xs in values.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="+")
    for path in parser.parse_args().archive:
        with gzip.open(path, "rt", encoding="utf-8") as source:
            result = report(map(json.loads, source))
            print(json.dumps(result, allow_nan=False, sort_keys=True))
