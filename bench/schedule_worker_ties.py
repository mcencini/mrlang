"""Offline four-worker traversal choices without any online timing.

python -m bench.schedule_worker_ties
"""

import json

from bench.schedule_regret import _median
from bench.schedule_resources import integer
from bench.schedule_score import DATA
from bench.schedule_trial_order import compare, read
from bench.schedule_way_score import identity, prepare, vector
from bench.schedule_worker_control import MODES
from bench.schedule_worker_control import read as control


def pick(first, plans, case, *, match_team=True, spare_bytes=0):
    """Consider only another execution of the same eligible named plan."""
    if spare_bytes is not None and (not integer(spare_bytes) or spare_bytes < 0):
        raise ValueError("invalid spare workspace")
    workers = case["threads"]
    if not integer(workers) or workers != 4:
        raise ValueError("expected four workers")
    plan, _, way = first.rpartition(" / ")
    other = plan + " / parts"
    if first not in plans:
        raise ValueError("missing baseline")
    if way != "strips" or other not in plans:
        return first
    for name in (first, other):
        meta = plans[name]
        vector(dict(meta, name=name), case["input"][-3:])
        if (
            meta.get("state", "eligible") != "eligible"
            or not 0 <= meta["image_error"] < 2e-5
        ):
            raise ValueError("invalid image")
    base, candidate = plans[first], plans[other]
    if any(
        base[k] != candidate[k] for k in ("parts", "passes", "launches", "moved_bytes")
    ):
        raise ValueError("changed plan metadata")
    if match_team and base["parts"] != workers:
        return first
    if (
        spare_bytes is not None
        and candidate["work_bytes"] - base["work_bytes"] > spare_bytes
    ):
        return first
    return other


def replay(rows, **options):
    if not rows or len({r["case"]["seed"] for r in rows}) != len(rows):
        raise ValueError("expected unique products")
    changed = {}
    within = before = 0
    for row in rows:
        case, plans = row["case"], row["candidates"]
        seed = case["seed"]
        base = row["shortlist"][0]
        name = pick(base, plans, case, **options)
        samples = row["evaluation_ms"]
        if set(samples) != set(plans) or any(len(v) != 11 for v in samples.values()):
            raise ValueError("incomplete evaluation")
        times = {n: _median(v) for n, v in samples.items()}
        limit = 1.05 * min(times.values())
        within += times[name] <= limit
        before += times[base] <= limit
        if name != base:
            item = dict(
                ratio=times[name] / times[base],
                saved_ms=times[base] - times[name],
                extra_bytes=plans[name]["work_bytes"] - plans[base]["work_bytes"],
                wins=sum(
                    a < b for a, b in zip(samples[name], samples[base], strict=True)
                ),
            )
            if "automatic" in row:
                auto = row["automatic"]
                if len(auto["ms"]) != 11 or not 0 <= auto["image_error"] < 2e-5:
                    raise ValueError("invalid automatic control")
                item["vs_automatic"] = times[name] / _median(auto["ms"])
            changed[seed] = item
    return dict(
        products=len(rows),
        before=before,
        within=within,
        harms=sum(r["ratio"] > 1.05 for r in changed.values()),
        saved_40_ms=40 * sum(r["saved_ms"] for r in changed.values()),
        changed=changed,
    )


def named():
    # Earlier probe, complete pool, including products with <=3 names.
    previous = None
    for i in (1, 2):
        with (DATA / f"cpu-four-{i}.jsonl").open() as f:
            data = prepare(map(json.loads, f))
        signature = {
            s: (identity(p.row["case"]), p.row["selected"], p.row["candidates"])
            for s, p in data.items()
        }
        if previous is not None and signature != previous:
            raise ValueError("changed named products")
        previous = signature
        yield [
            dict(
                p.row,
                shortlist=[p.row["selected"]],
                candidates={
                    c["name"]: c
                    for c in p.row["candidates"]
                    if c["state"] == "eligible"
                },
            )
            for p in data.values()
        ]


def recordings():
    for i, rows in enumerate(named(), 1):
        yield f"four-{i}", rows
    for mode in ("original", *MODES):
        pair = [
            read(4, i) if mode == "original" else control(mode, i)[1] for i in (0, 1)
        ]
        compare(*pair)  # Existing repeat, identity, eligibility and timing checks.
        for i, rows in enumerate(pair):
            yield f"{mode}-{i}", list(rows.values())


def paid(repeat, seeds):
    """Price #787 on exactly the switches, evaluating in this repeat."""
    from bench.schedule_worker_payback import account

    other = 1 - repeat
    source, target = read(4, other), read(4, repeat)
    with (DATA / f"cpu-worker-timer-{other}.jsonl").open() as f:
        rows = [r for r in map(json.loads, f) if r["case"]["seed"] in seeds]
    return {
        arm: account(
            rows, {s: source[s] for s in seeds}, {s: target[s] for s in seeds}, arm, 40
        )
        for arm in ("fixed", "cycle")
    }


def study():
    for label, rows in recordings():
        result = dict(
            label=label,
            tied=replay(rows, match_team=False, spare_bytes=None),
            equal_work=replay(rows, match_team=False),
            team=replay(rows, spare_bytes=None),
            both=replay(rows),
        )
        if label.startswith("original-"):
            result["paid"] = paid(int(label[-1]), result["both"]["changed"])
        yield result


if __name__ == "__main__":
    for result in study():
        print(json.dumps(result, allow_nan=False))
