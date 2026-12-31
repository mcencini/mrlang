"""Price four-worker trial wall time against repeated CPU development calls."""

import json
from statistics import median

from bench.schedule_worker_timer import DATA, extra, read, replay


def admit(prior_ms, calls):
    """Would a 5% saving cover nine nominal one-millisecond timer samples?"""
    return calls * prior_ms * 0.05 >= 9


def account(rows, source, target, arm, calls):
    if not isinstance(calls, int) or isinstance(calls, bool) or calls <= 0:
        raise ValueError("need a positive reuse count")
    # Reuse identity, candidate, error, timing and opposite-process checks.
    replay(rows, source, target, arm)
    results = {
        rule: dict(tuned=0, repaid=0, net_ms=0.0, wall_ms=0.0)
        for rule in ("clear", "gated", "oracle")
    }
    for row in rows:
        key = row["case"]["seed"]
        keep = row["shortlist"]
        base = keep[0]
        block = row["trials"][arm]
        prior = median(source[key]["trials"]["isolated"][base])
        trial = extra(key, {name: block["ms"][name] for name in keep})["clear"]
        run = admit(prior, calls)
        # Evaluation times enter only here. Oracle is a retrospective ceiling.
        times = {name: median(target[key]["evaluation_ms"][name]) for name in keep}
        for rule, stats in results.items():
            if rule == "gated" and not run:
                continue
            choice = min(keep, key=times.get) if rule == "oracle" else trial
            net = calls * (times[base] - times[choice]) - block["wall_ms"]
            stats["net_ms"] += net
            stats["wall_ms"] += block["wall_ms"]
            stats["repaid"] += int(net > 0)
            stats["tuned"] += 1
    return results


def study():
    for repeat in (0, 1):
        with (DATA / f"cpu-worker-timer-{repeat}.jsonl").open() as f:
            rows = list(map(json.loads, f))
        source, target = read(4, repeat), read(4, 1 - repeat)
        for arm in ("fixed", "cycle"):
            for calls in (40, 100, 500, 1000, 5000):
                yield dict(
                    repeat=repeat,
                    order=arm,
                    calls=calls,
                    products=len(rows),
                    rules=account(rows, source, target, arm, calls),
                )


if __name__ == "__main__":
    for item in study():
        print(json.dumps(item, allow_nan=False))
