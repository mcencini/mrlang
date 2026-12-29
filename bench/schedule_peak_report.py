"""Compare complete development replays, in bytes, without inferring causality.

Pass the same event and the rows returned by schedule_peak_pairs.replay to
report(event, rows). Both observations are second in a pair and include the
meter's own warmup. This tests history surviving that warmup. An isolated
spike or a missing NVML sample must remain visible alongside the median.
"""

from statistics import median

FIELDS = (
    "peak_bytes",
    "torch_peak",
    "outside_torch",
    "reserved_delta",
    "line_delta",
    "cached_delta",
    "unexplained",
    "own_unexplained",
    "other_compute_delta",
    "device_unexplained",
)


def report(event, rows):
    case = event["case"]
    if (case["size"], case["coils"], case["way"]) != (256, 8, "N"):
        raise ValueError("expected 256 development normal")
    t = event["name"]
    p = event["first"]["previous"]
    if not p or p == t or p != event["second"]["previous"]:
        raise ValueError("need a common preceding plan")
    pairs = ((p, t), (t, p), (t, t))
    seen = {}
    for row in rows:
        i, order, j = row["round"], tuple(row["order"]), row["index"]
        key = i, order, j
        if (
            order not in pairs
            or j not in (0, 1)
            or key in seen
            or row["name"] != order[j]
            or not 0 <= row["off"] < 2e-6
        ):
            raise ValueError("invalid or duplicate observation")
        seen[key] = row["reading"]
    n = len(seen) // 6
    if not n or set(seen) != {
        (i, o, j) for i in range(n) for o in pairs for j in (0, 1)
    }:
        raise ValueError("need complete rounds")

    def contrast(a, b):
        values = {}
        for field in FIELDS:
            x, y = a.get(field), b.get(field)
            values[field] = None if x is None or y is None else x - y
        return values

    baseline = event["first"]["peak"]
    rounds = []
    for i in range(n):
        after, repeat = seen[i, (p, t), 1], seen[i, (t, t), 1]
        rounds.append(
            dict(
                after_previous=after["peak_bytes"] - baseline,
                after_self=repeat["peak_bytes"] - baseline,
                paired=contrast(after, repeat),
            )
        )
    deltas = [r["paired"]["peak_bytes"] for r in rounds]
    return dict(
        archive_delta=event["second"]["peak"] - baseline,
        median_paired=median(deltas),
        rounds=rounds,
    )
