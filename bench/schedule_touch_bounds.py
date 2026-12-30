"""Reconstruct public timing and peak touches in the repaired c00 development run."""

import hashlib
import json
import lzma
import math
import subprocess
from collections import defaultdict
from statistics import median

from bench.schedule_poll_control import provenance

SOURCE = "7e2db801ace6769ebebe1b11750149f9fade3fa6"
PATH = "bench/schedule_data/dev-a98c476f-coil-c00.jsonl.xz"
DIGEST = "47424e9a2bb431367bfc5c0d90f46a82db12a904755f34f9ee03d97c65676a81"


def overlap(start, end, others):
    if not start <= end:
        raise ValueError("invalid interval")
    return any(
        (t["until"] is None or start <= t["until"])
        and (t["since"] is None or end >= t["since"])
        for t in others
    )


def bounds(samples, flags):
    """Allow flagged nonnegative values to move anywhere. None means no upper bound."""
    n = len(samples)
    if (
        n not in (3, 9)
        or len(flags) != n
        or any(not 0 <= v < math.inf for v in samples)
    ):
        raise ValueError("invalid samples")
    clean = sorted(x for x, flag in zip(samples, flags, strict=True) if not flag)
    k = n - len(clean)
    if k > n // 2:
        return (0, None)
    return (clean[n // 2 - k], clean[n // 2])


def check(row):
    others = row["watch"]["others"]
    public = row["public"]["routes"]
    masks = row["touched"]["public"]
    if masks.keys() - public.keys():
        raise ValueError("unknown touched route")
    record = dict(
        block=row["block"],
        peak=provenance(row),
        choice=row["touched"]["choice"],
        routes=len(public),
        late=0,
    )
    for name, r in public.items():
        marks = masks.get(name, {})
        times = r["ms"]
        intervals = [(s, s + t / 1000) for s, t in zip(r["ms_at"], times, strict=True)]
        for field, values, spans in [
            ("ms", times, intervals),
            ("peaks", r["peak_bytes"], r["peak_at"]),
        ]:
            flags = [overlap(s, e, others) for s, e in spans]
            if [i for i, f in enumerate(flags) if f] != marks.get(field, []):
                raise ValueError(f"mismatched {field} touches on {name}")
            interval = bounds(values, flags)
            if field == "ms":
                record["late"] += sum(
                    f and not overlap(s, s, others)
                    for f, (s, _) in zip(flags, spans, strict=True)
                )
            if name == "C":
                record[field] = interval
    return record


def combine(intervals):
    if len(intervals) != 3:
        raise ValueError("expected three starts")
    lo = median(a for a, _ in intervals)
    hi = median(math.inf if b is None else b for _, b in intervals)
    return (lo, None if math.isinf(hi) else hi)


def main():
    raw = subprocess.check_output(["git", "show", f"{SOURCE}:{PATH}"])
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unexpected archive")
    rows = defaultdict(list)
    for line in lzma.decompress(raw).splitlines():
        row = json.loads(line)
        rows[row["id"]].append(check(row))
    for name, group in sorted(rows.items()):
        if sorted(r["block"] for r in group) != [1, 2, 3]:
            raise ValueError("missing or duplicate start")
        print(
            json.dumps(
                dict(
                    id=name,
                    starts=group,
                    ms=combine([r["ms"] for r in group]),
                    peaks=combine([r["peaks"] for r in group]),
                    with_choice={
                        k: combine([(0, None) if r["choice"] else r[k] for r in group])
                        for k in ("ms", "peaks")
                    },
                )
            )
        )


if __name__ == "__main__":
    main()
