"""Development-only diagnostic for the card peak meter.

python -m bench.schedule_peak_parts < schedules-256.jsonl.gz
"""

import gc
import gzip
import json
import sys
from collections import defaultdict

from bench.schedule_a40_rounds import archive


def differences(before, after, torch_peak):
    """Preserve signed deltas, including releases hidden by the meter's clamp."""
    taken = before["free"] - after["free"]
    reserved = after["reserved"] - before["reserved"]
    external = taken - reserved
    line = after["line_bytes"] - before["line_bytes"]
    cached = after["cached_bytes"] - before["cached_bytes"]
    return dict(
        peak_bytes=torch_peak + max(0, external),
        torch_peak=torch_peak,
        driver_taken=taken,
        reserved_delta=reserved,
        outside_torch=external,
        line_delta=line,
        cached_delta=cached,
        unexplained=external - line - cached,
    )


def measure(run, x, *, processes=None):
    """One diagnostic repeat on an isolated card, with the schedule_times warmup.

    Use a single visible device. Native counters include all loaded devices.
    Return the output too, so the caller can check it against the reference.
    """
    import torch
    from mrlang import _runtime

    cuda = torch.cuda
    if not x.is_cuda or cuda.device_count() != 1:
        raise ValueError("need a CUDA input and one visible device")

    def snapshot():
        counts = _runtime.counters("cuda")
        extra = {} if processes is None else {"processes": processes()}
        return dict(
            **extra,
            line_bytes=counts["line_bytes"],
            cached_bytes=counts["cached_bytes"],
            reserved=cuda.memory_reserved(),
            free=cuda.mem_get_info()[0],
        )

    run(x)
    gc.collect()
    cuda.synchronize()
    _runtime._give_back()
    before = snapshot()
    allocated = cuda.memory_allocated()
    cuda.reset_peak_memory_stats()
    y = run(x)
    cuda.synchronize()
    peak = cuda.max_memory_allocated() - allocated
    after = snapshot()
    return y, dict(before=before, after=after, **differences(before, after, peak))


def neighbors(row, threshold):
    """Compare only within a case and identical declared work, in export order."""
    pool = [c for c in row["candidates"] if c["state"] == "eligible"]
    groups = defaultdict(list)
    for c in pool:
        groups[c["work_bytes"]].append(c["peak_bytes"])

    def entry(c):
        work = c["work_bytes"]
        peaks = groups[work]
        return dict(
            name=c["name"],
            work=work,
            peak=c["peak_bytes"],
            peers=len(peaks) - 1,
            excess=c["peak_bytes"] - min(peaks) if len(peaks) > 1 else None,
        )

    for i, c in enumerate(pool):
        excess = entry(c)["excess"]
        if excess is not None and excess > threshold:
            yield dict(
                case=row["case"],
                name=row["name"],
                index=i,
                previous=entry(pool[i - 1]) if i else None,
                current=entry(c),
                following=entry(pool[i + 1]) if i + 1 < len(pool) else None,
            )


def report(data):
    checked = archive(data)
    rows = []
    skipped = 0
    for row, case in zip(
        map(json.loads, data.splitlines()), checked["cases"], strict=True
    ):
        if row["case"] != case["case"]:
            raise ValueError("case order changed")
        if "problems" in case or case["uncertain"]:
            skipped += 1
            continue
        rows.append(row)
    return dict(
        export=checked["export"],
        rows=len(rows),
        skipped=skipped,
        events=[event for row in rows for event in neighbors(row, 32 << 20)],
    )


if __name__ == "__main__":
    with gzip.open(sys.stdin.buffer) as source:
        print(json.dumps(report(source.read()), indent=2))
