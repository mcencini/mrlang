"""Reconstruct overlapping device allocations from one Nsight Systems replay.

Use one fresh process and one physical device. This is separate from timed
runs. Only device allocation events are counted, not context or code bytes.
"""

import argparse
import json
import sqlite3
from pathlib import Path


def allocations(events):
    live = {}
    current = peak = made = freed = 0
    peak_at = first = last = who = None
    for stamp, pid, gpu, context, address, size, op in events:
        if who is None:
            who = pid, gpu
            first = stamp
        if who != (pid, gpu):
            raise ValueError("use one process and one device per trace")
        if not all(
            isinstance(v, int) and not isinstance(v, bool)
            for v in (stamp, pid, gpu, context, address, size, op)
        ):
            raise ValueError("missing allocation field")
        if last is not None and stamp < last:
            raise ValueError("unordered trace")
        last = stamp
        key = context, address
        if op == 1:
            if key in live or size <= 0 or not address:
                raise ValueError("overlap or invalid allocation")
            live[key] = size
            made += 1
            current += size
            if current > peak:
                peak, peak_at = current, stamp
        elif op == 2:
            if key not in live or size not in (0, live[key]):
                raise ValueError("unmatched release or incomplete trace")
            current -= live.pop(key)
            freed += 1
        else:
            raise ValueError(f"unknown CUDA memory operation {op}")
    if not made:
        raise ValueError("no device allocations recorded")
    return dict(
        first_ns=first,
        last_ns=last,
        device=who[1],
        global_pid=who[0],
        allocations=made,
        releases=freed,
        peak_ns=peak_at,
        peak_device_allocation_bytes=peak,
        outstanding_device_bytes=current,
    )


def inspect(db):
    # CUPTI ActivityMemoryKind DEVICE=3. Other device allocation
    # mechanisms require a different accounting model (e.g. migrated
    # pages). Never report a mixed run as a complete device allocation peak.
    table = "CUDA_GPU_MEMORY_USAGE_EVENTS"
    kinds = dict(
        db.execute(f"SELECT memoryKind,count(*) FROM {table} GROUP BY memoryKind")
    )
    if set(kinds) - {1, 2, 3}:
        raise ValueError(f"unsupported storage kinds {kinds}")
    events = db.execute(
        f"SELECT start,globalPid,deviceId,contextId,address,bytes,memoryOperationType "
        f"FROM {table} WHERE memoryKind=3 ORDER BY start,rowid"
    )
    return dict(allocations(events), memory_kind_counts=kinds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    path = parser.parse_args().database.resolve(strict=True)
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        print(json.dumps(inspect(db)))
    finally:
        db.close()


if __name__ == "__main__":
    main()
