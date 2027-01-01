"""Audit A40 launch changes in matched Nsight Systems exports (#416).

Use one process, GPU and workload per trace. Profiled durations are diagnostics
only. Retain the complete outer benchmark separately for performance.
"""

import argparse
import json
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

TARGETS = (88, 104, 112, 136, 144, 176, 184, 192, 200)


def launches(db, pattern):
    rows = db.execute(
        """SELECT k.deviceId,k.contextId,s.value,k.registersPerThread,
        k.blockX,k.blockY,k.blockZ,k.gridX,k.gridY,k.gridZ,
        k.staticSharedMemory,k.dynamicSharedMemory,k.end-k.start
        FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s
        ON k.demangledName=s.id ORDER BY k.start,k.rowid"""
    )
    result = defaultdict(list)
    contexts = set()
    for gpu, ctx, name, registers, *fields in rows:
        if not name or not all(
            isinstance(v, int) and v >= 0 for v in (gpu, ctx, registers, *fields)
        ):
            raise ValueError("missing or invalid kernel record")
        contexts.add((gpu, ctx))
        if not all(fields[:6]) or not fields[-1]:
            raise ValueError("invalid grid, block or duration")
        allocated = (registers + 7) // 8 * 8
        if allocated in TARGETS and pattern.search(name):
            result[name, registers].append((tuple(fields[:8]), fields[-1]))
    if len(contexts) != 1:
        raise ValueError("expected one GPU context per trace")
    return result


def compare(before, after):
    changed = set()
    summary = []
    for key in sorted(before.keys() | after.keys()):
        name, regs = key
        old, new = before.get(key, []), after.get(key, [])
        bucket = (regs + 7) // 8 * 8

        def arm(events):
            groups = defaultdict(list)
            for shape, duration in events:
                groups[shape].append(duration)
            return [
                dict(
                    block=s[:3],
                    grid=s[3:6],
                    static=s[6],
                    dynamic=s[7],
                    count=len(d),
                    median_ns=statistics.median(d),
                )
                for s, d in sorted(groups.items())
            ]

        matched = len(old) == len(new)
        different = matched and Counter(x[:3] for x, _ in old) != Counter(
            x[:3] for x, _ in new
        )
        if different:
            changed.add(bucket)
        summary.append(
            dict(
                name=name,
                registers=regs,
                rounded=bucket,
                equal_count=matched,
                block_changed=different,
                before=arm(old),
                after=arm(new),
            )
        )
    return dict(rows=summary, missing=sorted(set(TARGETS) - changed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--symbol", required=True, help="regex for MRLang kernels in the export"
    )
    args = parser.parse_args()
    pattern = re.compile(args.symbol)

    def read(path):
        with closing(
            sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)
        ) as db:
            return launches(db, pattern)

    report = compare(read(args.before), read(args.after))
    print(json.dumps(report))
    if not any(row["block_changed"] for row in report["rows"]):
        raise SystemExit("no matched block changes")


if __name__ == "__main__":
    main()
