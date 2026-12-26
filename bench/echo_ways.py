"""The two ways of a processor for echo trains with a field map, over their sizes: by
transforms along the train (LowerTrains.cpp) and by tables (``_line_times._Tables``).

    python bench/echo_ways.py [--out bench/echo_ways.jsonl] [--threads 1 4]

A process for every row; ms of ``A^H A``, the least of several, and MiB that it takes
beside its input and output, the first time it is applied.  Every fifth row is marked
``check``: for whoever fits a price to the others.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time

LINES, SHOTS, COILS = (8, 12, 16, 24, 32, 48, 64, 96, 128), (1, 2, 4), (4, 12, 32)
SHAPES = (4, 64), (16, 128)  # partitions (two fall on each other) and places


def memory() -> tuple[int, int]:
    """Bytes the process has, and the most it had since it was last asked."""
    with open("/proc/self/status") as f:
        rows = dict(line.split(":", 1) for line in f)
    now, most = (int(rows[k].split()[0]) << 10 for k in ("VmRSS", "VmHWM"))
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    return now, most


def run(way, lines, shots, coils, nz, nx, threads) -> dict | None:
    """``lines`` are those of a shot."""
    import mrlang as mr
    import torch
    from mrlang import _line_times

    torch.set_num_threads(threads)
    torch.manual_seed(0)
    _line_times.WAY = way
    count = lines * shots
    ny = 2 * count
    mask = torch.zeros(nz, ny, 1)
    mask[::2, 1::2] = 1  # every other partition, every other line
    # The shots take turns, each a little later than the one before.
    j = torch.arange(ny) // 2
    times = 7e-4 * (j // shots - lines / 2) + 7e-4 / shots * (j % shots)
    y, x = torch.linspace(-1, 1, ny)[:, None], torch.linspace(-1, 1, nx)
    field = (60 * y + 40 * x**2).expand(nz, ny, nx)
    maps = torch.randn(coils, nz, ny, nx, dtype=torch.complex64)
    A = mr.FieldCorrected(mr.Sense(maps, mask=mask), field, times[:, None])
    N, v = A.N, torch.randn(nz, ny, nx, dtype=torch.complex64)
    own = N.own
    if way == "train" and own.in_one() is None:
        return None
    if way == "tables" and (own.blocks is None or not own.compiled()):
        return None
    out = torch.ones_like(v)
    before, _ = memory()
    N._apply_native(v, out)
    _, most = memory()
    spent = []
    while len(spent) < 5 or (sum(spent) < 1 and len(spent) < 50):
        begun = time.perf_counter()
        N._apply_native(v, out)
        spent.append(time.perf_counter() - begun)
    row = {"way": way, "lines": lines, "shots": shots, "coils": coils}
    row |= {"nz": nz, "folds": own.folds, "ny": ny, "nx": nx, "threads": threads}
    if way == "tables":
        row["block"], row["blocks"] = own.blocks
    row |= {"ms": round(1e3 * min(spent), 3), "mib": round((most - before) / 2**20, 1)}
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--one", nargs=7)
    p.add_argument("--threads", nargs="*", type=int, default=[1, 4])
    p.add_argument("--out")
    args = p.parse_args()
    if args.one:
        print(json.dumps(run(args.one[0], *map(int, args.one[1:]))))
        return
    # Not every combination: what one size does is seen beside the usual others.
    usual = {(n, s, 12, *SHAPES[0]) for n in LINES for s in SHOTS}
    usual |= {(n, 1, c, *SHAPES[0]) for n in LINES for c in COILS}
    usual |= {(n, 1, 12, *SHAPES[1]) for n in LINES}
    usual = [c for c in sorted(usual) if c[0] * c[1] <= 192]
    out = open(args.out, "a") if args.out else sys.stdout
    for i, (c, t) in enumerate(itertools.product(usual, args.threads)):
        for way in ("train", "tables"):
            cmd = [sys.executable, __file__, "--one", way, *map(str, (*c, t))]
            got = subprocess.run(cmd, capture_output=True, text=True)
            if got.returncode:
                raise SystemExit(got.stderr)
            row = json.loads(got.stdout.splitlines()[-1])
            if row is not None:
                row["check"] = i % 5 == 2
                print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()
