"""Measure fresh-to-reused dictionary matching with different signal batches."""

import argparse
import gc
import json
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

CALLS = 24


def crossover(default, grouped):
    """First call after which the default stays strictly ahead over this trace."""
    if not default or len(default) != len(grouped):
        raise ValueError("need paired nonempty sequences")
    last = max(
        (i for i, (a, b) in enumerate(zip(default, grouped, strict=True), 1) if a >= b),
        default=0,
    )
    return last + 1 if last < len(default) else None


def summary(record):
    rounds = record["cumulative_ms"]

    def totals(name):
        return [
            median(column) for column in zip(*(p[name] for p in rounds), strict=True)
        ]

    a, b = totals("default"), totals("grouped")
    return dict(
        family=record["family"],
        complex=record["complex"],
        default_ms=a,
        grouped_ms=b,
        median_crossover=crossover(a, b),
        paired_crossovers=[crossover(r["default"], r["grouped"]) for r in rounds],
    )


def sequence(f, atoms, batches, grouped):
    import mrlang as mr
    from mrlang import _equation, _formula

    from bench.dictionary_cones import prepare
    from bench.dictionary_timed import match, ms

    gc.collect()
    elapsed, outputs = [], []
    start = perf_counter_ns()
    d = mr.Dictionary(atoms)
    if grouped:
        table = prepare(d)
    for x in batches:
        if grouped:
            pair = match(f, d, table, x, 0, 256)[:2]
        else:
            got = d.match(x)
            pair = got.index, got.scale
        outputs.append(pair)
        elapsed.append(ms(start))
    if not grouped:
        (near,) = (t for t in d._matched._tables if isinstance(t, _equation.Nearest))
        if _formula._told(near, x.device).turns_row != 0:
            raise AssertionError("expected native cone search")
    return elapsed, outputs


def measure(f, family, atoms, first):
    import mrlang as mr
    import torch
    from mrlang import _equation
    from test_dictionary import image

    noise = 0 if family == "cluster" else 0.1
    batches = [first] + [
        image(atoms, (256,), first.dtype, noise=noise, seed=i)[0]
        for i in range(2, CALLS + 1)
    ]
    ref = mr.Dictionary(atoms)
    with patch.object(_equation.Nearest, "whole", 1):
        want = [ref.match(x) for x in batches]
    rounds = []
    error = 0.0
    for turn in range(7):
        pair = {}
        for grouped in (False, True) if turn % 2 else (True, False):
            elapsed, outputs = sequence(
                f, atoms, batches if turn else batches[:1], grouped
            )
            pair["grouped" if grouped else "default"] = elapsed
            for (index, scale), expected in zip(
                outputs, want[: len(outputs)], strict=True
            ):
                if not torch.equal(index, expected.index):
                    raise AssertionError((family, turn, grouped, "changed label"))
                torch.testing.assert_close(scale, expected.scale, atol=2e-6, rtol=2e-6)
                error = max(error, float((scale - expected.scale).abs().max()))
        if turn:
            rounds.append(pair)
    return dict(
        family=family,
        complex=first.is_complex(),
        atoms=len(atoms),
        k=len(first),
        voxels=first.shape[1],
        max_scale_error=error,
        cumulative_ms=rounds,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        for line in args.report.read_text().splitlines():
            print(json.dumps(summary(json.loads(line))))
        return
    import torch

    from bench.dictionary_tiles import signals
    from bench.dictionary_timed import build

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        f = build(folder)
        for dtype in (torch.float32, torch.complex64):
            for case in signals(dtype):
                print(json.dumps(measure(f, *case), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
