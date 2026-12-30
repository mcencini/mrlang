"""Measure one-shot and prepared CPU SENSE precision on fresh synthetic data."""

import argparse
import json
import math
from statistics import median
from time import perf_counter_ns

import torch

from .cg_refinement import inputs


def compare(size, *, accuracy=0.02, reuses=200, rounds=12):
    import mrlang as mr

    if rounds < 4 or rounds % 4:
        raise ValueError("use a positive multiple of four rounds")
    maps, mask, data = inputs(837, 0.5, size)
    encoding = mr.Sense(maps, mask=mask)
    plan = mr.tune_adaptive_cg(
        mr.LeastSquares(encoding, data, 0.5), reuses=reuses, accuracy=accuracy
    )
    rng = torch.Generator().manual_seed(844)
    names = ("auto", "full", "compact", "replay")
    times = {name: [] for name in names}
    worst = 0.0
    storage = {}
    for k in range(rounds + 4):
        data = torch.randn(data.shape, dtype=data.dtype, generator=rng)
        problem = mr.LeastSquares(encoding, data, 0.5)
        for j in range(4):
            name = names[(k + (j if k % 2 else -j)) % 4]
            start = perf_counter_ns()
            if name == "replay":
                result = plan.solve(data)
            else:
                result = mr.adaptive_cg(problem, accuracy=accuracy, map_policy=name)
            elapsed = perf_counter_ns() - start
            if k >= 4:
                times[name].append(elapsed)
            if not result.relative_residual <= accuracy:
                raise ArithmeticError("missed original residual")
            worst = max(worst, result.relative_residual)
            storage[name] = str(result.corrections[0].map_storage)
            del result
    paired = list(zip(times["auto"], times["replay"], strict=True))
    gain = sum(a - b for a, b in paired)
    return dict(
        size=size,
        accuracy=accuracy,
        rounds=rounds,
        reuses=reuses,
        storage=storage,
        reason=plan.reason,
        median_ms={k: median(v) / 1e6 for k, v in times.items()},
        paired_replay_ratio=median(b / a for a, b in paired),
        calibration_ms=plan.tuning_ns / 1e6,
        break_even_solves=(
            math.ceil(plan.tuning_ns * rounds / gain) if gain > 0 else None
        ),
        max_relative_residual=worst,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 192, 256])
    parser.add_argument("--accuracy", type=float, default=0.02)
    parser.add_argument("--reuses", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for n in args.sizes:
        print(
            json.dumps(
                compare(
                    n, accuracy=args.accuracy, reuses=args.reuses, rounds=args.rounds
                )
            ),
            flush=True,
        )
