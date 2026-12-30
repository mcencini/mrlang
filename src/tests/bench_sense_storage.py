"""Alternate complete replays against a local copy of the previous storage module."""

import argparse
import importlib.util
import json
import resource
import sys
from statistics import median
from time import perf_counter_ns

import mrlang as mr
import torch
from test_precond import disc, smooth_maps


def compare(path, pairs=False):
    spec = importlib.util.spec_from_file_location("mrlang._old_storage", path)
    old = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = old
    spec.loader.exec_module(old)
    torch.set_num_threads(1)
    if pairs:
        return compare_pairs(old)
    n = 128
    maps = smooth_maps(8, n, n)
    row = torch.arange(n) % 2 == 1
    g = torch.Generator().manual_seed(254)
    for layout, mask in [
        ("regular", row[:, None]),
        ("variable", torch.rand(n, 1, generator=g) < 0.5),
        ("plane", torch.rand(n, n, generator=g) < 0.5),
    ]:
        a = mr.Sense(maps, mask=mask)
        b = a(disc(n))
        p = mr.LeastSquares(a, b, 0.5)
        for storage, accuracy in [("auto", 0.02), ("auto", 0.001), ("fp32", 0.02)]:
            plans = []
            setup = []
            for fn in (old.tune_sense_storage, mr.tune_sense_storage):
                t = perf_counter_ns()
                plans.append(fn(p, accuracy=accuracy, storage=storage))
                setup.append((perf_counter_ns() - t) / 1e6)
            assert (
                plans[0].storage == plans[1].storage
                and plans[0].retained_bytes == plans[1].retained_bytes
            )
            times = [[], []]
            results = [None, None]
            worst = 0
            for i in range(9):
                for k in (i % 2, 1 - i % 2):
                    t = perf_counter_ns()
                    results[k] = plans[k].solve(b)
                    elapsed = (perf_counter_ns() - t) / 1e6
                    if i:
                        times[k].append(elapsed)
                    assert results[k].relative_bound <= accuracy
                worst = max(
                    worst,
                    float((results[0].x - results[1].x).norm() / results[0].x.norm()),
                )
            print(
                json.dumps(
                    dict(
                        mask=layout,
                        storage=plans[0].storage,
                        retained_bytes=plans[0].retained_bytes,
                        setup_ms=setup,
                        median_ms=list(map(median, times)),
                        wins=sum(x > y for x, y in zip(*times, strict=True)),
                        products=[o.products for o in results],
                        max_relative_difference=worst,
                        original_relative_residual=[
                            plan.original_relative_residual for plan in plans
                        ],
                        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )


def compare_pairs(old):
    from mrlang._sense_storage import _fused_pairs, _projector

    names = ("previous", "fused", "fp32")
    for n, axis, offset in ((128, 0, 1), (128, 1, 0), (256, 0, 1)):
        mask = (torch.arange(n) % 2 == offset).unsqueeze(1 - axis)
        a = mr.Sense(smooth_maps(8, n, n), mask=mask)
        b = a(disc(n))
        problem = mr.LeastSquares(a, b, 0.5)
        plans = {}
        setup = {key: [] for key in names}
        times = {key: [] for key in names}
        outputs = {}
        for i in range(4):
            for key in names[i % 3 :] + names[: i % 3]:
                tune = (
                    old.tune_sense_storage
                    if key == "previous"
                    else mr.tune_sense_storage
                )
                storage = "fp32" if key == "fp32" else "int8"
                t = perf_counter_ns()
                plans[key] = tune(problem, storage=storage, accuracy=0.02)
                if i:
                    setup[key].append((perf_counter_ns() - t) / 1e6)
        maps = plans["fused"]._maps
        if _fused_pairs(maps, _projector(maps.mask)) is None:
            raise RuntimeError("rebuild CPU formula with INT8 pairs")
        assert plans["fused"].retained_bytes == plans["previous"].retained_bytes
        for i in range(13):
            for key in names[i % 3 :] + names[: i % 3]:
                t = perf_counter_ns()
                outputs[key] = plans[key].solve(b)
                if i:
                    times[key].append((perf_counter_ns() - t) / 1e6)
                assert outputs[key].relative_bound <= 0.02
        ref = outputs["previous"].x
        print(
            json.dumps(
                dict(
                    size=n,
                    axis=axis,
                    offset=offset,
                    setup_ms={k: median(v) for k, v in setup.items()},
                    replay_ms={k: median(v) for k, v in times.items()},
                    wins={
                        k: sum(
                            t < u for t, u in zip(times["fused"], times[k], strict=True)
                        )
                        for k in ("previous", "fp32")
                    },
                    products={k: v.products for k, v in outputs.items()},
                    relative_change=float(
                        (outputs["fused"].x - ref).norm() / ref.norm()
                    ),
                    original_relative_residual={
                        k: v.original_relative_residual for k, v in plans.items()
                    },
                    retained_bytes={k: v.retained_bytes for k, v in plans.items()},
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                ),
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "baseline", help="trusted _sense_storage.py from the base revision"
    )
    parser.add_argument("--int8-pairs", action="store_true")
    args = parser.parse_args()
    compare(args.baseline, args.int8_pairs)
