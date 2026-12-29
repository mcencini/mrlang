"""Compare tuned and structural solves on new CPU data after calibration."""

import json
import random
from statistics import median
from time import perf_counter_ns

import mrlang as mr
import torch
from test_precond import disc, smooth_maps, spokes


def problems(n=32):
    g = torch.Generator().manual_seed(259)
    yield "mix", mr.Mix(torch.randn(12, 6, dtype=torch.complex64, generator=g), (6, 64))
    coils = mr.Coils(smooth_maps(4, n, n), (n, n))
    f = mr.FFT(coils.oshape, (1, 2))
    yield "cartesian", f @ coils
    mask = mr.Diagonal(torch.rand(coils.oshape, generator=g))
    yield "weighted", mask @ f @ coils
    yield "radial", mr.NUFFT(spokes(n, n + 8), (n, n), toeplitz=False)


def measure(name, a, check=5, varied=False):
    rng = random.Random(259)
    g = torch.Generator().manual_seed(259)
    x = (
        disc(a.ishape[0])
        if name != "mix"
        else torch.randn(a.ishape, generator=g, dtype=torch.complex64)
    )
    b = a(x)
    args = dict(damp=0.5, tol=1e-5, allow_normal=True)
    # Both policies see a warm encoding.
    original = mr.least_squares(a, b, method="auto", **args).method
    calibration = b
    if varied:
        training = torch.Generator().manual_seed(144)
        calibration = [
            b + noise * torch.randn(b.shape, generator=training, dtype=b.dtype)
            for noise in (0.0, 0.01, 0.02)
        ]
    plan = mr.tune_least_squares(
        a, calibration, rounds=6 if varied else 7, check=check, **args
    )
    times = {"auto": [], "plan": []}
    worst = 0.0
    for i in range(15):
        y = b + 0.01 * torch.randn(b.shape, generator=g, dtype=b.dtype)
        initial = float(a.H(y).cdouble().norm())
        for policy in rng.sample(list(times), 2):
            start = perf_counter_ns()
            result = (
                plan.solve(y)
                if policy == "plan"
                else mr.least_squares(a, y, method="auto", **args)
            )
            times[policy].append((perf_counter_ns() - start) / 1000)
            r = a.H(a(result.x) - y) + args["damp"] ** 2 * result.x
            error = float(r.cdouble().norm()) / initial
            if not result.converged or not error <= args["tol"]:
                raise AssertionError((name, policy, i, error))
            worst = max(worst, error)
            del result
    gaps = sorted(x - y for x, y in zip(times["auto"], times["plan"], strict=True))
    return dict(
        problem=name,
        structural=original,
        selected=plan.method,
        sample_indices=plan.sample_indices,
        check=plan.check,
        calibration_us=plan.tuning_ns / 1000,
        estimated_replays=plan.break_even(),
        lower_quartile_replays=plan.break_even(conservative=True),
        median_us={k: median(t) for k, t in times.items()},
        paired_savings_us=[gaps[i] for i in (3, 7, 11)],
        worst_relative_normal=worst,
        trials_us={
            f"{t.method}/{t.check}": (
                t.median_ns / 1000 if t.median_ns is not None else t.rejection
            )
            for t in plan.trials
        },
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--auto-check", action="store_true")
    parser.add_argument("--varied", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name, a in problems(args.size):
        print(
            json.dumps(
                measure(name, a, "auto" if args.auto_check else 5, args.varied),
                allow_nan=False,
            ),
            flush=True,
        )
