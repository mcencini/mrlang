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
        estimated_batches=plan.break_even_batches(),
        batch_savings_us=(
            sum(plan.paired_savings_ns) / 1000 if plan.paired_savings_ns else None
        ),
        fresh_total_savings_us=sum(gaps),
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


def mixed_support(n):
    # Unit coil power on the left. Only the fourth image spans the
    # varying-power region, so Krylov methods do more work on it.
    maps = smooth_maps(4, n, n)
    maps[:, :, n // 2 :] *= torch.linspace(0.2, 1.4, n - n // 2)
    a = mr.FFT(maps.shape, (1, 2)) @ mr.Coils(maps, (n, n))
    x = disc(n)
    left = x.clone()
    left[:, n // 2 :] = 0
    data = [a(left * scale) for scale in (1, 2, 3)] + [a(x)]
    options = dict(damp=0.25, tol=1e-5, check=1)
    plan = mr.tune_least_squares(a, data, rounds=8, allow_normal=True, **options)
    base = plan.baseline
    power = maps.cdouble().abs().square().sum(0)
    results = {}
    for trial in plan.trials:
        if trial.rejection:
            raise AssertionError((trial.method, trial.rejection))
        wins = sum(t < b for t, b in zip(trial.times_ns, base.times_ns, strict=True))
        worst = 0.0
        # Independently check all four solves outside the timed rounds.
        for b in data:
            out = mr.least_squares(a, b, method=trial.method, **options)
            rhs = a.H(b).cdouble()
            g = (power + options["damp"] ** 2) * out.x.cdouble() - rhs
            error = float(g.norm() / rhs.norm())
            if not out.converged or not error <= options["tol"]:
                raise AssertionError((trial.method, error))
            worst = max(worst, error)
        results[trial.method] = dict(
            wins=wins,
            iterations=trial.iterations,
            total_ms=sum(trial.times_ns) / 1e6,
            median_ms=trial.median_ns / 1e6,
            worst_relative_normal=worst,
        )
    return dict(
        problem="mixed_support",
        structural=base.method,
        selected=plan.method,
        calibration_ms=plan.tuning_ns / 1e6,
        trials=results,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--auto-check", action="store_true")
    parser.add_argument("--varied", action="store_true")
    parser.add_argument("--mixed-support", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mixed_support:
        print(json.dumps(mixed_support(args.size), allow_nan=False))
        raise SystemExit
    for name, a in problems(args.size):
        print(
            json.dumps(
                measure(name, a, "auto" if args.auto_check else 5, args.varied),
                allow_nan=False,
            ),
            flush=True,
        )
