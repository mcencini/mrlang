"""Time actual data VJPs after calibration, checking both normal equations."""

import argparse
import random
from statistics import median
from time import perf_counter_ns

import mrlang as mr
import torch
from bench_least_squares_tune import problems
from test_precond import disc


def measure(name, a, *, allow_normal=False):
    b = a(disc(64))
    gen = torch.Generator().manual_seed(272)
    g = torch.randn(a.ishape, dtype=b.dtype, generator=gen)
    plan = mr.tune_least_squares(
        a, b, cotangent=g, damp=0.5, check="auto", allow_normal=allow_normal
    )
    elapsed = {"auto": [], "plan": []}
    rng = random.Random(259)
    errors = []
    for _ in range(12):
        y = (
            b + 0.01 * torch.randn(b.shape, generator=gen, dtype=b.dtype)
        ).requires_grad_()
        z = torch.randn(a.ishape, generator=gen, dtype=b.dtype)
        for policy in rng.sample(list(elapsed), 2):
            start = perf_counter_ns()
            if policy == "plan":
                x = plan.solve(y).x
            else:
                x = mr.least_squares(
                    a,
                    y,
                    method="auto",
                    damp=0.5,
                    implicit=True,
                    allow_normal=allow_normal,
                ).x
            v = torch.autograd.grad(x, y, z)[0]
            elapsed[policy].append((perf_counter_ns() - start) / 1e6)
            with torch.no_grad():
                for op, data, solution in ((a, y, x), (a.H, z, v)):
                    r = op.H(op(solution) - data) + 0.25 * solution
                    error = float(r.cdouble().norm() / op.H(data).cdouble().norm())
                    if not error <= plan.tol:
                        raise AssertionError((name, policy, error))
                    errors.append(error)
    savings = [x - y for x, y in zip(elapsed["auto"], elapsed["plan"], strict=True)]
    print(
        name,
        plan.method,
        plan.check,
        dict(
            baseline=plan.baseline.method,
            calibration_ms=plan.tuning_ns / 1e6,
            paired_savings_ms=median(savings),
            worst_relative_normal=max(errors),
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-normal", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name, a in problems(64):
        if name in ("cartesian", "weighted"):
            measure(name, a, allow_normal=args.allow_normal)
