"""One-thread whole CPU solve times for the Cartesian Jacobi proposal."""

from statistics import median
from time import perf_counter_ns

import mrlang as mr
import torch
from test_precond import disc, smooth_maps


def problem(n, spread):
    maps = smooth_maps(6, n, n) * torch.linspace(1 / spread, 1, n)
    generator = torch.Generator().manual_seed(259)
    mask = torch.rand(n, n, generator=generator) > 0.3
    return (
        mr.Sampling(mask, maps.shape)
        @ mr.FFT(maps.shape, (1, 2))
        @ mr.Coils(maps, (n, n))
    )


def measure(n, spread):
    a = problem(n, spread)
    b = a.H(a(disc(n)))
    settings = dict(lam=0.003, iters=300)
    tol = 3e-6
    samples = {None: [], "auto": []}
    answers = {}
    for i in range(9):
        for request in reversed(samples) if i % 2 else samples:
            start = perf_counter_ns()
            plan = mr.cg_plan(a, b, precond=request, **settings)
            built = perf_counter_ns()
            x = mr.cg(plan.normal, b, precond=plan.precond, tol=tol, **settings)
            end = perf_counter_ns()
            residual = a.H(a(x)) + settings["lam"] * x - b
            error = float(residual.cdouble().norm() / b.cdouble().norm())
            if not error <= tol:
                raise AssertionError((n, spread, request, i, error))
            answers[request] = plan, x
            if i:
                samples[request].append(
                    ((built - start) / 1e6, (end - start) / 1e6, error)
                )
    for request, rows in samples.items():
        plan, x = answers[request]
        # Fixed caps in units of the check interval. Infer the first one
        # reproducing the returned image exactly, outside the timed region.
        for cap in range(5, settings["iters"] + 1, 5):
            y = mr.cg(
                plan.normal,
                b,
                precond=plan.precond,
                tol=tol,
                lam=settings["lam"],
                iters=cap,
            )
            if torch.equal(x, y):
                break
        else:
            raise AssertionError("iteration cap replay failed")
        setup, total, errors = zip(*rows, strict=True)
        print(
            n,
            spread,
            plan.reason,
            median(setup),
            median(total),
            cap,
            max(errors),
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for size in (64, 128):
        for variation in (1, 20):
            measure(size, variation)
