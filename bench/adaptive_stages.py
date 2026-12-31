"""CPU checks for adaptive precision and stationary products at matched tolerances."""

import json
from statistics import median
from time import perf_counter_ns

import mrlang as mr
import torch

from bench.echo_integration import _products
from bench.echo_selection import case


def sparse(n=16):
    # A rotated two-component mixture with independently varying gains.
    u = torch.linspace(-1, 1, n)
    r, s = torch.meshgrid(u, u, indexing="ij")
    a, b = 0.75 + 0.04 * r, 0.6 - 0.05 * s
    w = torch.stack((torch.stack((a, -b)), torch.stack((b, a))))
    x = torch.stack(
        ((r > -0.3) * torch.exp(0.7j * s), (s < 0.4) * torch.exp(-0.6j * r))
    )
    gen = torch.Generator().manual_seed(961)
    y = (w * x).sum(1) + 0.01 * torch.randn(x.shape, dtype=x.dtype, generator=gen)
    probe = torch.randn(x.shape, dtype=x.dtype, generator=gen)
    return w, y, probe


def oracle(w, y):
    # W.T W equals a scalar times the identity independently at each pixel.
    b = (w.double() * y.cdouble()[:, None]).sum(0)
    return (
        b * (1 - 0.1 / b.abs()).clamp_min(0) / (w[:, 0].double().square().sum(0) + 0.25)
    )


def errors(got, ref):
    diff = [
        float((x.detach() - r).norm() / r.norm()) for x, r in zip(got, ref, strict=True)
    ]
    if not all(d <= 5e-4 for d in diff):
        raise ArithmeticError(f"stationary response errors {diff}")
    return diff


def compare(name, rounds=4):
    echo = name in ("echo", "short")
    if echo:
        prior, times, lam, sample = case(8, name == "short")
        data = sample(0)
        ref = _products("reference", prior, data, times, lam)
        times.requires_grad_()
        lam.requires_grad_()
        model = mr.LookLocker(times, prior.shape[1:])
    else:
        w, data, probe = sparse()
        data.requires_grad_()
        y = data.detach().cdouble().requires_grad_()
        reference = oracle(w, y)
        (grad,) = torch.autograd.grad(reference, y, probe.cdouble())
        ref = reference.detach(), grad
        problem = mr.LeastSquares(mr.Mix(w, data.shape), data, 0.5)
    results = {"full": [], "auto": []}
    for i in range(rounds + 1):
        for mode in results if i % 2 == 0 else reversed(results):
            start = perf_counter_ns()
            if echo:
                fit = mr.adaptive_echo_fit(model, data, prior, lam=lam, precision=mode)
                ready = perf_counter_ns()
                (g,) = torch.autograd.grad(fit.x[0].real.mean(), lam, create_graph=True)
                (mixed,) = torch.autograd.grad(g, times)
                values = fit.x, g, mixed
            else:
                fit = mr.adaptive_proximal(
                    problem, method=name, weight=0.1, precision=mode
                )
                ready = perf_counter_ns()
                (g,) = torch.autograd.grad(fit.x, data, probe)
                values = fit.x, g
            end = perf_counter_ns()
            results[mode].append(
                dict(
                    primal_ms=(ready - start) / 1e6,
                    gradient_ms=(end - ready) / 1e6,
                    total_ms=(end - start) / 1e6,
                    relative_errors=errors(values, ref),
                    residual=fit.residual,
                    stages=[s._asdict() for s in fit.stages],
                )
            )
    return dict(
        problem=name,
        shape=list(data.shape),
        threads=torch.get_num_threads(),
        results={
            k: dict(
                first_ms=v[0]["total_ms"],
                median_ms=median(r["total_ms"] for r in v[1:]),
                records=v,
            )
            for k, v in results.items()
        },
    )


if __name__ == "__main__":
    for method in ("fista", "admm", "echo", "short"):
        print(json.dumps(compare(method), allow_nan=False), flush=True)
