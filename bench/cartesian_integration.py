"""CPU Cartesian reconstruction on matched synthetic regular and irregular scans."""

import argparse
import json
import math
import sys
from statistics import median
from time import perf_counter_ns

import torch


def _fft(x, inverse=False):
    axes = (-2, -1)
    transform = torch.fft.ifft2 if inverse else torch.fft.fft2
    return torch.fft.fftshift(
        transform(torch.fft.ifftshift(x, dim=axes), norm="ortho"), dim=axes
    )


def _phantom(n, regular):
    if n < 8 or n % 2:
        raise ValueError("use an even grid of at least eight")
    axis = torch.linspace(-1, 1, n)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    angles = torch.arange(6)[:, None, None] * (math.pi / 3)
    distance = (x - angles.cos()).square() + (y - angles.sin()).square()
    maps = torch.exp(-distance / 1.2 + 1j * (angles + y * angles.cos()))
    maps = maps / maps.norm(dim=0) * torch.linspace(0.05, 1, n)
    image = (x.square() + 0.7 * y.square() < 0.55).float()
    image -= 0.6 * ((x + 0.2).square() + (y - 0.1).square() < 0.08)
    image = image * torch.exp(0.4j * y)
    if regular:
        mask = (torch.arange(n) % 2 == 0).expand(n, n).contiguous()
    else:
        rng = torch.Generator().manual_seed(259)
        mask = torch.randperm(n * n, generator=rng).reshape(n, n) < n * n // 2
    return maps, mask, image


def _residual(maps, mask, data, damp, x):
    # Independent complex128 products on the original, unscaled equation.
    c, b, x = maps.cdouble(), data.cdouble(), x.cdouble()

    def adjoint(v):
        return (c.conj() * _fft(mask * v, inverse=True)).sum(0)

    r = adjoint(mask * _fft(c * x) - b) + damp**2 * x
    return float(r.norm() / adjoint(b).norm())


def compare(n, regular, *, rounds=10, memory=128 << 20):
    import mrlang as mr

    if rounds < 2 or rounds % 2:
        raise ValueError("use an even number of replay rounds")
    damp = math.sqrt(0.003)
    accuracy = 1e-5
    settings = dict(accuracy=accuracy, memory=memory, iters=300)
    maps, mask, image = _phantom(n, regular)

    def acquisition(shift, axis):
        return (mask * _fft(maps.cdouble() * image.roll(shift, axis))).cfloat()

    first = acquisition(0, 0)
    second = acquisition(2, 0)
    start = perf_counter_ns()
    encoding = mr.Sense(maps, mask=mask)
    initial = mr.LeastSquares(encoding, first, damp)
    setup = perf_counter_ns() - start
    start = perf_counter_ns()
    cold = mr.solve(initial, **settings)
    cold_ns = perf_counter_ns() - start
    if not _residual(maps, mask, first, damp, cold.x) <= accuracy:
        raise ArithmeticError("cold solve missed the original target")
    del cold
    plan = mr.tune_solve(initial, samples=[second], rounds=6, **settings)
    rows = {"structural": [], "tuned": []}
    for i in range(rounds):
        data = acquisition(i + 1, 1)
        task = mr.LeastSquares(encoding, data, damp)
        pair = {}
        for name in reversed(rows) if i % 2 else rows:
            start = perf_counter_ns()
            answer = plan.solve(data) if name == "tuned" else mr.solve(task, **settings)
            pair[name] = (perf_counter_ns() - start, answer)
        for name, (elapsed, decision) in pair.items():
            ratio = _residual(maps, mask, data, damp, decision.x)
            result = decision.result
            if not result.converged or not ratio <= accuracy:
                raise ArithmeticError(f"{name} missed target on shift {i+1}: {ratio}")
            if decision.peak_planned_bytes > memory:
                raise MemoryError("solver exceeded modeled state budget")
            rows[name].append(
                dict(
                    ms=elapsed / 1e6,
                    method=result.method,
                    precision=decision.precision,
                    steps=result.iterations,
                    peak_bytes=decision.peak_planned_bytes,
                    residual=ratio,
                )
            )
        del answer, decision, pair, result

    def summary(records):
        return dict(
            median_ms=median(r["ms"] for r in records),
            median_steps=median(r["steps"] for r in records),
            peak_bytes=max(r["peak_bytes"] for r in records),
            worst_residual=max(r["residual"] for r in records),
            records=records,
        )

    rss = None
    if sys.platform.startswith("linux"):
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    saved = [a["ms"] - b["ms"] for a, b in zip(*rows.values(), strict=True)]
    return dict(
        grid=n,
        regular=regular,
        threads=torch.get_num_threads(),
        budget_bytes=memory,
        accuracy=accuracy,
        setup_ms=setup / 1e6,
        cold_structural_ms=cold_ns / 1e6,
        calibration_ms=plan.tuning_ns / 1e6,
        process_peak_rss_bytes=rss,
        selected=plan.selected.method,
        precond=plan.selected.precond,
        reason=plan.reason,
        wins=sum(s > 0 for s in saved),
        break_even=(
            math.ceil(plan.tuning_ns * rounds / 1e6 / sum(saved))
            if sum(saved) > 0 and plan.selected.method != "auto"
            else None
        ),
        **{name: summary(records) for name, records in rows.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sampling", choices=("regular", "irregular"))
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(compare(args.size, args.sampling == "regular"), allow_nan=False))
