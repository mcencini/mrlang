"""Compare measured and structural CPU solve plus data VJP on radial SENSE."""

import argparse
import json
import math
import sys
from statistics import median
from time import perf_counter_ns

import torch

from .cartesian_integration import _phantom


def _scan(n, temporal):
    maps, _, image = _phantom(n, True)
    maps = maps[:4] / maps[:4].norm(dim=0)
    angle = torch.arange(n + 3) * (math.pi * (math.sqrt(5) - 1) / 2)
    r = torch.linspace(-n / 2, n / 2, 2 * n)
    k = torch.stack((r * angle.cos()[:, None], r * angle.sin()[:, None]), -1)
    weights = ((0.25 + r.abs() / n).sqrt() * torch.exp(0.1j * angle[:, None])).cfloat()
    basis = None
    if temporal:
        basis = torch.stack((torch.ones_like(angle), torch.exp(1j * angle)))
        image = torch.stack((image, 0.3j * image.roll(n // 4, 1)))
    return image, maps, k, weights, basis


class _Fourier:
    """Independent, small-grid complex128 sum, without FINUFFT or convolution."""

    def __init__(self, maps, k, weights, basis):
        h, w = maps.shape[-2:]
        y, x = torch.meshgrid(
            torch.arange(h) - h // 2, torch.arange(w) - w // 2, indexing="ij"
        )
        coord = torch.stack((x.double().flatten() / w, y.double().flatten() / h))
        phase = k.flatten(0, 1).double() @ coord
        self.f = torch.exp((-2j * math.pi) * phase) / math.sqrt(h * w)
        self.maps = maps.cdouble()
        self.v = (
            weights.cdouble()[None]
            if basis is None
            else basis.cdouble()[..., None] * weights.cdouble()
        )
        self.temporal = basis is not None

    def forward(self, x):
        frames = x.cdouble() if self.temporal else x.cdouble()[None]
        values = (self.maps[:, None] * frames).flatten(-2) @ self.f.T
        return (values.reshape(len(self.maps), *self.v.shape) * self.v).sum(1)

    def adjoint(self, y):
        values = (y.cdouble()[:, None] * self.v.conj()).flatten(-2) @ self.f.conj()
        back = values.reshape(len(self.maps), len(self.v), *self.maps.shape[-2:])
        result = (self.maps.conj()[:, None] * back).sum(0)
        return result if self.temporal else result[0]


def _relative(delta, reference):
    return float(delta.norm() / reference.norm())


def compare(n, temporal, *, pairs=6, memory=128 << 20):
    import mrlang as mr

    if pairs < 2 or pairs % 2 or not 8 <= n <= 48:
        raise ValueError("use even pairs and a small grid from 8 through 48")
    image, maps, k, weights, basis = _scan(n, temporal)
    reference = _Fourier(maps, k, weights, basis)
    damp = 1.0
    # Manufacture q = (A.H A + damp² I) z, so the original solution
    # pullback in the data is A z. Only round q at the API boundary.
    z = image.flip(-1).cdouble()
    expected = reference.forward(z)
    q = (reference.adjoint(expected) + damp**2 * z).cfloat()
    settings = dict(accuracy=2e-5, memory=memory, iters=150)
    first, second = (reference.forward(image.roll(i, -2)).cfloat() for i in (0, 2))
    begin = perf_counter_ns()
    a = mr.Sense(
        maps,
        traj=k,
        weights=weights,
        basis=basis,
        toeplitz=False,
        tolerance=1e-6,
        upsampling=2,
        psf_tolerance=1e-6,
        psf_upsampling=2,
    )
    problem = mr.LeastSquares(a, first, damp)
    setup = perf_counter_ns() - begin

    def run(data, plan=None):
        b = data.detach().requires_grad_()
        task = mr.LeastSquares(a, b, damp)
        start = perf_counter_ns()
        out = (
            mr.solve(task, implicit=True, **settings) if plan is None else plan.solve(b)
        )
        mid = perf_counter_ns()
        (gradient,) = torch.autograd.grad(out.x, b, q)
        elapsed = perf_counter_ns() - start
        r = out.result
        if not r.converged or out.peak_planned_bytes > memory:
            raise ArithmeticError("failed solve or state limit")
        return (
            out.x.detach(),
            gradient,
            dict(
                solve_ms=(mid - start) / 1e6,
                total_ms=elapsed / 1e6,
                method=r.method,
                toeplitz="Toeplitz" in r.reason,
                steps=r.iterations,
                peak_bytes=out.peak_planned_bytes,
            ),
        )

    def check(data, measured):
        x, g, row = measured
        rhs = reference.adjoint(data)
        residual = (
            reference.adjoint(reference.forward(x) - data) + damp**2 * x.cdouble()
        )
        row.update(
            residual=_relative(residual, rhs),
            vjp_error=_relative(g.cdouble() - expected, expected),
        )
        if not (row["residual"] <= 1e-4 and row["vjp_error"] <= 3e-4):
            raise ArithmeticError(row)
        return row

    cold = check(first, run(first))
    plan = mr.tune_solve(
        problem, try_toeplitz=True, samples=[second], rounds=4, cotangent=q, **settings
    )
    rows = {"structural": [], "tuned": []}
    for i in range(pairs):
        data = reference.forward(image.roll(i + 1, -1)).cfloat()
        results = {}
        for key in reversed(rows) if i % 2 else rows:
            results[key] = run(data, plan if key == "tuned" else None)
        for key, result in results.items():
            rows[key].append(check(data, result))
    peak = None
    if sys.platform.startswith("linux"):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return dict(
        grid=n,
        temporal=temporal,
        threads=torch.get_num_threads(),
        setup_ms=setup / 1e6,
        cold=cold,
        calibration_ms=plan.tuning_ns / 1e6,
        budget_bytes=memory,
        peak_process_bytes=peak,
        reference_matrix_bytes=reference.f.nbytes,
        selected=plan.selected.method,
        toeplitz=plan.selected.toeplitz,
        reason=plan.reason,
        trials=[
            dict(
                method=t.method,
                toeplitz=t.toeplitz,
                precond=t.precond,
                times_ns=t.times_ns,
                rejection=t.rejection,
            )
            for t in plan.trials
        ],
        median_ms={
            key: median(r["total_ms"] for r in records) for key, records in rows.items()
        },
        wins=sum(
            a["total_ms"] > b["total_ms"] for a, b in zip(*rows.values(), strict=True)
        ),
        **rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--temporal", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(compare(args.size, args.temporal), allow_nan=False))
