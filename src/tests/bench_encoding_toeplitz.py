"""Time a fresh CPU reconstruction and trajectory or data gradient on synthetic data."""

import statistics
import time

import mrlang as mr
import torch
from test_precond import smooth_maps, spokes


def run(n, rank, *, data_only=False):
    torch.manual_seed(294)
    maps = smooth_maps(4, n, n)
    k = spokes(n, n + 3)
    v = torch.randn(rank, n + 3, dtype=torch.complex64) if rank else None
    b = torch.randn((4, *k.shape[:-1]), dtype=torch.complex64)

    def fit(convolution):
        begin = time.perf_counter()
        traj = k.clone().requires_grad_(not data_only)
        data = b.requires_grad_(data_only)
        a = mr.Sense(
            maps,
            traj=traj,
            basis=v,
            tolerance=1e-6,
            upsampling=2,
            toeplitz=convolution,
            psf_tolerance=1e-6,
            psf_upsampling=2,
        )
        out = mr.solve(
            mr.LeastSquares(a, data, 1.0),
            method="cg",
            implicit=True,
            accuracy=1e-4,
            check=5,
        )
        mid = time.perf_counter()
        (g,) = torch.autograd.grad(
            torch.view_as_real(out.x).square().sum(), data if data_only else traj
        )
        end = time.perf_counter()
        r = out.result
        assert ("Toeplitz" in r.reason) == convolution
        return (
            (
                1000 * (mid - begin),
                1000 * (end - begin),
                r.iterations,
                r.normal_residual / r.initial_normal_residual,
            ),
            out.x.detach(),
            g,
        )

    times = {False: [], True: []}
    worst = [0.0, 0.0]
    for i in range(7):
        pair = {}
        for mode in [True, False] if i % 2 else [False, True]:
            measurement, image, gradient = fit(mode)
            pair[mode] = image, gradient
            if i:
                times[mode].append(measurement)
        for j, (x, y) in enumerate(zip(pair[False], pair[True], strict=True)):
            error = float((y - x).norm() / x.norm())
            if not error < 1e-3:
                raise ValueError(f"relative discrepancy {error}")
            worst[j] = max(error, worst[j])
    print("grid", n, "rank", rank, "data only", data_only)
    for mode, measurements in times.items():
        print(
            "toeplitz",
            mode,
            "medians (solve ms, total ms, steps, residual)",
            [statistics.median(c) for c in zip(*measurements, strict=True)],
        )
    print(
        "total wins",
        sum(a[1] > t[1] for a, t in zip(*times.values(), strict=True)),
        "max relative image and gradient differences",
        worst,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for rank in [0, 2]:
        run(48, rank)
        run(48, rank, data_only=True)
