"""CPU mixed sensitivities through multi-echo Cartesian reconstruction.

Run one case per process for a separate process peak, for example
PYTHONPATH=src python src/tests/bench_echo_curvature.py --size 64 --mode implicit
"""

import argparse
import json
import statistics
import time

import mrlang as mr
import torch


def phantom(n):
    """Three echoes, four smooth coils, every second line plus a central band."""
    axis = torch.linspace(-1, 1, n)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    angles = torch.arange(4)[:, None, None] * (torch.pi / 2)
    u, v = angles.cos(), angles.sin()
    maps = torch.polar(0.5 + 0.18 * (u * x + v * y), u * y - v * x)
    times = torch.tensor([5.0, 12.0, 22.0])  # milliseconds
    inclusion = (x - 0.2).square() + (y + 0.25).square() < 0.25
    rate = 25 + 10 * y + 15 * inclusion
    water = torch.polar(1 + 0.1 * x + 0.25 * inclusion, 0.2 * y)
    field = 5 * x
    args = rate, times, water, field, maps, torch.tensor(0.12)
    mask = torch.ones(n, n, dtype=torch.bool)
    mask[::2] = False
    width = max(n // 12, 1)
    mask[n // 2 - width : n // 2 + width] = True
    gen = torch.Generator().manual_seed(294)
    noise = 0.003 * torch.randn(3, 4, n, n, dtype=water.dtype, generator=gen) * mask
    directions = tuple(
        scale * torch.randn(a.shape, dtype=a.dtype, generator=gen)
        for a, scale in zip(args, (3.0, 1.0, 0.1, 2.0, 0.05, 0.02), strict=True)
    )
    return tuple(a.requires_grad_() for a in args), mask, noise, directions


def encoding_problem(args, mask, noise):
    rate, times, water, field, maps, _ = args
    model = mr.MultiEcho(times * 1e-3, rate.shape)
    signal = model(torch.stack((rate, field, water)))
    encoding = mr.Sense(maps, mask=mask)
    samples = encoding(signal) + noise
    return encoding.N, encoding.H(samples)


def reconstruction(args, mask, noise, mode):
    rate, times, _, _, _, shift = args
    normal, b = encoding_problem(args, mask, noise)
    if mode == "implicit":
        images = mr.cg(normal, b, lam=shift, iters=80, tol=1e-7, check=1)
    elif mode in ("two", "checkpoint", "ten"):
        images = mr.cg_steps(
            normal,
            b,
            lam=shift,
            iters=10 if mode == "ten" else 2,
            checkpoint_every=1 if mode == "checkpoint" else None,
        )
    else:
        raise ValueError("choose two, checkpoint, ten or implicit")
    # Negative slope of log magnitude in seconds, with a fitted intercept.
    t = times - times.mean()
    magnitude = images.abs()
    if not bool(
        (torch.isfinite(magnitude.detach()) & (magnitude.detach() > 0)).all()
    ) or not bool(t.detach().square().sum() > 0):
        raise ValueError(
            "log fit requires finite positive magnitudes and distinct times"
        )
    estimate = -1000 * (t[:, None, None] * magnitude.log()).sum(0) / t.square().sum()
    return images, estimate, ((estimate - rate) / 25).square().mean()


def products(args, mask, noise, directions, mode):
    _, estimate, loss = reconstruction(args, mask, noise, mode)
    gradients = torch.autograd.grad(loss, args, create_graph=True)
    curvature = torch.autograd.grad(gradients, args, directions)
    return estimate.detach(), tuple(g.detach() for g in gradients), curvature


def measure(n, mode, repeats):
    import resource

    if n < 4 or n % 2 or repeats < 1:
        raise ValueError("use an even size of at least four and positive repeats")
    torch.set_num_threads(1)
    inputs = phantom(n)
    baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    times = []
    for _ in range(repeats + 1):
        start = time.perf_counter()
        estimate, _, hv = products(*inputs, mode)
        times.append(1000 * (time.perf_counter() - start))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    args, mask, noise, _ = inputs
    rate, *_, shift = args
    # Extra primal check outside the timing and peak interval.
    x, _, _ = reconstruction(args, mask, noise, mode)
    with torch.no_grad():
        normal, rhs = encoding_problem(args, mask, noise)
        res = normal(x) + shift * x - rhs
        relative = res.flatten(1).norm(dim=1) / rhs.flatten(1).norm(dim=1)
    return dict(
        size=n,
        mode=mode,
        repeats=repeats,
        first_ms=times[0],
        median_ms=statistics.median(times[1:]),
        linux_pre_run_peak_kib=baseline,
        linux_peak_rss_kib=peak,
        max_primal_relative_residual=relative.max().item(),
        rmse_per_second=(estimate - rate.detach()).square().mean().sqrt().item(),
        time_hvp_norm=hv[1].norm().item(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument(
        "--mode", choices=("two", "checkpoint", "ten", "implicit"), required=True
    )
    parser.add_argument("--repeats", type=int, default=5)
    opts = parser.parse_args()
    print(json.dumps(measure(opts.size, opts.mode, opts.repeats), allow_nan=False))
