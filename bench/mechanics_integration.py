"""CPU load denoising followed by constrained finite-strain equilibrium."""

import json
import math
import os
import resource
import tempfile
from time import perf_counter
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _runtime
from mrlang._stvk_equilibrium import _NeoHookean

from bench.cg_map_setup import Live

SCALES = (0.7, 0.4)
SPACING = (0.9, 1.1)
TOL = 1e-9


def setup(n):
    q = torch.linspace(-1, 1, n, dtype=torch.double)
    y, x = torch.meshgrid(q, q, indexing="ij")
    fixed = torch.zeros(2, n, n, dtype=torch.bool)
    fixed[:, 0] = True
    params = dict(
        material="neo_hookean",
        axes=(0, 1),
        spacing=SPACING,
        boundary=("clamp", "periodic"),
        scheme="forward",
        shift=q.new_tensor(3.0),
        lam=q.new_tensor(0.5),
        mu=0.7 + 0.2 * (x.square() + y.square()),
        prescribed=fixed,
        values=torch.zeros_like(fixed, dtype=q.dtype),
        iters=6,
        cg_iters=60,
        tol=TOL,
        return_reaction=True,
    )
    return x, y, mr.Gradient((n, n), axes=(0, 1), scales=SCALES), params


def frame(x, y, i):
    rng = torch.Generator().manual_seed(287 + min(i, 4))
    noise = torch.randn(x.shape, dtype=torch.cdouble, generator=rng)
    # After four moving frames, keep the same noise and apply a small drift.
    center = 0.15 * math.sin(0.08 * min(i, 4)) + 0.0002 * max(i - 4, 0)
    bump = torch.exp(-6 * ((x - center).square() + (y + 0.35).square()))
    return 0.03 * bump * (1 + 0.5j) + 0.0002 * noise


@torch.no_grad()
def run(data, grad, params, previous):
    steps = 0

    def normal(z):
        nonlocal steps
        steps += 1
        return grad.H(grad(z))

    start = perf_counter()
    z = mr.cg(normal, data, lam=1.0, iters=80, tol=TOL, check=1)
    load = torch.stack((z.real, z.imag))
    middle = perf_counter()
    u, reaction = mr.elastic_equilibrium(load, x0=previous, **params)
    end = perf_counter()
    return (load, u, reaction), dict(
        smooth_ms=1e3 * (middle - start),
        equilibrium_ms=1e3 * (end - middle),
        total_ms=1e3 * (end - start),
        smooth_cg=steps,
    )


def verify(data, params, load, u, reaction):
    z = torch.complex(*load)
    r = z - data
    for axis, scale in enumerate(SCALES):
        r += scale**2 * (2 * z - z.roll(1, axis) - z.roll(-1, axis))
    smooth = float(r.norm() / data.norm())

    # Differentiate the scalar energy using explicit 2-D differences and
    # determinant, independently of generated stresses and their adjoints.
    with torch.enable_grad():
        v = u.detach().requires_grad_()
        dy = torch.diff(v, dim=1, append=v[:, -1:]) / SPACING[0]
        dx = (v.roll(-1, 2) - v) / SPACING[1]
        a, b, c, d = 1 + dy[0], dx[0], dy[1], 1 + dx[1]
        det = a * d - b * c
        log = det.log()
        energy = (
            params["mu"] * (0.5 * (a * a + b * b + c * c + d * d - 2) - log)
            + 0.5 * params["lam"] * log.square()
        )
        (force,) = torch.autograd.grad(energy.sum(), v)
    fixed = params["prescribed"]
    balance = force + params["shift"] * u - load
    free = float(balance[~fixed].norm() / load[~fixed].norm())
    error = float((torch.where(fixed, balance, 0) - reaction).abs().max())
    minimum = float(det.detach().min())
    if not (
        smooth <= 1.01 * TOL
        and free <= 1.01 * TOL
        and minimum > 0
        and error <= 1e-12
        and torch.equal(u[fixed], params["values"][fixed])
    ):
        raise ArithmeticError((smooth, free, minimum, error))
    return dict(
        smooth_residual=smooth,
        free_residual=free,
        min_det=minimum,
        reaction_error=error,
    )


def replay(data, grad, params, previous, expected):
    # Each correction uses zero-start CG plus one explicit residual check.
    steps = []
    original = _NeoHookean.response

    def count(self, grid, u, lam, mu, direction=None, *, guard=None):
        if guard:
            steps.append(-1)
        if direction is not None:
            steps[-1] += 1
        return original(self, grid, u, lam, mu, direction, guard=guard)

    with (
        Live(data, previous, *params.values()) as trace,
        patch.object(_NeoHookean, "response", count),
    ):
        result, _ = run(data, grad, params, previous)
    if steps.pop() != -1 or not all(
        torch.equal(x, y) for x, y in zip(result, expected, strict=True)
    ):
        raise ArithmeticError("instrumented replay changed the solution")
    return dict(newton=len(steps), inner_cg=steps, live_bytes=trace.peak)


def compare(n=32):
    start = perf_counter()
    x, y, grad, params = setup(n)
    setup_ms = 1e3 * (perf_counter() - start)
    builds = []
    build = _runtime.build_library

    def measure(*args, **kwargs):
        start = perf_counter()
        out = build(*args, **kwargs)
        builds.append(1e3 * (perf_counter() - start))
        return out

    rows = []
    previous = None
    with mr.memory("128MiB"), patch.object(_runtime, "build_library", measure):
        for i in range(9):
            data = frame(x, y, i)
            starts = {"zero": None, "reuse": previous} if i else {"cold": None}
            order = list(starts) if i % 2 else list(reversed(starts))
            timed = {name: run(data, grad, params, starts[name]) for name in order}
            for name, (result, metrics) in timed.items():
                rows.append(
                    dict(
                        frame=i,
                        start=name,
                        **metrics,
                        **verify(data, params, *result),
                        **replay(data, grad, params, starts[name], result),
                    )
                )
            previous = timed["reuse" if i else "cold"][0][1]
            if i:
                difference = float(
                    (previous - timed["zero"][0][1]).norm() / previous.norm()
                )
                if not difference < 1e-8:
                    raise ArithmeticError("starts disagree")
                rows[-1]["relative_pair_difference"] = difference
            else:
                cold_builds = len(builds)
            del timed
    if len(builds) != cold_builds:
        raise RuntimeError("unexpected warm compilation")
    return dict(
        n=n,
        threads=torch.get_num_threads(),
        torch=torch.__version__,
        setup_ms=setup_ms,
        build_ms=builds,
        rows=rows,
        rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with (
        tempfile.TemporaryDirectory() as path,
        patch.dict(os.environ, MRLANG_CACHE=path),
    ):
        print(json.dumps(compare(), allow_nan=False))
