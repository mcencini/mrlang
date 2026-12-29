"""Measure reuse in a full CPU SENSE CG solve, including binding on every solve."""

import ctypes
import json
import random
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _apply, _composed, _native
from mrlang._linop import LinearOperator

SHIFT = 0.05


class Into(LinearOperator):
    """Call the same normal from Python with the solver's destination."""

    def __init__(self, normal, lookup):
        self.normal, self.lookup = normal, lookup
        self.ishape = self.oshape = normal.ishape

    def _as_steps(self, program, x, y):
        program.host(self.run, x, y, "CG dispatch control", self)

    def run(self, x, out):
        if self.lookup:
            # Remove only the repeat shortcut. All deeper plan caches stay warm.
            self.normal._kept.pop("again")
        result = _apply._run(self.normal, x, out)
        if result is not out:
            raise AssertionError("normal did not write into the CG vector")
        return out


def problem(n):
    g = torch.Generator().manual_seed(7)
    maps = torch.randn(4, n, n, dtype=torch.complex64, generator=g)
    maps /= maps.norm(dim=0)
    mask = torch.rand(n, n, generator=g) < 0.5
    op = mr.Sense(maps, mask=mask)
    image = torch.zeros(n, n, dtype=torch.complex128)
    image[n // 4 : 3 * n // 4, n // 4 : 3 * n // 4] = 1
    image[n // 3 : n // 2, n // 3 : n // 2] = 2j

    def transform(f, x):
        return torch.fft.fftshift(
            f(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1)
        )

    def forward(x):
        return transform(torch.fft.fft2, maps * x) * mask

    def adjoint(y):
        return (maps.conj() * transform(torch.fft.ifft2, y * mask)).sum(0)

    data = forward(image).to(torch.complex64)
    rhs = op.H(data)
    expected = adjoint(data.to(torch.complex128))
    if relative(rhs, expected) > 2e-6:
        raise AssertionError("adjoint mismatch")

    def system(x):
        return adjoint(forward(x)) + SHIFT * x

    return op.N, rhs, expected, system


def relative(x, y):
    return float((x - y).norm() / y.norm())


def reference(system, b, steps):
    x = torch.zeros_like(b)
    r = p = b
    for _ in range(steps):
        q = system(p)
        rr = torch.vdot(r.flatten(), r.flatten()).real
        alpha = rr / torch.vdot(p.flatten(), q.flatten()).real
        x = x + alpha * p
        r = r - alpha * q
        p = r + torch.vdot(r.flatten(), r.flatten()).real / rr * p
    return x


def audit(solve, name, steps, passes):
    make = _native._program
    hook = "_attempt" if name == "callback" else "_repeated"
    repeat = getattr(_apply, hook)
    route = []
    hits = 0
    lookups = 0
    choose = _composed.chosen

    def counted(*args, **kwargs):
        nonlocal lookups
        lookups += 1
        return choose(*args, **kwargs)

    def program(op, pool):
        made = make(op, pool)
        route.extend(step.kind for step in made.steps)
        if name == "bound":
            step = made.steps[0]
            fn, words, _ = passes.called
            if (
                step.fn != ctypes.cast(fn, ctypes.c_void_p).value
                or step.count != len(words)
                or step.args[2] != words[2]
            ):
                raise AssertionError("different native normal handle")
        return made

    def repeated(*args):
        nonlocal hits
        result = repeat(*args)
        hits += result is not None
        return result

    with (
        patch.object(_native, "_program", program),
        patch.object(_apply, hook, repeated),
        patch.object(_composed, "chosen", counted),
    ):
        y = solve(name)
    stats = _native.solves(y)[0]
    if (stats.count, stats.steps) != (1, steps):
        raise AssertionError((name, stats))
    if route != [_native.KERNEL if name == "bound" else _native.HOST]:
        raise AssertionError((name, route))
    if hits != (steps if name in ("callback", "into", "copy") else 0):
        raise AssertionError((name, hits))
    if name == "lookup" and lookups != steps:
        raise AssertionError((name, lookups))
    return dict(repeats=hits, choices=lookups)


@torch.no_grad()
def measure(n, steps, turns=15):
    normal, rhs, expected, system = problem(n)
    target = reference(system, expected, steps)
    normal(rhs)
    passes = _composed.chosen(normal, rhs.device, rhs.dtype)
    if passes is None or passes.called is None:
        raise AssertionError("need a generated CPU normal")
    launch = passes.launch_of(rhs.device)
    if normal._kept["ready"][0] is not launch or normal._kept["again"][0] is not launch:
        raise AssertionError("different cached launches")
    cases = dict(
        bound=normal,
        callback=lambda x: normal(x),
        copy=lambda x: _apply._run(normal, x),
        into=Into(normal, False),
        lookup=Into(normal, True),
    )

    def solve(name):
        return mr.cg(cases[name], rhs, lam=SHIFT, iters=steps, tol=0.0)

    times = {name: [] for name in cases}
    inner = {name: [] for name in cases}
    launch_solver = _native._launch
    spans = []

    def layer(kind, *args):
        if kind != "layer":
            raise AssertionError(kind)
        start = perf_counter_ns()
        result = launch_solver(kind, *args)
        spans.append(perf_counter_ns() - start)
        return result

    _native.solves(rhs)
    hits = {name: audit(solve, name, steps, passes) for name in cases}
    error, residual = {}, {}
    rng = random.Random(137)
    with patch.object(_native, "_launch", layer):
        for turn in range(turns + 2):
            for name in rng.sample(list(cases), len(cases)):
                answer = None
                spans.clear()
                start = perf_counter_ns()
                answer = solve(name)
                elapsed = perf_counter_ns() - start
                (used,) = spans
                if normal._kept["again"][0] is not launch:
                    raise AssertionError("normal changed during solve")
                if turn >= 2:
                    times[name].append(elapsed / 1000)
                    inner[name].append(used / 1000)
                x = answer.to(torch.complex128)
                err = relative(x, target)
                if not err < 3e-6:
                    raise AssertionError((name, err))
                error[name] = max(err, error.get(name, 0))
                if turn == 0:
                    residual[name] = relative(system(x), expected)
    stats = _native.solves(rhs)[0]
    count = len(cases) * (turns + 2)
    if stats.count != count or stats.steps != count * steps:
        raise AssertionError(stats)
    return dict(
        n=n,
        steps=steps,
        passes=passes.passes,
        workspace_bytes=8 * passes.work,
        audit=hits,
        error=error,
        residual=residual,
        solve_us=times,
        loop_us=inner,
    )


def summary(t):
    result = {name: median(v) for name, v in t.items()}
    for a, b in (
        ("callback", "bound"),
        ("into", "bound"),
        ("lookup", "into"),
        ("copy", "into"),
    ):
        gap = sorted(x - y for x, y in zip(t[a], t[b], strict=True))
        result[f"{a}-{b}"] = [gap[len(gap) // 4], median(gap), gap[3 * len(gap) // 4]]
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    for n in (32, 64, 128):
        for steps in (1, 8, 16):
            row = measure(n, steps)
            row["summary_us"] = summary(row["solve_us"])
            row["loop_summary_us"] = summary(row["loop_us"])
            print(json.dumps(row, allow_nan=False), flush=True)
