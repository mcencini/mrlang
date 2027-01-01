"""Whole-volume #351 controls. Run each method on a quiet card in a fresh process.

    python -m bench.step_bounds fista --device cuda --shape 32 64 96
    python -m bench.step_bounds pridu --device cuda --shape 32 64 96

Repeat with --loose to exercise a conservative weight bound. Keep the two
timings apart. A new normal pays for choosing the step. Another right-hand
side of the same operator can reuse it. Neither arm specifies a step.
"""

import argparse
import json
import math
import os
import statistics
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _native, _parts, _pridu, _solvers

from bench.architecture import maps


def fixture(shape, device, loose):
    weights = maps(8, shape)
    if loose:
        weights[:, 1, 1, 1] *= 3
    g = torch.Generator().manual_seed(351)
    mask = (torch.rand(shape, generator=g) < 0.3).float()
    region = tuple(slice(n // 4, n - n // 4) for n in shape)
    mask[region] = 1
    image = torch.zeros(shape, dtype=torch.complex64)
    image[region] = 1 + 0.5j
    weights, mask = weights.to(device), mask.to(device)

    def fresh():
        return mr.Sense(weights, mask=mask).N

    return fresh, fresh()(image.to(device))


@contextmanager
def control(disable):
    # Identical to the control in src/tests/test_norms.py.
    with ExitStack() as stack:
        if disable:
            for module in (_solvers, _parts, _pridu):
                stack.enter_context(patch.object(module, "above", lambda _: 0.0))
        yield


def diagnose(solve, normal, rhs):
    """Count products separately, without callbacks in the timed solves."""
    calls, bounds = [], []
    original = _native.lanczos

    def watch(above):
        def bound(op):
            value = above(op)
            bounds.append(value)
            return value

        return bound

    def observe(op, r, iters, most=0.0, launch=None):
        if launch is not None:
            raise RuntimeError("expected an unsplit volume")
        products = 0

        def counted(x):
            nonlocal products
            products += 1
            return op(x)

        estimate = original(op, r.clone(), iters, most)
        replay = original(counted, r, iters, most)
        if not math.isclose(estimate, replay, rel_tol=1e-4):
            raise RuntimeError("the counted Lanczos replay changed the estimate")
        calls.append(dict(products=products, most=most, eigenvalue=estimate))
        return estimate

    with ExitStack() as stack:
        stack.enter_context(patch.object(_native, "lanczos", observe))
        for module in (_solvers, _parts, _pridu):
            stack.enter_context(patch.object(module, "above", watch(module.above)))
        solve(normal, rhs)
        if len(bounds) != 1:
            raise RuntimeError(f"expected one step choice, got {bounds}")
        before = len(calls)
        solve(normal, rhs * 0.83)
        if len(calls) != before or len(bounds) != 1:
            raise RuntimeError("the repeat paid again for the step")
    return dict(upper=bounds[0], searches=calls)


def check_paths(report):
    """Refuse two identical arms or an unexercised conservative fallback."""
    old, new = report["control"], report["bound"]
    if old["upper"] != 0 or not new["upper"] > 0 or len(old["searches"]) != 1:
        raise RuntimeError("control must disable only the weight bound")
    if old["searches"][0]["products"] != 12:
        raise RuntimeError("expected the twelve-product control")
    searches = new["searches"]
    if report["loose"]:
        if (
            len(searches) != 1
            or searches[0]["products"] != old["searches"][0]["products"]
        ):
            raise RuntimeError("expected the conservative search")
    elif report["method"] == "pridu":
        if searches:
            raise RuntimeError("the TV bound should avoid Lanczos entirely")
    elif (
        len(searches) != 1
        or searches[0]["products"] > 4
        or searches[0]["eigenvalue"] != new["upper"]
    ):
        raise RuntimeError("expected early exit at the coil bound")


def timed(solve, normal, b):
    if b.is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
    then = time.perf_counter()
    x = solve(normal, b)
    if b.is_cuda:
        torch.cuda.synchronize()
    milliseconds = (time.perf_counter() - then) * 1000
    peak = torch.cuda.max_memory_allocated() - start if b.is_cuda else None
    return x.cpu(), milliseconds, peak


@torch.no_grad()
def measure(method, shape, device, loose=False, pairs=6):
    if pairs < 2 or pairs % 2:
        raise ValueError("use a positive even pair count to balance both orders")
    if len(shape) != 3 or min(shape) < 4:
        raise ValueError("need a 3D volume with axes at least four")
    fresh, b = fixture(shape, device, loose)
    if _native.library(b) is None:
        raise RuntimeError("requires matching native solver modules")
    if method == "fista":
        prior = mr.priors.L1(0.02)
        solver = mr.fista
    elif method == "pridu":
        prior = mr.priors.TotalVariation((-3, -2, -1), 0.02)
        solver = mr.pridu
    else:
        raise ValueError(method)

    def solve(normal, rhs):
        return solver(normal, rhs, prior, iters=60)

    report = dict(
        method=method,
        shape=shape,
        device=device,
        loose=loose,
        pairs=pairs,
        iterations=60,
        threads=torch.get_num_threads(),
    )
    if b.is_cuda:
        report["card"] = torch.cuda.get_device_name(b.device)
    arms = ("control", "bound")
    worst = 0.0
    other = b * 0.83
    with patch.dict(os.environ, MRLANG_PLACES="0"):
        for arm in arms:
            with control(arm == "control"):
                report[arm] = diagnose(solve, fresh(), b)
        check_paths(report)
        for i in range(pairs):
            answers = {}
            for arm in arms[:: (-1) ** i]:
                normal = fresh()
                with control(arm == "control"):
                    for phase, rhs in (("first", b), ("reuse", other)):
                        x, ms, peak = timed(solve, normal, rhs)
                        answers[arm, phase] = x
                        report[arm].setdefault(phase, []).append(ms)
                        if peak is not None:
                            key = phase + "_peak_bytes"
                            report[arm][key] = max(report[arm].get(key, 0), peak)
            for phase in ("first", "reuse"):
                ref = answers["control", phase]
                error = float((answers["bound", phase] - ref).norm() / ref.norm())
                if not error < 0.02:
                    raise RuntimeError(f"{phase} relative image error {error}")
                worst = max(worst, error)
    report["max_relative_error"] = worst
    for phase in ("first", "reuse"):
        a, b = (report[arm][phase] for arm in arms)
        report[phase + "_ms"] = dict(
            control=statistics.median(a),
            bound=statistics.median(b),
            paired_delta=statistics.median(
                new - old for old, new in zip(a, b, strict=True)
            ),
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("fista", "pridu"))
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument("--shape", nargs=3, type=int, default=(32, 64, 96))
    p.add_argument("--loose", action="store_true")
    p.add_argument("--pairs", type=int, default=6)
    print(json.dumps(measure(**vars(p.parse_args())), allow_nan=False))
