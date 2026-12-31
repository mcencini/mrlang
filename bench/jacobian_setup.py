"""Profile setup and replay of the four-coil tiled CPU step at a fixed cap."""

import json
from statistics import median
from time import process_time_ns
from unittest.mock import patch

import torch

from bench.jacobian_memory import _problem, _residual


def _millis(call, count=11):
    times = []
    for _ in range(count):
        start = process_time_ns()
        call()
        times.append((process_time_ns() - start) / 1e6)
    return median(times)


def _peaks(call, module):
    # Collect allocation events separately from timing. Carry surviving
    # tensors across the setup boundary, including the returned plans.
    original = module._step_plans

    def setup(*args, **kwargs):
        with torch.autograd.profiler.record_function("jacobian_setup"):
            return original(*args, **kwargs)

    with (
        patch.object(module, "_step_plans", setup),
        torch.autograd.profiler.profile(use_kineto=True, profile_memory=True) as prof,
    ):
        result = call()
    events = prof.kineto_results.events()
    (end,) = (e.end_ns() for e in events if e.name() == "jacobian_setup")
    live = setup_peak = replay_peak = 0
    for event in sorted(events, key=lambda e: e.start_ns()):
        if not event.nbytes():
            continue
        if event.start_ns() >= end:
            replay_peak = max(replay_peak, live)
        live += event.nbytes()
        if event.start_ns() < end:
            setup_peak = max(setup_peak, live)
        else:
            replay_peak = max(replay_peak, live)
    return result, setup_peak, replay_peak


def profile(n):
    from mrlang import _jacobian_precision as precision

    times, model, x, maps, mask, encoding, dy = _problem(n, varying=True)
    # Six solver vectors, two plans, workspace and one eighth of the
    # compact matrix. Keep this fixed to compare identical layouts.
    cap = 604 * n * n

    def prepare():
        return precision._step_plans(model, x, dy, encoding, 0.04, None, cap)

    def solve():
        return precision.jacobian_step(
            model,
            x,
            dy,
            lam=1.0,
            encoding=encoding,
            max_error=0.04,
            max_bytes=cap,
            tol=2e-5,
        )

    for _ in range(3):
        solve()
    result, setup_peak, replay_peak = _peaks(solve, precision)
    residual = _residual(times, x, maps, mask, dy, result.step)
    if (
        not residual <= 2e-5
        or result.total_bytes != cap
        or not result.compact_residuals
        or result.compact_residuals[-1] != result.relative_residual
    ):
        raise RuntimeError("expected an accepted step at the specified budget")
    _, compact, _, _ = prepare()
    tile = compact.matrix.operator.op.weights
    blocks = compact._source.split(tile.shape[-1], 2)

    def refill():
        for block in blocks:
            tile.copy_(block)

    return dict(
        side=n,
        planned_execution_bytes=cap,
        peak_setup_bytes=setup_peak,
        peak_execution_bytes=replay_peak,
        setup_ms=_millis(prepare),
        solve_including_setup_ms=_millis(solve),
        one_refill_sweep_ms=_millis(refill, 51),
        independent_residual=residual,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for n in (64, 128):
        print(json.dumps(profile(n), allow_nan=False), flush=True)
