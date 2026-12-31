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


def _comparison(n):
    from mrlang import _jacobian_precision as precision

    times, model, x, maps, mask, encoding, dy = _problem(n, varying=True)
    # The matrix-only lower bound omits the retained encoding and the
    # compact maps. The second cap pays for both. Each uses six vectors.
    matrix = 8 * times.numel() * x.numel()
    no_encoding = 6 * x.nbytes + 3 * matrix // 2 + 3 * times.numel() * n * n * 8
    caps = {
        "tile": no_encoding,
        "retain": no_encoding + maps.nbytes * 3 // 2 + 2 * mask.numel(),
    }

    def solve(layout):
        return precision.jacobian_step(
            model,
            x,
            dy,
            lam=1.0,
            encoding=encoding,
            max_error=0.04,
            max_bytes=caps[layout],
            tol=2e-5,
        )

    def check(layout, result):
        residual = _residual(times, x, maps, mask, dy, result.step)
        if (
            not residual <= 2e-5
            or result.state_bytes != 6 * x.nbytes
            or result.total_bytes > caps[layout]
            or result.compact_bytes
            != maps.nbytes // 2 + matrix // (16 if layout == "tile" else 2)
            or not result.compact_residuals
            or result.compact_residuals[-1] != result.relative_residual
        ):
            raise RuntimeError(f"unexpected {layout} solve")
        return residual

    def reuse(layout, count):
        _, compact, _, _ = precision._step_plans(
            model, x, dy, encoding, 0.04, None, caps[layout]
        )
        for _ in range(count):
            out = compact.normal(x)
        return out

    return caps, solve, check, reuse


def compare_reuse(n):
    from mrlang import _jacobian_precision as precision

    caps, solve, check, reuse = _comparison(n)
    rows = {}
    steps = []
    for layout in caps:
        solve(layout)
        result, setup, replay = _peaks(lambda layout=layout: solve(layout), precision)
        rows[layout] = dict(
            layout=layout,
            side=n,
            cap=caps[layout],
            planned_bytes=result.total_bytes,
            peak_setup_bytes=setup,
            peak_execution_bytes=replay,
            independent_residual=check(layout, result),
        )
        steps.append(result.step)
    if not torch.equal(steps[0].view(torch.uint8), steps[1].view(torch.uint8)):
        raise RuntimeError("layout changed the solve")
    for count in (1, 8):
        timings = {layout: [] for layout in caps}
        for pair in range(-2, 9):
            outputs = []
            for layout in reversed(caps) if pair % 2 else caps:
                start = process_time_ns()
                outputs.append(reuse(layout, count))
                if pair >= 0:
                    timings[layout].append((process_time_ns() - start) / 1e6)
            if not torch.equal(
                outputs[0].view(torch.uint8), outputs[1].view(torch.uint8)
            ):
                raise RuntimeError("layout changed a normal product")
        for layout in caps:
            rows[layout][f"setup_and_{count}_normals_ms"] = median(timings[layout])
    return rows.values()


def process_peaks(layout):
    # Run each layout in its own fresh Linux process, without the PyTorch
    # profiler. The high-water mark includes imports and native libraries.
    import resource
    import sys

    from mrlang import _jacobian_precision as precision

    if sys.platform != "linux":
        raise RuntimeError("ru_maxrss units in this probe require Linux")
    _, solve, check, _ = _comparison(128)
    prepare = precision._step_plans
    row = dict(layout=layout)

    def peak():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    def setup(*args, **kwargs):
        plans = prepare(*args, **kwargs)
        row["through_setup_bytes"] = peak()
        return plans

    with patch.object(precision, "_step_plans", setup):
        row["before_setup_bytes"] = peak()
        result = solve(layout)
        row["through_solve_bytes"] = peak()
    row["independent_residual"] = check(layout, result)
    return row


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rss", choices=["tile", "retain"])
    mode.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.rss:
        rows = [process_peaks(args.rss)]
    elif args.reuse:
        rows = compare_reuse(128)
    else:
        rows = (profile(n) for n in (64, 128))
    for row in rows:
        print(json.dumps(row, allow_nan=False), flush=True)
