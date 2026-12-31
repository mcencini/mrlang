"""Probe #404 CPU Sense operators in fresh processes.

python -m bench.schedule_cpu_routes pf48 --pattern shifted --repeat 7

The default explicit mask samples from index zero and keeps the first 3/4
of the second axis in pf48 and pf96. Shifted uses tools.patterns.lattice
and keeps the last 3/4. The nominal 3x2 grid is paired with a divisible
control. Verify the mask's true lattice, a Fold in the lowered operator and
the bound call on each repetition. Times exclude setup and reference checks.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

from bench.schedule_boundaries import probes

CASES = {
    "pf48": ((48, 96, 96), 2),
    "pf96": ((96, 160, 160), 2),
    "regular48": ((48, 96, 96), 2),
    "plane256": ((256, 256), 2),
    "plane512": ((512, 512), 2),
    "3x2": ((64, 128, 128), 3),
    "3x2-control": ((66, 128, 128), 3),
}
# Cross the same shapes at every thread count. Each is a full-grid,
# irregular mask so no shortened transform changes the nominal size.
BOUNDARIES = {"x".join(map(str, probe.shape)): probe.shape for probe in probes()}
ROUTES = ("passes", "lines", "plain")


class Miss(Exception):
    """No timing is valid for this requested route."""


def _environment(route, threads):
    return dict(
        os.environ,
        MRLANG_JIT="0",
        MRLANG_WISDOM="0",
        MRLANG_SHORT="1",
        MRLANG_COMPOSED="1" if route == "passes" else "0",
        MRLANG_LINES_CPU="1",
        MRLANG_LINES="lines" if route == "lines" else "plain",
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
    )


def _check_calls(route, before, after, *, counted_passes=False):
    counts = tuple(after[k] - before[k] for k in ("fused", "plain"))
    fused = route == "lines" or (route == "passes" and counted_passes)
    if counts != (int(fused), 0):
        raise Miss(f"unexpected listed line/fallback counts {counts}")


def _mask(pattern, shape, stride, *, partial=False):
    pf = 0.75 if partial else 1.0
    if pattern == "shifted":
        from tools.patterns import lattice

        return lattice(shape, ry=2, rz=stride, pf=pf).float()
    import torch

    z, y = shape[:2]
    mask = torch.zeros(z, y)
    stop = round(y * pf)
    mask[::stride, :stop:2] = 1
    return mask


def _grid(module, mask, shape, record):
    # _on_grid tries both mask and mask.T. The cheaper orientation can
    # express the same shifted lattice with different spacing and period.
    regular = module._on_grid(mask, (1, 2), (8, *shape))
    if regular is None:
        raise Miss("no regular lattice found")
    f = regular.found
    record["grid"] = dict(
        axes=regular.axes,
        spacing=f.spacing,
        period=f.p,
        step=f.step,
        fold=f.fold,
        together=regular.together,
        short=f.short,
    )
    return f.fold


def _bind(route, op, x, out, record):
    from mrlang import _apply, _composed

    if route == "passes":
        made = _composed.composed(op, x.device)
        if isinstance(made, str):
            raise Miss(made)
        # #404 counts CPU passes as one fused call. Older main binds
        # any_run directly without incrementing the line counters.
        record.update(
            parts=made.parts,
            passes=made.passes,
            launches=made.launches,
            work=made.work,
            counted_passes=hasattr(type(made), "called"),
        )
        return lambda: made._apply_native(x, out)

    # Bind this exact product. _plan would try stand_in a second time and
    # could split the product, thereby timing a different operation graph.
    try:
        step = _apply._step(op, x.device, x.dtype)
    except _apply.MissingKernel as error:
        raise Miss(str(error)) from error
    if step is None:
        raise Miss("no single listed kernel")
    plan = _apply.Plan([step], fused=True)
    fn = step.fn
    if bool(getattr(fn, "fused", False)) != (route == "lines"):
        raise Miss("requested listed variant unavailable")
    record["symbol"] = getattr(fn, "form", getattr(fn, "__name__", None))
    held = []
    launch = _apply._launch(plan, x.device, x.dtype, held)
    # Keep packed operands alive for the lifetime of the launch.
    return lambda held=held, plan=plan: launch.run(x, out, False, False)


def _peak_bytes():
    """Process high-water mark, including imports and live tensors."""
    if sys.platform not in ("linux", "darwin"):
        return None
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * (1024 if sys.platform == "linux" else 1)


def _reference(operator, maps, mask, x):
    import torch

    def transform(fn, values):
        result = fn(torch.fft.ifftshift(values), norm="ortho")
        return torch.fft.fftshift(result)

    if operator == "forward":
        return torch.stack(
            [mask * transform(torch.fft.fftn, coil * x) for coil in maps]
        )
    result = torch.zeros_like(maps[0])
    for i, coil in enumerate(maps):
        data = (
            x[i]
            if operator == "adjoint"
            else mask * transform(torch.fft.fftn, coil * x)
        )
        result += coil.conj() * transform(torch.fft.ifftn, mask * data)
    return result


def _check_folds(module, op, expected, record):
    # Both one-way operators have a fold and a scatter/gather at the
    # samples. Check each direction independently, including split folds.
    down, up = [], []
    for factor in op._factors():
        f = module._plainly(factor)
        if isinstance(f, module.Fold):
            way = down if f is factor else up
            way.append(math.prod(f.ishape) // math.prod(f.oshape))
    record.update(folds=down, unfolds=up)
    if math.prod(down) != expected or math.prod(up) != expected:
        raise Miss("lowered product lacks the expected fold pair")


def _worker(args, record):
    import mrlang as mr
    import torch
    from mrlang import _lattice, _runtime

    torch.set_num_threads(args.threads)
    record.update(
        cpu_level=_runtime.cpu_level(),
        torch_version=torch.__version__,
        fft_library=_runtime.fft_library(),
        threads_attached=_runtime.threads_attached(),
        core_cache_kib_override=os.environ.get("MRLANG_CORE_CACHE"),
    )
    if torch.get_num_threads() != args.threads or (
        args.threads > 1 and not record["threads_attached"]
    ):
        raise Miss("requested CPU thread pool unavailable")
    shape = record["shape"]
    g = torch.Generator().manual_seed(404)
    if args.case in BOUNDARIES:
        mask = torch.rand(shape, generator=g).round()
        expected = requested = 1
        record.update(pattern="irregular", nominal_bytes=8 * math.prod(shape))
    else:
        _, stride = CASES[args.case]
        mask = _mask(args.pattern, shape, stride, partial=args.case.startswith("pf"))
        requested = 2 if args.effective else stride * 2
        record.update(requested=[stride, 2])
        expected = _grid(_lattice, mask, shape, record)
        if len(shape) == 3:
            mask = mask[..., None]
    record["acquired"] = int(mask.count_nonzero())
    maps = torch.randn(8, *shape, dtype=torch.complex64, generator=g)
    sense = mr.Sense(maps, mask=mask)
    target = sense
    if args.operator == "normal":
        target = sense.N
    elif args.operator == "adjoint":
        target = sense.H
    x = torch.randn(target.ishape, dtype=torch.complex64, generator=g)
    # Fault in the output pages before measuring the process high-water mark.
    out = torch.full(target.oshape, float("nan"), dtype=x.dtype)
    record["peak_before_plan_bytes"] = _peak_bytes()
    start = time.perf_counter_ns()
    op = _lattice.stand_in(target, x.device)
    record["short"] = getattr(op, "_short_why", None)
    _check_folds(_lattice, op, expected, record)
    if expected != requested:
        raise Miss("effective fold differs from requested acceleration")
    run = _bind(args.route, op, x, out, record)
    record["bind_ms"] = (time.perf_counter_ns() - start) / 1e6
    counters = _runtime.counters()
    samples = []
    for i in range(args.repeat + 1):
        before = dict(_runtime.LINE_CALLS)
        start = time.perf_counter_ns()
        got = run()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        _check_calls(
            args.route,
            before,
            _runtime.LINE_CALLS,
            counted_passes=record.get("counted_passes", False),
        )
        if got.data_ptr() != out.data_ptr():
            raise Miss("bound kernel did not return supplied output")
        if i:
            samples.append(elapsed)
    record["peak_through_run_bytes"] = _peak_bytes()
    record["runtime_counts"] = {
        k: value - counters[k] for k, value in _runtime.counters().items()
    }
    reference = _reference(args.operator, maps, mask, x)
    error = float((out - reference).norm() / reference.norm())
    record["relative_error"] = error if math.isfinite(error) else None
    if not math.isfinite(error) or error > 1e-4:
        raise ArithmeticError("independent FFT reference mismatch")
    record.update(status="verified", samples_ms=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*CASES, *BOUNDARIES])
    parser.add_argument(
        "--operator", choices=("normal", "forward", "adjoint"), default="normal"
    )
    parser.add_argument(
        "--effective", action="store_true", help="require fold 2 on nominal 3x2"
    )
    parser.add_argument(
        "--pattern", choices=("explicit", "shifted"), default="explicit"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--route", choices=ROUTES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.repeat, args.threads) < 1:
        parser.error("repeat and threads must be positive")
    if args.effective and args.case != "3x2":
        parser.error("--effective applies only to nominal 3x2")
    if args.case in BOUNDARIES and args.pattern != "explicit":
        parser.error("boundary cases use fixed irregular sampling")
    if args.route:
        shape = BOUNDARIES.get(args.case) or CASES[args.case][0]
        record = dict(vars(args), pid=os.getpid(), shape=shape)
        try:
            _worker(args, record)
        except Miss as error:
            record.update(status="coverage_miss", reason=str(error))
        except (ImportError, OSError, RuntimeError, ArithmeticError) as error:
            record.update(status="error", reason=str(error))
        print(json.dumps(record, allow_nan=False), flush=True)
        return int(record["status"] == "error")
    failed = False
    for route in ROUTES:
        cmd = [sys.executable, "-m", "bench.schedule_cpu_routes", *sys.argv[1:]]
        result = subprocess.run(
            [*cmd, "--route", route], env=_environment(route, args.threads), check=False
        )
        failed |= result.returncode != 0
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
