"""Probe #404 CPU normal operators in fresh processes.

python -m bench.schedule_cpu_routes pf48 --pattern shifted --repeat 7

The default explicit mask samples from index zero and keeps the first 3/4
of the second axis for partial Fourier. Shifted uses tools.patterns.lattice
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

CASES = {
    "pf48": ((48, 96, 96), 2),
    "pf96": ((96, 160, 160), 2),
    "3x2": ((64, 128, 128), 3),
    "3x2-control": ((66, 128, 128), 3),
}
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


def _check_calls(route, before, after):
    counts = tuple(after[k] - before[k] for k in ("fused", "plain"))
    if counts != ((1, 0) if route == "lines" else (0, 0)):
        raise Miss(f"unexpected listed line/fallback counts {counts}")


def _mask(pattern, shape, stride):
    pf = 0.75 if stride == 2 else 1.0
    if pattern == "shifted":
        from tools.patterns import lattice

        return lattice(shape, ry=2, rz=stride, pf=pf).float()
    import torch

    z, y, _ = shape
    mask = torch.zeros(z, y)
    stop = round(y * pf)
    mask[::stride, :stop:2] = 1
    return mask


def _grid(module, mask, shape, stride, record):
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
    if f.fold != stride * 2:
        raise Miss("effective fold differs from requested acceleration")
    return f.fold


def _bind(route, op, x, out, record):
    from mrlang import _apply, _composed

    if route == "passes":
        made = _composed.composed(op, x.device)
        if isinstance(made, str):
            raise Miss(made)
        record.update(passes=made.passes, launches=made.launches, work=made.work)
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


def _worker(args, record):
    import torch

    import mrlang as mr
    from mrlang import _lattice, _runtime

    torch.set_num_threads(args.threads)
    record.update(cpu_level=_runtime.cpu_level(), torch_version=torch.__version__)
    shape, stride = CASES[args.case]
    mask = _mask(args.pattern, shape, stride)
    record.update(requested=[stride, 2], acquired=int(mask.count_nonzero()))
    fold = _grid(_lattice, mask, shape, stride, record)
    mask = mask[..., None]
    g = torch.Generator().manual_seed(404)
    maps = torch.randn(8, *shape, dtype=torch.complex64, generator=g)
    x = torch.randn(*shape, dtype=torch.complex64, generator=g)
    out = torch.empty_like(x)
    normal = mr.Sense(maps, mask=mask).N
    op = _lattice.stand_in(normal, x.device)
    record["short"] = getattr(op, "_short_why", None)
    folds = [
        math.prod(f.ishape) // math.prod(f.oshape)
        for f in map(_lattice._plainly, op._factors())
        if isinstance(f, _lattice.Fold)
    ]
    record["folds"] = folds
    if math.prod(folds) != fold**2:
        raise Miss("lowered normal product lacks the requested fold pair")
    run = _bind(args.route, op, x, out, record)
    samples = []
    for i in range(args.repeat + 1):
        before = dict(_runtime.LINE_CALLS)
        start = time.perf_counter_ns()
        got = run()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        _check_calls(args.route, before, _runtime.LINE_CALLS)
        if got.data_ptr() != out.data_ptr():
            raise Miss("bound kernel did not return supplied output")
        if i:
            samples.append(elapsed)
    # A Cartesian normal is circulant before applying coil maps. Image shifts
    # cancel, leaving only the shift of the sampling weights.
    weights = torch.fft.ifftshift(mask)
    reference = torch.zeros_like(x)
    for coil in maps:
        data = torch.fft.fftn(coil * x)
        reference += coil.conj() * torch.fft.ifftn(data * weights)
    error = float((out - reference).norm() / reference.norm())
    record["relative_error"] = error if math.isfinite(error) else None
    if not math.isfinite(error) or error > 1e-4:
        raise ArithmeticError("independent FFT reference mismatch")
    record.update(status="verified", samples_ms=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument(
        "--pattern", choices=("explicit", "shifted"), default="explicit"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--route", choices=ROUTES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.repeat, args.threads) < 1:
        parser.error("repeat and threads must be positive")
    if args.route:
        record = dict(vars(args), pid=os.getpid(), shape=CASES[args.case][0])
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
