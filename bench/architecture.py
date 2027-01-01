"""One fixed development workload per process for #151. No schedule search data."""

import argparse
import json
import resource
import statistics
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang.uncertainty import Noisy, covariance


# Reproduce the six #854 development controls from solvers_card.py at
# dfeab853, with one method and budget per fresh process.
def maps(coils, shape):
    axes = [torch.linspace(-1, 1, n) for n in shape]
    x = torch.meshgrid(*axes, indexing="ij")
    out = []
    for k in range(coils):
        a = torch.tensor(2 * torch.pi * k / coils)
        r = (x[-1] - a.cos()) ** 2 + (x[-2] - a.sin()) ** 2
        out.append(torch.exp(-r / 2 + 1j * (x[-1] * a.cos() + x[-2] * a.sin() + a)))
    m = torch.stack(out)
    return (m / m.abs().square().sum(0).sqrt()).to(torch.complex64)


def problems(flat=(256, 256), volume=(128, 192, 192)):
    g = torch.Generator().manual_seed(4)
    # Whole readouts along the last axis are missing or there.
    lines = (torch.rand(flat[0], 1, generator=g) < 0.35).float().expand(flat).clone()
    lines[flat[0] * 15 // 32 : flat[0] * 17 // 32] = 1
    every = torch.zeros(flat)
    every[:, ::2] = 1
    both = torch.zeros(flat)
    both[::2, ::2] = 1
    some = (
        (torch.rand(*volume[:-1], 1, generator=g) < 0.3).float().expand(volume).clone()
    )
    twice = torch.zeros(volume)
    twice[::2, ::2] = 1
    dense = torch.randn(12, 4, *flat, dtype=torch.complex64, generator=g)
    return {
        "random": (flat, lines),
        "every": (flat, every),
        "both": (flat, both),
        "mix": (None, dense),
        "volume": (volume, some),
        "volume-both": (volume, twice),
    }


def operator(shape, given, to):
    if shape is None:
        return mr.Mix(to(given), (given.shape[1], *given.shape[2:]))
    axes = tuple(range(1, len(shape) + 1))
    E = mr.FFT((8, *shape), axes) @ mr.Coils(to(maps(8, shape)), shape)
    return mr.Diagonal(to(given), (8, *shape)) @ E


def _setup_peaks(report):
    for name, value in (
        ("setup_peak_bytes", torch.cuda.max_memory_allocated()),
        ("setup_reserved_peak_bytes", torch.cuda.max_memory_reserved()),
    ):
        report[name] = max(report.get(name, 0), value)


@contextmanager
def _tuning_peaks(report):
    """Preserve the absolute high-water marks before each per-trial reset.

    This benchmark owns one process and device. The tuner synchronizes before
    resetting, outside its solve timer. Keep the resets and their semantics.
    """
    reset = torch.cuda.reset_peak_memory_stats

    def observe(*args, **kwargs):
        _setup_peaks(report)
        return reset(*args, **kwargs)

    with patch.object(torch.cuda, "reset_peak_memory_stats", observe):
        yield


@contextmanager
def _cg_parts(report):
    """Observe the two counter reads already made by _cg_on_card.

    The first clears stale counts. The last supplies the maximum iteration
    count (#961), which alone cannot tell how much work all slabs took.
    """
    from mrlang import _native

    read = _native.solves
    counts = []

    def observe(like):
        result = read(like)
        counts.append(result[0])
        return result

    with patch.object(_native, "solves", observe):
        yield
    if counts:
        work = report["solves"][-1]
        if (
            len(counts) != 2
            or work["method"] != "cg"
            or counts[-1].most != work["iterations"]
        ):
            raise RuntimeError("native CG counts do not match the measured solve")
        work["cg_parts"] = counts[-1]._asdict()


def solver(case, shape, device, pattern, report):
    flat, volume = (256, 256) if len(shape) == 3 else shape, (
        shape if len(shape) == 3 else (1, *shape)
    )
    dims, given = problems(flat, volume)[pattern]
    op = operator(dims, given, lambda x: x.to(device))
    g = torch.Generator().manual_seed(5)
    x = torch.randn(op.ishape, dtype=torch.complex64, generator=g).to(device)
    data = op(x)
    noise = torch.randn(data.shape, dtype=data.dtype, generator=g).to(device)
    data += 0.02 * data.abs().square().mean().sqrt() * noise
    options = dict(damp=0.1, tol=1e-4, iters=400)
    plan = None
    report.update(options=options, solves=[])
    if case == "timed":
        with _tuning_peaks(report) if data.is_cuda else nullcontext():
            plan = mr.tune_least_squares(op, data, allow_normal=True, **options)
        report.update(
            tuning_ms=plan.tuning_ns / 1e6,
            selected=plan.method,
            selected_check=plan.check,
            baseline=plan.baseline.method,
            break_even=plan.break_even(),
            trials=[
                dict(
                    method=t.method,
                    check=t.check,
                    median_ns=t.median_ns,
                    times_ns=t.times_ns,
                    iterations=t.iterations,
                    relative_residuals=t.relative_residuals,
                    added_peak_bytes=t.peak_bytes,
                    refused=t.rejection,
                )
                for t in plan.trials
            ],
        )

    def solve():
        result = (
            plan.solve(data)
            if plan is not None
            else mr.least_squares(
                op, data, method=case, allow_normal=case == "auto", **options
            )
        )
        expected = plan.method if plan is not None else case
        if expected != "auto" and expected != result.method:
            raise RuntimeError(f"locked {expected} returned {result.method}")
        if not result.converged:
            raise RuntimeError(result.reason)
        # Iterations can vary across replays. Preserve the final summary
        # and a one-to-one history alongside times_ms and the memory peaks.
        work = result._asdict()
        del work["x"]
        report["solves"].append(work)
        report.update(work)
        return result.x

    def check(y):
        error = op.H(op(y) - data) + options["damp"] ** 2 * y
        ratio = error.norm() / op.H(data).norm()
        report.update(true_normal_relative=float(ratio))
        if not ratio <= options["tol"]:
            raise RuntimeError(f"normal residual exceeds tolerance {ratio}")
        if len(shape) == 2:
            host = operator(dims, given, lambda t: t)
            truth = mr.least_squares(
                host, data.cpu(), method="lsmr", damp=0.1, iters=4000, tol=3e-6
            )
            if not truth.converged:
                raise RuntimeError("CPU reference did not converge")
            report.update(
                image_relative=float((y.cpu() - truth.x).norm() / truth.x.norm())
            )

    return solve, check


METHODS = ("auto", "cg", "lsmr", "lsqr", "timed", "direct")


TRAINING = tuple(
    f"{mode}-{prior}"
    for mode in ("unroll", "point", "stopped")
    for prior in ("tv", "tgv")
)


def training(case, normal, b, axes, report, native):
    """The same loss from zero, across both storage implementations."""
    mode, kind = case.split("-")
    penalty = (
        mr.priors.TotalGeneralizedVariation
        if kind == "tgv"
        else mr.priors.TotalVariation
    )
    weight = torch.tensor(
        0.05, dtype=torch.float32, device=b.device, requires_grad=True
    )
    block = mr.PRIDUBlock(penalty(axes, weight))
    block.native = native
    tolerance = 0.05 if mode == "stopped" else 0.0
    model = (
        mr.Unrolled(block, 6)
        if mode == "unroll"
        else mr.FixedPoint(block, 24, tolerance)
    )
    if report is not None:
        report.update(native_requested=native, tolerance=tolerance, iterations=[])

    def run():
        rhs = b.detach().requires_grad_()
        image = model(normal, rhs)
        loss = image.abs().square().sum()
        gradient, level = torch.autograd.grad(loss, (rhs, weight))
        if report is not None:
            counts = (
                (6, 6)
                if mode == "unroll"
                else (model.iterations, model.backward_iterations)
            )
            report["iterations"].append(counts)
        # Pack for comparison on the host after measuring the step.
        return gradient, loss.detach(), level

    return run, lambda _: None


def workload(case, shape, device, pattern=None, report=None, *, native=True):
    if case in METHODS:
        return solver(
            case,
            shape,
            device,
            pattern or ("volume" if len(shape) == 3 else "random"),
            {} if report is None else report,
        )
    g = torch.Generator().manual_seed(151)

    def sample(*size):
        return torch.randn(*size, generator=g, dtype=torch.complex64).to(device)

    if case == "variance":
        noise = Noisy(sample(*shape).real.contiguous())

        def variance():
            return covariance(
                lambda x: 0.125 * x,
                noise,
                space=len(shape),
                method="gradients",
                check=False,
            ).variance(0)

        return variance, lambda y: torch.testing.assert_close(
            y, torch.full_like(y, 1 / 64)
        )

    maps = sample(8, *shape)
    maps /= maps.abs().square().sum(0).sqrt()
    mask = (torch.rand(*shape[:-1], 1, generator=g) < 0.4).expand(shape)
    op = mr.Sense(maps, mask=mask.float().to(device))
    if case == "echo":
        model = mr.MultiEcho(torch.linspace(0.002, 0.02, 12, device=device), shape)
        mask = (torch.rand(12, *shape[:-1], 1, generator=g) < 0.4).float().to(device)
        encoding = mr.Sense(maps, mask=mask, image_shape=model.oshape)
        jac = model.linearize(model.initial(R2=20.0, water=0.9).to(device))
        x = sample(*jac.ishape)
        normal = jac.H @ encoding.N @ jac

        def verify(y):
            z = jac(x)
            expected = jac.H(encoding.H(encoding(z)))
            torch.testing.assert_close(y, expected, rtol=2e-4, atol=2e-5)

        return lambda: normal(x), verify
    b = sample(*shape)
    if case.startswith("real-"):
        op = op @ mr.RealImage(None, shape)
        b = b.real + 0j
        case = case.removeprefix("real-")
    axes = tuple(range(-len(shape), 0))
    if case in TRAINING:
        return training(case, op.N, b, axes, report, native)
    prior = (
        mr.priors.TotalGeneralizedVariation
        if "tgv" in case
        else mr.priors.TotalVariation
    )(axes, 0.01)

    def run():
        if case.startswith("admm"):
            return mr.admm(op.N, b, prior, iters=5, cg_iters=4, cg_tol=0.0)
        x = b.detach().requires_grad_(case.startswith("grad"))
        if case == "grad-cg":
            out = mr.cg(op.N, x, lam=0.5, iters=24, tol=1e-6)
        elif case in ("fista", "grad-fista", "l1"):
            prox = mr.priors.L1(0.01) if case == "l1" else mr.priors.Box(-0.2, 0.4)
            out = mr.fista(op.N, x, prox, step=0.9, iters=8)
        else:
            out = mr.pridu(op.N, x, prior, step=0.9, iters=8)
        if x.requires_grad:
            return torch.autograd.grad(out.abs().square().sum(), x)[0]
        return out

    return run, lambda _: None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case",
        choices=[
            *METHODS,
            *TRAINING,
            "variance",
            "echo",
            "real-l1",
            "real-admm-tv",
            "real-admm-tgv",
            "grad-cg",
            "grad-fista",
            "fista",
            "admm-tv",
            "admm-tgv",
            "pridu-tv",
            "pridu-tgv",
            "grad-tv",
            "grad-tgv",
        ],
    )
    parser.add_argument("shape", help="e.g. 64x96x128")
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--budget")
    parser.add_argument(
        "--recorded",
        action="store_true",
        help="training control with native block disabled",
    )
    parser.add_argument(
        "--pattern", choices=["random", "every", "both", "mix", "volume", "volume-both"]
    )
    parser.add_argument("--repeat", type=int, default=5)
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--save", type=Path)
    files.add_argument("--compare", type=Path)
    args = parser.parse_args()
    shape = tuple(map(int, args.shape.split("x")))
    if len(shape) not in (2, 3) or min(shape) < 1 or args.repeat < 1:
        parser.error("use a positive plane or volume and at least one warm repeat")
    if args.recorded and args.case not in TRAINING:
        parser.error("--recorded is only for the training controls")
    card = args.device == "cuda"
    timings, peaks, reserved = [], [], []
    if args.pattern and (
        args.case not in METHODS
        or args.pattern.startswith("volume") != (len(shape) == 3)
    ):
        parser.error("solver pattern does not match the workload dimensions")
    if args.case in METHODS and args.pattern is None:
        args.pattern = "volume" if len(shape) == 3 else "random"
    report = {}
    allocated, live = [], []
    if card:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    with mr.memory(budget=args.budget):
        begin = time.perf_counter()
        run, check = workload(
            args.case,
            shape,
            args.device,
            args.pattern,
            report,
            native=not args.recorded,
        )
        if card:
            torch.cuda.synchronize()
            _setup_peaks(report)
            report.update(device_name=torch.cuda.get_device_name())
        report.update(setup_ms=1000 * (time.perf_counter() - begin))
        for i in range(args.repeat + 1):
            if card:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
            measure_cg = card and args.case in METHODS
            with _cg_parts(report) if measure_cg else nullcontext():
                start = time.perf_counter()
                out = run()
                if card:
                    torch.cuda.synchronize()
                timings.append(1000 * (time.perf_counter() - start))
            if card:
                allocated.append(torch.cuda.max_memory_allocated())
                peaks.append(torch.cuda.max_memory_allocated() - before)
                reserved.append(torch.cuda.max_memory_reserved())
                free, total = torch.cuda.mem_get_info()
                live.append(total - free)
            if i < args.repeat:
                del out
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if card:
            from mrlang import _runtime

            report.update(
                driver_used_after_bytes=live,
                retained_scratch_bytes=_runtime.release_scratch(
                    (out[0] if args.case in TRAINING else out).device
                ),
            )
        check(out)
    if args.case in TRAINING:
        grad, loss, level = out
        report.update(loss=loss.item(), weight_gradient=level.item())
        out = torch.cat((grad.cpu().flatten(), torch.stack((loss.cpu(), level.cpu()))))
    else:
        out = out.detach().cpu()
    if not torch.isfinite(out).all():
        raise ValueError("nonfinite result")
    if args.case.startswith("real-") and out.is_complex() and out.imag.count_nonzero():
        raise ValueError("real constraint lost")
    if args.save:
        with args.save.open("xb") as target:
            torch.save(out, target)
    if args.compare:
        ref = torch.load(args.compare, map_location="cpu", weights_only=True)
        torch.testing.assert_close(out, ref, rtol=2e-4, atol=2e-5)
    print(
        json.dumps(
            dict(
                **report,
                case=args.case,
                pattern=args.pattern,
                torch=torch.__version__,
                cuda=torch.version.cuda,
                allocated_peak_bytes=allocated,
                shape=shape,
                device=args.device,
                budget=args.budget,
                first_ms=timings[0],
                median_ms=statistics.median(timings[1:]),
                times_ms=timings,
                added_peak_bytes=peaks,
                reserved_peak_bytes=reserved,
                linux_peak_rss_kib=rss,
                compared=bool(args.compare),
            )
        )
    )


if __name__ == "__main__":
    main()
