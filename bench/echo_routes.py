"""One MultiEcho execution route per process for #1018.

Run python -m bench.echo_routes listed --device cuda, then staged and apart,
and repeat each with --volume. Use a package with the model catalogue and
line libraries. No JIT or schedule search is needed.
"""

import argparse
import json
import statistics
import time

import mrlang as mr
import torch
from mrlang import _apply, _composed, _runtime
from mrlang._linop import Mix, as_given, form


def problem(shape, device):
    """The architecture.py echo workload and the #1018 3D counterpart."""
    echoes, coils = (12, 8) if len(shape) == 2 else (8, 4)
    gen = torch.Generator().manual_seed(151)
    maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=gen).to(device)
    maps /= maps.abs().square().sum(0).sqrt()
    torch.rand(*shape[:-1], 1, generator=gen)  # architecture.py's initial single mask
    model = mr.MultiEcho(torch.linspace(0.002, 0.02, echoes, device=device), shape)
    mask = (torch.rand(echoes, *shape[:-1], 1, generator=gen) < 0.4).float().to(device)
    encoding = mr.Sense(maps, mask=mask, image_shape=model.oshape)
    jac = model.linearize(model.initial(R2=20.0, water=0.9).to(device))
    x = torch.randn(*jac.ishape, dtype=torch.complex64, generator=gen).to(device)
    mix, projection = jac._factors()

    def reference():
        # No compressed normal, native pass, or catalogue kernel. Keep one
        # coil at a time and the full complex spectrum in CPU double.
        matrix = as_given(mix).cpu().cdouble()
        axes = tuple(range(1, 1 + len(shape)))
        image = x.cpu().cdouble()
        image[: projection.count].imag.zero_()
        z = (matrix * image).sum(1)
        summed = torch.zeros_like(z)
        binary = torch.fft.ifftshift(mask.cpu().expand_as(z), dim=axes)
        for coil in maps.cpu().cdouble():
            k = torch.fft.fftn(
                torch.fft.ifftshift(z * coil, dim=axes), dim=axes, norm="ortho"
            )
            k *= binary
            y = torch.fft.ifftn(k, dim=axes, norm="ortho")
            summed += torch.fft.fftshift(y, dim=axes) * coil.conj()
        out = (matrix.conj() * summed[:, None]).sum(0)
        out[: projection.count].imag.zero_()
        return out

    return jac.H @ encoding.N @ jac, x, reference


def listed(normal, device):
    text, weights = form(
        normal, device=device, dtype=torch.complex64, defer_phases=device.type == "cuda"
    )
    symbol = _runtime.symbol(text, normal._even())
    # Never substitute a JIT or pass plan. A line kernel gets no fallback.
    line = _runtime._line_kernel if device.type == "cuda" else _runtime._panel_kernel
    fn = line(text, None) if normal._even() else None
    kind = "line"
    if fn is None:
        kind = "plain"
        for lib in _runtime._libraries(device.type, False):
            if (fn := getattr(lib, symbol, None)) is not None:
                fn.restype = None
                break
    if fn is None:
        raise RuntimeError(f"listed MultiEcho kernel unavailable: {symbol}")
    plan = _apply.Plan([_apply.Step(normal, fn, weights)], True)
    held = []
    launch = _apply._launch(plan, device, torch.complex64, held)

    def call(x, keep=(plan, held)):
        return _apply._launched(launch, device, x, None, False, False)

    return call, {"symbol": symbol, "listed_kernel": kind}


def staged(normal, device):
    # Use the same native cuts as at_waists, bypassing only the preference
    # for the listed kernel. composed(normal) would not make these cuts.
    order, after, between, _ = _apply._in_order(normal)
    mixes = tuple(int(isinstance(getattr(f, "op", f), Mix)) for f in order)
    native = _apply.extension()
    if native is None:
        raise RuntimeError("model stage planner unavailable")
    cuts = native.stages(tuple(between), mixes)
    if after or len(cuts) != 2:
        raise RuntimeError("expected two native model stage cuts")
    stages = []
    for run in _apply._between(order, cuts):
        part = _composed.composed(_apply._product(run), device)
        if isinstance(part, str):
            raise RuntimeError(f"model stage unavailable: {part}")
        stages.append(part)

    def call(x):
        for op in stages:
            x = op._apply_native(x)
        return x

    return call, {
        "cuts": list(cuts),
        "passes": [s.passes for s in stages],
        "work_bytes": [8 * s.work for s in stages],
    }


def apart(normal, device):
    parts = _apply._model_apart(normal._factors(), device)
    if not parts or len(parts) != 3:
        raise RuntimeError("_model_apart unavailable on this device or budget")

    def call(x):
        for part in parts:
            x = _apply._run(part, x)
        return x

    return call, {"parts": [list(p.oshape) for p in parts]}


ROUTES = {"listed": listed, "staged": staged, "apart": apart}


def compare(route, shape, device, repeats):
    normal, x, reference = problem(shape, device)
    run, info = ROUTES[route](normal, x.device)
    expected = reference()
    before = x.clone()
    cuda = x.is_cuda

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def timed():
        sync()
        start = time.perf_counter_ns()
        y = run(x)
        sync()
        return y, (time.perf_counter_ns() - start) / 1e6

    y, first = timed()
    torch.testing.assert_close(y.cpu().cdouble(), expected, rtol=2e-4, atol=2e-5)
    del y
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    times = []
    for _ in range(repeats):
        y, elapsed = timed()
        times.append(elapsed)
        if len(times) < repeats:
            del y
    if cuda:
        info["torch_peak_increment"] = torch.cuda.max_memory_allocated() - base
        runtime = _runtime.runtime("cuda")
        info["native_retained"] = (
            runtime.mrlang_cuda_cached_bytes() + runtime.mrlang_cuda_fft_held_bytes()
        )
    torch.testing.assert_close(y.cpu().cdouble(), expected, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(x, before, atol=0, rtol=0)
    rel = float((y.cpu().cdouble() - expected).norm() / expected.norm())
    return dict(
        route=route,
        device=str(x.device),
        shape=shape,
        repeats=repeats,
        first_ms=first,
        median_ms=statistics.median(times),
        relative_error=rel,
        **info,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=ROUTES)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--volume", action="store_true")
    parser.add_argument("--repeat", type=int, default=9)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    shape = (48, 96, 90) if args.volume else (192, 180)
    print(
        json.dumps(compare(args.route, shape, torch.device(args.device), args.repeat))
    )


if __name__ == "__main__":
    main()
