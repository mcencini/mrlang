"""Coil kernels and rebound weights against independent complex128 FFTs.

PYTHONPATH=src python bench/check_schedule_maps.py
PYTHONPATH=src:src/tests python bench/check_schedule_maps.py --emulate

After writes, renew and reacquire private forced handles (#639).
The expanded cases isolate the same path as test_maps_where_used. The bank
control leaves the map policy alone. Gradients use the public live operator,
separately from forcing the native forward, adjoint and normal schedules.
"""

import argparse
import tempfile
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _composed
from schedule_probe_plan import forced

CPU = torch.device("cpu")


def random(shape, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def maps(k, scale, oversampling):
    # Crop or pad once in frequency space, then take the central image.
    shape = scale.shape
    wide = tuple(round(n * oversampling) for n in shape)

    def middle(a, b):
        i = a // 2 - b // 2
        return slice(i, i + b)

    sizes = k.shape[1:]
    common = tuple(map(min, sizes, wide))
    grid = torch.zeros((len(k), *wide), dtype=torch.complex128)
    into = (slice(None), *map(middle, wide, common))
    take = (slice(None), *map(middle, sizes, common))
    grid[into] = k[take].cdouble()
    axes = tuple(range(1, k.ndim))
    centre = torch.fft.ifftshift(grid, dim=axes)
    image = torch.fft.ifftn(centre, dim=axes, norm="ortho")
    image = torch.fft.fftshift(image, dim=axes)
    return image[(slice(None), *map(middle, wide, shape))] * scale.double()


def gradients(k, scale, factor, x, y):
    # Live weights bypass the forced plan. Check input, kernels and scale.
    args = [v.detach().clone().requires_grad_() for v in (k, scale, x)]
    op = mr.CoilKernels(args[0], x.shape, factor, args[1])
    got = torch.autograd.grad(op(args[2]), args, y)
    want = maps(*args[:2], factor) * args[2].cdouble()
    ref = torch.autograd.grad(want, args, y.cdouble())
    for actual, expected in zip(got, ref, strict=True):
        torch.testing.assert_close(actual, expected, rtol=5e-5, atol=5e-5)


def products(shape, kernel, factor):
    k = random((3, *kernel), 10)
    scale = random((*shape[:-1], 2 * shape[-1]), 11).real[..., ::2].abs() + 0.5
    scale = scale.transpose(-1, -2).contiguous().transpose(-1, -2)
    coil = mr.CoilKernels(k, shape, factor, scale)
    axes = tuple(range(1, len(shape) + 1))
    x, y = random(shape, 12), random(coil.oshape, 13)
    yield "grad", lambda: gradients(k, scale, factor, x, y)
    fft = mr.FFT(coil.oshape, axes=axes, centred=False)
    op = fft @ coil
    mask = random(shape, 15).real.contiguous()
    masked = mr.Multiply(mask, op.oshape) @ op
    original, gain = k.clone(), scale.clone()
    refs = []
    for label, sample, weight in (
        ("initial", original, gain),
        ("kernel", random(k.shape, 14), gain),
        ("scale", original, gain.flip(-1)),
        ("restore", original, gain),
    ):
        w = maps(sample, weight, factor)
        a = torch.fft.fftn(w * x.cdouble(), dim=axes, norm="ortho")
        ah = torch.fft.ifftn(y.cdouble(), dim=axes, norm="ortho")
        back = (w.conj() * ah).sum(0)
        filtered = torch.fft.ifftn(a * mask.double().square(), dim=axes, norm="ortho")
        normal = (w.conj() * filtered).sum(0)
        refs.append((label, sample, weight, (a, back, normal)))

    def steps(index):
        for label, sample, weight, values in refs:
            coil.kernels.copy_(sample)
            coil.scale.copy_(weight)
            yield label, values[index]

    yield "A", (op, x, lambda _: steps(0))
    yield "AH", (op.H, y, lambda _: steps(1))
    yield "N", (masked.H @ masked, x, lambda _: steps(2))


def rebound():
    # The first and last use the same addresses. The middle two include a
    # gap, a repeated read and a reversal within the same allocation.
    shape = (1, 8, 8)
    w, x = random((14, 8, 8), 20), random((6, 8, 8), 21)
    f = mr.FFT(shape, axes=1, centred=False)
    weights = [torch.empty(shape, device="meta", dtype=w.dtype) for _ in range(6)]
    t = [mr.Multiply(v) @ f for v in weights]
    op = mr.block_diag([mr.hstack(t[:3]), mr.hstack(t[3:])])
    fx = torch.fft.fft(x.cdouble(), dim=1, norm="ortho")
    plain = (0, 1, 2, 3, 4, 5)

    def steps(made):
        for order in (plain, (0, 1, 3, 4, 5, 7), (6, 6, 8, 9, 8, 6), plain):
            views = [w[j : j + 1] for j in order]
            made.given(torch.empty(0, 3, dtype=torch.float64), views)
            yield order, (torch.cat(views) * fx).reshape(2, 3, 8, 8).sum(1)

    return op, x, steps


def exercise(label, fixture, counts):
    op, x, steps = fixture
    names = _composed.ways(op, CPU, lacking=False)
    print(label, "ways", len(names), list(names), flush=True)
    if not names:
        counts["unavailable"] += 1
        print("UNAVAILABLE", label, _composed.composed(op, CPU))
        return
    for name in names:
        made = forced(op, CPU, name)
        if isinstance(made, str):
            counts["fail"] += 1
            print("FAIL", label, name, made)
            continue
        counts[label.split("/")[0]] += 1
        start = random(op.oshape, 22)
        for stage, expected in steps(made):
            for add in (False, True):
                counts["calls"] += 1
                arg = x.clone()
                made = forced(op, CPU, name)
                if isinstance(made, str):
                    raise RuntimeError((label, stage, name, made))
                got = made._apply_native(arg, start.clone(), add=add)
                want = expected + start.cdouble() if add else expected
                peak = max(1.0, float(want.abs().max()))
                error = float((got - want).abs().max()) / peak
                if not error <= 5e-5 or not torch.equal(arg, x):
                    print("FAIL", label, name, stage, add, error, flush=True)
                    counts["fail"] += 1


def public_bank():
    """Distinguish a stale public call from a stale low-level plan."""
    shape = (8, 8)
    k = random((3, 3, 4), 10)
    x = random(shape, 12)
    scale = torch.ones(shape)
    op = mr.CoilKernels(k, shape, scale=scale)
    first = op(x).clone()
    torch.testing.assert_close(
        first.cdouble(), maps(k, scale, 1) * x, atol=5e-5, rtol=5e-5
    )
    stale = []
    for field in ("kernels", "scale"):
        weight = getattr(op, field)
        old = weight.clone()
        weight.zero_()
        try:
            reused = op(x).clone()
            fresh = mr.CoilKernels(op.kernels, shape, scale=op.scale)(x)
            print("public", field, float(reused.abs().max()), float(fresh.abs().max()))
            torch.testing.assert_close(fresh, torch.zeros_like(fresh), atol=0, rtol=0)
            if not torch.equal(reused, fresh):
                stale.append(field)
        finally:
            weight.copy_(old)
        torch.testing.assert_close(op(x), first, atol=5e-5, rtol=5e-5)
    if stale:
        raise AssertionError(f"public and fresh results differ for {stale}")


def run():
    counts = Counter()
    exercise("bind", rebound(), counts)
    for mode, shape, kernel, factor in (
        ("expanded", (8, 8), (3, 4), 1.0),
        ("expanded", (8, 8, 8), (3, 4, 5), 1.0),
        ("expanded", (5, 8, 8), (3, 4, 5), 2.0),
        ("expanded", (8, 8), (3, 9), 1.0),
        ("bank", (8, 8), (3, 4), 1.0),
    ):
        flag = patch.object(_composed, "WHOLE_MAPS", 0)
        with flag if mode == "expanded" else nullcontext():
            for part, fixture in products(shape, kernel, factor):
                label = f"{mode}/{shape}/{kernel}/{part}"
                if part != "grad":
                    exercise(label, fixture, counts)
                    continue
                try:
                    fixture()
                    counts["grad"] += 1
                except AssertionError as error:
                    counts["fail"] += 1
                    print("FAIL", label, error)
    print(dict(counts))
    missing = any(not counts[k] for k in ("expanded", "bind", "bank"))
    return int(bool(counts["fail"]) or missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emulate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ExitStack() as stack:
        if args.emulate:
            import card_on_host

            folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            unit = card_on_host.RUNTIME / "cuda" / "lines" / "any.cu"
            lib = card_on_host.lines(folder, unit, guarded=True)
            target = _composed._entries(lib)
            stack.enter_context(
                patch.object(_composed, "_library", return_value=target)
            )
        status = run()
        if not args.emulate:
            public_bank()
        return status


if __name__ == "__main__":
    raise SystemExit(main())
