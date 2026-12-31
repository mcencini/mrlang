"""Adversarial checks of the shot line product in #533, #591 and #598.

PYTHONPATH=src python bench/check_schedule_shots.py
PYTHONPATH=src:src/tests python bench/check_schedule_shots.py --emulate

These are the passes of one shot after posing the image and before the
readout FFT. No dispatch, timings, physical card or rigid-motion derivative.
"""

import argparse
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _composed, _rigid

CPU = torch.device("cpu")


def sample(shape, seed):
    g = torch.Generator(device=CPU).manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g, device=CPU)


def dft(n):
    k = torch.arange(n, dtype=torch.float64, device=CPU)
    return torch.exp((-2j * torch.pi / n) * torch.outer(k, k)) / n**0.5


def expected(maps, x, lines, at, w, matrix):
    """Direct sum per acquired line. Repeated locations retain separate weights.

    Differentiate this independent expression to get the input VJP and the
    gradient of half the squared signal norm, i.e. A.H @ A applied to x.
    """
    _, nz, ny, _ = maps.shape
    z = dft(nz) if matrix is None else matrix.cdouble()
    image = x.cdouble().requires_grad_()
    rows = z[at // ny, :, None] * dft(ny)[at % ny, None, :]
    rows = w.cdouble()[:, None, None] * rows
    y = torch.einsum("lzy,czyx->clx", rows, maps.cdouble() * image)
    (back,) = torch.autograd.grad(y, image, lines.cdouble(), retain_graph=True)
    (normal,) = torch.autograd.grad(y.abs().square().sum() / 2, image)
    return (x, y.detach()), (lines, back), (x, normal)


def padded(t, gap):
    """Rows of a shot interleaved with sentinel lines from other shots."""
    full = t.new_full((len(t), t.shape[1] + gap, *t.shape[2:]), 17 - 19j)
    part = full.narrow(1, 1, t.shape[1])
    part.copy_(t)
    return full, part


def calls(plan, mode, x, want, counts):
    before = sample(want.shape, 57)
    for add in (False, True):
        src, out = x.clone(), before.clone()
        got = plan._apply_native(src, out, add=add)
        counts["add" if add else "overwrite"] += 1
        yield f"{add=}", got, want + before.cdouble() if add else want, src, x

    # Only the coils' sample lines are separated. Check adjacent shots too.
    if mode != "N":
        src, inp = padded(x, 3) if mode == "H" else (x.clone(), None)
        dst, out = padded(before, 5) if mode == "A" else (before.clone(), None)
        saved = src.clone()
        if plan.runs_apart(src if inp is None else inp, dst if out is None else out):
            counts["apart"] += 1
            target = padded(want, 5)[0] if mode == "A" else want
            yield "apart", dst, target, src, saved
    else:
        # Shot normals overwrite their input through a temporary image.
        arg = x.clone()
        if not _rigid._ShotLines._ran(plan, arg, arg):
            raise RuntimeError("normal refused in-place application")
        counts["inplace"] += 1
        yield "inplace", arg, want, None, None


def run_case(label, coils, grid, slab, counts):
    nz, ny, nx = grid
    # Interleave two partitions of one ky, revisit exactly the same line,
    # include edge rows, and give every visit its own complex multiplier.
    at = torch.tensor([ny, ny - 1, 0, ny, 2 * ny + 1, 0, 1], device=CPU)
    matrix = sample((3, nz), 31) if slab else None
    w = sample((2 * len(at),), 32)[1::2]
    maps = sample((coils, nz, ny, nx + 2), 33)[..., 1:-1]
    c = mr.Coils(maps, grid)
    a = _rigid._line_passes(c, None, at.int(), w, matrix)
    x, lines = sample(grid, 35), sample((coils, len(at), nx), 36)
    active = []
    failures = 0
    for mode, op in (("A", a), ("H", a.H), ("N", a.H @ a)):
        ways = _composed.ways(op, CPU, lacking=False)
        if not ways:
            print("FAIL empty", label, mode, _composed.composed(op, CPU))
            failures += 1
        forced = {}
        for name in ways:
            plan = _composed.composed(op, CPU, name)
            if isinstance(plan, str):
                print("FAIL refused", label, mode, name, plan)
                failures += 1
                continue
            forced[name] = plan
            counts["ways"] += 1
            counts["read"] += int("read" in name)
            counts["multi"] += int(plan.parts > 1 and plan.launches < plan.passes)
        active.append((mode, forced))

    # Change the operator's stored maps, not a view the constructor may copy.
    # Retain exactly the same compiled handles and the same sampling table.
    for stage in ("initial", "changed"):
        if stage == "changed":
            c.weights.copy_(sample(c.weights.shape, 34))
        results = expected(c.weights, x, lines, at, w, matrix)
        for (mode, plans), (arg, want) in zip(active, results, strict=True):
            for name, plan in plans.items():
                variant = "setup"
                try:
                    tests = calls(plan, mode, arg, want, counts)
                    for kind, got, ref, src, kept in tests:
                        variant = kind
                        tol = 3e-5 * max(1.0, float(ref.abs().max()))
                        torch.testing.assert_close(got.cdouble(), ref, atol=tol, rtol=0)
                        if src is not None:
                            torch.testing.assert_close(src, kept, atol=0, rtol=0)
                except (AssertionError, RuntimeError) as error:
                    failures += 1
                    what = (label, stage, mode, name, variant)
                    print("FAIL", *what, error, flush=True)
    return failures


def public_weights():
    """Same logical Sampled weights, contiguous or strided, on a reused handle."""
    at = torch.tensor([[2], [0], [2], [-1]])
    x = sample((3, 5), 71)
    y = sample((4, 5), 72)
    failed = []
    for step in (1, 2):
        w = torch.ones(4 * step, dtype=x.dtype)[::step]
        op = mr.Sampled(at, x.shape, ndim=2, weights=w)
        for stage, value in enumerate((1, 0, 1)):
            op.weights.fill_(value)
            z = x.cdouble().requires_grad_()
            ref = torch.stack((z[2], z[0], z[2], 0 * z[0])) * value
            (back,) = torch.autograd.grad(ref, z, y.cdouble(), retain_graph=True)
            (normal,) = torch.autograd.grad(ref, z, ref.detach())
            new = mr.Sampled(at, x.shape, ndim=2, weights=w)
            for label, src, want in (("A", x, ref), ("H", y, back), ("N", x, normal)):
                for kind, a in (("reuse", op), ("fresh", new)):
                    route = {"A": a, "H": a.H, "N": a.N}[label]
                    got = route(src).cdouble()
                    if not torch.allclose(got, want, atol=1e-6, rtol=1e-6):
                        err = float((got - want.detach()).abs().max())
                        failed.append((step, stage, label, kind, err))
    if failed:
        raise AssertionError(f"sample weight mismatches {failed}")
    print("sample weights: repeated and padded A, H and N passed at both strides")


def public_motion():
    """CPU public dispatch with integer shifts and unequal repeated shot lines."""
    grid = (4, 8, 8)
    maps = sample((2, *grid), 41)
    weights = sample((3, 6), 42)
    where = torch.full((3, 6, 2), -1)
    for i, count in enumerate((4, 5, 6)):
        for j in range(count):
            where[i, j] = torch.tensor([j % 3, (i + j % 3) % 8])
    shifts = torch.eye(3, dtype=torch.float64)
    model = mr.ShotSense(maps, None, (1, 1, 1), positions=where, weights=weights)
    a = model.posed(shifts=shifts)
    x = sample(grid, 43)
    y = sample(a.oshape, 44)
    z = x.cdouble().requires_grad_()
    ref = torch.zeros(a.oshape, dtype=z.dtype)
    axes = (-3, -2, -1)
    for i, count in enumerate((4, 5, 6)):
        moved = torch.roll(z, 1, dims=2 - i)
        data = torch.fft.ifftshift(maps * moved, dim=axes)
        freq = torch.fft.fftn(data, dim=axes, norm="ortho")
        full = torch.fft.fftshift(freq, dim=axes)
        p, line = where[i, :count].unbind(-1)
        ref[:, i, :count] = full[:, p, line] * weights[i, :count, None]
    (back,) = torch.autograd.grad(ref, z, y.cdouble(), retain_graph=True)
    (normal,) = torch.autograd.grad(ref, z, ref.detach())
    for _ in range(2):
        x.requires_grad_()
        out = a(x)
        (vjp,) = torch.autograd.grad(out, x, y)
        checks = ((out, ref), (vjp, back), (a.H(y), back), (a.N(x.detach()), normal))
        for got, want in checks:
            torch.testing.assert_close(got.cdouble(), want, rtol=5e-5, atol=5e-5)
    print("public shots: forward, adjoint, normal and input VJP passed twice")


def check(emulate):
    counts = Counter()
    failures = 0
    for case in (
        ("slab-even", 2, (4, 8, 8), True),
        ("slab-odd", 3, (5, 7, 9), True),
        ("volume-odd", 3, (3, 5, 7), False),
    ):
        failures += run_case(*case, counts)
        print(case[0], "cumulative", dict(counts), "failures", failures, flush=True)
    if emulate and not all(counts[k] for k in ("read", "multi", "apart")):
        raise RuntimeError("coverage missing for read, multi-image or apart")
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emulate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.emulate:
        if _composed._library(CPU) is None:
            raise RuntimeError("build the CPU library of passes first")
        status = check(False)
        public_motion()
        public_weights()
        return status

    import card_on_host

    unit = card_on_host.RUNTIME / "cuda" / "lines" / "any.cu"
    with tempfile.TemporaryDirectory() as out:
        lib = card_on_host.lines(Path(out), unit, guarded=True)
        with patch.object(_composed, "_library", return_value=_composed._entries(lib)):
            return check(True)


if __name__ == "__main__":
    raise SystemExit(main())
