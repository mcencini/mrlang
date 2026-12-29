"""Exercise every named basis schedule on CPU and check public gradients.

PYTHONPATH=src python bench/check_schedule_basis.py
PYTHONPATH=src:src/tests python bench/check_schedule_basis.py --emulate

Public CPU calls run first on independent operators. For private forced handles
renew the operator and look up its plan again before using saved addresses.
Emulation covers forced handles only. Requires #639.
"""

import argparse
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _composed
from schedule_probe_plan import forced

CPU = torch.device("cpu")


def sample(shape, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=gen)


def product(x, maps, basis, weight):
    coils = mr.Coils(maps, x.shape)
    fft = mr.FFT(coils.oshape, axes=(-2, -1), centred=False)
    mix = mr.Mix(basis, coils.oshape, axis=1)
    mask = mr.Multiply(weight, mix.oshape)
    return mask @ mix @ fft @ coils, (coils, mix, mask)


def reference(x, maps, basis, weight):
    im = maps.cdouble() * x.cdouble()
    fx = torch.fft.fft2(im, norm="ortho")
    return torch.einsum("fr,crzyx->cfzyx", basis.cdouble(), fx) * weight.cdouble()


def check_gradients(args, y):
    # Trainable factors have their own route. Do not count this as forcing it.
    live = [v.detach().clone().requires_grad_() for v in args]
    op, _ = product(*live)
    got = torch.autograd.grad(op(live[0]), live, y)
    expect = torch.autograd.grad(reference(*live), live, y.cdouble())
    names = ("input", "maps", "basis", "weight")
    for name, a, b in zip(names, got, expect, strict=True):
        torch.testing.assert_close(
            a, b, atol=6e-5, rtol=6e-5, msg=lambda m, n=name: n + m
        )


def case(frames, shape, counts, *, public=False):
    rank, coils, depth = 3, 2, 2
    x = sample((rank, depth, *shape), 1)
    maps = sample((coils, 1, depth, *shape), 2)
    basis = sample((frames, rank), 3) / rank**0.5
    weight = sample((1, frames, 1, *shape), 4)
    op, factors = product(x, maps, basis, weight)
    y = sample(op.oshape, 5)
    label = frames, shape
    plans = []
    operators = {"A": op, "AH": op.H, "N": op.H @ op}
    for mode, operator in operators.items():
        if public:
            continue
        names = _composed.ways(operator, CPU, lacking=False)
        if not names:
            print("UNAVAILABLE", label, mode, _composed.composed(operator, CPU))
            counts["unavailable"] += 1
        for name in names:
            plan = forced(operator, CPU, name)
            if isinstance(plan, str):
                print("REFUSED", label, mode, name, plan)
                counts["failed"] += 1
                continue
            counts["ways"] += 1
            counts["coils"] += int(name.endswith(" / coils"))
            plans.append((mode, name))
    # Keep broadcast axes broadcast. A materialized .weights tensor can be a
    # cache separate from the compact values the operator was given.
    current = [maps, basis, weight]
    for factor, tensor in zip(factors, current, strict=True):
        stored = _composed.as_given(factor)
        if stored.data_ptr() != tensor.data_ptr():
            raise RuntimeError(f"fixture lost backing storage for {factor}")
    pristine = [v.clone() for v in current]
    for stage, change in enumerate((None, 0, 1, 2, None)):
        for i, (v, base) in enumerate(zip(current, pristine, strict=True)):
            v.copy_(sample(v.shape, 7 + i) if change == i else base)
        z = x.clone().requires_grad_()
        f = reference(z, *current)
        (ah,) = torch.autograd.grad(f, z, y.cdouble(), retain_graph=True)
        (normal,) = torch.autograd.grad(f, z, f.detach())
        expected = {"A": (x, f.detach()), "AH": (y, ah), "N": (x, normal)}
        if public:
            for mode, operator in operators.items():
                src, want = expected[mode]
                arg = src.clone()
                result = operator(arg)
                error = float((result - want).abs().max()) / max(
                    1, float(want.abs().max())
                )
                counts["public"] += 1
                if not error <= 4e-5 or not torch.equal(arg, src):
                    counts["public_failed"] += 1
                    print("PUBLIC FAIL", label, stage, mode, error, flush=True)
            continue
        for mode, name in plans:
            src, want = expected[mode]
            for add in (False, True):
                counts["calls"] += 1
                before = sample(want.shape, 17)
                arg = src.clone()
                plan = forced(operators[mode], CPU, name)
                if isinstance(plan, str):
                    raise RuntimeError((label, stage, mode, name, plan))
                result = plan._apply_native(arg, before.clone(), add=add)
                ref = want + before if add else want
                peak = max(1, float(ref.abs().max()))
                error = float((result - ref).abs().max()) / peak
                if not error <= 4e-5 or not torch.equal(arg, src):
                    counts["failed"] += 1
                    print("FAIL", label, stage, mode, name, add, error, flush=True)
    if public:
        return
    try:
        check_gradients((x, maps, basis, weight), y)
        counts["gradient_sets"] += 1
    except (RuntimeError, AssertionError) as err:
        counts["failed"] += 1
        print("GRAD", label, err, flush=True)
    print(label, dict(counts), flush=True)


def check(*, include_public=False):
    counts = Counter()
    for frames, shape in ((7, (7, 9)), (8, (8, 8)), (9, (9, 8)), (9, (16, 32))):
        if include_public:
            case(frames, shape, counts, public=True)
        case(frames, shape, counts)
    return int(bool(counts["failed"] or counts["public_failed"] or not counts["ways"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emulate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.emulate:
        return check(include_public=True)
    import card_on_host

    unit = card_on_host.RUNTIME / "cuda" / "lines" / "any.cu"
    with tempfile.TemporaryDirectory() as out:
        lib = card_on_host.lines(Path(out), unit, guarded=True)
        with patch.object(_composed, "_library", return_value=_composed._entries(lib)):
            return check()


if __name__ == "__main__":
    raise SystemExit(main())
