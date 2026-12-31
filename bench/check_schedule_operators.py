"""Compare every named schedule of tiny public operators to complex128 PyTorch.

Run from the root with CPU libraries built
    PYTHONPATH=src python bench/check_schedule_operators.py
Exercise the card's grouping code on the CPU, using g++, PyTorch and pytest
    PYTHONPATH=src:src/tests python bench/check_schedule_operators.py --emulate

The CPU library does not call compose::beside. Emulation checks its numerical
effect, with no accelerator, tuning, wisdom or fallback to separate kernels.
"""

import argparse
import tempfile
from pathlib import Path
from unittest.mock import patch

import mrlang as mr
import torch
from mrlang import _composed

CPU = torch.device("cpu")


def samples(shape, seed):
    g = torch.Generator(device=CPU).manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g, device=CPU)


def dft(n, centred=False):
    """Tiny unitary matrix, independent of both native and PyTorch FFT kernels."""
    at = torch.arange(n, dtype=torch.float64, device=CPU)
    if centred:
        at = at - n // 2
    return torch.exp((-2j * torch.pi / n) * torch.outer(at, at)) / n**0.5


def blocks():
    """Two sums. The same inputs and maps for every arrangement of the weights."""
    maps = samples((5, 8, 8), 1)
    x, y = samples((4, 8, 8), 2), samples((2, 8, 8), 3)
    f = dft(8)
    fx = f @ x.cdouble()
    repeated = y.cdouble().repeat_interleave(2, dim=0)
    layouts = {
        "regular": [0, 1, 2, 3],
        "gap": [0, 1, 2, 4],
        "reverse": [1, 0, 4, 3],
        "turn": [0, 1, 3, 2],
        "shared": [0, 0, 2, 2],
        "shared-first": [0, 0, 2, 3],
    }
    for label, order in layouts.items():
        terms = []
        for i in order:
            w = mr.Multiply(maps[i : i + 1])
            if w.weights.data_ptr() != maps[i].data_ptr():
                raise RuntimeError("test requires views of the same backing array")
            terms.append(w @ mr.FFT((1, 8, 8), axes=1, centred=False))
        op = mr.block_diag([mr.hstack(terms[:2]), mr.hstack(terms[2:])])
        weights = maps[order].cdouble()
        forward = (weights * fx).reshape(2, 2, 8, 8).sum(1)
        back = f.mH @ (weights.conj() * repeated)
        yield label, op, x, forward
        yield label + ".H", op.H, y, back


def images():
    """Two rows of three terms, reducing either within or across the rows."""
    maps = samples((8, 8, 8), 10)
    x, y = samples((6, 8, 8), 11), samples((2, 8, 8), 12)
    f = dft(8)
    along = mr.FFT((2, 8, 8), axes=2, centred=False)
    for label, second in (
        ("uniform", [3, 4, 5]),
        ("different", [3, 5, 7]),
        ("bent", [3, 4, 6]),
    ):
        order = [0, 1, 2, *second]
        terms = [
            mr.Multiply(maps[i : i + 1]) @ mr.FFT((1, 8, 8), axes=1, centred=False)
            for i in order
        ]
        rows = (terms[:3], terms[3:])
        weights = maps[order].cdouble().reshape(2, 3, 8, 8)
        summed = mr.block_diag([mr.hstack(r) for r in rows])
        parts = (f @ x.cdouble()).reshape(2, 3, 8, 8)
        yield "part-" + label, along @ summed, x, (weights * parts).sum(1) @ f.T

        columns = mr.hstack([mr.concatenate(r) for r in rows])
        common = (f @ (y.cdouble() @ f.T)).unsqueeze(1)
        yield "across-" + label, columns @ along, y, (weights * common).sum(0)


def normals():
    """A two-axis coil normal with a full mask or one axis free to cancel."""
    shape, axes = (6, 8), (-2, -1)
    x = samples(shape, 4)
    maps = samples((3, *shape), 5)
    coils = mr.Coils(maps, shape)
    for centred in (False, True):
        fft = mr.FFT(coils.oshape, axes=axes, centred=centred)
        row, col = (dft(n, centred) for n in shape)
        k = row @ (maps.cdouble() * x.cdouble()) @ col.T
        for sizes in (shape, (1, 8), (6, 1)):
            mask = samples(sizes, 6).real.contiguous()
            op = mr.Multiply(mask, coils.oshape) @ fft @ coils
            v = row.mH @ (k * mask.double().square()) @ col.conj()
            want = (maps.cdouble().conj() * v).sum(0)
            yield f"normal({centred},{sizes})", op.H @ op, x, want


def cases():
    for label, op, x, want in (*blocks(), *images(), *normals()):
        yield label, op, x, [("fixed", want, None)]

    # Three terms in a single reduction. Their placeholder IDs are consecutive
    # even when the addresses supplied to Composed.given are not. Both possible
    # last planes (2 and 3) are inside this allocation.
    maps = samples((4, 8, 8), 8)
    x = samples((3, 8, 8), 9)
    fx = dft(8) @ x.cdouble()

    def row(weights):
        return mr.hstack(
            [mr.Multiply(w) @ mr.FFT(w.shape, axes=1, centred=False) for w in weights]
        )

    def step(tag, last):
        weights = [maps[i : i + 1] for i in (0, 1, last)]
        want = (torch.cat(weights).cdouble() * fx).sum(0, keepdim=True)
        return tag, want, weights

    first, changed, restored = step("first", 2), step("gap", 3), step("restored", 2)
    _, want, weights = changed
    yield "row-static", row(weights), x, [("gap", want, None)]
    placeholders = [torch.empty_like(w, device="meta") for w in weights]
    yield "row-bound", row(placeholders), x, [first, changed, restored]


def compare(made, title, x, steps):
    tested = failed = 0
    for stage, want, weights in steps:
        if x.shape != made.ishape or want.shape != made.oshape:
            raise RuntimeError(f"shape mismatch before native call for {title}")
        if weights is not None:
            made.given(torch.empty((0, 3), dtype=torch.float64), weights)
        before = samples(want.shape, 7)
        for add in (False, True):
            arg, out = x.clone(), before.clone()
            made._apply_native(arg, out, add=add)
            expected = want + before.cdouble() if add else want
            tested += 1
            try:
                torch.testing.assert_close(
                    out.cdouble(), expected, rtol=2e-5, atol=2e-5
                )
                torch.testing.assert_close(arg, x, rtol=0, atol=0)
            except AssertionError as error:
                print(f"FAIL {title} {stage} add={add} {error}")
                failed += 1
    return tested, failed


def check(emulate):
    tested = failed = 0
    for label, op, x, steps in cases():
        ways = _composed.ways(op, CPU, lacking=False)
        if not ways:
            reason = _composed.composed(op, CPU)
            print(f"FAIL {label} no runnable schedules ({reason})")
            failed += 1
            continue
        # A regular reduction must exercise the join in the emulated build.
        joined = paired = False
        start = tested
        for name in ways:
            made = _composed.composed(op, CPU, name)
            if isinstance(made, str):
                print(f"FAIL {label} {name} unavailable by name ({made})")
                failed += 1
                continue
            joined |= made.parts == 4 and made.launches == 1
            paired |= name.endswith(" / images 2")
            count, errors = compare(made, f"{label} {name}", x, steps)
            tested += count
            failed += errors
        print(f"{label} calls={tested - start} {joined=} {paired=}", flush=True)
        if emulate and label == "regular" and not joined:
            print("FAIL no positive control with four parts in one launch")
            failed += 1
        if emulate and label in ("part-uniform", "across-uniform") and not paired:
            print(f"FAIL {label} did not exercise images 2")
            failed += 1
    print(f"emulated={emulate} calls={tested} failures={failed}")
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emulate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.emulate:
        if _composed._library(CPU) is None:
            raise RuntimeError("build the CPU library of passes first")
        return check(False)

    import card_on_host

    unit = card_on_host.RUNTIME / "cuda" / "lines" / "any.cu"
    with tempfile.TemporaryDirectory() as out:
        lib = card_on_host.lines(Path(out), unit, guarded=True)
        with patch.object(_composed, "_library", return_value=_composed._entries(lib)):
            return check(True)


if __name__ == "__main__":
    raise SystemExit(main())
