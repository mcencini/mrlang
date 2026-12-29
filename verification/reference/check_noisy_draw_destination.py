"""Check the real Noisy.draw descriptor with a small ndarray adapter.

Build runtime/cpu/moments.cpp as a shared library, then run:
    python verification/reference/check_noisy_draw_destination.py \
        src/mrlang/uncertainty.py /path/to/moments.so

Use --baseline for the unguarded source: invalid launches are intercepted in
both modes, never executed. This is a bounded host ABI check, not a PyTorch,
GPU or package test.
"""

import argparse
import ast
import ctypes
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class Tensor:
    def __init__(self, value, device="cpu", conj=False, neg=False):
        self.value = value
        self.shape, self.dtype, self.device = value.shape, value.dtype, device
        self.conj, self.neg = conj, neg

    def is_contiguous(self):
        return self.value.flags.c_contiguous

    def is_conj(self):
        return self.conj

    def is_neg(self):
        return self.neg

    def is_complex(self):
        return self.dtype.kind == "c"

    def data_ptr(self):
        return self.value.ctypes.data


def empty(shape, dtype, device="cpu"):
    return Tensor(np.empty(shape, dtype=dtype), device)


def extract(path, launch):
    tree = ast.parse(path.read_text())
    draw = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_Draw"
    )
    noisy = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Noisy"
    )
    noisy.body = [
        n
        for n in noisy.body
        if isinstance(n, ast.FunctionDef) and n.name in ("draw", "_run")
    ]
    module = ast.Module(body=[draw, noisy], type_ignores=[])
    scope = dict(
        ctypes=ctypes,
        torch=SimpleNamespace(
            Tensor=Tensor, empty_like=lambda x: empty(x.shape, x.dtype, x.device)
        ),
        _launch=launch,
    )
    exec(compile(module, str(path), "exec"), scope)
    return scope["Noisy"]


def instance(noisy, kind, axis, correlated, scaled):
    n = noisy()
    shape = 3, 4, 5
    n.data = Tensor(np.zeros(shape, dtype=kind))
    n.axis = axis
    n._lay = (
        (int(np.prod(shape[:axis])), shape[axis], int(np.prod(shape[axis + 1 :])))
        if correlated
        else (1, 1, int(np.prod(shape)))
    )
    _, channels, inner = n._lay
    if correlated:
        f = np.tril(np.full((channels, channels), 0.125, dtype=np.complex64))
        f[np.diag_indices(channels)] = 1.5
        if kind == np.complex64:
            f += 1j * np.tril(
                np.full((channels, channels), 0.25, dtype=np.complex64), -1
            )
        n._factor = Tensor(f)
    else:
        n._factor = None
    n._scale = (
        Tensor(np.linspace(0.1, 0.8, np.prod(shape), dtype=np.float32))
        if scaled
        else None
    )
    n._step = (channels * inner, inner, 1) if scaled else (0, 0, 0)
    n._by = 0.3
    return n


def valid(path, native):
    def launch(entry, device, p, how):
        assert (entry, device, how) == ("draws", "cpu", 0)
        assert not native(ctypes.byref(p), how, 1)

    noisy = extract(path, launch)
    count = 0
    for kind in (np.float32, np.complex64):
        for axis in (0, 1, 2):
            for correlated in (False, True):
                for scaled in (False, True):
                    n = instance(noisy, kind, axis, correlated, scaled)
                    old = n.draw(1, 2, 3).value
                    storage = np.full(old.size + 2, 17, dtype=kind)
                    into = Tensor(storage[1:-1].reshape(old.shape))
                    assert n.draw(1, 2, 3, into) is into
                    assert np.array_equal(old, into.value)
                    assert storage[0] == 17 and storage[-1] == 17
                    assert np.all(np.isfinite(old))
                    assert not np.array_equal(old, n.draw(1, 2, 4).value)
                    count += 1
    print("Valid native draw equivalence, canaries and seed identity:", count)
    assert count == 24


def invalid(path):
    class LaunchReached(Exception):
        pass

    def launch(*args):
        raise LaunchReached()

    noisy = extract(path, launch)
    rejected = escaped = 0
    for kind in (np.float32, np.complex64):
        n = instance(noisy, kind, 0, False, False)
        shape = n.data.shape
        other = np.float32 if kind == np.complex64 else np.complex64
        cases = [
            (empty((3, 4, 4), kind), "same shape"),
            (empty(shape, np.float16), "same shape"),
            (empty(shape, other), "same shape"),
            (empty(shape, kind, "meta"), "same shape"),
            (
                Tensor(np.empty((4, 3, 5), dtype=kind).transpose(1, 0, 2)),
                "contiguous",
            ),
            (
                Tensor(np.broadcast_to(np.empty((1, 4, 5), dtype=kind), shape)),
                "contiguous",
            ),
            (Tensor(np.empty(shape, dtype=kind), neg=True), "views resolved"),
        ]
        if kind == np.complex64:
            cases.append(
                (Tensor(np.empty(shape, dtype=kind), conj=True), "views resolved")
            )
        for t, msg in cases:
            try:
                n.draw(1, 2, 3, t)
            except ValueError as e:
                assert msg in str(e)
                rejected += 1
            except LaunchReached:
                escaped += 1
            else:
                raise AssertionError("no launch or rejection")
    print("Invalid rejected:", rejected, "; intercepted at native launch:", escaped)
    return rejected, escaped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    lib = ctypes.CDLL(str(args.library.resolve()))
    run = lib.mrlang_cpu_draws
    run.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    run.restype = ctypes.c_int64
    valid(args.source, run)
    assert invalid(args.source) == ((0, 15) if args.baseline else (15, 0))


if __name__ == "__main__":
    main()
