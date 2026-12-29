"""Check the exact formula matrix and PERK output allocations at the FP32 ABI.

Run without PyTorch or MRLang using NumPy:
    python verification/reference/check_formula_storage_precision.py src/mrlang

Pass --baseline for the unguarded source. Selected methods and the actual
_single dtype guard are executed with a small ndarray adapter; launch and
equation arithmetic are stand-ins, not real native or PyTorch computations.
"""

import argparse
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class Tensor:
    def __init__(self, value):
        self.value = value
        self.shape, self.dtype = value.shape, value.dtype
        self.device = SimpleNamespace(type="cpu")

    def __getitem__(self, key):
        return Tensor(self.value[key])

    def __lt__(self, other):
        return self.value < other

    def zero_(self):
        self.value.fill(0)

    def expand(self, shape):
        return Tensor(np.broadcast_to(self.value, shape))


class Torch:
    Tensor = Tensor
    float32, complex64 = np.float32, np.complex64

    def __init__(self, default):
        self.default = default

    def empty(self, shape, dtype=None, device=None):
        return Tensor(np.empty(shape, dtype=self.default if dtype is None else dtype))

    def eye(self, count, dtype=None, device=None):
        return Tensor(np.eye(count, dtype=self.default if dtype is None else dtype))


def extract(path, names, scope, cls=None):
    tree = ast.parse(path.read_text())
    body = tree.body
    if cls is not None:
        body = next(
            n.body for n in body if isinstance(n, ast.ClassDef) and n.name == cls
        )
    funcs = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(funcs) == len(names)
    for n in funcs:
        n.decorator_list = []
    module = ast.Module(body=funcs, type_ignores=[])
    exec(compile(module, str(path), "exec"), scope)
    return [scope[n] for n in names]


def matrix(source, torch, shape):
    scope = dict(torch=torch, MATRIX=8, PRODUCT=2, _most=lambda *_: 0)
    (single,) = extract(source / "_formula.py", ["_single"], scope)
    (method,) = extract(source / "_formula.py", ["matrix"], scope, "Formula")

    class Formula:
        unknowns, contrasts = shape[-1], 3
        outputs = Tensor(np.zeros((contrasts, 2), dtype=np.int32))
        tables = ()
        coeff = (1 + 1j) * np.arange(1, contrasts * unknowns + 1).reshape(
            contrasts, unknowns
        )

        def program(self, *_):
            return SimpleNamespace(sizes=(1, 1, 5))

        def _run(self, what, first, count, voxels, *, x, d, y):
            assert (what, first, count, voxels) == (2, 0, 3, shape[:-1])
            for t in (x, d, y):
                single(t)
            y.value[:] = np.einsum("ck,...k->c...", self.coeff, d.value)

    f, x = Formula(), torch.empty(shape, dtype=np.float32)
    found = method(f, x)
    right = f.coeff.reshape(3, shape[-1], *((1,) * (len(shape) - 1)))
    assert found.dtype == np.complex64
    assert np.array_equal(found.value, np.broadcast_to(right, found.shape))


def perk(source, torch, kind, axis, values):
    scope = dict(torch=torch, _formula=SimpleNamespace(SIGNAL=1))
    (single,) = extract(source / "_formula.py", ["_single"], scope)
    (method,) = extract(source / "_perk.py", ["forward"], scope, "_Mapped")
    x = Tensor(np.full((3, 4, 5), 2, dtype=kind))

    class Along:
        def run(self, what, image, at, known, *, y):
            assert (what, at, known) == (1, axis, None)
            assert image is x
            for t in y:
                single(t)
            y[0].value.fill(7)
            y[1].value[:] = image.value.sum(axis=axis)

    regressor = SimpleNamespace(values=values, _along=Along())
    ctx = SimpleNamespace(save_for_backward=lambda *_: None)
    a, b = method(ctx, x, regressor, axis, None)
    space = (*x.shape[:axis], *x.shape[axis + 1 :])
    assert a.dtype == np.float32 and b.dtype == kind
    assert a.shape == (values, *space) and b.shape == space
    assert (a.value == 7).all() and (b.value == 2 * x.shape[axis]).all()


def checks(source, baseline):
    passed = failed = 0

    def checked(fn, torch, *args):
        nonlocal passed, failed
        try:
            fn(source, torch, *args)
        except TypeError as e:
            assert baseline and torch.default != np.float32
            assert "single precision" in str(e)
            failed += 1
        else:
            assert not baseline or torch.default == np.float32
            passed += 1

    for default in (np.float32, np.float64, np.float16):
        torch = Torch(default)
        for shape in ((6, 1), (3, 7, 4), (2, 3, 4, 5)):
            checked(matrix, torch, shape)
        for kind in (np.float32, np.complex64):
            for axis in (0, 1, 2):
                for values in (1, 3):
                    checked(perk, torch, kind, axis, values)
    print("Passing dtype/shape/value checks:", passed, "; ABI type errors:", failed)
    assert (passed, failed) == ((15, 30) if baseline else (45, 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    checks(args.source, args.baseline)
