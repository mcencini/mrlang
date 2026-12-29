"""Independent FFT comparison of exact source with a NumPy adapter.

This diagnostic executes only the selected pure synthesis functions from
_coils.py. The adapter is NOT PyTorch, autograd, packaged MRLang or CUDA.
Run with the actual candidate source: python check_separable_band.py _coils.py
An optional second source is the original baseline for comparisons.
"""

import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class Arr(np.ndarray):
    def __new__(cls, x):
        return np.asarray(x).view(cls)

    device = "cpu"
    requires_grad = False

    def dim(self):
        return self.ndim

    def narrow(self, axis, first, count):
        key = [slice(None)] * self.ndim
        key[axis] = slice(first, first + count)
        return self[tuple(key)]

    def movedim(self, a, b):
        return np.moveaxis(self, a, b)

    def to(self, target):
        return self if target == "cpu" else self.astype(target)

    def double(self):
        return self.astype(np.float64)

    def data_ptr(self):
        return self.__array_interface__["data"][0]

    def copy_(self, other):
        self[...] = other
        return self

    def mul_(self, other):
        self[...] *= other
        return self


def load(path):
    names = {"_synthesis", "_crop_band", "_expanded", "maps_at"}
    tree = ast.parse(path.read_text())
    future = ast.parse("from __future__ import annotations").body[0]
    selected = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    env = dict(
        math=math,
        _SYNTHESIS={},
        torch=SimpleNamespace(
            arange=lambda n: Arr(np.arange(n)),
            full=lambda shape, val, dtype: Arr(np.full(shape, val, dtype=dtype)),
            float64=np.float64,
            polar=lambda r, p: Arr(r * np.exp(1j * p)),
            matmul=np.matmul,
        ),
    )
    unit = ast.fix_missing_locations(ast.Module(body=[future, *selected], type_ignores=[]))
    exec(compile(unit, str(path), "exec"), env)
    return env


def exact(k, spatial, over):
    dims = len(spatial)
    wide = tuple(max(n, round(n * over)) for n in spatial)
    lead = k.ndim - dims
    spec = np.zeros((*k.shape[:lead], *wide), dtype=k.dtype)
    src, dst = [slice(None)] * lead, [slice(None)] * lead
    for m, n in zip(k.shape[lead:], wide):
        lo, hi = max(-(m // 2), -(n // 2)), min(
            m - m // 2, n - n // 2
        )
        src.append(slice(lo + m // 2, hi + m // 2))
        dst.append(slice(lo + n // 2, hi + n // 2))
    spec[tuple(dst)] = k[tuple(src)]
    axes = tuple(range(lead, spec.ndim))
    maps = np.fft.fftshift(
        np.fft.ifftn(np.fft.ifftshift(spec, axes=axes), axes=axes, norm="ortho"),
        axes=axes,
    )
    mid = [slice(None)] * lead + [
        slice(m // 2 - n // 2, m // 2 - n // 2 + n)
        for m, n in zip(wide, spatial)
    ]
    return maps[tuple(mid)]


def checks(env, old=None):
    rng = np.random.default_rng(294110)
    errs = []
    count = slabs = 0
    for _ in range(300):
        dims = int(rng.integers(1, 4))
        spatial = tuple(map(int, rng.integers(1, 8, size=dims)))
        size = tuple(map(int, rng.integers(1, 13, size=dims)))
        over = float(rng.choice([1, 1.25, 1.5, 2]))
        leading = tuple(map(int, rng.integers(1, 4, size=int(rng.integers(0, 3)))))
        shape = (*leading, *size)
        dt = rng.choice([np.complex64, np.complex128])
        k = Arr((rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dt))
        if k.ndim >= 2:
            k = k[..., ::-1]
        want = exact(k.astype(np.complex128), spatial, over)
        got = env["_expanded"](k, spatial, None, over)
        if old is not None:
            before = old["_expanded"](k, spatial, None, over)
            np.testing.assert_allclose(got, before, rtol=2e-5, atol=2e-6)
        err = np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-30)
        assert err < (1e-6 if dt == np.complex64 else 2e-15), (shape, spatial, over, err)
        errs.append(float(err))
        out = Arr(np.empty(got.shape, dtype=dt))
        assert env["_expanded"](k, spatial, out, over) is out
        np.testing.assert_allclose(out, want, rtol=2e-5, atol=2e-6)
        count += 1
        if dims > 1:
            shape = (3, *size)
            k = Arr((rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dt))
            scale = Arr(rng.random(spatial))
            c = SimpleNamespace(kernels=k, spatial=spatial, oversampling=over, scale=scale)
            want = exact(k.astype(np.complex128), spatial, over) * scale
            for axis, n in enumerate(spatial):
                first = n // 2
                shape = (3, n - first, *(m for a, m in enumerate(spatial) if a != axis))
                out = Arr(np.empty(shape, dtype=dt))
                env["maps_at"](c, axis, first, out)
                np.testing.assert_allclose(
                    out, np.moveaxis(want, axis + 1, 1)[:, first:], rtol=2e-5, atol=2e-6
                )
                slabs += 1
    print(f"{count} synthesis/out cases, {slabs} plane-slab cases; max relative {max(errs):.3g}")


if __name__ == "__main__":
    checks(load(Path(sys.argv[1])), load(Path(sys.argv[2])) if len(sys.argv) > 2 else None)
