"""Exercise the actual NUFFT source's two fixed-precision ABI boundaries.

Run with NumPy and Python, without mrlang, PyTorch, native libraries or a card:
    python verification/reference/check_nufft_precision_contract.py src/mrlang/_nufft.py

Only the selected methods are loaded from the given file; a small NumPy
adapter models torch's default dtype/device and the native buffer contracts.
This is not a native NUFFT, PyTorch integration or performance test.
"""

import argparse
import ast
import ctypes
import itertools
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class Line:
    def __init__(self, tensor, device):
        self.tensor, self.device = tensor, device

    def data_ptr(self):
        assert self.device == "cpu"
        return self.tensor.ctypes.data

    def to(self, device):
        return Line(self.tensor.copy(), device)


class Torch:
    float32 = np.float32
    cuda = SimpleNamespace(device=lambda *_: nullcontext())

    def __init__(self, dtype, device):
        self.dtype, self.device = dtype, device
        self.allocations = []

    def empty(self, size, dtype=None, device=None):
        # Zero the allocation to make the wrong-dtype observation repeatable.
        dtype = self.dtype if dtype is None else dtype
        device = self.device if device is None else device
        self.allocations.append((dtype, device))
        return Line(np.zeros(size, dtype=dtype), device)

    def full(self, shape, value, dtype=None, device=None):
        return np.full(shape, value, dtype=self.dtype if dtype is None else dtype)

    @staticmethod
    def zeros_like(x):
        return np.zeros_like(x)

    @staticmethod
    def complex(real, imag):
        dtype = np.complex64 if real.dtype == np.float32 else np.complex128
        out = np.empty(real.shape, dtype=dtype)
        out.real, out.imag = real, imag
        return out


def load(path):
    source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    classes = {n.name: n for n in source.body if isinstance(n, ast.ClassDef)}
    grid = next(
        n for n in classes["_Points"].body if getattr(n, "name", None) == "grid"
    )
    toeplitz = next(
        n for n in classes["NUFFT"].body if getattr(n, "name", None) == "_toeplitz_made"
    )
    entries = next(n for n in source.body if getattr(n, "name", None) == "_entries")
    module = ast.Module(
        body=[
            ast.parse("from __future__ import annotations").body[0],
            grid,
            toeplitz,
            entries,
            classes["_LaterPoints"],
        ],
        type_ignores=[],
    )
    env = dict(ctypes=ctypes, itertools=itertools, gridded_takes=lambda *_: True)
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), env)
    return env


def grid_check(env, dtype, default_device, spatial):
    torch = env["torch"] = Torch(dtype, default_device)
    env["_LINES"] = {}
    fine = tuple(2 * n for n in spatial)
    calls = []

    def grid(handle, size):
        size[:] = fine
        return 1

    def kernel(handle, d, at):
        calls.append(d)
        count = spatial[2 - d] // 2 + 1
        # A host float array, just like mrlang_cuda_nufft_kernel's output.
        out = (ctypes.c_float * count).from_address(at.value)
        out[:] = [d + i / 4 for i in range(count)]
        return 0

    receiver = SimpleNamespace(
        kind="cuda",
        device="cpu",
        given=(None, spatial, 1e-4, 1.25),
        framed=None,
        handle=1,
        lib=SimpleNamespace(
            mrlang_cuda_nufft_plan=lambda *_: 1,
            mrlang_cuda_nufft_grid=grid,
            mrlang_cuda_nufft_kernel=kernel,
        ),
    )
    size, lines = env["grid"](receiver)
    receiver.framed = None
    assert env["grid"](receiver)[1] is lines
    assert size == fine and calls == [2, 1, 0]
    assert torch.allocations == [(np.float32, "cpu")] * 3, torch.allocations
    for axis, line in enumerate(lines):
        want = np.array([2 - axis + i / 4 for i in range(spatial[axis] // 2 + 1)])
        assert line.tensor.dtype == np.float32
        np.testing.assert_array_equal(line.tensor, want)


def energy_check(env, dtype, count, scale):
    env["torch"] = Torch(dtype, "cpu")
    receiver = SimpleNamespace(
        spatial=(4, 6),
        _scale=scale,
        weights=None,
        _points=SimpleNamespace(count=count),
        traj=SimpleNamespace(device="cpu"),
        _part=None,
        _whole_axes=lambda: (False, False),
        _scheduled=lambda: SimpleNamespace(name="lines"),
        _zero_filled=lambda points, energy, big, whole: energy,
    )
    energy = env["_toeplitz_made"](receiver)
    ((samples, _),) = env["_entries"](None, energy)
    expected = np.full(count, np.float32(scale**2), dtype=np.complex64)
    # Native expects a run of complex<float>, not an arbitrary torch dtype.
    native_view = samples.view(np.complex64)[:count]
    np.testing.assert_array_equal(native_view, expected)
    assert energy.dtype == np.float32 and samples.dtype == np.complex64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    env = load(args.source)
    total, errors = 0, []
    for dtype in (np.float32, np.float64):
        for device in ("cpu", "meta"):
            for spatial in ((8, 10, 12), (5, 6, 9), (3, 7, 11)):
                total += 1
                try:
                    grid_check(env, dtype, device, spatial)
                except AssertionError as e:
                    errors.append(f"grid {dtype.__name__}/{device} {spatial}: {e}")
        for count in (1, 7, 31):
            for scale in (0.25, 1 / np.sqrt(120), 0.87):
                total += 1
                try:
                    energy_check(env, dtype, count, scale)
                except AssertionError as e:
                    errors.append(f"energy {dtype.__name__} {count}/{scale}: {e}")
    print(f"{total - len(errors)}/{total} source-selected ABI cases passed")
    for error in errors[:3]:
        print(error)
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
