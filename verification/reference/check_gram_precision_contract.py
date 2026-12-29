"""Execute the actual packed-normal builder with a small NumPy tensor adapter.

Run without PyTorch, native libraries or a card:
    python verification/reference/check_gram_precision_contract.py src/mrlang/_linop.py

BF16 storage is modeled by rounding finite FP32 inputs to the BF16 format
using nearest-even, then holding the values in FP32 arrays.
The reference computes directly on those stored numbers in complex128.
This is not a native-kernel, PyTorch integration or performance test.
"""

import argparse
import ast
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class Dtype:
    def __init__(self, name, physical):
        self.name, self.physical = name, np.dtype(physical)
        self.is_complex = self.physical.kind == "c"


bf16 = Dtype("bf16", np.float32)
f32 = Dtype("f32", np.float32)
f64 = Dtype("f64", np.float64)
c64 = Dtype("c64", np.complex64)
c128 = Dtype("c128", np.complex128)
dtypes = {d.physical: d for d in (f32, f64, c64, c128)}


def round_bf16(data):
    bits = np.array(data, dtype=np.float32, copy=True).view(np.uint32)
    # All fixtures are finite and bounded away from BF16 overflow.
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)


class Tensor:
    device = "cpu"

    def __init__(self, value, dtype=None):
        if dtype is None:
            self.value = np.asarray(value)
            self.dtype = dtypes[self.value.dtype]
        else:
            self.dtype = dtype
            data = np.asarray(value)
            if not dtype.is_complex and np.iscomplexobj(data):
                # Model torch's explicit complex -> real cast, not promotion.
                data = data.real
            self.value = (
                round_bf16(data) if dtype is bf16 else data.astype(dtype.physical)
            )

    @classmethod
    def view(cls, value, dtype):
        out = object.__new__(cls)
        out.value, out.dtype = value, dtype
        return out

    @property
    def shape(self):
        return self.value.shape

    @property
    def real(self):
        value = self.value.real
        dtype = dtypes[value.dtype] if self.dtype.is_complex else self.dtype
        return Tensor.view(value, dtype)

    def dim(self):
        return self.value.ndim

    def to(self, dtype):
        return self if dtype is self.dtype else Tensor(self.value, dtype)

    def stride(self, d):
        return self.value.strides[d] // self.value.itemsize

    def narrow(self, d, first, length):
        idx = [slice(None)] * self.dim()
        idx[d] = slice(first, first + length)
        return Tensor.view(self.value[tuple(idx)], self.dtype)

    def expand(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        shape = tuple(
            n if n != -1 else k for n, k in zip(shape, self.shape, strict=True)
        )
        return Tensor.view(np.broadcast_to(self.value, shape), self.dtype)

    def reshape(self, shape):
        return Tensor.view(self.value.reshape(shape), self.dtype)

    def abs(self):
        return Tensor(np.abs(self.value))

    def conj(self):
        return Tensor.view(np.conj(self.value), self.dtype)

    def sum(self, axis):
        return Tensor(self.value.sum(axis=axis))

    def __pow__(self, power):
        return Tensor(self.value**power)

    def __mul__(self, other):
        return Tensor(self.value * other.value)

    def __getitem__(self, key):
        return Tensor.view(self.value[key], self.dtype)

    def __setitem__(self, key, value):
        self.value[key] = value.value


class Torch:
    bfloat16, float32, float64, complex64, complex128 = bf16, f32, f64, c64, c128

    @staticmethod
    def promote_types(a, b):
        return dtypes[np.promote_types(a.physical, b.physical)]

    @staticmethod
    def empty(shape, dtype, device):
        return Tensor.view(np.empty(shape, dtype=dtype.physical), dtype)

    broadcast_shapes = staticmethod(np.broadcast_shapes)


def load(path):
    source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    select = {n.name: n for n in source.body if isinstance(n, ast.FunctionDef)}
    module = ast.Module(
        body=[
            ast.parse("from __future__ import annotations").body[0],
            select["_once"],
            select["_gram"],
        ],
        type_ignores=[],
    )
    env = dict(
        torch=Torch(),
        as_given=lambda mask: mask.weights,
        Mix=lambda W, shape, **kw: SimpleNamespace(weights=W, ishape=shape, **kw),
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), env)
    return env["_gram"]


def compare(gram, mask_dtype, basis_dtype, once, varying, layout, seed):
    rng = np.random.default_rng(seed)
    frames, count, spatial = 4, 2, (3, 5)
    shape = (frames, 1, spatial[-1]) if layout == "broadcast" else (frames, *spatial)
    m = rng.normal(size=shape)
    if mask_dtype.is_complex:
        m = m + 1j * rng.normal(size=shape)
    m = Tensor(m, mask_dtype).expand(frames, *spatial)
    shape = (frames, count, spatial[-1]) if varying else (frames, count)
    B = rng.normal(size=shape)
    if basis_dtype.is_complex:
        B = B + 1j * rng.normal(size=shape)
    B = Tensor(B, basis_dtype)
    basis = SimpleNamespace(
        weights=B, axis=0, ishape=(count, *spatial), oshape=(frames, *spatial)
    )
    with warnings.catch_warnings():
        # A baseline may discard imaginary values when assigning a complex pair.
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        result = gram(SimpleNamespace(weights=m), basis, once=once)

    stored = m.value.astype(np.complex128 if mask_dtype.is_complex else np.float64)
    energy = stored if once else np.abs(stored) ** 2
    B_ref = np.broadcast_to(
        B.value.astype(np.complex128).reshape(
            frames, count, 1, spatial[-1] if varying else 1
        ),
        (frames, count, *spatial),
    )
    reference = np.einsum("fiab,fab,fjab->ijab", B_ref.conj(), energy, B_ref)
    reference = np.stack(
        [reference[lo, hi] for hi in range(count) for lo in range(hi + 1)]
    )
    double = any(d in (f64, c128) for d in (mask_dtype, basis_dtype))
    expected_dtype = c128 if double else c64
    if not basis_dtype.is_complex:
        expected_dtype = f64 if double else f32
    if not basis_dtype.is_complex:
        reference = reference.real
    error = float(np.max(np.abs(result.weights.value - reference)))
    relative = error / max(1.0, float(np.max(np.abs(reference))))
    assert result.packed and result.ishape == (count, *spatial)
    assert result.weights.value.shape == reference.shape
    return result.weights.dtype is expected_dtype, relative, 1e-12 if double else 3e-6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    gram = load(args.source)
    total, errors, maxima = 0, [], {"single": 0.0, "double": 0.0}
    for mask_dtype in (bf16, f32, f64, c64, c128):
        for basis_dtype in (bf16, f32, f64, c64, c128):
            for once in (False, True) if not mask_dtype.is_complex else (False,):
                for varying in (False, True):
                    for layout in ("full", "broadcast"):
                        for seed in range(10):
                            total += 1
                            case = (
                                mask_dtype, basis_dtype, once, varying, layout, seed
                            )
                            correct_dtype, relative, tol = compare(gram, *case)
                            kind = "double" if tol == 1e-12 else "single"
                            maxima[kind] = max(maxima[kind], relative)
                            if not correct_dtype or relative > tol:
                                errors.append(
                                    (
                                        mask_dtype.name, basis_dtype.name, once,
                                        varying, layout, seed, correct_dtype, relative,
                                    )
                                )
    print(f"{total - len(errors)}/{total} source-selected packed normal cases passed")
    print("maximum scaled component errors:", maxima)
    for error in errors[:5]:
        print("failure:", error)
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
