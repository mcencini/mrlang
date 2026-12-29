"""Finite offset linear operators through the native CPU pipeline."""

import subprocess

import numpy as np
import pytest
from test_denotation import OPT
from test_lowering import Form, _levels, differences


class Stencil(Form):
    def __init__(self, seed, shape, periodic, offsets, varying, kind, mode):
        self.shape = shape
        self.periodic = periodic
        self.offsets = offsets
        self.varying = varying
        self.kind = kind
        self.mode = mode
        super().__init__(seed)

    def tensor(self, shape, element=None, known=False):
        if element is None:
            element = "f32" if self.kind == "real" else "complex<f32>"
        return super().tensor(shape, element, known)

    def noise(self, shape, real=False):
        return super().noise(shape, real or self.kind == "real")

    def written(self):
        self.known = True
        self.double = self.varying
        shape = self.shape
        terms = len(self.offsets)
        size = (terms, *shape) if self.varying else (terms,)
        real = self.kind != "complex"
        kind = self.tensor(size, "f32" if real else "complex<f32>")
        weights = self.noise(size, real)
        if self.varying:
            # Absent contributions must not propagate a dummy weight's NaN.
            for t, delta in enumerate(self.offsets):
                for a, d in enumerate(delta):
                    if d and not self.periodic[a]:
                        plane = 0 if d < 0 else -1
                        weights[(t, *(slice(None),) * a, plane)] = np.nan
        arg = self.argument(weights, kind)
        flags = ", ".join(str(p).lower() for p in self.periodic)
        shifts = ", ".join(str(d) for delta in self.offsets for d in delta)
        text = (
            f"mri.stencil {arg} {{offsets = array<i64: {shifts}>, "
            f"periodic = array<i1: {flags}>}} : {kind} as {self.linop(shape)}"
        )
        op = self.emit(text), shape, shape
        if self.mode == "adjoint":
            op = self.adjoint(op)
        elif self.mode == "normal":
            op = self.product(self.adjoint(op), op)
        return self.kernel(op)


def test_weighted_offsets():
    high = 2**63 - 1
    cases = []
    for shape, periodic, offsets, kind in (
        ((2,), (True,), [(0,), (1,), (-1,), (1,), (-high - 1,)], "complex"),
        ((3,), (False,), [(high,), (-high - 1,)], "real"),
        ((3, 5), (False, True), [(0, 0), (1, -7), (-2, high)], "complex"),
        ((1, 4, 3), (True, False, False), [(3, -1, 2), (1, 1, -2)], "mixed"),
        ((6,), (False,), [(0,), (-2,), (1,)], "real"),
    ):
        for varying in (False, True):
            for mode in ("forward", "adjoint", "normal"):
                cases.append(
                    Stencil(len(cases), shape, periodic, offsets, varying, kind, mode)
                )
    assert not differences(cases, _levels()[-1])


@pytest.mark.parametrize(
    "grid, weights, shifts, flags, reason",
    [
        ("?x4xf32", "1xf32", "0, 0", "true, false", "static grids"),
        ("0xf32", "1xf32", "0", "true", "static grids"),
        ("3x4xf32", "1xf32", "0", "true, false", "offset vectors"),
        ("3x4xf32", "1xf32", "0, 0", "true", "periodic flag"),
        ("3xf32", "2xf32", "0", "true", "weights must have shape"),
        ("3xf32", "1x4xf32", "0", "true", "weights must have shape"),
        ("3xf32", "1xcomplex<f32>", "0", "true", "weights must match"),
        ("3xi32", "1xi32", "0", "true", "real or complex"),
    ],
)
def test_invalid_stencil(grid, weights, shifts, flags, reason):
    text = f"""
    func.func @check(%w: tensor<{weights}>) {{
      %a = mri.stencil %w {{offsets = array<i64: {shifts}>,
                           periodic = array<i1: {flags}>}}
        : tensor<{weights}> as !mri.linop<tensor<{grid}> -> tensor<{grid}>>
      return
    }}
    """
    parsed = subprocess.run([OPT, "-"], input=text, capture_output=True, text=True)
    assert parsed.returncode != 0 and reason in parsed.stderr, parsed.stderr
