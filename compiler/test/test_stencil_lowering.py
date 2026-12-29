"""Finite offset linear operators through the native CPU pipeline."""

import subprocess

import numpy as np
import pytest
from test_denotation import OPT
from test_lowering import Form, _levels, differences


class Stencil(Form):
    def __init__(self, seed, shape, periodic, offsets, varying, kind, mode, clamp=None):
        self.shape = shape
        self.periodic = periodic
        self.clamp = clamp or (False,) * len(shape)
        self.offsets = offsets
        self.varying = varying
        self.kind = kind
        self.mode = mode
        super().__init__(seed)

    by_weights = False

    def written(self):
        self.known = True
        self.double = self.varying
        terms = len(self.offsets)
        size = (terms, *self.shape) if self.varying else (terms,)
        kind = self.tensor(size, "complex<f32>" if self.kind == "complex" else "f32")
        grid = self.tensor(self.shape, "f32" if self.kind == "real" else "complex<f32>")
        if self.by_weights:
            domain, given = kind, grid
            fixed = self.noise(self.shape, self.kind == "real")
        else:
            domain, given = grid, kind
            fixed = self.noise(size, self.kind != "complex")
            if self.varying:
                # A dummy load from an absent term must not propagate NaNs.
                for t, delta in enumerate(self.offsets):
                    for a, d in enumerate(delta):
                        if d and not (self.periodic[a] or self.clamp[a]):
                            plane = 0 if d < 0 else -1
                            fixed[(t, *(slice(None),) * a, plane)] = np.nan
        arg = self.argument(fixed, given)
        by = "by_weights, " if self.by_weights else ""
        flags = ", ".join(str(p).lower() for p in self.periodic)
        if any(self.clamp):
            edges = ", ".join(str(p).lower() for p in self.clamp)
            by += f"clamp = array<i1: {edges}>, "
        shifts = ", ".join(str(d) for delta in self.offsets for d in delta)
        text = (
            f"mri.stencil {arg} {{{by}offsets = array<i64: {shifts}>, "
            f"periodic = array<i1: {flags}>}} : {given} as "
            f"!mri.linop<{domain} -> {grid}>"
        )
        op = self.emit(text), size if self.by_weights else self.shape, self.shape
        if self.mode == "adjoint":
            return self.kernel(self.adjoint(op), (grid, domain))
        if self.mode == "normal":
            return self.kernel(self.product(self.adjoint(op), op), (domain, domain))
        return self.kernel(op, (domain, grid))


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
@pytest.mark.parametrize("by_weights", [False, True])
def test_invalid_stencil(grid, weights, shifts, flags, reason, by_weights):
    domain, given = (weights, grid) if by_weights else (grid, weights)
    by = "by_weights, " if by_weights else ""
    text = f"""
    func.func @check(%w: tensor<{given}>) {{
      %a = mri.stencil %w {{{by}offsets = array<i64: {shifts}>,
                           periodic = array<i1: {flags}>}}
        : tensor<{given}> as !mri.linop<tensor<{domain}> -> tensor<{grid}>>
      return
    }}
    """
    parsed = subprocess.run([OPT, "-"], input=text, capture_output=True, text=True)
    assert parsed.returncode != 0 and reason in parsed.stderr, parsed.stderr


class ByWeights(Stencil):
    """Treat the fixed field as the operand and the weights as variables."""

    by_weights = True


def test_coefficient_derivative():
    cases = []
    for shape, periodic, offsets, kind in (
        ((2,), (True,), [(0,), (1,), (-1,), (1,)], "complex"),
        ((3, 5), (False, True), [(1, -7), (0, 0), (-3, 0), (-2, 1)], "mixed"),
        ((1, 3, 2), (True, False, False), [(3, -1, 1), (0, 1, -1)], "complex"),
        ((4,), (False,), [(0,), (2**63 - 1,), (-(2**63),), (-1,)], "real"),
    ):
        for varying in (False, True):
            for mode in ("forward", "adjoint", "normal"):
                cases.append(
                    ByWeights(len(cases), shape, periodic, offsets, varying, kind, mode)
                )
    assert not differences(cases, _levels()[-1])


def test_clamped_endpoints():
    cases = []
    for shape, periodic, clamp, offsets, kind in (
        ((5,), (False,), (True,), [(2,), (-1,), (2,)], "real"),
        (
            (3, 4),
            (False, False),
            (True, True),
            [(1, -2), (-(2**63), 2**63 - 1)],
            "complex",
        ),
        (
            (1, 3, 2),
            (False, False, True),
            (True, True, False),
            [(1, -1, 4), (-2, 1, -1)],
            "mixed",
        ),
        ((2, 3), (False, False), (False, True), [(-1, 1), (2, -2)], "complex"),
    ):
        for op in (Stencil, ByWeights):
            for varying in (False, True):
                for mode in ("forward", "adjoint", "normal"):
                    cases.append(
                        op(
                            len(cases),
                            shape,
                            periodic,
                            offsets,
                            varying,
                            kind,
                            mode,
                            clamp,
                        )
                    )
    assert not differences(cases, _levels()[-1])


@pytest.mark.parametrize(
    "clamp, reason", [("true", "both periodic"), ("false, true", "one clamp flag")]
)
def test_invalid_clamp(clamp, reason):
    text = f"""
    func.func @check(%w: tensor<1xf32>) {{
      %a = mri.stencil %w {{offsets = array<i64: 1>, clamp = array<i1: {clamp}>,
                           periodic = array<i1: true>}}
        : tensor<1xf32> as !mri.linop<tensor<3xf32> -> tensor<3xf32>>
      return
    }}
    """
    parsed = subprocess.run([OPT, "-"], input=text, capture_output=True, text=True)
    assert parsed.returncode != 0 and reason in parsed.stderr, parsed.stderr
