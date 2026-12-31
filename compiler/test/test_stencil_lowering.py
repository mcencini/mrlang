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


@pytest.mark.parametrize(
    "route, reason",
    [
        ("0, 0", "triple per offset"),
        ("-1, 0, 0", "channel or slot"),
        ("3, 0, 0", "channel or slot"),
        ("0, 2, 0", "channel or slot"),
        ("0, 0, 1", "channel or slot"),
    ],
)
@pytest.mark.parametrize("by_weights", [False, True])
def test_invalid_stencil_route(route, reason, by_weights):
    field, weights = "2x5xf32", "1x5xf32"
    domain, given = (weights, field) if by_weights else (field, weights)
    by = "by_weights, " if by_weights else ""
    text = f"""
    func.func @check(%w: tensor<{given}>) {{
      %a = mri.stencil %w {{{by}offsets = array<i64: 0>,
                           periodic = array<i1: false>, routes = array<i64: {route}>}}
        : tensor<{given}> as !mri.linop<tensor<{domain}> -> tensor<3x5xf32>>
      return
    }}
    """
    parsed = subprocess.run([OPT, "-"], input=text, capture_output=True, text=True)
    assert parsed.returncode != 0 and reason in parsed.stderr, parsed.stderr


class Routed(Form):
    factor_shifts = ()
    mixed = False
    decimate = False

    def written(self):
        self.known = self.double = True
        field = (2, 3, 5)
        grid = (3, 2, 2) if self.decimate else (3, 3, 5)
        weights = (2,) if self.seed < 6 else (2, *grid[1:])
        domain, given = field, weights
        by = ""
        if self.seed % 6 >= 3:
            domain, given = weights, field
            by = "by_weights, "
        if self.decimate:
            by += "strides = array<i64: 2, 3>, "
        arg = self.argument(self.noise(given), self.tensor(given))
        if self.factor_shifts:
            shapes = [field] * len(self.factor_shifts)
            if self.mixed:
                shapes = [(3, 3, 5), (1, 3, 5)]
                by += "factor_channels = array<i64: -1, 2, 0, -1, -1, 0>, "
                if self.seed >= 6:
                    by += "active_terms = array<i1: false, true, true>, "
            operands = [
                self.argument(self.noise(shape), self.tensor(shape)) for shape in shapes
            ]
            types = ", ".join(self.tensor(shape) for shape in shapes)
            arg += f" factor {', '.join(operands)} : {types}"
            by += f"factor_offsets = array<i64: {', '.join(self.factor_shifts)}>, "
        text = (
            f"mri.stencil {arg} {{{by}offsets = array<i64: 0, 0, -5, 1, 0, -2>, "
            "routes = array<i64: 2, 1, 0, 1, 0, 1, 0, 1, 1>, "
            "periodic = array<i1: false, true>, clamp = array<i1: true, false>} "
            f": {self.tensor(given)} as {self.linop(domain, grid)}"
        )
        op = self.emit(text), domain, grid
        if self.seed % 3 == 1:
            op = self.adjoint(op)
        if self.seed % 3 == 2:
            op = self.product(self.adjoint(op), op)
        return self.kernel(op)


def test_routed_stencil():
    assert not differences([Routed(i) for i in range(12)], _levels()[-1])


class Products(Routed):
    factor_shifts = ("1, -2, 1, 0, -2, 1",)


def test_stencil_products():
    assert not differences([Products(i) for i in range(12)], _levels()[-1])


@pytest.mark.parametrize(
    "factor, shifts, reason",
    [
        ("", ", factor_offsets = array<i64: 0>", "together"),
        ("5xf32", "", "together"),
        ("4xf32", ", factor_offsets = array<i64: 0>", "field type"),
        ("5xf64", ", factor_offsets = array<i64: 0>", "field type"),
        ("5xf32", ", factor_offsets = array<i64: 0, 0>", "one offset"),
    ],
)
def test_invalid_product_stencil(factor, shifts, reason):
    given = f", %z: tensor<{factor}>" if factor else ""
    extra = f" factor %z : tensor<{factor}>" if factor else ""
    text = f"""
    func.func @check(%w: tensor<1xf32>{given}) {{
      %a = mri.stencil %w{extra} {{offsets = array<i64: 0>,
                           periodic = array<i1: false>{shifts}}}
        : tensor<1xf32> as !mri.linop<tensor<5xf32> -> tensor<5xf32>>
      return
    }}
    """
    parsed = subprocess.run([OPT, "-"], input=text, capture_output=True, text=True)
    assert parsed.returncode != 0 and reason in parsed.stderr, parsed.stderr


class Decimated(Products):
    decimate = True


def test_decimated_products():
    assert not differences([Decimated(i) for i in range(12)], _levels()[-1])


@pytest.mark.parametrize(
    "steps,output,reason",
    [
        ("2, 3", 3, "one stride"),
        ("0", 3, "positive strides"),
        ("-1", 3, "positive strides"),
        ("2", 2, "decimated input grid"),
        ("2", 5, "decimated input grid"),
    ],
)
def test_invalid_stencil_stride(steps, output, reason):
    text = f"""
    func.func @check(%w: tensor<1xf32>) {{
      %a = mri.stencil %w {{offsets = array<i64: 0>,
                           periodic = array<i1: false>, strides = array<i64: {steps}>}}
        : tensor<1xf32> as !mri.linop<tensor<5xf32> -> tensor<{output}xf32>>
      return
    }}
    """
    parsed = subprocess.run([OPT, "-"], input=text, capture_output=True, text=True)
    assert parsed.returncode != 0 and reason in parsed.stderr, parsed.stderr


class Polynomial(Decimated):
    factor_shifts = (*Products.factor_shifts, "0, 3, -1, 1, 1, -4")


def test_decimated_polynomial():
    assert not differences([Polynomial(i) for i in range(12)], _levels()[-1])


@pytest.mark.parametrize(
    "factor, shifts, reason",
    [("5xf32", "1", "one offset"), ("4xf32", "1, 2", "field type")],
)
def test_invalid_later_factor(factor, shifts, reason):
    text = f"""
    func.func @check(%w: tensor<1xf32>, %x: tensor<5xf32>, %z: tensor<{factor}>) {{
      %a = mri.stencil %w factor %x, %z : tensor<5xf32>, tensor<{factor}>
        {{offsets = array<i64: 0>, periodic = array<i1: false>,
         factor_offsets = array<i64: {shifts}>}}
        : tensor<1xf32> as !mri.linop<tensor<5xf32> -> tensor<5xf32>>
      return
    }}
    """
    parsed = subprocess.run([OPT, "-"], input=text, capture_output=True, text=True)
    assert parsed.returncode != 0 and reason in parsed.stderr, parsed.stderr


class Mixed(Polynomial):
    mixed = True


def test_decimated_mixed_stencil():
    assert not differences([Mixed(i) for i in range(12)], _levels()[-1])


@pytest.mark.parametrize(
    "factor, attrs, reason",
    [
        ("3x5xf32", "factor_channels = array<i64: 3>", "factor channel outside"),
        ("3x5xf32", "factor_channels = array<i64: -2>", "factor channel outside"),
        ("3x5xf32", "factor_channels = array<i64: 0, 0>", "one channel per"),
        ("3x6xf32", "factor_channels = array<i64: 0>", "field grid"),
        ("3x5xf64", "factor_channels = array<i64: 0>", "field grid"),
        ("3x5xf32", "active_terms = array<i1: true, false>", "one active flag"),
    ],
)
def test_bad_factor_channel(factor, attrs, reason):
    text = f"""
    func.func @check(%w: tensor<1xf32>, %z: tensor<{factor}>) {{
      %a = mri.stencil %w factor %z : tensor<{factor}>
        {{offsets = array<i64: 0>, periodic = array<i1: false>,
         factor_offsets = array<i64: 0>, routes = array<i64: 0, 1, 0>, {attrs}}}
        : tensor<1xf32> as !mri.linop<tensor<2x5xf32> -> tensor<1x5xf32>>
      return
    }}
    """
    parsed = subprocess.run([OPT, "-"], input=text, capture_output=True, text=True)
    assert parsed.returncode != 0 and reason in parsed.stderr, parsed.stderr
