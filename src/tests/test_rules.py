"""The deciding rules of runtime/common/rules.h, asked through the library
the wheel ships (the compiler asks the same source when it writes the
kernels: tests/test_frontend.py, the generated line kernels)."""

import mrlang as mr
import pytest
import torch
from mrlang import _rules
from mrlang._linop import Pad

pytestmark = pytest.mark.skipif(
    _rules.rules_library() is None, reason="rules_cpu_*.so is not built"
)


def parts(op):
    found = _rules.passes(op)
    return None if found is None else (found.state, [p for p, _ in found.parts])


def test_forward_adjoint_and_normal_of_a_cartesian_encoding():
    maps = torch.randn(3, 6, 8, 10, dtype=torch.complex64)
    E = mr.Sense(maps, mask=torch.ones(6, 8, 10))
    assert parts(E) == ("forward", ["load", "transform", "store"])
    assert parts(E.H) == ("adjoint", ["load", "transform", "store"])
    state, found = parts(E.N)
    assert state == "normal"
    assert found[:2] == ["load", "transform"] and found[-2:] == ["back", "store"]
    assert set(found[2:-2]) == {"middle"}


def test_wave_encoding_is_two_stages():
    maps = torch.randn(3, 6, 8, 10, dtype=torch.complex64)
    psf = mr.wave_psf(20, (6, 8), 4.0, 18000.0, 3, 2.0, 0.1)
    E = mr.Wave(maps, 20, psf)
    found = _rules.passes(E)
    assert found.state == "forward" and found.stages == 2
    assert found.parts == (
        ("load", 0),
        ("fill", 0),
        ("transform", 0),
        ("store", 0),
        ("transform", 1),
    )
    found = _rules.passes(E.H)
    assert found.state == "adjoint" and found.stages == 2
    assert [p for p, _ in found.parts] == [
        "transform",
        "store",
        "transform",
        "crop",
        "tail",
    ]
    assert "Coils.H: tail of stage 2" in found.text(list(reversed(E.H._factors())))


def test_the_zero_filled_convolution():
    n, big = (6, 8), (12, 16)
    Z = Pad(n, big, corner=True)
    F = mr.FFT(big, axes=(0, 1), centred=False)
    K = mr.Diagonal(torch.rand(big), big)
    op = Z.H @ F.H @ K @ F @ Z
    assert parts(op) == ("normal", ["fill", "transform", "middle", "back", "crop"])
    # Zero-filled lines are transformed uncentred, and there and back.
    assert (
        parts(Z.H @ mr.FFT(big, axes=(0, 1)).H @ K @ mr.FFT(big, axes=(0, 1)) @ Z)
        is None
    )
    assert parts(F @ Z) is None


def test_what_the_rules_refuse():
    shape = (8, 8)
    F = mr.FFT(shape, axes=(0, 1))
    w = mr.Diagonal(torch.rand(shape), shape)
    assert parts(w) is None  # no transform
    assert parts(F @ F) is None  # the same axes twice
    ax0, ax1 = mr.FFT(shape, axes=(0,)), mr.FFT(shape, axes=(1,))
    assert parts(ax0 @ w @ ax1) == ("forward", ["transform", "store", "transform"])
    assert parts(ax0.H @ ax1) is None  # directions that differ
