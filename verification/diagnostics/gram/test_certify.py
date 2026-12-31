"""Regression checks for the real pass and altered proof inputs."""

import os
from pathlib import Path

import pytest
from certify import Guard, check_indices, emit, verify

OPT = Path(
    os.environ.get(
        "MRLANG_OPT", Path(__file__).resolve().parents[3] / "build/compiler/mrlang-opt"
    )
)


@pytest.mark.parametrize("axis,rank", [(0, 1), (0, 2), (1, 1)])
@pytest.mark.parametrize("once,real", [(False, False), (False, True), (True, True)])
def test_certificate(axis, rank, once, real):
    cert = emit(OPT, Guard(axis, rank, once, real))
    verify(OPT, cert)
    for k, bad in [
        ("before", cert["before"].replace("mri.adjoint %b", "mri.adjoint %m")),
        ("after", cert["after"].replace("packed = true", "packed = false")),
        ("after", cert["after"].replace("%arg2, %arg1", "%arg1, %arg2")),
        ("after", cert["after"].replace("return %2", "return %arg0")),
        ("theorem", "MriVerification.unchecked"),
        ("guard", dict(cert["guard"], once=not once)),
    ]:
        assert bad != cert[k]
        with pytest.raises(ValueError):
            verify(OPT, {**cert, k: bad})


@pytest.mark.parametrize(
    "g",
    [
        Guard(1, 2, False, True),
        Guard(0, 2, True, False),
        Guard(-1, 1, False, True),
        Guard(True, 1, False, False),
    ],
)
def test_bad_guards(g):
    with pytest.raises(ValueError):
        emit(OPT, g)


@pytest.mark.parametrize("shape", [(65537, 1, 1), (12, 4, 5), (2, 2**62, 5), (0, 1, 1)])
def test_bad_layout(shape):
    with pytest.raises(ValueError):
        check_indices("missing", *shape)
