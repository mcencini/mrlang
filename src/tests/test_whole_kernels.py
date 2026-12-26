"""Every ready-made Cartesian encoding is one kernel, however its mask is given.

A mask may leave out axes, or have size one along them, and images may share it.
Without a kernel for the form that follows, a product runs in pieces, with a bank
of coil images between them.
"""

import math
import pathlib
import sys

import mrlang as mr
import pytest
import torch
from mrlang._linop import _Adjoint, _Compose, form
from mrlang._shape import Permute, Reshape

TOOLS = pathlib.Path(__file__).resolve().parents[2] / "tools"


def _c(*shape):
    return torch.randn(*shape, dtype=torch.complex64)


def _mask(*shape):
    return (torch.rand(*shape) < 0.5).float()


@pytest.fixture(scope="module")
def catalog():
    if not TOOLS.is_dir():
        pytest.skip("needs the source tree")
    sys.path.insert(0, str(TOOLS))
    try:
        import build_kernels
    finally:
        sys.path.remove(str(TOOLS))
    return {form(op)[0] for op in build_kernels.catalog()}


def _moves(f):
    return isinstance(f.op if isinstance(f, _Adjoint) else f, Reshape | Permute)


def _whole(op, catalog):
    kept = [f for f in op._factors() if not _moves(f)]
    return form(_Compose(kept))[0] in catalog


def _spatial(ndim):
    return (12, 10, 14)[-ndim:]


def _masks(n):
    """For images over ``n``: all of it, and constant along one axis or another."""
    return [n, (*n[:-1], 1), (1, *n[1:])]


@pytest.mark.parametrize("storage", [None, torch.bfloat16], ids=["full", "half"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_a_mask_of_any_shape_has_a_kernel(ndim, storage, catalog):
    n = _spatial(ndim)
    maps = _c(4, *n)
    basis = torch.randn(3, 8)
    cases = {}
    for m in _masks(n):
        cases["image", m] = mr.Sense(maps, mask=_mask(*m), storage=storage)
        for lead in ((5,), (3, 2)):
            for own in ((), lead):
                mask = _mask(*own, *m)
                A = mr.Sense(maps, (*lead, *n), mask=mask, storage=storage)
                cases[lead, own, m] = A
        for own in ((), (8,)):
            mask = _mask(*own, *m)
            A = mr.Sense(maps, mask=mask, basis=basis, storage=storage)
            cases["basis", own, m] = A
    missing = [
        (case, name)
        for case, A in cases.items()
        for name, op in (("A", A), ("A.H", A.H), ("A.N", A.N))
        if not _whole(op, catalog)
    ]
    assert not missing


def _reference(maps, mask, x):
    """Coil samples of ``x``, (*lead, *n), by PyTorch."""
    ndim = maps.dim() - 1
    axes = tuple(range(-ndim, 0))
    lead = x.dim() - ndim
    full = maps.reshape(maps.shape[0], *(1,) * lead, *maps.shape[1:])
    y = torch.fft.ifftshift(full * x, dim=axes)
    y = torch.fft.fftshift(torch.fft.fftn(y, dim=axes, norm="ortho"), dim=axes)
    return mask * y


@pytest.mark.parametrize("lead", [(), (5,), (3, 2)], ids=["image", "one", "two"])
@pytest.mark.parametrize("own", [False, True], ids=["shared", "a mask each"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_encodings_agree_with_pytorch(ndim, own, lead):
    torch.manual_seed(1)
    n = _spatial(ndim)
    maps = _c(4, *n)
    for m in _masks(n):
        mask = _mask(*(lead if own else ()), *m)
        A = mr.Sense(maps, (*lead, *n), mask=mask)
        x = _c(*lead, *n)
        y = _reference(maps, mask, x)
        torch.testing.assert_close(A(x), y, rtol=1e-4, atol=1e-5)
        z = _c(*y.shape)
        left, right = (
            torch.vdot(z.ravel(), y.ravel()),
            torch.vdot(A.H(z).ravel(), x.ravel()),
        )
        assert abs(left - right) < 1e-3 * math.prod(y.shape) ** 0.5
        torch.testing.assert_close(A.N(x), A.H(y), rtol=1e-4, atol=1e-5)


def test_a_mask_shared_by_the_frames_of_a_basis():
    torch.manual_seed(2)
    n = _spatial(2)
    maps, basis = _c(4, *n), torch.randn(3, 8)
    for m in _masks(n):
        mask = _mask(*m)
        x = _c(3, *n)
        A = mr.Sense(maps, mask=mask, basis=basis)
        frames = torch.einsum("kt,kyx->tyx", basis.to(x.dtype), x)
        y = _reference(maps, mask, frames)
        torch.testing.assert_close(A(x), y, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(A.N(x), A.H(y), rtol=1e-4, atol=1e-5)


def test_a_mask_without_the_first_axis_is_written_out_for_a_kernel_only():
    n = _spatial(3)
    S = mr.Sampling(_mask(1, *n[1:]), (4, *n))
    A = S @ mr.FFT((4, *n), axes=(1, 2, 3))
    left, _ = A._factors()
    assert left._wtype() == "tensor<?x?x?xf32>"
    assert "weights" not in left.__dict__  # nothing made yet
    assert left._constant == S._constant
