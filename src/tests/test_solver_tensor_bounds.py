"""Broadcast box constraints without Python calls during the projection."""

import pytest
import torch

import mrlang as mr
from mrlang import _native


def box(x):
    sizes = (*x.shape, 2) if x.is_complex() else x.shape
    dtype = x.real.dtype
    # A non-contiguous lower bound and a different pattern of zero strides above.
    high = torch.linspace(0.1, 0.6, sizes[-1], dtype=dtype)
    low = torch.linspace(-0.7, -0.2, 2 * sizes[0], dtype=dtype)[1::2]
    return mr.priors.Box(low.reshape(-1, *([1] * (len(sizes) - 1))), high)


def library(dtype):
    if (
        _native.solver_library("cpu", dtype in (torch.float64, torch.complex128))
        is None
    ):
        pytest.skip("needs CPU solver module")


def forbidden(*args):
    pytest.fail("unexpected call back into Python to enforce a bound")


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("method", ["fista", "admm"])
def test_tensor_box(dtype, method, monkeypatch):
    library(dtype)
    b = torch.randn(
        5, 3, 7, dtype=dtype, generator=torch.Generator().manual_seed(15127)
    )
    n = mr.Identity(b.shape)
    prior = box(b)
    step = _native.ProxStep(prior, b.shape, _native.Pool([b]))
    assert step.c.kind == _native.PROX_TENSOR_BOX
    assert (step.bounds.low, step.bounds.high) == (
        prior.low.data_ptr(),
        prior.high.data_ptr(),
    )
    options = {"step": 0.7} if method == "fista" else {"rho": 0.5}
    solve = getattr(mr, method)

    class Reference(mr.priors.Prior):
        prox = staticmethod(prior.prox)

    expected = solve(n, b, Reference(), iters=8, **options)
    monkeypatch.setattr(mr.priors.Box, "prox", forbidden)
    out = solve(n, b, prior, iters=8, **options)
    torch.testing.assert_close(out, expected)
    assert not torch.allclose(out, b)


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128]
)
def test_tensor_box_adam(dtype, monkeypatch):
    library(dtype)
    x = torch.randn(
        5, 3, 7, dtype=dtype, generator=torch.Generator().manual_seed(15128)
    )
    prior = box(x)

    def loss(v):
        return (v - 1).abs().square().sum()

    expected = mr.adam(loss, x, prior=prior.prox, iters=8, step=0.1)
    monkeypatch.setattr(mr.priors.Box, "prox", forbidden)
    out = mr.adam(loss, x, prior=prior, iters=8, step=0.1)
    torch.testing.assert_close(out, expected)
    assert not torch.allclose(out, x)


def test_tensor_box_adam_normal(monkeypatch):
    library(torch.complex64)
    x = torch.randn(
        5, 3, 7, dtype=torch.complex64, generator=torch.Generator().manual_seed(15129)
    )
    prior = box(x)
    loss = mr.Misfit(mr.Identity(x.shape), 2 * x)
    expected = mr.adam(loss, x, prior=prior.prox, iters=6, step=0.1)
    monkeypatch.setattr(mr.priors.Box, "prox", forbidden)
    out = mr.adam(loss, x, prior=prior, iters=6, step=0.1)
    torch.testing.assert_close(out, expected)


def test_tensor_box_fallback(monkeypatch):
    x = torch.zeros(4, 5, dtype=torch.complex64)
    prior = box(x)
    pool = _native.Pool([x])
    prior.high.requires_grad_(True)
    assert not _native.ProxStep(prior, x.shape, pool).native
    prior.high.requires_grad_(False)
    monkeypatch.setattr(_native, "solver_library", lambda *args: object())
    assert not _native.ProxStep(prior, x.shape, pool).native


def test_mixed_adam_projects_only_updated_unknowns(monkeypatch):
    library(torch.complex64)
    x = torch.zeros(3, 5, dtype=torch.complex64)
    y = torch.zeros(3, 5, dtype=torch.float64)
    z = torch.full((3, 5), 10.0)
    priors = [box(x), box(y), box(z), lambda v, step: v.clamp_max(0.25)]

    def loss(values):
        a, b, _, c = values
        return -(a.real + b + c).sum()

    monkeypatch.setattr(mr.priors.Box, "prox", forbidden)
    a, b, untouched, c = mr.adam(
        loss, [x, y, z, y.clone()], prior=priors, iters=4, step=0.5
    )
    torch.testing.assert_close(a.real, priors[0].high[0].expand_as(a.real))
    torch.testing.assert_close(b, priors[1].high.expand_as(b))
    torch.testing.assert_close(untouched, z)
    torch.testing.assert_close(c, torch.full_like(c, 0.25))


def test_tape_tracks_borrowed_views():
    from mrlang import _tape

    prior = box(torch.zeros(5, 5))
    with torch.no_grad():
        key = _tape._facts(prior, (5, 5))
        assert key is not None
        prior.high.add_(1)
        assert _tape._facts(prior, (5, 5)) == key
        prior.high = prior.high.clone()
        assert _tape._facts(prior, (5, 5)) != key
        key = _tape._facts(prior, (5, 5))
        prior.low.t_()
        assert _tape._facts(prior, (5, 5)) != key
