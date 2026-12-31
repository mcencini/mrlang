"""Differentiate a dense DFT solve independently of adaptive CG."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _runtime
from torch.autograd import forward_ad


def inputs():
    rng = torch.Generator().manual_seed(840)
    shape = (3, 5, 4)
    m, y, dm, dy = (
        torch.randn(shape, dtype=torch.complex64, generator=rng) for _ in range(4)
    )
    mask = torch.rand(shape[1:], generator=rng) < 0.6
    return (m.requires_grad_(), y.requires_grad_()), (dm, dy), mask


def dense(m, y, mask):
    def dft(n):
        pos = torch.arange(n, dtype=torch.float64) - n // 2
        return torch.exp((-2j * math.pi / n) * torch.outer(pos, pos)) / math.sqrt(n)

    c, h, w = m.shape
    f = torch.kron(dft(h), dft(w))
    e = f * m.cdouble().reshape(c, 1, -1)
    if mask is not None:
        e = mask.expand(h, w).reshape(1, -1, 1) * e
    e = e.reshape(-1, h * w)
    matrix = e.mH @ e + 0.25 * torch.eye(h * w, dtype=torch.complex128)
    # Not `linalg.solve`: PyTorch 2.14 has its gradient over a jvp wrong.
    return (torch.linalg.inv(matrix) @ (e.mH @ y.cdouble().flatten())).reshape(h, w)


def solve(m, y, mask):
    p = mr.LeastSquares(mr.Sense(m, mask=mask), y, 0.5)
    return mr.adaptive_cg(p, implicit=True, accuracy=1e-11).x


def products(fn, args, tangents, mask):
    image = fn(*args, mask)
    loss = image.abs().square().sum() + image.imag.sum()
    grad = torch.autograd.grad(loss, args, create_graph=True)
    hvp = torch.autograd.grad(grad, args, tangents)
    return image, *grad, *hvp


@pytest.mark.parametrize("kind", ["masked", "full", "zero", "lines"])
def test_products(kind):
    (m, y), tangents, mask = inputs()
    if kind == "full":
        mask = None
    if kind == "lines":
        mask = torch.arange(m.shape[-1]) % 2 == 0
    if kind == "zero":
        y = torch.zeros_like(y, requires_grad=True)
    args = (m, y)
    expected = products(dense, args, tangents, mask)
    actual = products(solve, args, tangents, mask)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("which", ["maps", "data", "both"])
def test_forward_ad(which):
    (m, y), (dm, dy), mask = inputs()
    with forward_ad.dual_level():
        if which != "data":
            m = forward_ad.make_dual(m, dm)
        if which != "maps":
            y = forward_ad.make_dual(y, dy)
        x = forward_ad.unpack_dual(solve(m, y, mask))
        ref = forward_ad.unpack_dual(dense(m, y, mask))
        torch.testing.assert_close(x.tangent, ref.tangent, atol=1e-8, rtol=1e-8)
        actual = torch.autograd.grad(x.tangent.real.sum(), (m, y))
        expected = torch.autograd.grad(ref.tangent.real.sum(), (m, y))
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


def test_refuse_mutation_and_live_mask():
    (m, y), _, mask = inputs()
    x = solve(m, y, mask)
    with torch.no_grad():
        m.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        x.real.sum().backward()
    with pytest.raises(ValueError, match="fixed sampling"):
        solve(m, y, mask.float().requires_grad_())
    with pytest.raises(ValueError, match="full-precision"):
        p = mr.LeastSquares(mr.Sense(m, mask=mask, storage=torch.bfloat16), y, 0.5)
        mr.adaptive_cg(p, implicit=True)


def test_loose_primal_uses_original_maps_for_response():
    (m, y), _, mask = inputs()
    m = (m.detach() / m.detach().norm(dim=0)).requires_grad_()
    p = mr.LeastSquares(mr.Sense(m, mask=mask), y, 0.5)
    result = mr.adaptive_cg(p, accuracy=0.02, implicit=True, map_policy="compact")

    if _runtime.cpu_lines() is not None and _runtime.solver_library("cpu") is not None:
        assert result.corrections[0].map_storage == torch.bfloat16
    # This data derivative is independent of primal error, even for a
    # deliberately loose primal. Neither maps nor response may be rounded.
    ref = dense(m, y, mask)
    (want,) = torch.autograd.grad(ref.real.sum(), (y,))
    (got,) = torch.autograd.grad(result.x.real.sum(), (y,))
    torch.testing.assert_close(got, want, atol=1e-7, rtol=1e-7)


def test_failed_response_is_reported():
    (m, y), _, mask = inputs()
    p = mr.LeastSquares(
        mr.Sense(m, mask=mask), torch.zeros_like(y, requires_grad=True), 0.5
    )
    x = mr.adaptive_cg(p, implicit=True, iters=1).x
    with pytest.raises(FloatingPointError, match="original target"):
        x.real.sum().backward()


def test_forward_over_reverse():
    (m, y), (dm, dy), mask = inputs()

    with forward_ad.dual_level():
        a = forward_ad.make_dual(m, dm)
        b = forward_ad.make_dual(y, dy)
        x = solve(a, b, mask)
        grad = torch.autograd.grad(x.abs().square().sum(), (a, b))
        got = tuple(forward_ad.unpack_dual(g).tangent for g in grad)

    # Central difference of the dense VJP avoids depending on forward
    # differentiation through a library solve's saved factorization.
    def gradient(t):
        a = m.cdouble() + t * dm.cdouble()
        b = y.cdouble() + t * dy.cdouble()
        loss = dense(a, b, mask).abs().square().sum()
        return torch.autograd.grad(loss, (a, b))

    step = 1e-5
    pairs = zip(gradient(step), gradient(-step), strict=True)
    ref = tuple(((p - q) / (2 * step)).cfloat() for p, q in pairs)
    torch.testing.assert_close(got, ref, atol=3e-6, rtol=3e-6)
