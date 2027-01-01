"""Finite proximal derivatives, including identically zero groups."""

import pytest
import torch
from torch.autograd import forward_ad

import mrlang as mr


def shrink(x, t):
    # Each column is a group. Evaluate only the smooth branch that
    # applies there, with an independent sum over real coordinates.
    out = []
    for v in x.unbind(1):
        sq = (
            torch.view_as_real(v).square().sum() if v.is_complex() else v.square().sum()
        )
        assert abs(float((sq - t.square()).detach())) > 1e-4
        if sq.detach() > t.detach().square():
            out.append(v - t * (v / sq.sqrt()))
        else:
            out.append(torch.zeros_like(v))
    return torch.stack(out, dim=1)


def products(y, args):
    loss = (y.real + y.abs().square()).sum()
    grad = torch.autograd.grad(loss, args, create_graph=True)
    along = sum((g.real + 0.3 * g.imag if g.is_complex() else g).sum() for g in grad)
    return y, *grad, *torch.autograd.grad(along, args)


@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_group_shrinkage_at_zero(dtype):
    x = torch.tensor(
        [[0, 3, 0.01, 0], [0, 4, 0.02, 2]], dtype=dtype, requires_grad=True
    )
    t = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    want = products(shrink(x, t), (x, t))
    got = products(mr.soft_threshold(x, t, (0,)), (x, t))
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("move", ["field", "threshold"])
def test_group_tangent_without_reverse_recording(move):
    x = torch.tensor([[3, 0], [4, 0]], dtype=torch.complex64)
    t = torch.tensor(0.5)
    dx = torch.ones_like(x) if move == "field" else torch.zeros_like(x)
    dt = torch.ones_like(t) if move == "threshold" else torch.zeros_like(t)
    _, want = torch.autograd.functional.jvp(shrink, (x, t), (dx, dt))
    with torch.no_grad(), forward_ad.dual_level():
        v = forward_ad.make_dual(x.clone(), dx) if move == "field" else x.clone()
        a = forward_ad.make_dual(t, dt) if move == "threshold" else t
        result = mr.soft_threshold(v, a, (0,))
        primal, tangent = forward_ad.unpack_dual(result)
        torch.testing.assert_close(primal, shrink(x, t))
        torch.testing.assert_close(tangent, want)


@pytest.mark.parametrize("checkpoint", [False, True])
def test_finite_fista_curvature(checkpoint, derivative_device):
    b = torch.tensor(
        [[0, 2 + 1j, 0.01], [0, 1 - 2j, 0.01]],
        dtype=torch.complex64,
        requires_grad=True,
        device=derivative_device,
    )
    start = torch.zeros_like(b, requires_grad=True)
    d = torch.tensor(
        [[1, 0.7, 0.5], [1.2, 1.3, 1]], requires_grad=True, device=derivative_device
    )
    w = torch.nn.Parameter(torch.tensor(0.22, device=derivative_device))
    block = mr.FISTABlock(
        mr.priors.L1(w, joint_axes=0),
        step=torch.tensor(0.2, dtype=torch.float64, device=derivative_device),
    )
    block.native = False
    tau = block.step.requires_grad_()
    args = b, start, d, w, tau
    net = mr.Unrolled(block, 3, checkpoint=checkpoint)
    result = net(mr.Diagonal(d), b, start)
    # Three accelerated updates and the final prox. Use separate
    # high-precision inputs to avoid sharing any derivative graph.
    ref = tuple(
        v.detach()
        .cpu()
        .to(torch.complex128 if v.is_complex() else torch.float64)
        .requires_grad_()
        for v in args
    )
    rhs, x, diag, weight, h = ref
    prev, length = x, 1.0
    for _ in range(3):
        z = shrink(x, weight * h)
        next_length = (1 + (1 + 4 * length**2) ** 0.5) / 2
        y = z + (z - prev) * ((length - 1) / next_length)
        x, prev, length = y + h * (rhs - diag * y), z, next_length
    want = products(shrink(x, weight * h), ref)
    for a, c in zip(products(result, args), want, strict=True):
        torch.testing.assert_close(a.to(c), c, rtol=5e-5, atol=3e-6)


def test_spatial_weight_derivatives():
    x = torch.tensor([[3.0, 0], [4.0, 0]], dtype=torch.complex64)
    where = torch.tensor([0.6, 0.8], dtype=x.real.dtype, requires_grad=True)
    # The first column changes by -t * x / norm(x), the second stays zero.
    want = torch.tensor([[-0.3, 0], [-0.4, 0]], dtype=x.dtype)
    with torch.no_grad(), forward_ad.dual_level():
        factors = forward_ad.make_dual(where, torch.ones_like(where))
        y = mr.soft_threshold(x.clone(), 0.5, (0,), factors)
        torch.testing.assert_close(forward_ad.unpack_dual(y).tangent, want)
    y = mr.soft_threshold(x.clone(), 0.5, (0,), where)
    torch.testing.assert_close(
        torch.autograd.grad(y.real.sum(), where)[0], want.real.sum(0)
    )
