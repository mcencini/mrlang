"""Checked response systems against independent refits and real adjoints."""

from functools import partial

import mrlang as mr
import pytest
import torch
from mrlang import (
    calibration_response,
    fixed_point_response,
    ist_response,
)


def pair(a, b):
    return (a.conj() * b).real.sum()


def check_products(product, reference, params, x, *, tol=2e-7):
    g = torch.Generator().manual_seed(294)

    def random(t):
        return torch.randn(t.shape, dtype=t.dtype, generator=g).to(t.device) / 5

    p, q = (tuple(map(random, params)) for _ in range(2))
    v = random(x)
    jvp = product(tangent=p)
    back = product(cotangent=v)
    mixed = product(mixed=(p, q))
    swapped = product(mixed=(q, p))
    torch.testing.assert_close(mixed, swapped, rtol=tol, atol=tol)
    torch.testing.assert_close(
        pair(v, jvp),
        sum(pair(a, b) for a, b in zip(back, p, strict=True)),
        rtol=tol,
        atol=tol,
    )

    def shifted(i, j):
        return reference(
            *(
                a.cpu().to(torch.complex128 if a.is_complex() else torch.float64)
                + i * u.cpu().to(torch.complex128 if u.is_complex() else torch.float64)
                + j * w.cpu().to(torch.complex128 if w.is_complex() else torch.float64)
                for a, u, w in zip(params, p, q, strict=True)
            )
        )

    torch.testing.assert_close(shifted(0, 0).to(x), x, rtol=tol, atol=tol)
    errors = []
    for h in (0.02, 0.01, 0.005):
        first = (shifted(h, 0) - shifted(-h, 0)) / (2 * h)
        second = (shifted(h, h) + shifted(-h, -h) - shifted(h, -h) - shifted(-h, h)) / (
            4 * h**2
        )
        errors.append((first, second))
    for k, actual in enumerate((jvp, mixed)):
        assert actual.norm() > 1e-4
        fine = (4 * errors[2][k] - errors[1][k]) / 3
        torch.testing.assert_close(actual, fine.to(actual), rtol=tol, atol=tol)
        if x.dtype in (torch.float64, torch.complex128):
            # Independent refits and their differences stay on the host.
            target = actual.cpu()
            assert (errors[2][k] - target).norm() < 0.13 * (
                errors[0][k] - target
            ).norm()


def test_nonlinear_state_curvature(derivative_device):
    a = torch.tensor([[0.2, 0.1], [-0.07, 0.3]], dtype=torch.double)
    b = torch.tensor([0.3, -0.5], dtype=torch.double)

    def step(x, w, y):
        return torch.tanh(w @ x + y)

    def refit(w, y):
        # Independent Newton solve of atanh(x) = W x + y.
        x = torch.zeros_like(y)
        for _ in range(10):
            matrix = torch.diag(1 / (1 - x.square())) - w
            x -= torch.linalg.solve(matrix, x.atanh() - w @ x - y)
        return x

    x = refit(a, b).to(derivative_device)
    a, b = a.to(derivative_device), b.to(derivative_device)
    # tanh is nonexpansive and the Frobenius norm is below 0.5.
    f = partial(
        fixed_point_response, step, x, (a, b), contraction=0.5, radius=1, tol=1e-12
    )
    check_products(f, refit, (a, b), x)


def shrinkage(diagonal, b, weight):
    # Solve the scalar group optimality equation with bisection on ||x||.
    def column(d, y):
        if y.norm() <= weight:
            return torch.zeros_like(y)
        lo, hi = 0.0, float(y.norm() / d.min())
        for _ in range(70):
            r = (lo + hi) / 2
            if (y / (r * d + weight)).norm() > 1:
                lo = r
            else:
                hi = r
        return y * r / (r * d + weight)

    return torch.stack(
        [column(d, y) for d, y in zip(diagonal.T, b.T, strict=True)], dim=1
    )


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_joint_ist(dtype, derivative_device):
    b = torch.tensor([[2j, 0, 1.3, 0.01j], [0.6, 0, 2j, -0.01]], dtype=dtype)
    d = torch.tensor([[1.1, 1, 1.3, 1], [0.8, 1, 1.05, 1]], dtype=b.real.dtype)
    w = b.real.new_tensor(0.3)
    params = d, b, w
    if dtype == torch.complex64:
        model = mr.FixedPoint(
            mr.ISTBlock(mr.priors.L1(float(w), joint_axes=0), step=0.8),
            iters=100,
            tol=1e-7,
        )
        x = model(mr.Diagonal(d), b)
        tol, accuracy = 2e-5, 4e-5
    else:
        x = shrinkage(*params)
        tol, accuracy = 1e-12, 2e-7
    params = tuple(a.to(derivative_device) for a in params)
    x = x.to(derivative_device)
    f = partial(ist_response, *params, step=0.8, joint_axes=(0,), solution=x, tol=tol)
    check_products(f, shrinkage, params, x, tol=accuracy)


def fit(s, t, r):
    gram = s @ s.mH
    ridge = r * gram.diagonal().real.mean()
    return torch.linalg.solve(
        gram + ridge * torch.eye(len(s), dtype=s.dtype), s @ t.mH
    ).mH


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
def test_grappa_calibration(dtype, derivative_device):
    data = torch.randn(2, 27, dtype=dtype, generator=torch.Generator().manual_seed(295))
    r = data.real.new_tensor(1.2)
    s = torch.stack([data[:, :-2], data[:, 2:]], 1).flatten(0, 1)
    t = data[:, 1:-1]
    params = s, t, r
    if dtype == torch.complex64:
        op = mr.Grappa(data, torch.arange(24) % 2 == 0, kernel_size=3, lambda_=float(r))
        x = op.kernels[0, :, :, ::2].flatten(1)
        tol, accuracy = 4e-5, 4e-5
    else:
        x = fit(*params)
        tol, accuracy = 1e-12, 2e-7
    params = tuple(a.to(derivative_device) for a in params)
    x = x.to(derivative_device)
    f = partial(calibration_response, *params, solution=x, tol=tol)
    check_products(f, fit, params, x, tol=accuracy)


def test_refusals(derivative_device):
    b = torch.ones(3, device=derivative_device)
    f = partial(
        fixed_point_response,
        lambda x, y: 0.5 * x + y,
        2 * b,
        (b,),
        tangent=(b,),
        radius=1.0,
    )
    with pytest.raises(RuntimeError, match="response residual"):
        f(contraction=0.5, iters=1)
    with pytest.raises(RuntimeError, match="violates"):
        f(contraction=0.2)
    for contraction in (1, 1 - 1e-6, float("nan")):
        with pytest.raises(ValueError, match="contraction"):
            f(contraction=contraction)
    with pytest.raises(ValueError, match="exactly one"):
        f(contraction=0.5, cotangent=b)
    w = b.new_tensor(0.5)
    opts = dict(step=0.5, solution=b * 0, cotangent=b)
    with pytest.raises(RuntimeError, match="candidate"):
        ist_response(b, b, w, **opts)
    with pytest.raises(ValueError, match="active set"):
        ist_response(b, b * 0.5, w, **opts)
    with pytest.raises(ValueError, match="positive diagonal"):
        ist_response(b * 0, b, w, **opts)
    with pytest.raises(ValueError, match="contraction"):
        ist_response(b * 1e-6, b, w, **opts)
    s = b.new_ones(2, 3)
    identity = torch.eye(2, device=derivative_device)
    for source, ridge, reason in [
        (s, 0, "positive"),
        (s, 1e-7, "contraction"),
        (s * 0, 1, "energy"),
    ]:
        with pytest.raises(ValueError, match=reason):
            calibration_response(
                source, s, w * ridge, solution=identity, cotangent=identity
            )


@pytest.mark.parametrize("checkpoint", [True, False])
def test_one_finite_step_vs_stationary(checkpoint, derivative_device):
    b = torch.tensor([[2j, 1.3], [0.6, 2j]], dtype=torch.complex64)
    direction = torch.tensor([[0.7, 1j], [-1j, -0.2]], dtype=b.dtype)
    weight = torch.tensor(0.3)
    diagonal = torch.full_like(b.real, 1.2)
    point = shrinkage(diagonal, b, weight)
    b, diagonal, point, direction, weight = (
        a.to(derivative_device) for a in (b, diagonal, point, direction, weight)
    )
    left = (torch.zeros_like(diagonal), direction, torch.zeros_like(weight))
    right = (torch.zeros_like(diagonal), torch.zeros_like(b), torch.ones_like(weight))
    root = ist_response(
        diagonal,
        b,
        weight,
        solution=point,
        step=0.5,
        joint_axes=(0,),
        mixed=(left, right),
        tol=1e-5,
    )
    size = b.cdouble().norm(dim=0)
    axis = b.cdouble() / size
    du = (direction - axis * (axis.conj() * direction).real.sum(0)) / size
    torch.testing.assert_close(root, (-du / 1.2).cfloat(), rtol=3e-5, atol=3e-6)
    for count, scale in [(1, 0.5), (16, (1 - 0.4**16) / 1.2)]:
        w = torch.nn.Parameter(weight.clone())
        rhs = b.clone().requires_grad_()
        block = mr.ISTBlock(mr.priors.L1(w, joint_axes=0), step=0.5)
        block.native = False
        finite = mr.Unrolled(block, count, checkpoint=checkpoint)
        image = finite(mr.Diagonal(diagonal), rhs)
        # With one common diagonal, the iterates stay parallel to each
        # input group. The coefficient is a finite geometric sum.
        (grad,) = torch.autograd.grad(image.real.sum(), rhs, create_graph=True)
        (actual,) = torch.autograd.grad(pair(grad, direction), w)
        expected = -scale * du.real.sum().float()
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)
        if count == 1:
            assert abs(float(actual - root.real.sum())) > 0.01
        else:
            torch.testing.assert_close(actual, root.real.sum(), rtol=3e-5, atol=2e-6)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_local_selection_among_multiple_roots(sign):
    # x²=p has two roots. On either radius-1/4 ball, the selected
    # iteration has state Jacobian norm at most 1/4.
    def step(x, p):
        return x - sign * 0.5 * (x.square() - p)

    one = torch.tensor(1.0, dtype=torch.double)
    f = partial(
        fixed_point_response,
        step,
        sign * one,
        (one,),
        radius=0.25,
        contraction=0.25,
        tol=1e-12,
    )
    torch.testing.assert_close(f(tangent=(one,)), sign * one / 2)
    torch.testing.assert_close(f(mixed=((one,), (one,))), -sign * one / 4)
    with pytest.raises(ValueError, match="direction"):
        f(tangent=())
    with pytest.raises(ValueError, match="finite"):
        f(tangent=(one * float("inf"),))
    with pytest.raises(ValueError, match="outside transforms"), torch.inference_mode():
        f(tangent=(one,))
    with pytest.raises(RuntimeError, match="radius"):
        fixed_point_response(
            step,
            sign * 0.98 * one,
            (one,),
            radius=0.01,
            contraction=0.1,
            tol=0.1,
            tangent=(one,),
        )


def test_line_search_candidate_requires_stationarity():
    # The accepted step sequence is not an input to the response.
    class Energy(torch.nn.Module):
        def energy(self, x):
            return 0.5 * x.square().flatten(1).sum(1)

    b = torch.tensor([1j, 0.7, 0.5 - 0.2j, -1.5], dtype=torch.complex64)
    w = torch.tensor(0.25)
    normal = mr.Diagonal(torch.ones_like(b.real))
    prior = mr.priors.SmoothPrior(Energy(), float(w), spatial=1)
    with torch.no_grad():
        first = mr.nmapg(normal, b, prior, step=3.0, iters=1)
        solved = mr.nmapg(normal, b, prior, step=3.0, iters=30, tol=1e-7)

    def request(candidate):
        return fixed_point_response(
            lambda x, y, a: y - a * x,
            candidate,
            (b, w),
            contraction=0.25,
            radius=1.0,
            mixed=((b, w * 0), (b * 0, w * 0 + 1)),
            tol=1e-4,
        )

    with pytest.raises(RuntimeError, match="candidate"):
        request(first)
    torch.testing.assert_close(
        request(solved), -b / (1 + w).square(), atol=2e-4, rtol=2e-4
    )
