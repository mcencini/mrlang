"""Masked diffusion sensitivities against a dense two-sided gather."""

import pytest
import torch
from mrlang._face_flux import face_equilibrium
from test_face_flux import gather
from test_stencil import compiler  # noqa:F401


def problem():
    active = torch.tensor([[True, True, False], [True, False, True]])
    return dict(axes=(1, 0), boundary=("periodic", "closed"), active=active)


def solve(b, w, h, s, *, iters=60):
    return face_equilibrium(
        b, w, spacing=h, shift=s, iters=iters, tol=5e-6, **problem()
    )


def dense(b, w, h, s):
    options = problem()
    eye = torch.eye(b.numel(), dtype=b.dtype)
    columns = [gather(e.view_as(b), w, h, cubic=False, **options) for e in eye]
    k = torch.stack(columns, -1).reshape_as(eye) + s * eye
    rhs = torch.where(options["active"], b, 0)
    return torch.linalg.solve(k, rhs.flatten()).view_as(b)


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("shared", [False, True])
def test_face_equilibrium_products(shared):
    gen = torch.Generator().manual_seed(294)
    b = torch.randn(2, 3, dtype=torch.complex64, generator=gen)
    w = torch.rand((2,) if shared else (2, 2, 3), generator=gen)
    b[0, 2] = float("nan")
    if not shared:
        w[0, 0, 1] = float("nan")
        w[1, 0, 0] = 0
    args = b, w, torch.tensor([1.5, 0.75]), torch.tensor(0.8)
    directions = tuple(torch.randn(a.shape, dtype=a.dtype, generator=gen) for a in args)
    ref = tuple(
        a.to(torch.complex128 if a.is_complex() else torch.float64).requires_grad_()
        for a in args
    )

    def loss(x):
        return (x[0] + 0.3j * x[1]).abs().square().sum()

    y = dense(*ref)
    want = torch.autograd.grad(loss(y), ref, create_graph=True)
    curvature = torch.autograd.grad(
        want, ref, tuple(v.to(a) for a, v in zip(ref, directions, strict=True))
    )

    def objective(*values):
        return loss(solve(*values))

    grad = torch.func.grad(objective, argnums=(0, 1, 2, 3))
    g, hv = torch.func.jvp(grad, args, directions)
    x = solve(*args)
    assert not x[~problem()["active"]].any()
    assert g[0][0, 2] == 0
    if not shared:
        assert g[1][0, 0, 1] == 0
        assert g[1][1, 0, 0].abs() > 1.0e-4
    for result, expected in zip((x, *g, *hv), (y, *want, *curvature), strict=True):
        torch.testing.assert_close(result, expected.to(result), rtol=4e-4, atol=3e-5)


@pytest.mark.usefixtures("compiler")
def test_face_equilibrium_guards():
    b = torch.arange(6.0).reshape(2, 3).cfloat()
    h = torch.ones(2)
    s = torch.tensor(1.0)
    with pytest.raises(ValueError, match="conductivities"):
        solve(b, -h, h, s)
    with pytest.raises(RuntimeError, match="residual"):
        solve(b, h, h, s, iters=1)
