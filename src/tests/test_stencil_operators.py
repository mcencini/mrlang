"""Generated channel routes against existing transforms and complete priors."""

import mrlang as mr
import pytest
import torch
from test_stencil import compiler  # noqa:F401

pytestmark = pytest.mark.usefixtures("compiler")


@pytest.mark.parametrize("shape", [(2, 5), (1, 3, 4)])
def test_weighted_normal(shape, tmp_path, monkeypatch):
    g = torch.Generator().manual_seed(287)
    x = torch.randn(shape, generator=g, dtype=torch.complex128, requires_grad=True)
    axes = (0, -1, 0)
    scales = (1.0, 2.0, -0.7)
    weights = torch.randn(
        3, *shape, dtype=torch.double, generator=g, requires_grad=True
    )
    G = mr.as_stencil(mr.Gradient(shape, axes, scales))
    u = sum(
        s * s * (w * (x - x.roll(-1, a)) + w.roll(1, a) * (x - x.roll(1, a)))
        for a, s, w in zip(G.gradient.axes, G.gradient.scales, weights, strict=True)
    )
    with mr.build_stencils(tmp_path / "normals"):
        G.weighted_normal(x, weights)
        G.N(x)
        G(x)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(tmp_path / "normals"):
        y = G.weighted_normal(x, weights)
        torch.testing.assert_close(y, u)
        torch.testing.assert_close(G.N(x), G.H(G(x)))
        v = x.detach().flip(-1)
        torch.testing.assert_close(
            torch.autograd.grad(y, (x, weights), v),
            torch.autograd.grad(u, (x, weights), v),
        )


@pytest.mark.parametrize("tgv", [False, True])
def test_variation(tgv, tmp_path, monkeypatch):
    x = torch.randn(3, 5, dtype=torch.complex64)
    field = torch.randn(2, *x.shape, dtype=x.dtype)
    prior = (mr.priors.TotalGeneralizedVariation if tgv else mr.priors.TotalVariation)(
        (1, 0), 0.05, scales=(1.5, 0.5)
    )
    op = mr.as_stencil(prior, shape=x.shape)
    z = torch.cat((x[None], field)) if tgv else x
    z.requires_grad_()
    G = op.transform(z.shape)
    orig = prior.transform(x.shape)
    ref = orig.full(z[0], z[1:]) if tgv else orig(z)
    energy = prior(z[0], z[1:]) if tgv else prior(z)
    probe = torch.randn_like(ref)
    with mr.build_stencils(tmp_path / "bundle"):
        G(z)
        G.N(z)
        G.weighted_normal(z, probe)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(tmp_path / "bundle"):
        torch.testing.assert_close(G(z), ref)
        torch.testing.assert_close(op(z), energy)
        torch.testing.assert_close(G.H(probe), torch.autograd.grad(ref, z, probe)[0])
        torch.testing.assert_close(
            torch.autograd.grad(op(z), z), torch.autograd.grad(energy, z)
        )
        torch.testing.assert_close(
            op.prox(probe.clone(), 0.4), prior.prox(probe.clone(), 0.4)
        )
        torch.testing.assert_close(G.N(z), G.H(G(z)))
        torch.testing.assert_close(G.weighted_normal(z, probe), G.H(probe * G(z)))


def test_solver(monkeypatch):
    monkeypatch.setenv("MRLANG_HALVES", "0")
    x = torch.randn(
        4, 5, dtype=torch.complex64, generator=torch.Generator().manual_seed(287)
    )
    p = mr.priors.TotalVariation((0, 1), 0.1)
    op = mr.as_stencil(p, shape=x.shape)

    def run(prior):
        return mr.admm(lambda y: y.clone(), x, [prior], iters=4, cg_iters=7, rho=0.25)

    with torch.no_grad():
        torch.testing.assert_close(run(op), run(p), atol=1e-5, rtol=1e-5)


def test_packed_tgv_solve():
    # Keep both the image and the field in the primal. Compare the finite
    # updates to a separate dense split with an exact primal solve.
    shape = (3, 4)
    gen = torch.Generator().manual_seed(287)
    x = torch.randn(shape, dtype=torch.complex128, generator=gen)
    rhs = torch.cat((x[None], torch.zeros(2, *x.shape, dtype=x.dtype)))
    p = mr.priors.TotalGeneralizedVariation((0, 1), 0.1, scales=(1.0, 0.5))
    op = mr.as_stencil(p, shape=shape)
    ref = p.transform(shape)

    def normal(z):
        return torch.cat((z[:1], torch.zeros_like(z[1:])))

    rho = 0.25
    basis = torch.eye(rhs.numel(), dtype=x.dtype).view(-1, *rhs.shape)
    matrix = torch.stack([ref.full(e[0], e[1:]).flatten() for e in basis], 1)
    system = torch.diag(normal(torch.ones_like(rhs)).flatten()) + rho * (
        matrix.mH @ matrix
    )
    z = u = torch.zeros(ref.oshape, dtype=x.dtype)
    for _ in range(3):
        value = torch.linalg.solve(
            system, rhs.flatten() + rho * matrix.mH @ (z - u).flatten()
        )
        point = (matrix @ value).view(ref.oshape) + u
        z = p.prox(point.clone(), 1 / rho)
        u = point - z
    with torch.no_grad():
        actual = mr.admm(
            normal, rhs, [op], rho=rho, iters=3, alpha=1.0, cg_iters=64, cg_tol=1e-12
        )
    torch.testing.assert_close(actual, value.view_as(rhs), rtol=1e-9, atol=1e-9)
    with pytest.raises(ValueError, match="primal"):
        op.transform(x.shape)


def test_tv_joint_mask():
    x = torch.randn(2, 3, 5, dtype=torch.complex64)
    where = torch.rand(2, 1, 3, 5)
    where[..., 1, 1] = 0
    p = mr.priors.TotalVariation(
        (1, 2), 0.2, joint_axes=(0,), isotropic=False, where=where
    )
    prior = mr.as_stencil(p, shape=x.shape)
    torch.testing.assert_close(prior(x), p(x))
    with pytest.raises(ValueError, match="original image shape"):
        mr.as_stencil(p)
