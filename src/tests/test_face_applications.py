"""The same generated face flux in Cartesian reconstruction and diffusion."""

import math

import mrlang as mr
import pytest
import torch
from mrlang._face_flux import face_diffusion, face_equilibrium
from test_stencil import compiler  # noqa: F401


def _edges(active, spacing, weights):
    # Dense reference. Each edge deposits a 2-by-2 block, also at the seam.
    ny, nx = active.shape
    terms = []
    for i in range(ny):
        for j in range(nx):
            for axis, (a, b) in enumerate(((i + 1, j), (i, (j + 1) % nx))):
                if a < ny and active[i, j] and active[a, b]:
                    row = weights.new_zeros(ny, nx)
                    row[i, j] -= 1
                    row[a, b] += 1
                    edge = row.flatten() / spacing[axis]
                    terms.append(weights[axis, i, j] * torch.outer(edge, edge))
    return sum(terms).cdouble()


def _dft(n):
    k = torch.arange(n, dtype=torch.double) - n // 2
    return torch.exp((-2j * math.pi / n) * torch.outer(k, k)) / math.sqrt(n)


@pytest.mark.usefixtures("compiler")
def test_shared_face_metric():
    ny, nx = 4, 6
    rng = torch.Generator().manual_seed(287)

    def field(*batch):
        return torch.randn(*batch, ny, nx, generator=rng, dtype=torch.complex64)

    maps = field(3)
    maps = maps / maps.norm(dim=0)
    mask = torch.ones(ny, nx, dtype=torch.bool)
    mask[1::2] = False
    active = torch.ones_like(mask)
    active[1, 2] = False
    spacing = (0.75, 1.25)
    grid = dict(
        axes=(0, 1), spacing=spacing, boundary=("closed", "periodic"), active=active
    )
    weights = (0.2 + 0.1 * field(2).abs()).requires_grad_()
    data = field(3).requires_grad_()
    probe = field()
    encoding = mr.Sense(maps, mask=mask)
    settings = dict(iters=80, tol=4e-6)
    shift = weights.new_tensor(0.125)

    def normal(x):
        return encoding.N(x) + face_diffusion(x, weights, **grid)

    image = mr.cg(normal, encoding.H(data), lam=shift, check=1, **settings)
    load = field().requires_grad_()
    u = face_equilibrium(load, weights, shift=shift, **settings, **grid)

    # Independently assemble both systems, including the encoding and RHS.
    w = weights.detach().double().requires_grad_()
    y = data.detach().cdouble().requires_grad_()
    f = load.detach().cdouble().requires_grad_()
    laplace = _edges(active, spacing, w)
    matrix = laplace + shift.double() * torch.eye(active.numel(), dtype=torch.double)
    fourier = torch.kron(_dft(ny), _dft(nx))
    A = torch.cat([mask.flatten()[:, None] * fourier * m.flatten() for m in maps])
    for result, system, source, input_, rhs in (
        (image, A.mH @ A + matrix, A.mH @ y.flatten(), data, y),
        (u, matrix, (active * f).flatten(), load, f),
    ):
        residual = system @ result.detach().cdouble().flatten() - source
        assert residual.norm() <= 5e-6 * source.norm()
        expected = torch.linalg.solve(system, source).view_as(active)
        actual = torch.autograd.grad(result, (input_, weights), probe)
        reference = torch.autograd.grad(
            expected, (rhs, w), probe.cdouble(), retain_graph=True
        )
        for value, want in zip((result, *actual), (expected, *reference), strict=True):
            torch.testing.assert_close(value, want.to(value), rtol=2e-4, atol=2e-5)


@pytest.mark.usefixtures("compiler")
def test_periodic_variable_conductivity_refinement():
    # u = sin(y)+sin(x), conductivity 2+cos(t) in direction t on [0,2pi)^2.
    errors = []
    for n in (8, 16, 32):
        h = 2 * math.pi / n
        q = torch.arange(n, dtype=torch.double) * h
        t = torch.stack(torch.meshgrid(q, q, indexing="ij"))
        u = t.sin().sum(0)
        weights = 2 + (t + h / 2).cos()
        result = face_diffusion(
            u, weights, axes=(0, 1), spacing=(h, h), boundary=("periodic",) * 2
        )
        exact = (2 * t.sin() + (2 * t).sin()).sum(0)
        errors.append(float((result - exact).norm() / exact.norm()))
    assert all(3.6 < a / b < 4.2 for a, b in zip(errors[:-1], errors[1:], strict=True))
