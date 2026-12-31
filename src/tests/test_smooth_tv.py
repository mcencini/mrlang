"""Generated smooth TV against shifted slices and dense curvature."""

import mrlang as mr
import pytest
import torch
from mrlang._smooth_tv import SmoothTV
from test_stencil import compiler  # noqa:F401


def energy(x, weights, spacing, active, sigma, factor=None):
    # Independent reference, vertical closed and horizontal periodic.
    x = torch.where(active, x, 0)
    dy = torch.nn.functional.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
    dx = torch.cat((x[..., 1:], x[..., :1]), -1) - x
    down = active & torch.nn.functional.pad(active[1:], (0, 0, 0, 1))
    right = active & torch.cat((active[:, 1:], active[:, :1]), 1)
    q = torch.where(down, weights[0], 0) * (dy / spacing[0]).square().sum(1)
    q = q + torch.where(right, weights[1], 0) * (dx / spacing[1]).square().sum(1)
    if factor is not None:
        v = torch.where(down, dy / spacing[0], 0)
        u = torch.where(right, dx / spacing[1], 0)
        for row in factor:
            q = q + (row[0] * v + row[1] * u).square().sum(1)
    return ((q + sigma.square()).sqrt() - sigma).sum((1, 2))


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("channels", [1, 2])
def test_energy_derivatives(channels):
    generator = torch.Generator().manual_seed(287)

    def rand(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.double)

    active = torch.ones(3, 5, dtype=torch.bool)
    active[1, 2] = False
    x = rand(2, channels, 3, 5)
    x[..., 1, 2] = torch.nan
    w = rand(2, 3, 5).square()
    w[:, 1, 2] = torch.nan
    w = torch.nn.Parameter(w)
    h = torch.nn.Parameter(x.new_tensor([0.75, 1.3]))
    net = SmoothTV(w, spacing=h, boundary=("closed", "periodic"), active=active)
    args = (x.requires_grad_(), w, h, x.new_tensor(0.35, requires_grad=True))
    sigma = args[-1]
    directions = tuple(rand(*a.shape) for a in args)

    def products(e):
        g = torch.autograd.grad(e.sum(), args, create_graph=True)
        return g, torch.autograd.grad(g, args, directions)

    want = energy(x, w, h, active, sigma)
    got = net.energy(x, sigma)
    torch.testing.assert_close(got, want)
    expected = products(want)
    torch.testing.assert_close(products(got), expected)
    slope = net.gradient(x, sigma)
    torch.testing.assert_close(slope, expected[0][0])
    _, tangent = torch.func.jvp(
        lambda v: net.gradient(v, sigma), (x,), (directions[0],)
    )
    g = torch.autograd.grad(energy(x, w, h, active, sigma).sum(), x, create_graph=True)[
        0
    ]
    torch.testing.assert_close(tangent, torch.autograd.grad(g, x, directions[0])[0])


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("directed", [False, True])
def test_sense_reconstruction(directed):
    shape = (4, 5)
    rng = torch.Generator().manual_seed(798)

    def rand(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.complex64)

    maps = rand(4, *shape)
    maps = maps / maps.norm(dim=0)
    mask = torch.ones(shape, dtype=torch.bool)
    mask[::2, ::2] = False
    A = mr.Sense(maps, mask=mask)
    active = torch.ones_like(mask)
    active[1, 2] = False
    b = A.H(A(rand(*shape))).detach().requires_grad_()
    sigma = torch.tensor(0.4, requires_grad=True)
    w = torch.nn.Parameter(torch.tensor([0.7, 1.3]))
    h = torch.tensor([1.25, 1.0])
    factor = torch.nn.Parameter(rand(1, 2, *shape).real * 0.6) if directed else None
    learned = (b, sigma, w, factor) if directed else (b, sigma, w)
    net = SmoothTV(
        w, spacing=h, boundary=("closed", "periodic"), active=active, factor=factor
    )
    prior = mr.priors.SmoothPrior(net, 0.07, sigma=sigma, spatial=2)
    u = mr.nmapg(A.N, b, prior, iters=100, tol=1e-6)
    probe = rand(*shape)
    got = torch.autograd.grad(u, learned, probe)

    def planes(x):
        return torch.view_as_real(x.resolve_conj()).movedim(-1, 0).double()

    def image(p):
        return torch.complex(p[0], p[1])

    eye = torch.eye(2 * b.numel())
    N = torch.stack([planes(A.N(image(e.view(2, *shape)))).flatten() for e in eye], 1)

    def regularizer(p):
        return (
            0.07
            * energy(
                p[None],
                w.double(),
                h.double(),
                active,
                sigma.double(),
                factor.double() if directed else None,
            ).sum()
        )

    p = planes(u.detach()).requires_grad_()
    slope = torch.autograd.grad(regularizer(p), p, create_graph=True)[0]
    residual = (N @ p.flatten()).view_as(p) - planes(b) + slope
    assert residual.norm() < 5e-4 * b.norm()
    H = torch.autograd.functional.hessian(regularizer, p).reshape_as(N)
    correction = torch.linalg.solve(N + H, residual.flatten())
    assert correction.norm() < 5e-4 * p.norm()
    z = torch.linalg.solve((N + H).T, planes(probe).flatten())
    want = torch.autograd.grad(residual, learned, -z.view_as(p))
    torch.testing.assert_close(got, want, rtol=5e-4, atol=2e-4)


def test_domains():
    x = torch.ones(1, 1, 3)
    net = SmoothTV(torch.ones(1), spacing=(1.0,), boundary=("closed",))
    with pytest.raises(ValueError, match="positive"):
        net.energy(x, 0.0)
    with pytest.raises(TypeError, match="Parameter"):
        SmoothTV(
            torch.ones(1, requires_grad=True), spacing=(1.0,), boundary=("closed",)
        )
    net.weights.fill_(-1.0)
    with pytest.raises(ValueError, match="nonnegative"):
        net.gradient(x, 0.2)
