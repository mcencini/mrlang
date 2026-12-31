"""Packed tensor stencils compared to full matrices and the existing TGV prior."""

import math

import mrlang as mr
import pytest
import torch
from mrlang._vector_differences import GridDifferences
from test_differences import direct
from test_stencil import compiler  # noqa: F401


def packed(matrix):
    n = len(matrix)
    diagonal = [matrix[i, i] for i in range(n)]
    upper = [math.sqrt(2) * matrix[i, j] for i in range(n) for j in range(i + 1, n)]
    return torch.stack(diagonal + upper)


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("scheme", ["central", "backward"])
def test_matrix_and_adjoint(scheme):
    gen = torch.Generator().manual_seed(287)
    shape = (3, 2, 4)

    def rand(*lead):
        return torch.randn(
            *lead, *shape, generator=gen, dtype=torch.complex128, requires_grad=True
        )

    x, v = rand(), rand(3)
    h = torch.tensor([0.75, 1.1, 2.0], dtype=torch.float64, requires_grad=True)
    boundary = ("zero", "periodic", "clamp")
    grid = GridDifferences((-1, 0, 1), spacing=h, boundary=boundary, scheme=scheme)
    axes = (2, 0, 1)

    def d(z, *a):
        return direct(z, a, h, boundary, scheme)

    grad = torch.stack([d(x, a) for a in axes])
    jac = torch.stack([torch.stack([d(z, a) for z in v]) for a in axes])
    sym = (jac + jac.transpose(0, 1)) / 2
    hess = torch.stack([torch.stack([d(x, a, b) for b in axes]) for a in axes])
    for op, source, expected in (
        (grid.gradient, x, grad),
        (grid.symmetric_gradient, v, packed(sym)),
        (grid.hessian, x, packed(hess)),
        (grid.laplacian, x, hess.diagonal(dim1=0, dim2=1).sum(-1)),
    ):
        value = op(source)
        torch.testing.assert_close(value, expected)
        y = rand(*value.shape[:-3])
        want = torch.autograd.grad(expected, (source, h), y, retain_graph=True)
        torch.testing.assert_close(torch.autograd.grad(value, (source, h), y), want)
        back = op(y, adjoint=True)
        torch.testing.assert_close(back, want[0])
        torch.testing.assert_close(torch.autograd.grad(back, h, source)[0], want[1])
    torch.testing.assert_close(grid.symmetric_gradient(v).norm(), sym.norm())


@pytest.mark.usefixtures("compiler")
def test_tgv():
    gen = torch.Generator().manual_seed(287)
    x = torch.randn(4, 5, dtype=torch.complex128, generator=gen, requires_grad=True)
    v = torch.randn(2, 4, 5, dtype=x.dtype, generator=gen, requires_grad=True)
    grid = GridDifferences(
        (0, 1), spacing=(0.5, 1.25), boundary=("periodic",) * 2, scheme="forward"
    )
    prior = mr.priors.TotalGeneralizedVariation(
        (0, 1), 0.3, scales=(2.0, 0.8), alpha=(1.0, 1.5)
    )
    g = grid.gradient(x) + v
    e = grid.symmetric_gradient(v)
    transform = prior.transform(x.shape)
    together = torch.cat((g, e))
    torch.testing.assert_close(together, transform.full(x, v))
    torch.testing.assert_close(grid.gradient(g, adjoint=True), transform.H(together))
    torch.testing.assert_close(
        g + grid.symmetric_gradient(e, adjoint=True), transform.pull(together)
    )
    value = 0.3 * (g.norm(dim=0).sum() + 1.5 * e.norm(dim=0).sum())
    expected = prior(x, v)
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(
        torch.autograd.grad(value, (x, v)), torch.autograd.grad(expected, (x, v))
    )


def test_grid_validation():
    options = dict(spacing=(1, 2), boundary=("periodic", "zero"), scheme="forward")
    for axes in [(), (2,), (-3,), (0, -2)]:
        with pytest.raises(ValueError):
            GridDifferences(axes, **options)
    grid = GridDifferences((0, 1), **options)
    with pytest.raises(ValueError, match="channels"):
        grid.symmetric_gradient(torch.ones(2, 3, 4), adjoint=True)
    with pytest.raises(ValueError, match="channels"):
        grid.gradient(torch.ones(3, 3, 4), adjoint=True)
    with pytest.raises(ValueError, match="scalar"):
        grid.hessian(torch.ones(2, 3, 4))


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("spatial", [False, True])
def test_channel_coupling(spatial):
    gen = torch.Generator().manual_seed(287)
    x = torch.randn(4, 5, dtype=torch.complex128, generator=gen, requires_grad=True)
    y = torch.randn(4, 5, dtype=x.dtype, generator=gen)
    size = (2, 2, *x.shape) if spatial else (2, 2)
    matrix = torch.randn(
        size,
        dtype=x.dtype if spatial else torch.float64,
        generator=gen,
        requires_grad=True,
    )
    h = torch.tensor([0.75, 2.0], dtype=torch.float64, requires_grad=True)
    grid = GridDifferences(
        (0, 1), spacing=h, boundary=("clamp", "periodic"), scheme="forward"
    )

    def grad(z):
        return torch.stack(
            [direct(z, (i,), h, grid.boundary, "forward") for i in range(2)]
        )

    # Compare <G y, W G x> directly without implementing a second divergence.
    paired = torch.einsum(
        "i...,ij...,j...->", grad(y).conj(), matrix.to(x.dtype), grad(x)
    )
    value = grid.flux(x, matrix)
    torch.testing.assert_close(torch.vdot(y.flatten(), value.flatten()), paired)
    want = torch.autograd.grad(paired.real, (x, matrix, h))
    torch.testing.assert_close(torch.autograd.grad(value, (x, matrix, h), y), want)
    torch.testing.assert_close(grid.flux(y, matrix, adjoint=True), want[0])
