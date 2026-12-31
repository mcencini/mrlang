"""Finite differences through the CPU JIT compared to pointwise PyTorch."""

import mrlang as mr
import pytest
import torch
from mrlang._differences import difference
from test_stencil import compiler  # noqa: F401


def translated(x, axis, distance, boundary):
    n = x.shape[axis]
    index = torch.arange(n) + distance
    if boundary == "periodic":
        return x.index_select(axis, index % n)
    result = x.index_select(axis, index.clamp(0, n - 1))
    if boundary == "zero":
        mask = index.ge(0) & index.lt(n)
        result = result * mask.reshape([n if d == axis else 1 for d in range(x.ndim)])
    return result


def direct(x, axes, h, modes, scheme):
    def first(y, a):
        left = translated(y, a, -1, modes[a])
        right = translated(y, a, 1, modes[a])
        if scheme == "forward":
            return (right - y) / h[a]
        if scheme == "backward":
            return (y - left) / h[a]
        return (right - left) / (2 * h[a])

    a = axes[0]
    if len(axes) == 1:
        return first(x, a)
    if a != axes[1]:
        return first(first(x, a), axes[1])
    centre = {"forward": 1, "central": 0, "backward": -1}[scheme]
    left, middle, right = (translated(x, a, centre + i, modes[a]) for i in (-1, 0, 1))
    return ((right - middle) - (middle - left)) / h[a].square()


@pytest.mark.parametrize("scheme", ["central", "forward", "backward"])
@pytest.mark.parametrize("axes", [(0,), (1, 1), (0, 1)])
@pytest.mark.usefixtures("compiler")
def test_field_and_coefficients(axes, scheme):
    gen = torch.Generator().manual_seed(287)
    x = torch.randn(4, 5, generator=gen, dtype=torch.complex128, requires_grad=True)
    c = torch.randn(4, 5, generator=gen, dtype=x.dtype, requires_grad=True)
    y = torch.randn(4, 5, generator=gen, dtype=x.dtype)
    h = torch.tensor([0.75, 1.4], dtype=torch.float64, requires_grad=True)
    modes = ("clamp", "zero")
    options = dict(spacing=h, boundary=modes, scheme=scheme, coefficient=c)
    expected = c * direct(x, axes, h, modes, scheme)
    value = difference(x, axes, **options)
    torch.testing.assert_close(value, expected)
    want = torch.autograd.grad(expected, (x, h, c), y)
    torch.testing.assert_close(torch.autograd.grad(value, (x, h, c), y), want)
    back = difference(y, axes, adjoint=True, **options)
    torch.testing.assert_close(back, want[0])
    torch.testing.assert_close(torch.autograd.grad(back, (h, c), x), want[1:])


@pytest.mark.usefixtures("compiler")
def test_periodic_gradient_and_tv():
    gen = torch.Generator().manual_seed(17)
    x = torch.randn(4, 6, generator=gen, dtype=torch.complex128, requires_grad=True)
    y = torch.randn(2, 4, 6, generator=gen, dtype=x.dtype)
    h = (0.75, 2.0)
    scales = tuple(1 / s for s in h)
    options = dict(spacing=h, boundary=("periodic",) * 2, scheme="forward")
    grad = torch.stack([difference(x, a, **options) for a in (0, -1)])
    back = sum(difference(v, a, adjoint=True, **options) for a, v in enumerate(y))
    G = mr.Gradient(x.shape, axes=(0, 1), scales=scales)
    torch.testing.assert_close(grad, G(x))
    torch.testing.assert_close(back, G.H(y))
    tv = mr.priors.TotalVariation((0, 1), 0.3, scales=scales)
    value = 0.3 * torch.linalg.vector_norm(grad, dim=0).sum()
    expected = tv(x)
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(
        torch.autograd.grad(value, x), torch.autograd.grad(expected, x)
    )


@pytest.mark.usefixtures("compiler")
def test_closed_face_flux():
    x = torch.tensor([0.0, 1.0, 2.0])
    c = torch.tensor([1.0, 3.0, 100.0], requires_grad=True)
    h = torch.tensor([0.5], requires_grad=True)
    options = dict(spacing=h, boundary=("clamp",), scheme="forward")
    g = difference(x, 0, **options)
    normal = difference(g, 0, adjoint=True, coefficient=c, **options)
    torch.testing.assert_close(normal, torch.tensor([-4.0, -8.0, 12.0]))
    dc, dh = torch.autograd.grad(normal @ x, (c, h))
    torch.testing.assert_close(dc, torch.tensor([4.0, 4.0, 0.0]))
    torch.testing.assert_close(dh, torch.tensor([-64.0]))


@pytest.mark.usefixtures("compiler")
def test_mixed_joint_derivative():
    def apply(x, h, c):
        return difference(
            x,
            (-2, 1),
            spacing=h,
            scheme="central",
            boundary=("clamp", "periodic"),
            coefficient=c,
        )

    x = torch.randn(3, 4, dtype=torch.complex128, requires_grad=True)
    h = torch.tensor([0.7, 1.3], dtype=torch.float64, requires_grad=True)
    c = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        apply, (x, h, c), check_forward_ad=True, fast_mode=True
    )
    assert torch.autograd.gradgradcheck(apply, (x, h, c), fast_mode=True)


@pytest.mark.usefixtures("compiler")
def test_physical_coordinates():
    u = torch.arange(5)[:, None] * 0.25
    v = torch.arange(6)[None, :] * 2.0
    x = 2 * u.square() + 3 * u * v - 4 * v + 1
    options = dict(spacing=(0.25, 2.0), boundary=("zero", "clamp"), scheme="central")
    for axes, want in (
        (0, 4 * u + 3 * v),
        ((0, -2), torch.full_like(x, 4)),
        ((1, 0), torch.full_like(x, 3)),
    ):
        result = difference(x, axes, **options)
        torch.testing.assert_close(result[1:-1, 1:-1], want[1:-1, 1:-1])


def test_bad_grid():
    x = torch.ones(3, 4)
    options = dict(
        axes=0, spacing=(1.0, 2.0), boundary=("periodic", "clamp"), scheme="central"
    )
    for invalid in (
        dict(axes=2),
        dict(axes=(1, 1, 1)),
        dict(spacing=(0.0, 1.0)),
        dict(spacing=(1.0, float("nan"))),
        dict(spacing=[1.0]),
        dict(boundary=("zero",)),
        dict(boundary=("periodic", "none")),
        dict(scheme="unspecified"),
        dict(coefficient=torch.ones(3)),
    ):
        with pytest.raises(ValueError):
            difference(x, **(options | invalid))
    with pytest.raises(TypeError):
        difference(x, **options, coefficient=torch.ones(3, 4, dtype=torch.complex64))
    with pytest.raises(TypeError):
        difference(x, **(options | dict(spacing=torch.ones(2, dtype=torch.float64))))
    with pytest.raises(TypeError):
        difference(x.long(), **options)
