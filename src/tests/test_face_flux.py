"""Generated face diffusion against an independent two-sided gather."""

import itertools

import pytest
import torch
from mrlang._face_flux import face_diffusion
from test_stencil import compiler  # noqa: F401


def gather(x, w, h, axes, boundary, active, cubic):
    values = []
    for p in itertools.product(*(range(n) for n in x.shape)):
        value = x.new_zeros(())
        if active[p]:
            for k, a in enumerate(axes):
                for sign in (-1, 1):
                    q = list(p)
                    q[a] += sign
                    if boundary[a] == "periodic":
                        q[a] %= x.shape[a]
                    elif not 0 <= q[a] < x.shape[a]:
                        continue
                    q = tuple(q)
                    if active[q]:
                        owner = p if sign > 0 else q
                        delta = (x[p] - x[q]) / h[a]
                        c = w[(k, *owner)] if w.ndim > 1 else w[k]
                        if cubic:
                            c = c + delta.abs().square()
                        value = value + c * delta / h[a]
        values.append(value)
    return torch.stack(values).reshape_as(x)


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("cubic", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_masked_flux_and_derivatives(cubic, shared):
    shape = (2, 3, 4)
    gen = torch.Generator().manual_seed(287)
    x = torch.randn(shape, generator=gen, dtype=torch.complex128, requires_grad=True)
    y = torch.randn(shape, generator=gen, dtype=x.dtype)
    h = torch.tensor([0.75, 1.1, 2.0], dtype=torch.float64, requires_grad=True)
    w = torch.rand(
        (3,) if shared else (3, *shape),
        generator=gen,
        dtype=h.dtype,
        requires_grad=True,
    )
    active = torch.rand(shape, generator=gen) > 0.25
    axes = (-1, 0, 1)
    boundary = ("periodic", "closed", "periodic")
    options = dict(axes=axes, boundary=boundary, active=active, cubic=cubic)

    def apply(x, w, h):
        return face_diffusion(x, w, spacing=h, **options)

    def reference(x, w, h):
        return gather(x, w, h, **options)

    value = apply(x, w, h)
    expected = reference(x, w, h)
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(value.sum(), x.new_zeros(()))
    assert (x.conj() * value).sum().real >= 0
    args = (x, w, h)
    got = torch.autograd.grad(value, args, y)
    want = torch.autograd.grad(expected, args, y)
    torch.testing.assert_close(got, want)
    tangent = (y, torch.ones_like(w), -h.detach())
    _, jvp = torch.func.jvp(apply, args, tangent)
    _, direct = torch.func.jvp(reference, args, tangent)
    torch.testing.assert_close(jvp, direct)
    _, state = torch.func.jvp(lambda z: apply(z, w, h), (x,), (y,))
    torch.testing.assert_close(state, got[0])


@pytest.mark.usefixtures("compiler")
def test_shared_endpoints_and_absent_faces():
    args = dict(axes=(0,), spacing=(1.0,), boundary=("closed",))
    x = torch.tensor([0.0, 1.0, 2.0])
    w = torch.tensor([[1.0, 3.0, float("nan")]], requires_grad=True)
    value = face_diffusion(x, w, **args)
    torch.testing.assert_close(value, torch.tensor([-1.0, -2.0, 3.0]))
    torch.testing.assert_close(
        torch.autograd.grad(value @ x, w)[0], torch.tensor([[1.0, 1.0, 0.0]])
    )

    active = torch.tensor([True, False, True])
    x[1] = float("nan")
    masked = face_diffusion(x, w, active=active, cubic=True, **args)
    torch.testing.assert_close(masked, torch.zeros_like(x))

    # A two-cell cycle has two distinct oriented faces with the same endpoints.
    x = torch.tensor([0.0, 2.0])
    w = torch.tensor([[0.0, 3.0]], requires_grad=True)
    value = face_diffusion(x, w, **(args | dict(boundary=("periodic",))))
    torch.testing.assert_close(value, torch.tensor([-6.0, 6.0]))
    torch.testing.assert_close(
        torch.autograd.grad(value @ x, w)[0], torch.tensor([[4.0, 4.0]])
    )


def test_invalid_faces():
    args = dict(axes=(0,), spacing=(1.0,), boundary=("closed",))
    x = torch.ones(3)
    with pytest.raises(ValueError, match="periodic or closed"):
        face_diffusion(x, x, **(args | dict(boundary=("zero",))))
    with pytest.raises(ValueError, match="weights"):
        face_diffusion(x, x, **args)
    with pytest.raises(ValueError, match="mask"):
        face_diffusion(x, torch.ones(1), active=x, **args)
    with pytest.raises(TypeError, match="real"):
        face_diffusion(x, torch.ones(1, dtype=torch.complex64), **args)


@pytest.mark.usefixtures("compiler")
def test_cubic_second_derivatives():
    def apply(x, w, h):
        return face_diffusion(
            x, w, axes=(0,), spacing=h, boundary=("closed",), cubic=True
        )

    args = tuple(
        torch.tensor(v, dtype=torch.float64, requires_grad=True)
        for v in ([0.2, -0.5, 0.9], [[0.4, 0.0, 0.7]], [1.25])
    )
    assert torch.autograd.gradcheck(apply, args)
    assert torch.autograd.gradgradcheck(apply, args)


@pytest.mark.usefixtures("compiler")
def test_cubic_mixed_forward_products():
    gen = torch.Generator().manual_seed(294)
    x = torch.randn(3, 4, dtype=torch.complex128, generator=gen)
    w = torch.rand(2, dtype=torch.float64, generator=gen)
    h = torch.tensor([1.5, 0.75], dtype=w.dtype)
    args = (x, w, h)
    options = dict(
        axes=(0, 1), boundary=("periodic", "closed"), active=x.real > -0.6, cubic=True
    )

    def direction():
        return tuple(torch.randn(v.shape, dtype=v.dtype, generator=gen) for v in args)

    first, second = direction(), direction()

    def mixed(fn):
        def inner(*p):
            return torch.func.jvp(fn, p, first)[1]

        return torch.func.jvp(inner, args, second)[1]

    got = mixed(lambda a, b, c: face_diffusion(a, b, spacing=c, **options))
    want = mixed(lambda a, b, c: gather(a, b, c, **options))
    torch.testing.assert_close(got, want)


@pytest.mark.usefixtures("compiler")
def test_cubic_third_products():
    gen = torch.Generator().manual_seed(294)
    x = torch.randn(3, 4, dtype=torch.complex128, generator=gen)
    w = torch.rand(2, 3, 4, dtype=torch.float64, generator=gen)
    h = torch.tensor([1.5, 0.75], dtype=w.dtype)
    args = (x, w, h)
    options = dict(
        axes=(0, 1), boundary=("periodic", "closed"), active=x.real > -0.6, cubic=True
    )

    def direction():
        return tuple(torch.randn(v.shape, dtype=v.dtype, generator=gen) for v in args)

    first, second = direction(), direction()

    def loss(a, b, c):
        out = face_diffusion(a, b, spacing=c, **options)
        return (out.conj() * out).real.sum()

    # Build the reference from the two-sided gather with three reverse
    # passes. For complex fields all directions use the real inner product.
    ref = tuple(v.clone().requires_grad_() for v in args)
    value = gather(*ref, **options)
    grad = torch.autograd.grad(
        (value.conj() * value).real.sum(), ref, create_graph=True
    )
    hv = torch.autograd.grad(grad, ref, first, create_graph=True)
    want = torch.autograd.grad(hv, ref, second)

    def slope(*p):
        return torch.func.jvp(loss, p, first)[1]

    def curvature(*p):
        return torch.func.jvp(slope, p, second)[1]

    reverse_last = torch.func.grad(curvature, argnums=(0, 1, 2))(*args)
    reverse_middle = torch.func.jvp(
        torch.func.grad(slope, argnums=(0, 1, 2)), args, second
    )[1]
    torch.testing.assert_close(reverse_last, want)
    torch.testing.assert_close(reverse_middle, want)
