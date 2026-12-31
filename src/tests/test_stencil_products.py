"""Nonlinear offset products, independent scalar equations and transposes."""

import itertools
import sys

import mrlang as mr
import pytest
import torch
from mrlang._stencil import stencil
from test_stencil import compiler  # noqa: F401


def _index(point, delta, shape):
    # First axis clamps, second wraps and any third axis has zero exterior.
    i, j, *rest = (p + d for p, d in zip(point, delta, strict=True))
    if rest and not 0 <= rest[0] < shape[2]:
        return None
    return (min(max(0, i), shape[0] - 1), j % shape[1], *rest)


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("shape", [(3, 5), (1, 3, 4)])
@pytest.mark.parametrize("varying", [False, True])
def test_shifted_product_gradients(shape, varying):
    rng = torch.Generator().manual_seed(923)
    routes = [(0, 0, 0), (1, 1, 0), (2, 0, 1), (2, 1, 1)]
    offsets = [(2, 1, -1), (-5, -2, 0), (0, 1, 1), (1, 0, 0)]
    extra = [(-1, -2, 0), (1, 2, 1), (2, -1, 0), (-1, 1, -2)]
    offsets = [d[: len(shape)] for d in offsets]
    extra = [d[: len(shape)] for d in extra]
    flags = (False, True, False)[: len(shape)]
    edge = (True, False, False)[: len(shape)]

    def direct(x, w, z):
        output = []
        for o in range(3):
            for point in itertools.product(*(range(n) for n in shape)):
                value = x.new_zeros(())
                for (out, inp, slot), d, e in zip(routes, offsets, extra, strict=True):
                    if out != o:
                        continue
                    q, r = _index(point, d, shape), _index(point, e, shape)
                    if q is not None and r is not None:
                        a = w[(slot, *point)] if varying else w[slot]
                        value = value + a * x[(inp, *q)] * z[(inp, *r)]
                output.append(value)
        return torch.stack(output).view(3, *shape)

    def apply(x, w, z, adjoint=False):
        return stencil(
            x,
            w,
            offsets,
            flags,
            clamp=edge,
            channels=(2, 3),
            routes=routes,
            factor=z,
            factor_offsets=extra,
            adjoint=adjoint,
        )

    x, z = (
        torch.randn(
            2, *shape, generator=rng, dtype=torch.complex128, requires_grad=True
        )
        for _ in range(2)
    )
    w = torch.randn(
        (2, *shape) if varying else (2,),
        generator=rng,
        dtype=torch.float64 if varying else x.dtype,
        requires_grad=True,
    )
    y = torch.randn(3, *shape, generator=rng, dtype=x.dtype)
    args = (x, w, z)
    got = apply(*args)
    expected = direct(*args)
    torch.testing.assert_close(got, expected)
    grad = torch.autograd.grad(got, args, y)
    reference = torch.autograd.grad(expected, args, y)
    torch.testing.assert_close(grad, reference)
    torch.testing.assert_close(apply(y, w, z, adjoint=True), reference[0])
    tangent = tuple(torch.randn(v.shape, generator=rng, dtype=v.dtype) for v in args)
    _, jvp = torch.func.jvp(apply, args, tangent)
    _, want = torch.func.jvp(direct, args, tangent)
    torch.testing.assert_close(jvp, want)
    torch.testing.assert_close(
        (y.conj() * jvp).real.sum(),
        sum((g.conj() * v).real.sum() for g, v in zip(grad, tangent, strict=True)),
    )


@pytest.mark.usefixtures("compiler")
def test_tied_quadratic_field_and_mixed_product():
    # Forward flux difference of the squared field, plus a cross term.
    def local(x, w):
        shifts = [(1,), (0,), (-1,)]
        return stencil(
            x,
            w,
            shifts,
            [False],
            clamp=[True],
            factor=x,
            factor_offsets=[(1,), (0,), (1,)],
        )

    def direct(x, w):
        plus = torch.cat((x[1:], x[-1:]))
        minus = torch.cat((x[:1], x[:-1]))
        return w[0] * plus.square() + w[1] * x.square() + w[2] * minus * plus

    x = torch.linspace(-1, 2, 5, dtype=torch.float64, requires_grad=True)
    w = torch.tensor([1.0, -1.0, 0.125], dtype=x.dtype, requires_grad=True)
    torch.testing.assert_close(local(x, w), direct(x, w))
    assert torch.autograd.gradcheck(local, (x, w), check_forward_ad=True)
    assert torch.autograd.gradgradcheck(local, (x, w))
    directions = (x.flip(0), w.roll(1))

    def mixed(fn):
        def first(x, w):
            return torch.func.jvp(fn, (x, w), directions)[1]

        return torch.func.jvp(first, (x, w), (x, w))[1]

    torch.testing.assert_close(mixed(local), mixed(direct))


@pytest.mark.usefixtures("compiler")
def test_zero_factor_boundary_blocks_nonfinite_dummy_read():
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    z = torch.tensor([float("nan"), 4.0, 5.0], requires_grad=True)
    w = torch.ones(1, requires_grad=True)
    y = stencil(x, w, [(0,)], [False], factor=z, factor_offsets=[(1,)])
    torch.testing.assert_close(y, torch.tensor([4.0, 10.0, 0.0]))
    dx, dw, dz = torch.autograd.grad(y.sum(), (x, w, z))
    torch.testing.assert_close(dx, torch.tensor([4.0, 5.0, 0.0]))
    torch.testing.assert_close(dw, torch.tensor([14.0]))
    torch.testing.assert_close(dz, torch.tensor([0.0, 1.0, 2.0]))


@pytest.mark.usefixtures("compiler")
@pytest.mark.skipif(sys.platform == "win32", reason="dynamic binding")
def test_product_bundle(tmp_path, monkeypatch):
    x = torch.arange(5, dtype=torch.float64, requires_grad=True)
    z = x.detach().flip(0).requires_grad_()
    w = torch.tensor([2.0, -3.0], dtype=x.dtype, requires_grad=True)
    opts = dict(offsets=[(0,), (-1,)], periodic=[True], factor_offsets=[(1,), (0,)])
    path = tmp_path / "products"
    with mr.build_stencils(path):
        stencil(x, w, factor=z, **opts)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(path):
        y = stencil(x, -w, factor=z, **opts)
        expected = -(w[0] * x * z.roll(-1) + w[1] * x.roll(1) * z)
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(
            torch.autograd.grad(y.sum(), (x, w, z)),
            torch.autograd.grad(expected.sum(), (x, w, z)),
        )


def test_invalid_product_parameters():
    x = torch.arange(5, dtype=torch.float64)
    w = x.new_ones(1)
    for z, shifts in [
        (None, [(0,)]),
        (x, None),
        (x[:2], [(1,)]),
        (x.float(), [(0,)]),
        (x, [(1,), (2,)]),
        (x, [(1, 2)]),
    ]:
        with pytest.raises(ValueError, match="factor"):
            stencil(x, w, [(0,)], [True], factor=z, factor_offsets=shifts)
