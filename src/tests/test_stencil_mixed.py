"""Variable local degree and independent factor channels on the CPU."""

import itertools
import sys

import mrlang as mr
import pytest
import torch
from mrlang._stencil import stencil
from test_stencil import compiler  # noqa: F401


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("shape", [(3, 5), (2, 5, 3)])
def test_mixed_degree_partials(shape):
    rng = torch.Generator().manual_seed(944)
    rank = len(shape)
    grid = (shape[0], 3, *shape[2:])
    routes = [(0, 0, 0), (0, 1, 0), (1, 0, 1), (2, 1, 1)]
    offsets = [(0, 0, 0), (1, 1, 0), (-3, -1, 1), (0, 3, 0)]
    left = [(99, 99, 99), (-1, 2, 1), (99, 99, 99), (-1, 2, -1)]
    right = [(99, 99, 99), (99, 99, 99), (1, -3, 0), (2, -1, 0)]

    def sample(field, channel, p, shift):
        i = min(max(p[0] + shift[0], 0), shape[0] - 1)
        j = (2 * p[1] + shift[1]) % shape[1]
        if rank == 2:
            return field[channel, i, j]
        k = p[2] + shift[2]
        return field[channel, i, j, k] if 0 <= k < shape[2] else field.new_zeros(())

    def direct(x, w, a, b):
        values = []
        for p in itertools.product(*(range(n) for n in grid)):
            c, d = w[(slice(None), *p)] if w.ndim > 1 else w
            # Explicit sums with no dummy read for omitted factors.
            values.append(
                torch.stack(
                    (
                        c
                        * (
                            sample(x, 0, p, offsets[0])
                            + sample(x, 1, p, offsets[1]) * sample(a, 2, p, left[1])
                        ),
                        d * sample(x, 0, p, offsets[2]) * sample(b, 0, p, right[2]),
                        d
                        * sample(x, 1, p, offsets[3])
                        * sample(a, 0, p, left[3])
                        * sample(b, 0, p, right[3]),
                    )
                )
            )
        return torch.stack(values, dim=1).reshape(3, *grid)

    def block(entries):
        return [v[:rank] for v in entries]

    def apply(x, w, a, b, *, adjoint=False):
        return stencil(
            x,
            w,
            block(offsets),
            (False, True, False)[:rank],
            clamp=(True, False, False)[:rank],
            strides=(1, 2, 1)[:rank],
            input_spatial=shape,
            channels=(2, 3),
            routes=routes,
            factors=[(a, block(left)), (b, block(right))],
            factor_channels=[(None, 2, None, 0), (None, None, 0, 0)],
            adjoint=adjoint,
        )

    def random(size, dtype=torch.complex128):
        return torch.randn(size, generator=rng, dtype=dtype, requires_grad=True)

    w = random((2, *grid), torch.float64) if rank == 3 else random((2,))
    args = (random((2, *shape)), w, random((3, *shape)), random((1, *shape)))
    directions = tuple(random(a.shape, a.dtype) for a in args)
    dy = random((3, *grid))
    got, expected = apply(*args), direct(*args)
    torch.testing.assert_close(got, expected)
    _, tangent = torch.func.jvp(apply, args, directions)
    torch.testing.assert_close(tangent, torch.func.jvp(direct, args, directions)[1])

    def pullback(y):
        grads = torch.autograd.grad(y, args, dy, create_graph=True)
        pairing = sum(
            (g.conj() * d).real.sum() for g, d in zip(grads, directions, strict=True)
        )
        return grads, pairing, torch.autograd.grad(pairing, args)

    actual = pullback(got)
    torch.testing.assert_close(actual, pullback(expected))
    torch.testing.assert_close(actual[1], (tangent.conj() * dy).real.sum())
    torch.testing.assert_close(apply(dy, *args[1:], adjoint=True), actual[0][0])


@pytest.mark.usefixtures("compiler")
@pytest.mark.skipif(sys.platform == "win32", reason="dynamic binding")
def test_mixed_bundle(tmp_path, monkeypatch):
    x = torch.linspace(-1.0, 1.0, 5, dtype=torch.float64, requires_grad=True)
    w = x.new_tensor([0.1, -0.5, 0.3], requires_grad=True)
    a, b = x.detach().flip(0).requires_grad_(), x.detach().roll(1).requires_grad_()

    def apply(x, w, a, b):
        return stencil(
            x,
            w,
            [(0,), (0,), (0,)],
            [True],
            factors=[(a, [(9,), (1,), (-1,)]), (b, [(9,), (9,), (1,)])],
            factor_channels=[(None, 0, 0), (None, None, 0)],
            response="pseudo_huber",
        )

    def direct(x, w, a, b):
        value = x * (w[0] + w[1] * a.roll(-1) + w[2] * a.roll(1) * b.roll(-1))
        return torch.sqrt(1 + value.square()) - 1

    args = (x, w, a, b)
    path = tmp_path / "mixed"
    with mr.build_stencils(path):
        apply(*args)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(path):
        torch.testing.assert_close(apply(*args), direct(*args))
        assert torch.autograd.gradcheck(apply, args, check_forward_ad=True)
        assert torch.autograd.gradgradcheck(apply, args)

        def mixed(fn):
            def first(*args):
                return torch.func.jvp(fn, args, tuple(v.flip(0) for v in args))[1]

            return torch.func.jvp(first, args, args)[1]

        torch.testing.assert_close(mixed(apply), mixed(direct))


@pytest.mark.usefixtures("compiler")
def test_unused_factor_is_never_read():
    x = torch.arange(5.0, requires_grad=True)
    a = torch.full((5,), torch.nan, requires_grad=True)
    w = torch.ones(1, requires_grad=True)
    y = stencil(
        x, w, [(0,)], [False], factor=a, factor_offsets=[(3,)], factor_channels=[[None]]
    )
    torch.testing.assert_close(y, x)
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), (x, w, a)),
        (torch.ones_like(x), x.detach().sum().view(1), torch.zeros_like(a)),
    )


def test_invalid_factor_channels():
    x = torch.ones(2, 4)
    for channels in [[], [[0, 1]], [[0], [1]], [[-1]], [[1]]]:
        with pytest.raises(ValueError, match="factor"):
            stencil(
                x,
                x.new_ones(1),
                [(0,)],
                [True],
                channels=(2, 1),
                routes=[(0, 1, 0)],
                factor=x[:1],
                factor_offsets=[(1,)],
                factor_channels=channels,
            )
    with pytest.raises(ValueError, match="factor"):
        stencil(
            x[0],
            x.new_ones(1),
            [(0,)],
            [True],
            factor=x[0],
            factor_offsets=[(0,)],
            factor_channels=[[1]],
        )


@pytest.mark.usefixtures("compiler")
@pytest.mark.skipif(sys.platform == "win32", reason="dynamic binding")
def test_tied_channel_bundle(tmp_path, monkeypatch):
    x = torch.linspace(-1.0, 1.0, 10, dtype=torch.float64).view(2, 5).requires_grad_()
    z = torch.linspace(1.0, -2.0, 15, dtype=x.dtype).view(3, 5).requires_grad_()
    w = x.new_tensor([0.3, -0.5], requires_grad=True)

    def apply(x, w, z):
        return stencil(
            x,
            w,
            [(0,), (0,), (0,)],
            [False],
            clamp=[True],
            channels=(2, 1),
            routes=[(0, 0, 0), (0, 1, 1), (0, 0, 1)],
            factors=[(z, [(0,), (1,), (0,)]), (x, [(0,), (0,), (0,)])],
            factor_channels=[(None, 2, 0), (None, None, 1)],
        )

    path = tmp_path / "routed"
    with mr.build_stencils(path):
        apply(x, w, z)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(path):
        y = apply(x, w, z)[0]
        guide = torch.cat((z[2, 1:], z[2, -1:]))
        expected = w[0] * x[0] + w[1] * x[1] * (guide + x[0] * z[0])
        torch.testing.assert_close(y, expected)
        args = (x, w, z)
        torch.testing.assert_close(
            torch.autograd.grad(y.sum(), args),
            torch.autograd.grad(expected.sum(), args),
        )
