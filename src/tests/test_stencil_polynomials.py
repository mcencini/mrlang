"""Variadic local polynomials against direct sums and differentiated references."""

import itertools
import sys

import mrlang as mr
import pytest
import torch
from mrlang._stencil import stencil
from test_stencil import compiler  # noqa: F401


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("shape", [(3, 5), (2, 5, 5)])
def test_decimated_polynomial(shape):
    rng = torch.Generator().manual_seed(935)
    rank = len(shape)
    wrap = (False, True, False)[:rank]
    clamp = (True, False, False)[:rank]
    strides = (1, 2, 2)[:rank]
    grid = tuple(len(range(0, n, s)) for n, s in zip(shape, strides, strict=True))
    shifts = [
        [d[:rank] for d in block]
        for block in [
            [(-3, 1, 1), (0, 0, 0)],
            [(1, -3, 0), (1, 1, 0)],
            [(1, 0, 0), (-1, 2, -1)],
            [(0, 2, -1), (-2, -3, 1)],
        ]
    ]

    def direct(x, w, *others):
        entries = []
        for p in itertools.product(*(range(n) for n in grid)):
            value = x.new_zeros(())
            for t in range(2):
                v = w[(t, *p)] if w.ndim > 1 else w[t]
                for field, block in zip((x, *others), shifts, strict=True):
                    i, j, *rest = block[t]
                    q = min(shape[0] - 1, max(0, p[0] + i)), (2 * p[1] + j) % shape[1]
                    if rest:
                        k = 2 * p[2] + rest[0]
                        if not 0 <= k < shape[2]:
                            break
                        q = (*q, k)
                    v = v * field[q]
                else:
                    value = value + v
            entries.append(value)
        return torch.stack(entries).reshape(grid)

    def apply(x, w, *others, adjoint=False):
        return stencil(
            x,
            w,
            shifts[0],
            wrap,
            factors=list(zip(others, shifts[1:], strict=True)),
            clamp=clamp,
            strides=strides,
            input_spatial=shape,
            adjoint=adjoint,
        )

    def random(size, dtype=torch.complex128):
        return torch.randn(size, dtype=dtype, generator=rng, requires_grad=True)

    w = random((2, *grid), torch.float64) if rank == 3 else random((2,))
    args = (random(shape), w, random(shape), random(shape), random(shape))
    got, expected = apply(*args), direct(*args)
    torch.testing.assert_close(got, expected)
    dy = random(grid)
    grads = torch.autograd.grad(got, args, dy)
    torch.testing.assert_close(grads, torch.autograd.grad(expected, args, dy))
    torch.testing.assert_close(apply(dy, *args[1:], adjoint=True), grads[0])
    ds = tuple(random(a.shape, a.dtype) for a in args)
    _, tangent = torch.func.jvp(apply, args, ds)
    torch.testing.assert_close(tangent, torch.func.jvp(direct, args, ds)[1])
    torch.testing.assert_close(
        (dy.conj() * tangent).real.sum(),
        sum((g.conj() * d).real.sum() for g, d in zip(grads, ds, strict=True)),
    )


@pytest.mark.usefixtures("compiler")
@pytest.mark.skipif(sys.platform == "win32", reason="dynamic binding")
def test_cubic_difference_bundle(tmp_path, monkeypatch):
    # Trainable expansion of (x[p+1] - x[p])**3 with a clamped endpoint.
    def cubic(x, w):
        return stencil(
            x,
            w,
            [(1,), (1,), (1,), (0,)],
            [False],
            clamp=[True],
            factors=[(x, [(1,), (1,), (0,), (0,)]), (x, [(1,), (0,), (0,), (0,)])],
        )

    def direct(x, w):
        z = torch.cat((x[1:], x[-1:]))
        return w[0] * z**3 + w[1] * z * z * x + w[2] * z * x * x + w[3] * x**3

    x = torch.linspace(-1, 2, 5, dtype=torch.float64, requires_grad=True)
    w = x.new_tensor([1.0, -3.0, 3.0, -1.0], requires_grad=True)
    path = tmp_path / "cubic"
    with mr.build_stencils(path):
        cubic(x, w)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(path):
        torch.testing.assert_close(cubic(x, w), torch.diff(x, append=x[-1:]).pow(3))
        assert torch.autograd.gradcheck(cubic, (x, w), check_forward_ad=True)
        assert torch.autograd.gradgradcheck(cubic, (x, w))

        def second(fn):
            def first(u, v):
                return torch.func.jvp(fn, (u, v), (x.flip(0), w.roll(1)))[1]

            return torch.func.jvp(first, (x, w), (x, w))[1]

        torch.testing.assert_close(second(cubic), second(direct))


@pytest.mark.usefixtures("compiler")
def test_late_exterior_blocks_nan():
    x = torch.arange(1.0, 4.0, requires_grad=True)
    z = torch.tensor([float("nan"), 4.0, 5.0], requires_grad=True)
    w = torch.ones(1, requires_grad=True)
    y = stencil(
        x, w, [(0,)], [False], factor=x, factor_offsets=[(0,)], factors=[(z, [(1,)])]
    )
    torch.testing.assert_close(y, x.new_tensor([4.0, 20.0, 0.0]))
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), (x, w, z)),
        (
            x.new_tensor([8.0, 20.0, 0.0]),
            w.new_tensor([24.0]),
            z.new_tensor([0.0, 1.0, 4.0]),
        ),
    )


def test_later_factor_validation():
    x = torch.ones(3)
    for invalid in [(x[:1], [(1,)]), (x, [(1,), (2,)]), (x, [(1, 2)])]:
        with pytest.raises(ValueError, match="factor"):
            stencil(x, x[:1], [(0,)], [True], factors=[(x, [(0,)]), invalid])
