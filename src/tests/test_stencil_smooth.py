"""Smooth stencil responses, linearizations and their transposes on CPU."""

import itertools
import math
import sys

import mrlang as mr
import pytest
import torch
from mrlang import _compile, _runtime
from mrlang._stencil import _form, stencil
from test_stencil import compiler  # noqa: F401


def _reference(u, response):
    q = u.real.square() + u.imag.square() if u.is_complex() else u.square()
    root = torch.sqrt(1 + q)
    return root - 1 if response == "pseudo_huber" else u / root


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize(
    "shape, response", [((3, 5), "pseudo_huber"), ((2, 5, 3), "influence")]
)
def test_smooth_product_linearization(shape, response):
    rng = torch.Generator().manual_seed(940)
    rank = len(shape)
    routes = [(0, 0, 0), (0, 1, 1), (1, 0, 1)]
    offsets = [d[:rank] for d in [(-3, 2, 1), (0, -2, 0), (1, 3, 0)]]
    extra = [d[:rank] for d in [(0, -1, 0), (1, 2, 1), (-2, -3, -1)]]
    grid = (shape[0], 3, *shape[2:])

    def sample(field, channel, p, shift):
        i = min(max(p[0] + shift[0], 0), shape[0] - 1)
        j = (2 * p[1] + shift[1]) % shape[1]
        if rank == 2:
            return field[channel, i, j]
        k = p[2] + shift[2]
        return field[channel, i, j, k] if 0 <= k < shape[2] else field.new_zeros(())

    def direct(x, w, z):
        output = []
        for o in range(2):
            for p in itertools.product(*(range(n) for n in grid)):
                u = x.new_zeros(())
                for (target, channel, slot), d, e in zip(
                    routes, offsets, extra, strict=True
                ):
                    if target == o:
                        weight = w[(slot, *p)] if w.ndim > 1 else w[slot]
                        u = u + weight * sample(x, channel, p, d) * sample(
                            z, channel, p, e
                        )
                output.append(u)
        return _reference(torch.stack(output).view(2, *grid), response)

    def apply(x, w, z):
        return stencil(
            x,
            w,
            offsets,
            (False, True, False)[:rank],
            clamp=(True, False, False)[:rank],
            channels=(2, 2),
            routes=routes,
            strides=(1, 2, 1)[:rank],
            factor=z,
            factor_offsets=extra,
            response=response,
        )

    def random(size):
        return torch.randn(size, generator=rng, dtype=torch.float64, requires_grad=True)

    w = random((2, *grid) if rank == 3 else (2,))
    args = (random((2, *shape)), w, random((2, *shape)))
    directions = tuple(random(a.shape) for a in args)
    dy = random((2, *grid))
    got, expected = apply(*args), direct(*args)
    torch.testing.assert_close(got, expected)
    _, tangent = torch.func.jvp(apply, args, directions)
    torch.testing.assert_close(tangent, torch.func.jvp(direct, args, directions)[1])

    def pullback(y):
        grads = torch.autograd.grad(y, args, dy, create_graph=True)
        pairing = sum((g * d).sum() for g, d in zip(grads, directions, strict=True))
        return grads, pairing, torch.autograd.grad(pairing, args)

    actual = pullback(got)
    torch.testing.assert_close(actual, pullback(expected))
    torch.testing.assert_close(actual[1], (tangent * dy).sum())


@pytest.mark.usefixtures("compiler")
@pytest.mark.parametrize("dtype, tiny", [(torch.float32, 1e-8), (torch.float64, 1e-16)])
def test_extreme_finite_scales(dtype, tiny):
    # Squaring huge overflows. For tiny, sqrt(1 + x*x) rounds to one.
    huge = torch.finfo(dtype).max / 4
    x = torch.tensor(
        [-huge, -1.0, -tiny, 0.0, tiny, 1.0, huge], dtype=dtype, requires_grad=True
    )
    y = stencil(x, x.new_ones(1), [(0,)], [False], response="pseudo_huber")
    (g,) = torch.autograd.grad(y.sum(), (x,), create_graph=True)
    (h,) = torch.autograd.grad(g.sum(), (x,))
    rows = []
    for value in x.detach().tolist():
        root = math.hypot(1.0, value)
        rows.append((value * (value / (root + 1)), value / root, (1 / root) ** 3))
    expected = x.new_tensor(rows).T
    torch.testing.assert_close(
        torch.stack((y, g, h)), expected, atol=0.0, rtol=8 * torch.finfo(dtype).eps
    )


@pytest.mark.usefixtures("compiler")
@pytest.mark.skipif(sys.platform == "win32", reason="dynamic binding")
def test_robust_difference_bundle(tmp_path, monkeypatch):
    x = torch.linspace(-1.0, 1.0, 5, dtype=torch.float64, requires_grad=True)
    w = x.new_tensor([-1.0, 1.0], requires_grad=True)
    opts = dict(offsets=[(0,), (1,)], periodic=[False], clamp=[True])

    def penalty(x, w):
        return stencil(x, w, **opts, response="pseudo_huber")

    def direct(x, w):
        u = w[0] * x + w[1] * torch.cat((x[1:], x[-1:]))
        return _reference(u, "pseudo_huber")

    def second(fn):
        def first(x, w):
            return torch.func.jvp(fn, (x, w), (x.flip(0), w.roll(1)))[1]

        return torch.func.jvp(first, (x, w), (x, w))[1]

    path = tmp_path / "robust"
    with mr.build_stencils(path):
        penalty(x, w)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(path):
        torch.testing.assert_close(penalty(x, w), direct(x, w))
        assert torch.autograd.gradcheck(penalty, (x, w), check_forward_ad=True)
        assert torch.autograd.gradgradcheck(penalty, (x, w))
        torch.testing.assert_close(second(penalty), second(direct))
        # J^T y = A^T (influence(Ax) * y), with the clamped endpoint.
        dy = x.detach().roll(1)
        (g,) = torch.autograd.grad(penalty(x, w), (x,), dy)
        f = stencil(x, w, **opts, response="influence")
        torch.testing.assert_close(g, stencil(f * dy, w, **opts, adjoint=True))


@pytest.mark.usefixtures("compiler")
def test_fused_response_ir(tmp_path):
    x = torch.ones(4, 5, dtype=torch.float64, requires_grad=True)
    y = stencil(
        x,
        x.new_tensor([-1.0, 1.0]),
        [(0, 0), (1, 0)],
        [False, True],
        clamp=[True, False],
        response="pseudo_huber",
    )
    for response in ("pseudo_huber", "influence", "curvature"):
        spec = y.grad_fn.spec._replace(response=response)
        ir = _compile._ir(
            _form(spec, 2),
            False,
            "cpu",
            tmp_path,
            _compile.host_target(),
            _runtime.cpu_level(),
        ).read_text()
        assert "@llvm.sqrt.f64" in ir
        assert "@mrlang_take" not in ir
        assert (
            sum(
                "fork_call(" in line and "call void" in line for line in ir.splitlines()
            )
            == 1
        )


def test_reject_undefined_response():
    x = torch.ones(3)
    with pytest.raises(ValueError, match="response"):
        stencil(x, x[:1], [(0,)], [True], response="unknown")
    with pytest.raises(ValueError, match="linearization"):
        stencil(x, x[:1], [(0,)], [True], response="pseudo_huber", adjoint=True)


@pytest.mark.usefixtures("compiler")
@pytest.mark.skipif(sys.platform == "win32", reason="dynamic binding")
def test_complex_penalty_bundle(tmp_path, monkeypatch):
    x = torch.tensor(
        [1 + 2j, -1j, 0j, 0j, 3 - 4j], dtype=torch.complex128, requires_grad=True
    )
    w = torch.tensor([-1.0, 1.0], dtype=torch.float64, requires_grad=True)
    opts = dict(offsets=[(0,), (1,)], periodic=[True])

    def penalty(x, w):
        return stencil(x, w, **opts, response="pseudo_huber")

    path = tmp_path / "radial"
    with mr.build_stencils(path):
        penalty(x, w)
    monkeypatch.setenv("MRLANG_JIT", "0")
    with mr.use_stencils(path):
        for response in ("pseudo_huber", "influence"):

            def local(a, b, response=response):
                return stencil(a, b, **opts, response=response)

            def direct(a, b, response=response):
                return _reference(b[0] * a + b[1] * a.roll(-1), response)

            args = (x, w)
            directions = (x.flip(0), w.roll(1))
            torch.testing.assert_close(
                torch.func.jvp(local, args, directions),
                torch.func.jvp(direct, args, directions),
            )
            assert torch.autograd.gradcheck(local, args, check_forward_ad=True)
            assert torch.autograd.gradgradcheck(local, args)


@pytest.mark.usefixtures("compiler")
def test_complex_radial_extremes():
    large = torch.finfo(torch.float32).max / 4
    x = torch.tensor(
        [1e-8 - 2e-8j, complex(large, -large), 0j],
        dtype=torch.complex64,
        requires_grad=True,
    )
    y = stencil(x, torch.ones(1), [(0,)], [False], response="pseudo_huber")
    (g,) = torch.autograd.grad(y.sum(), (x,))
    z = x.detach().to(torch.complex128)
    h = torch.sqrt(1 + z.abs().square())
    torch.testing.assert_close(
        y, (z.abs().square() / (h + 1)).float(), rtol=1e-6, atol=0.0
    )
    torch.testing.assert_close(g, (z / h).to(x.dtype), rtol=1e-6, atol=0.0)
