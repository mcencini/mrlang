"""The fixed-grid CPU frontend against differentiable pointwise sums."""

import itertools
import os
import shutil

import pytest
import torch
from mrlang import _compile, _runtime
from mrlang._stencil import stencil


@pytest.fixture
def compiler(monkeypatch, tmp_path):
    opt = _compile._ROOT / "build" / "compiler" / "mrlang-opt"
    if not shutil.which(os.environ.get("MRLANG_OPT", str(opt))):
        pytest.skip("needs mrlang-opt")
    monkeypatch.setenv("MRLANG_JIT", "1")
    monkeypatch.setenv("MRLANG_CACHE", str(tmp_path))


def direct(x, w, offsets, periodic):
    values = []
    for p in itertools.product(*(range(n) for n in x.shape)):
        value = x.new_zeros(())
        for t, delta in enumerate(offsets):
            index = []
            for a, n in enumerate(x.shape):
                q = p[a] + delta[a]
                if not periodic[a] and not 0 <= q < n:
                    break
                index.append(q % n)
            else:
                value = value + x[tuple(index)] * (w[t] if w.ndim == 1 else w[(t, *p)])
        values.append(value)
    return torch.stack(values).reshape_as(x)


@pytest.mark.parametrize(
    "dtype, weights, shared",
    [
        (torch.complex128, torch.float64, True),
        (torch.complex64, torch.complex64, False),
        (torch.float32, torch.float32, True),
        (torch.complex128, torch.complex128, True),
        (torch.float64, torch.float64, False),
    ],
)
def test_stencil(compiler, dtype, weights, shared):
    gen = torch.Generator().manual_seed(287)
    offsets = [(0, 0), (1, -7), (1, -7), (-1, 2**63 - 1), (-(2**63), 0)]
    periodic = [False, True]

    def rand(*shape, kind=dtype):
        return torch.randn(*shape, generator=gen, dtype=kind)

    x = rand(5, 3).T.conj().requires_grad_()
    y = rand(5, 3).T.conj().requires_grad_()
    size = (len(offsets),) if shared else (len(offsets), 5, 3)
    w = rand(*size, kind=weights).requires_grad_()
    if not shared:
        w = w.transpose(1, 2).conj()
    expected = direct(x, w, offsets, periodic)
    got = stencil(x, w, offsets, periodic)
    torch.testing.assert_close(got, expected)
    dx, dw = torch.autograd.grad(expected, (x, w), y)
    torch.testing.assert_close(torch.autograd.grad(got, (x, w), y), (dx, dw))
    back = stencil(y, w, offsets, periodic, adjoint=True)
    torch.testing.assert_close(back, dx)
    torch.testing.assert_close(torch.autograd.grad(back, (y, w), x), (expected, dw))

    def apply(a, b):
        return stencil(a, b, offsets, periodic)

    u, v = rand(*x.shape), rand(*w.shape, kind=weights)
    _, tangent = torch.func.jvp(apply, (x, w), (u, v))
    want = direct(u, w, offsets, periodic) + direct(x, v, offsets, periodic)
    torch.testing.assert_close(tangent, want)


def test_second_derivative_and_alias(compiler):
    x = torch.linspace(1, 2, 3, dtype=torch.float64, requires_grad=True)
    offsets, flags = [(0,), (1,), (-1,)], [True]
    torch.testing.assert_close(
        stencil(x, x, offsets, flags), direct(x, x, offsets, flags)
    )

    def apply(a, b):
        return stencil(a, b, offsets, flags, adjoint=True)

    w = x.detach().clone().requires_grad_()
    assert torch.autograd.gradcheck(apply, (x, w), check_forward_ad=True)
    assert torch.autograd.gradgradcheck(apply, (x, w))


def test_dynamic_weights_reuse_the_same_form(compiler):
    x = torch.linspace(1, 2, 4)
    w = torch.tensor([2.0, -3.0], requires_grad=True)
    offsets, flags = [(0,), (1,)], [False]
    value = stencil(x, w, offsets, flags)
    count = _runtime.jit_compile_count()
    torch.testing.assert_close(stencil(x, -w, offsets, flags), -value)
    assert _runtime.jit_compile_count() == count
    (gradient,) = torch.autograd.grad(value.sum(), w)
    torch.testing.assert_close(gradient, torch.stack((x.sum(), x[1:].sum())))


def test_clamped_corner(compiler):
    x = torch.ones(3, 4)
    back = stencil(
        x, torch.ones(1), [(1, -2)], [False, False], clamp=[True, True], adjoint=True
    )
    torch.testing.assert_close(
        back, x.new_tensor([[0, 0, 0, 0], [3, 1, 0, 0], [6, 2, 0, 0]])
    )


@pytest.mark.parametrize("shared", [True, False])
def test_clamped_weights(compiler, shared):
    gen = torch.Generator().manual_seed(287)
    x = torch.randn(3, 4, dtype=torch.complex128, generator=gen, requires_grad=True)
    y = torch.randn(3, 4, dtype=x.dtype, generator=gen, requires_grad=True)
    w = torch.randn(
        2 if shared else (2, 3, 4),
        dtype=torch.float64,
        generator=gen,
        requires_grad=True,
    )
    offsets = [(2, 1), (-(2**63), -1)]
    periodic, clamp = [False, True], [True, False]
    expected = w[0] * x[[2, 2, 2]].roll(-1, 1) + w[1] * x[[0, 0, 0]].roll(1, 1)
    value = stencil(x, w, offsets, periodic, clamp=clamp)
    torch.testing.assert_close(value, expected)
    want = torch.autograd.grad(expected, (x, w), y)
    torch.testing.assert_close(torch.autograd.grad(value, (x, w), y), want)
    back = stencil(y, w, offsets, periodic, clamp=clamp, adjoint=True)
    torch.testing.assert_close(back, want[0])
    torch.testing.assert_close(
        torch.autograd.grad(back, (y, w), x), (expected, want[1])
    )

    def apply(a, b):
        return stencil(a, b, offsets, periodic, clamp=clamp)

    _, tangent = torch.func.jvp(apply, (x, w), (x, w))
    torch.testing.assert_close(tangent, 2 * expected)


def test_validation_and_missing_kernel(monkeypatch):
    x = torch.ones(3)
    w = torch.ones(1)
    for offsets, flags in (
        ([], [True]),
        ([(0, 0)], [True]),
        ([(0,)], [0]),
        ([(2**63,)], [True]),
    ):
        with pytest.raises(ValueError):
            stencil(x, w, offsets, flags)
    with pytest.raises(TypeError):
        stencil(x, w, [(1.0,)], [True])
    with pytest.raises(TypeError, match="weights"):
        stencil(x, w.double(), [(0,)], [True])
    with pytest.raises(ValueError, match="shape"):
        stencil(x, w, [(0,), (1,)], [False])
    with pytest.raises(ValueError, match="nonempty"):
        stencil(x[:0], w, [(0,)], [False])
    for clamp in ([True], [False, False], [1]):
        with pytest.raises(ValueError, match="clamp"):
            stencil(x, w, [(1,)], [True], clamp=clamp)
    monkeypatch.setattr(_runtime, "kernel", lambda *args: None)
    with pytest.raises(RuntimeError, match="MRLANG_JIT=1"):
        stencil(x, w, [(0,)], [False])


def test_mixed_stencil_hessian(compiler):
    x = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
    w = torch.tensor([-0.5, 1.5], dtype=x.dtype)

    def loss(a, b):
        out = stencil(a, b, [(1,), (-1,)], [False], clamp=[True])
        return out.sin().sum()

    def reference(a, b):
        return (b[0] * a[[1, 2, 2]] + b[1] * a[[0, 0, 1]]).sin().sum()

    got = torch.func.hessian(loss, argnums=(0, 1))(x, w)
    expected = torch.autograd.functional.hessian(reference, (x, w))
    torch.testing.assert_close(got, expected)


def test_complex_batched_stencil_adjoint(compiler):
    gen = torch.Generator().manual_seed(294)
    y = torch.randn(4, 3, generator=gen, dtype=torch.complex128)
    w = torch.randn(3, 2, 4, generator=gen, dtype=y.dtype)

    def apply(a, b):
        return stencil(a, b, [(1,), (1,)], [True], adjoint=True)

    result = torch.vmap(apply, in_dims=(1, 0))(y, w)
    torch.testing.assert_close(result, (w.sum(1).conj() * y.T).roll(1, 1))
    with pytest.raises(ValueError, match="nonempty mapped"):
        torch.vmap(apply, in_dims=(1, None))(y[:, :0], w[0])


@pytest.mark.parametrize("adjoint", [False, True])
def test_nested_jvp_keeps_both_cross_terms(compiler, adjoint):
    gen = torch.Generator().manual_seed(294)

    def pair():
        return (
            torch.randn(3, 4, dtype=torch.complex128, generator=gen),
            torch.randn(2, 3, 4, dtype=torch.complex128, generator=gen),
        )

    args, first, second = pair(), pair(), pair()

    def apply(x, w):
        return stencil(
            x,
            w,
            [(1, -2), (-2, 1)],
            [False, True],
            clamp=[True, False],
            adjoint=adjoint,
        )

    def inner(*p):
        return torch.func.jvp(apply, p, first)[1]

    result = torch.func.jvp(inner, args, second)[1]
    want = apply(first[0], second[1]) + apply(second[0], first[1])
    torch.testing.assert_close(result, want)


def test_nested_jacobian_and_depth_limit(compiler):
    x = torch.tensor([1.0, 2.0, -3.0], dtype=torch.float64)
    w = torch.tensor([0.25, 1.0], dtype=x.dtype)

    def apply(a, b):
        return stencil(a, b, [(1,), (-1,)], [True])

    def ref(a, b):
        return b[0] * a.roll(-1) + b[1] * a.roll(1)

    def cross(fn):
        return torch.func.jacfwd(torch.func.jacfwd(fn, argnums=0), argnums=1)(x, w)

    torch.testing.assert_close(cross(apply), cross(ref))

    def directional(fn):
        return lambda a: torch.func.jvp(fn, (a,), (x,))[1]

    with pytest.raises(NotImplementedError, match="two nested"):
        directional(directional(directional(lambda a: apply(a, w))))(x)

    grad = torch.func.grad(lambda a: apply(a, w).sin().sum())
    with pytest.raises(NotImplementedError, match="combined"):
        directional(directional(grad))(x)

    def curvature(a):
        return directional(directional(lambda z: apply(z, w).sin().sum()))(a)

    with pytest.raises(NotImplementedError, match="one reverse"):
        torch.func.grad(lambda a: torch.func.grad(curvature)(a).sum())(x)
