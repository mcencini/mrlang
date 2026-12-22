"""Checks for the MLIR spike kernel.  Run: python -m pytest spike/mlir_cpu."""

import pytest
import torch
from mrlang_spike import cuda_launch_count, diag_chain, diag_chain_adjoint

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
DEVICE = "cpu"


@pytest.fixture(autouse=True, params=DEVICES)
def _device(request):
    """Run every test once per available device."""
    global DEVICE
    DEVICE = request.param
    before = cuda_launch_count()
    yield
    if DEVICE == "cuda" and "no_kernel" not in request.keywords:
        # The value alone cannot tell a card kernel from a fallback.
        assert cuda_launch_count() > before


def _rand(*shape, seed):
    g = torch.Generator().manual_seed(seed)
    out = torch.complex(
        torch.randn(shape, generator=g), torch.randn(shape, generator=g)
    )
    return out.to(DEVICE)


def test_matches_torch():
    x, a, b = (
        _rand(8, 33, 17, seed=0),
        _rand(8, 33, 17, seed=1),
        _rand(8, 33, 17, seed=2),
    )
    assert torch.allclose(diag_chain(x, a, b), a * (b * x), rtol=1e-5, atol=1e-6)
    assert torch.allclose(
        diag_chain_adjoint(x, a, b), b.conj() * (a.conj() * x), rtol=1e-5, atol=1e-6
    )


def test_adjoint_identity():
    x, y = _rand(1000, seed=0), _rand(1000, seed=1)
    a, b = _rand(1000, seed=2), _rand(1000, seed=3)
    lhs = torch.vdot(y, diag_chain(x, a, b))
    rhs = torch.vdot(diag_chain_adjoint(y, a, b), x)
    assert abs(lhs - rhs) / abs(lhs) < 1e-5


def test_gradient_matches_torch():
    """Complex-valued loss gradient: catches adjoint-versus-transpose mistakes."""
    a, b, target = _rand(257, seed=1), _rand(257, seed=2), _rand(257, seed=3)
    grads = []
    for op in (diag_chain, lambda x, a, b: a * (b * x)):
        x = _rand(257, seed=0).requires_grad_(True)
        loss = (op(x, a, b) - target).abs().pow(2).sum()
        (g,) = torch.autograd.grad(loss, x)
        grads.append(g)
    assert torch.allclose(grads[0], grads[1], rtol=1e-4, atol=1e-5)


def test_second_order_through_adjoint():
    a, b = _rand(64, seed=1), _rand(64, seed=2)
    x = _rand(64, seed=0).requires_grad_(True)
    (g,) = torch.autograd.grad(
        diag_chain(x, a, b).abs().pow(2).sum(), x, create_graph=True
    )
    (h,) = torch.autograd.grad(g.abs().pow(2).sum(), x)
    xr = _rand(64, seed=0).requires_grad_(True)
    (gr,) = torch.autograd.grad((a * b * xr).abs().pow(2).sum(), xr, create_graph=True)
    (hr,) = torch.autograd.grad(gr.abs().pow(2).sum(), xr)
    assert torch.allclose(h, hr, rtol=1e-3, atol=1e-4)


def test_sizes_around_the_block_size():
    """The card kernel runs 256 threads per block with a bounds check."""
    for n in (1, 255, 256, 257, 1000, 65537):
        x, a, b = _rand(n, seed=0), _rand(n, seed=1), _rand(n, seed=2)
        assert torch.allclose(diag_chain(x, a, b), a * (b * x), rtol=1e-5, atol=1e-6)


@pytest.mark.no_kernel
def test_no_copy_of_contiguous_input():
    x = _rand(128, seed=0)
    from mrlang_spike import _flat

    assert _flat(x).data_ptr() == x.data_ptr()
