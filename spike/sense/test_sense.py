"""The compiled SENSE operators against plain PyTorch.

Every test runs for the size the compiler specialised (centering and scaling
folded into the passes) and for sizes it did not know, odd ones included
(the runtime kernel centers and scales).
"""

import pytest
import torch

import mrlang_sense as ms

SHAPES = [(8, 256, 256), (4, 64, 48), (3, 15, 20), (2, 9, 7), (1, 1, 1)]


def problem(shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    nc, nx, ny = shape
    x = torch.randn(nx, ny, dtype=torch.complex64, generator=g)
    y = torch.randn(nc, nx, ny, dtype=torch.complex64, generator=g)
    maps = torch.randn(nc, nx, ny, dtype=torch.complex64, generator=g)
    mask = (torch.rand(nx, ny, generator=g) < 0.4).float()
    return x, y, maps, mask


def fftc(x, inverse=False):
    f = torch.fft.ifftn if inverse else torch.fft.fftn
    return torch.fft.fftshift(f(torch.fft.ifftshift(x, dim=(-2, -1)), dim=(-2, -1), norm="ortho"), dim=(-2, -1))


def ref_forward(x, maps, mask):
    return mask * fftc(maps * x)


def ref_adjoint(y, maps, mask):
    return (maps.conj() * fftc(mask * y, inverse=True)).sum(0)


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize("shape", SHAPES)
def test_forward_adjoint_normal_match_pytorch(shape):
    x, y, maps, mask = problem(shape)
    assert rel(ms.forward(x, maps, mask), ref_forward(x, maps, mask)) < 2e-6
    assert rel(ms.adjoint(y, maps, mask), ref_adjoint(y, maps, mask)) < 2e-6
    expected = ref_adjoint(ref_forward(x, maps, mask), maps, mask)
    assert rel(ms.normal(x, maps, mask), expected) < 2e-6


@pytest.mark.parametrize("shape", SHAPES)
def test_adjoint_is_the_adjoint(shape):
    x, y, maps, mask = problem(shape, seed=1)
    lhs = torch.vdot(y.flatten(), ms.forward(x, maps, mask).flatten())
    rhs = torch.vdot(ms.adjoint(y, maps, mask).flatten(), x.flatten())
    assert abs(lhs - rhs) / abs(lhs).clamp_min(1e-30) < 1e-5


@pytest.mark.parametrize("shape", SHAPES)
def test_inputs_are_not_modified(shape):
    x, y, maps, mask = problem(shape, seed=2)
    copies = [t.clone() for t in (x, y, maps, mask)]
    ms.forward(x, maps, mask), ms.adjoint(y, maps, mask), ms.normal(x, maps, mask)
    for t, c in zip((x, y, maps, mask), copies):
        assert torch.equal(t, c)


@pytest.mark.parametrize("shape", [(8, 256, 256), (3, 15, 20)])
def test_gradients_match_pytorch(shape):
    x, y, maps, mask = problem(shape, seed=3)

    def loss(fwd, adj):
        xr = x.clone().requires_grad_(True)
        yr = y.clone().requires_grad_(True)
        value = (fwd(xr, maps, mask) - y).abs().pow(2).sum() + (adj(yr, maps, mask) - x).abs().pow(2).sum()
        return torch.autograd.grad(value, (xr, yr))

    for got, expected in zip(loss(ms.forward, ms.adjoint), loss(ref_forward, ref_adjoint)):
        assert rel(got, expected) < 1e-5


def test_normal_gradient_matches_pytorch():
    x, _, maps, mask = problem((3, 15, 20), seed=4)
    xr = x.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(ms.normal(xr, maps, mask).abs().pow(2).sum(), xr)
    xe = x.clone().requires_grad_(True)
    (e,) = torch.autograd.grad(ref_adjoint(ref_forward(xe, maps, mask), maps, mask).abs().pow(2).sum(), xe)
    assert rel(g, e) < 1e-5


def test_centering_is_folded_only_when_sizes_are_known():
    """The plan is visible: a missed folding cannot pass silently."""
    x, _, maps, mask = problem((8, 256, 256))
    calls, unfolded = ms.fft_counts()
    ms.normal(x, maps, mask)
    assert ms.fft_counts() == (calls + 2, unfolded)

    x, _, maps, mask = problem((3, 15, 20))
    calls, unfolded = ms.fft_counts()
    ms.normal(x, maps, mask)
    assert ms.fft_counts() == (calls + 2, unfolded + 2)


def test_non_contiguous_and_other_dtypes_are_accepted():
    x, _, maps, mask = problem((4, 64, 48))
    expected = ref_forward(x, maps, mask)
    assert rel(ms.forward(x.t().contiguous().t(), maps, mask.bool()), expected) < 2e-6
    assert rel(ms.forward(x.to(torch.complex128), maps, mask), expected) < 2e-6


def test_shape_errors_are_reported():
    x, y, maps, mask = problem((4, 64, 48))
    with pytest.raises(ValueError, match="image has shape"):
        ms.forward(x[:10], maps, mask)
    with pytest.raises(ValueError, match="mask of shape"):
        ms.forward(x, maps, mask[:10])
