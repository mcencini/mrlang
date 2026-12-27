"""GRAPPA and slice GRAPPA: against bartorch, alone and inside the maps."""

import math

import mrlang as mr
import pytest
import torch
from mrlang._linop import Sampling

torch.manual_seed(0)


def scene(shape, coils):
    z, y, x = torch.meshgrid(
        *(torch.linspace(-1, 1, n + 1)[:n] for n in shape), indexing="ij"
    )
    maps = []
    for c in range(coils):
        a = 2 * math.pi * c / coils
        d = (x - math.cos(a)) ** 2 + (y - math.sin(a)) ** 2 + (z - (-1) ** c) ** 2
        maps.append(torch.polar(torch.exp(-d), 1.5 * math.cos(a) * y - a * x + z))
    maps = torch.stack(maps)
    maps = maps / maps.abs().square().sum(0).sqrt()
    return maps, (torch.rand(shape) + 0.5 + 0j) * (x**2 + y**2 < 0.7)


def lattice(shape, ry, rz, first=0):
    nz, ny, _ = shape
    mask = torch.zeros(shape, dtype=torch.bool)
    for i, y in enumerate(range(ny // 2 % ry, ny, ry)):
        if y >= first:
            mask[i % rz :: rz, y] = True
    return mask


def kspace_of(maps, image):
    F = mr.FFT(maps.shape, axes=tuple(range(1, maps.dim())))
    return F(maps * image)


def dots(A):
    x = torch.randn(A.ishape, dtype=torch.complex64)
    y = torch.randn(A.oshape, dtype=torch.complex64)
    a, b = (
        torch.vdot(y.flatten(), A(x).flatten()),
        torch.vdot(A.H(y).flatten(), x.flatten()),
    )
    return (a - b).abs() / (x.norm() * y.norm()), a


def off(a, b):
    return float((a - b).norm() / b.norm())


CASES = [  # shape, ry, rz, first line, kernel
    ((1, 24, 20), 2, 1, 0, (1, 5, 5)),
    ((8, 24, 20), 4, 2, 0, (3, 5, 5)),
    ((8, 24, 20), 2, 2, 7, (3, 5, 3)),
    ((9, 26, 21), 2, 3, 5, (5, 5, 3)),  # the lattice does not close, odd sizes
]


@pytest.mark.parametrize("shape, ry, rz, first, size", CASES)
def test_zero_edges_are_bartorch(shape, ry, rz, first, size):
    bt = pytest.importorskip("bartorch")
    maps, image = scene(shape, 5)
    full, mask = kspace_of(maps, image), lattice(shape, ry, rz, first)
    G = mr.Grappa(full, mask, size, edges="zero")
    theirs = bt.linop.Grappa(full, mask, size)
    assert off(G(full * mask), theirs(full * mask)) < 2e-4
    assert dots(G)[0] < 1e-6


@pytest.mark.parametrize("shape, ry, rz, first, size", CASES)
def test_wrapped_kernels_in_the_maps_are_those_in_kspace(shape, ry, rz, first, size):
    maps, image = scene(shape, 5)
    full, mask = kspace_of(maps, image), lattice(shape, ry, rz, first)
    G = mr.Grappa(full, mask, size)
    y = full + 0.1  # calibration lines and the like off the lattice are not used
    F = mr.FFT(maps.shape, axes=(1, 2, 3))
    C = mr.Coils(maps, shape)
    A = C.H @ F.H @ G
    assert "Grappa" not in A._name()
    assert off(A(y), (C.H @ F.H)(G(y))) < 1e-5
    assert dots(G)[0] < 1e-6 and dots(A)[0] < 1e-6
    other = G.H @ F @ C  # written the other way round
    assert "Grappa" not in other._name()
    assert off(other(image), G.H((F @ C)(image))) < 1e-5


def test_away_from_the_edges_both_are_the_same_and_the_image_comes_back():
    shape, size = (8, 48, 40), (3, 5, 5)
    maps, image = scene(shape, 8)
    full, mask = kspace_of(maps, image), lattice(shape, 2, 2)
    wrap = mr.Grappa(full, mask, size)
    zero = mr.Grappa(full, mask, size, edges="zero")
    a, b = wrap(full * mask), zero(full * mask)
    inner = (slice(None), slice(1, -1), slice(2, -2), slice(2, -2))
    assert off(a[inner], b[inner]) < 1e-6
    assert off(a, b) > 1e-3
    assert off(a, full) < off(b, full) < 0.2


@pytest.mark.parametrize("oversampling", [1.0, 2.0])
def test_maps_kept_as_kernels_stay_kernels(oversampling):
    shape = (8, 24, 20)
    maps, image = scene(shape, 5)
    mask = lattice(shape, 2, 2)
    G = mr.Grappa(kspace_of(maps, image), mask, (3, 5, 5))
    kernels = mr.coil_kernels(maps, (5, 8, 7))
    scale = torch.rand(shape)
    C = mr.CoilKernels(kernels, shape, oversampling=oversampling, scale=scale)
    F = mr.FFT(maps.shape, axes=(1, 2, 3))
    A = C.H @ F.H @ G
    assert isinstance(A.factors[0].op, mr.CoilKernels)
    y = kspace_of(maps, image)
    full = mr.Coils(C.weights.reshape(maps.shape).clone(), shape)
    assert off(A(y), (full.H @ F.H @ G)(y)) < 1e-5


def multiband(ny=40, nx=36, slices=3, coils=8, ry=2, first=4):
    maps, image = scene((slices, ny, nx), coils)
    maps = maps.transpose(0, 1).contiguous()  # (slices, coils, y, x)
    F = mr.FFT((slices, coils, ny, nx), axes=(2, 3))
    full = F(maps * image[:, None])
    mask = torch.zeros(ny, nx, dtype=torch.bool)
    mask[first::ry] = True
    turn = torch.arange(slices)[:, None] * torch.arange(ny) / ry / slices
    phase = 0.5 * torch.polar(torch.ones(()), 2 * math.pi * turn)
    y = ((full * phase[:, None, :, None]).sum(0) * mask).contiguous()
    return maps, image, full, mask, phase, y


def test_slices_apart_as_in_bartorch():
    bt = pytest.importorskip("bartorch")
    _, _, full, mask, phase, y = multiband()
    lines = mask[:, 0].nonzero().flatten()
    S = mr.SliceGrappa(full, phase, mask, (3, 5), edges="zero")
    theirs = bt.linop.SliceGrappa(full[:, :, lines], phase[:, lines], (3, 5))
    want = theirs(y[:, lines]) / phase[:, None, lines, None]
    got = S(y)
    assert off(got[:, :, lines].transpose(0, 1), want) < 2e-4
    assert not got[:, :, 1::2].any()  # only on lines of the lattice
    assert dots(S)[0] < 1e-6


def test_slices_lines_and_coils_in_one_kernel():
    maps, image, full, mask, phase, y = multiband()
    S = mr.SliceGrappa(full, phase, mask, (3, 5))
    G = mr.Grappa(full, mask, (5, 5))
    F = mr.FFT(G.oshape, axes=(2, 3))
    C = mr.Coils(maps.transpose(0, 1), image.shape)
    A = C.H @ F.H @ G @ S
    assert "Grappa" not in A._name()
    assert not any(isinstance(f, Sampling) for f in A.factors)
    step = (C.H @ F.H)(G(S(y)))
    assert off(A(y), step) < 1e-5
    assert dots(A)[0] < 1e-6
    B = S.H @ G.H @ F @ C
    assert "Grappa" not in B._name()
    assert off(B(image), S.H(G.H((F @ C)(image)))) < 1e-5
    assert off(A(y), image) < 0.25


def test_gradients_reach_samples_and_maps():
    shape = (1, 16, 12)
    maps, image = scene(shape, 4)
    mask = lattice(shape, 2, 1)
    full = kspace_of(maps, image)
    G = mr.Grappa(full, mask, (1, 3, 3))
    F = mr.FFT(maps.shape, axes=(1, 2, 3))
    y = (full * mask).requires_grad_()
    m = maps.clone().requires_grad_()
    (mr.Coils(m, shape).H @ F.H @ G)(y).abs().square().sum().backward()
    y2, m2 = y.detach().clone().requires_grad_(), maps.clone().requires_grad_()
    coil = (F.H)(G(y2))
    (m2.conj() * coil).sum(0).abs().square().sum().backward()
    assert off(y.grad, y2.grad) < 1e-5
    assert off(m.grad, m2.grad) < 1e-4


def test_what_is_no_lattice_is_refused():
    maps, image = scene((1, 24, 20), 4)
    full = kspace_of(maps, image)
    mask = torch.rand(1, 24, 1).expand(1, 24, 20) > 0.5
    with pytest.raises(ValueError, match="lattice"):
        mr.Grappa(full, mask, (1, 5, 5))
    regular = lattice((1, 24, 20), 2, 1)
    G = mr.Grappa(full, regular, (1, 5, 5))
    assert G.matches(lattice((1, 24, 20), 2, 1, first=6))
    assert not G.matches(lattice((1, 24, 20), 3, 1))
    assert "k-space" in G.plan()


def test_the_adjoint_runs_first_or_second():
    """The operator and its adjoint share the tables, whoever makes them."""
    k, mask = torch.randn(2, 12, 10, dtype=torch.complex64), torch.zeros(12, 10)
    mask[::2] = 1
    G = mr.Grappa(k, mask, kernel_size=(3, 3))
    there = torch.vdot(G(k).flatten(), k.flatten())
    back = torch.vdot(k.flatten(), G.H(k).flatten())
    assert abs(there - back) < 1e-3 * abs(back)


@pytest.mark.parametrize("shape, ry, rz, first, size", CASES)
def test_the_acquired_lines_alone_give_the_same_image(shape, ry, rz, first, size):
    """In any order, and with no grid of samples in between."""
    maps, image = scene(shape, 4)
    mask, full = lattice(shape, ry, rz, first), kspace_of(maps, image)
    G = mr.Grappa(full, mask, size)
    A = mr.Coils(maps, shape).H @ mr.FFT(maps.shape, axes=(1, 2, 3)).H @ G
    lines = mask[:, :, 0].nonzero()
    lines = lines[torch.randperm(len(lines))]
    B = A @ mr.Sampled(lines, maps.shape, ndim=3).H
    y = full[(slice(None), *lines.T)]
    assert off(B(y), A(full * mask)) < 1e-6
    # A single partition has no short form; lines left out at the start take kernels
    # that older libraries do not have.
    assert first or shape[0] == 1 or "Sampled.H(" not in str(B.plan("cpu"))
    assert dots(B)[0] < 1e-5


@pytest.mark.parametrize("first", [0, 4])
def test_the_lines_of_a_multiband_scan_alone(first):
    maps, image, full, mask, phase, y = multiband(first=first)
    S = mr.SliceGrappa(full, phase, mask, (3, 5))
    G = mr.Grappa(full, mask, (5, 5))
    C = mr.Coils(maps.transpose(0, 1), image.shape)
    A = C.H @ mr.FFT(G.oshape, axes=(2, 3)).H @ G @ S
    lines = mask.any(1).nonzero().flip(0)
    B = A @ mr.Sampled(lines, S.ishape, ndim=2).H
    assert off(B(y[:, lines[:, 0]]), A(y)) < 1e-6
    # Lines left out at the start take kernels that older libraries do not have.
    assert first or "Sampled.H(" not in str(B.plan("cpu"))
    assert dots(B)[0] < 1e-5


def test_a_list_of_lines_stays_where_it_is():
    """Whatever PyTorch's default device is."""
    lines = torch.arange(0, 12, 3)[:, None]
    with torch.device("meta"):
        S = mr.Sampled(lines, (2, 12, 8), ndim=2)
    x = torch.randn(2, 12, 8, dtype=torch.complex64)
    assert torch.equal(S(x), x[:, ::3])


@pytest.mark.parametrize("kind", ["volume", "slices"])
def test_kernels_are_found_whatever_the_default_device(kind):
    """``meta`` computes nothing: what is made there by mistake is seen."""
    if kind == "volume":
        maps, image = scene((6, 24, 20), 6)
        y, mask = kspace_of(maps, image), lattice((6, 24, 20), 2, 1)
        made, given = mr.Grappa, (y, mask, (3, 3, 3))
    else:
        _, _, full, mask, phase, y = multiband()
        made, given = mr.SliceGrappa, (full, phase, mask, (5, 5))
    want = made(*given)(y)
    with torch.device("meta"):
        got = made(*given)(y)
    assert torch.equal(got, want)
