"""The priors against bartorch, which runs BART's own code."""

import mrlang as mr
import pytest
import torch

bartorch = pytest.importorskip("bartorch")
from bartorch import priors as ref  # noqa: E402

S = (-2, -1)


def cplx(*shape, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def check(ours, theirs, x, step=0.7, tol=2e-6):
    want = theirs.prox(x, step)
    assert 0.05 < float(want.norm() / x.norm()) < 0.99  # something is shrunk
    assert rel(ours.prox(x.clone(), step), want) < tol


def test_thresholds():
    x = cplx(3, 16, 16)
    check(mr.priors.L1(0.5), ref.L1(0.5), x)
    check(mr.priors.L1(0.5, 0), ref.L1(0.5, 0), x)
    check(mr.priors.L2(0.5), ref.L2(0.5), x)
    check(mr.priors.NonNegative(), ref.NonNegative(), x)


def test_total_variation():
    x = cplx(16, 24)
    ours, theirs = mr.priors.TotalVariation(S, 0.5), ref.TotalVariation(S, 0.5)
    G = ours.transform(x.shape)
    # BART stacks the differences in the other order of the axes.
    d = theirs.apply_transform(x).reshape(G.oshape)
    assert rel(G(x), d.flip(0)) < 1e-6
    assert rel(G.N(x), theirs.apply_transform(x, mode="normal")) < 1e-6
    want = theirs.prox(theirs.apply_transform(x), 0.7, image_shape=x.shape)
    assert rel(ours.prox(G(x), 0.7), want.reshape(G.oshape).flip(0)) < 1e-6


@pytest.mark.parametrize("n", [16, 32, 48, 64, 256])
def test_haar_wavelet(n):
    make = dict(family="haar", randshift=False)
    x = cplx(n, n)
    check(mr.priors.Wavelet(S, 0.5, **make), ref.Wavelet(S, 0.5, **make), x)
    x = cplx(3, n, n)
    check(mr.priors.Wavelet(S, 0.5, 0, **make), ref.Wavelet(S, 0.5, 0, **make), x)


def test_dau2_wavelet_away_from_the_edges():
    x = cplx(64, 64)
    want = ref.Wavelet(S, 0.5, randshift=False).prox(x, 1.0)
    ours = mr.priors.Wavelet(S, 0.5, randshift=False)
    # The grids of the two transforms differ by six entries at three levels.
    out = torch.roll(ours.prox(torch.roll(x, (6, 6), S), 1.0), (-6, -6), S)
    assert rel(out[24:40, 24:40], want[24:40, 24:40]) < 2e-6


@pytest.mark.parametrize(
    "shape, block",
    [
        ((4, 32, 32), 8),
        ((20, 16, 24), 4),  # more frames than voxels
        ((4, 30, 21), 8),  # sizes the block does not divide
        ((4, 32, 6), 8),  # an axis shorter than the block
    ],
)
def test_locally_low_rank(shape, block):
    make = dict(block=block, randshift=False)
    # In bartorch the blocks extend over joint_axes.
    theirs = ref.LocallyLowRank(S, 0.3, S, **make)
    check(mr.priors.LocallyLowRank(S, 0.3, **make), theirs, cplx(*shape), tol=5e-6)


def test_locally_low_rank_volume():
    make = dict(block=4, randshift=False)
    axes = (-3, -2, -1)
    theirs = ref.LocallyLowRank(axes, 0.3, axes, **make)
    check(mr.priors.LocallyLowRank(axes, 0.3, **make), theirs, cplx(5, 8, 12, 16))
