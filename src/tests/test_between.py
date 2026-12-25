"""The passes between unknown maps and the images of some coils, as the compiler writes
them, against those of runtime/series.h."""

import ctypes
import math

import pytest
import torch
from mrlang._between import KINDS, Between
from mrlang._joint import _series_at, _series_pass
from mrlang._runtime import series_library
from mrlang._samples import Factors, Seen

GRID = (3, 5, 9)  # 135 voxels: registers of 16, and some left over


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.complex64, generator=g)


def derivative(kind, maps, images):
    if kind == "decay":
        at = torch.stack([torch.zeros(images), torch.arange(images).flip(0)], 1)
        a, b = cplx(images, maps, seed=1), cplx(images, maps, seed=2)
        rates = cplx(1, *GRID, seed=3).abs()
        after = torch.linspace(0, 5, images)
        x = cplx(maps, *GRID, seed=4)
        return Factors(None, None, x, a, b, at, [0] * maps, 0, 1, rates, after)
    w = cplx(images, maps, *GRID, seed=1)
    return w if kind == "complex" else w.real.to(torch.bfloat16)


@pytest.mark.parametrize("apart", [False, True])
@pytest.mark.parametrize("gather", [False, True])
@pytest.mark.parametrize(
    "kind, maps, coils",
    [(k, *n) for k in KINDS[:3] for n in ((1, 1), (3, 7), (6, 13))]
    + [("decay", 3, 1), ("decay", 3, 7)],
)
def test_same_as_by_hand(kind, maps, coils, gather, apart):
    images, t, count, factor = 9, 2, 4, 0.7
    w, s = derivative(kind, maps, images), None
    if not hasattr(series_library("cpu"), "mrlang_cpu_series_together"):
        pytest.skip("series_cpu from before the amplitude")
    if kind != "decay":
        s = cplx(*GRID, seed=5) if kind == "amplitude" else cplx(images, *GRID, seed=5)
    S, x = cplx(coils, *GRID, seed=6), cplx(maps + coils, *GRID)
    u = cplx(*((count, coils) if apart else (coils, count)), *GRID, seed=7)
    ours = x.clone(), u.clone()
    scale = factor if gather else 1.0
    if not Between(s, w, S)(t, gather, *ours, scale, apart):
        pytest.skip("models_cpu without these kernels")
    run, _ = _series_pass(S.device)
    at, real = _series_at(s if s is None or kind == "amplitude" else s[t:], w, t)
    way = gather | 2 * apart | 4 * (kind == "amplitude")
    sizes = maps, coils, count, math.prod(GRID)
    seen = Seen(S.data_ptr(), *at, factor, *sizes, real, way)
    ends = (u, x) if gather else (x, u)
    pointers = ends[0].data_ptr(), None, ends[1].data_ptr(), None
    assert not run(*pointers, ctypes.byref(seen))
    for a, b in zip((x, u), ours, strict=True):
        assert (a - b).norm() <= 1e-6 * a.norm()
