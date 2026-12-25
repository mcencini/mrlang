"""The passes between unknown maps and the images of some coils, as the compiler writes
them, against those of runtime/series.h."""

import ctypes
import functools

import pytest
import torch
from mrlang._between import KINDS, Between
from mrlang._joint import _series_at, _series_pass
from mrlang._runtime import series_library
from mrlang._samples import Factors, Seen

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()
GRID = (3, 5, 9)  # 135 voxels: registers of 16, and some left over


def cplx(*shape, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.complex64, generator=g).to(device)


def made(kind, maps, images, grid=GRID, device="cpu"):
    """Signals, or their amplitude, and derivative."""
    c = functools.partial(cplx, device=device)
    if kind == "decay":
        at = torch.stack([torch.zeros(images), torch.arange(images).flip(0)], 1)
        a, b = c(images, maps, seed=1), c(images, maps, seed=2)
        rates, x = c(1, *grid, seed=3).abs(), c(maps, *grid, seed=4)
        after = torch.linspace(0, 5, images, device=device)
        at = at.to(device)
        return None, Factors(None, None, x, a, b, at, [0] * maps, 0, 1, rates, after)
    w = c(images, maps, *grid, seed=1)
    w = w if kind == "complex" else w.real.to(torch.bfloat16)
    return c(*([images] * (kind != "amplitude")), *grid, seed=5), w


def by_hand(s, w, S, t, gather, x, u, factor=1.0, apart=False) -> None:
    """What `Between` does, by the kernels of runtime/series.h."""
    run, stream = _series_pass(S.device)
    amplitude = s is not None and s.dim() == S.dim() - 1
    at, real = _series_at(s if s is None or amplitude else s[t:], w, t)
    way = gather | 2 * apart | 4 * amplitude
    count = len(u) if apart else u.shape[1]
    sizes = len(x) - len(S), len(S), count, S[0].numel()
    seen = Seen(S.data_ptr(), *at, factor, *sizes, real, way)
    ends = (u, x) if gather else (x, u)
    pointers = ends[0].data_ptr(), None, ends[1].data_ptr(), None
    assert not run(*pointers, ctypes.byref(seen), *stream)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("apart", [False, True])
@pytest.mark.parametrize("gather", [False, True])
@pytest.mark.parametrize(
    "kind, maps, coils",
    [(k, *n) for k in KINDS[:3] for n in ((1, 1), (3, 7), (6, 13))]
    + [("decay", 3, 1), ("decay", 3, 7)],
)
def test_same_as_by_hand(kind, maps, coils, gather, apart, device):
    images, t, count = 9, 2, 4
    library = series_library(device)
    if library is None or not hasattr(library, f"mrlang_{device}_series_together"):
        pytest.skip("series from before the amplitude")
    s, w = made(kind, maps, images, device=device)
    S = cplx(coils, *GRID, seed=6, device=device)
    x = cplx(maps + coils, *GRID, device=device)
    shape = (count, coils) if apart else (coils, count)
    u = cplx(*shape, *GRID, seed=7, device=device)
    ours, factor = (x.clone(), u.clone()), 0.7 if gather else 1.0
    if not Between(s, w, S)(t, gather, *ours, factor, apart):
        pytest.skip("models without these kernels")
    by_hand(s, w, S, t, gather, x, u, factor, apart)
    for a, b in zip((x, u), ours, strict=True):
        assert (a - b).norm() <= 1e-6 * a.norm()
