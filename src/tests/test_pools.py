"""What intervals do to exchanging pools: runtime/pools.h against PyTorch's
matrix exponential, by BlochSim's closed forms or, for more pools, a series."""

import mrlang as mr
import pytest
import torch
from mrlang import _epg, _pools

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
VOXELS = 301
# Seconds: with the exchange below, eigenvalues near each other and far apart.
LENGTHS = torch.tensor([1e-4, 1.2e-2, 0.1, 1.0, 5.0], dtype=torch.float64)


def voxels(letters, bound, close, device):
    g = torch.Generator().manual_seed(1)

    def between(a, b):
        return (a + (b - a) * torch.rand(VOXELS, generator=g)).to(device)

    out = {"T1": between(300, 3000), "T2": between(20, 300)}
    for x in letters:
        out |= {
            f"pool{x}_fraction": between(0, 0.25 / len(letters)),
            f"pool{x}_exchange": between(1, 80),
            f"pool{x}_T1": between(200, 1500),
            f"pool{x}_T2": between(5, 100),
            f"pool{x}_shift": between(-30, 30),
        }
    if bound:
        out |= {
            "bound_fraction": between(0, 0.2),
            "bound_exchange": between(1, 60),
            "bound_T1": between(200, 1200),
        }
    if bound > 1:
        out["bound_T1D"] = between(1, 30)
    if close:  # eigenvalues that all but coincide
        for k in out:
            if "exchange" in k:
                out[k] = 1e-4 * out[k]
            elif k.endswith(("_T1", "_T2")):
                out[k] = out[k[-2:]].clone()
        for x in letters:
            out.pop(f"pool{x}_shift")
    return out


# By the orders of the semisolid pool: none, Zeeman and dipolar.
KINDS = [("", 1), ("B", 0), ("B", 1), ("BC", 1), ("BCDE", 1), ("", 2), ("B", 2)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("close", [False, True])
@pytest.mark.parametrize("letters, bound", KINDS)
def test_operators_in_cpp(letters, bound, close, device, monkeypatch):
    tissue = voxels(letters, bound, close, device)
    g = torch.Generator().manual_seed(2)
    along = {
        k: 0.1 * v * torch.randn(VOXELS, generator=g).to(device)
        for k, v in tissue.items()
    }
    rows, entries = (
        2 + len(LENGTHS),
        _pools._compiled(tissue, LENGTHS, letters, bound).shape[1],
    )
    grad = torch.randn((2, rows, entries, 304), generator=g).to(device)

    def everything():
        given = tissue, LENGTHS, letters, bound
        yield _pools.operators(*given, ("T1", None)).unflatten(1, (3, -1)).unbind(1)
        yield _pools.operators_and_rates(*given, along)
        yield _pools.back_to_tissue(*given, grad[:1]).values()
        yield _pools.back_to_tissue(*given, grad, along).values()

    ours = [x for some in everything() for x in some]
    monkeypatch.setattr(_pools, "pools_library", lambda kind: None)
    theirs = [x for some in everything() for x in some]
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs, strict=True):
        assert a.shape == b.shape
        assert (a - b).abs().max() <= 2e-5 * b.abs().max()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("letters, bound", [("", True), ("B", False), ("B", True)])
def test_operators_made_ahead_or_in_the_kernel(letters, bound, device, monkeypatch):
    maps = voxels(letters, bound, False, device)
    g = torch.Generator().manual_seed(3)
    trains = 10.0 + 5.0 * torch.rand(60, generator=g)
    # As long as three pools' series allows, or any time for two.
    TI = 60.0 if letters and bound else 900.0
    s = mr.MRF(60 * torch.rand(60, generator=g), trains, TI=TI)
    for ms, fits in ((TI, True), (900.0, not (letters and bound))):
        length = torch.tensor([1e-3 * ms])
        assert _pools.in_kernel(maps, length, letters, bound) == fits
    M = s.operator((VOXELS,), *maps)
    x = M.initial(1.0, **maps)
    ahead, inside = [], []
    for formed, out in ((False, ahead), (True, inside)):
        monkeypatch.setattr(_epg, "FORMED", formed)
        out += M._simulate(x, True).unbind(1)
    for a, b in zip(ahead, inside, strict=True):
        assert (a - b).norm() < 2e-5 * a.norm()
