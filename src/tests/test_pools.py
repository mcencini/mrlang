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


def test_pool_gradient_descriptor_before_native_access(monkeypatch):
    tissue = voxels("B", 0, False, "cpu")
    grad = torch.zeros(1, 2 + len(LENGTHS), _pools.entries_of("B", 0), VOXELS)
    monkeypatch.setattr(_pools, "pools_library", lambda kind: object())
    for bad in (
        grad.half(),
        grad.double(),
        grad[..., :-1],
        grad[:, :-1],
        grad[:, :, :-1],
        grad[0],
    ):
        with pytest.raises(ValueError, match="pool gradient"):
            _pools.back_to_tissue(tissue, LENGTHS, "B", 0, bad)


def test_absorption_tiles_are_single_precision(monkeypatch):
    monkeypatch.setattr(_pools, "AT_ONCE", 2)
    monkeypatch.setattr(_pools, "absorption", lambda b0, t2: b0.expand(3, -1))
    b0 = torch.arange(5, dtype=torch.float32)
    bands = [[(0.0, 1.0)]]
    saved = torch.get_default_dtype()
    try:
        for dtype in (torch.float16, torch.float64):
            torch.set_default_dtype(dtype)
            got = _pools.saturated(b0, bands, 0.01, 1)
            torch.testing.assert_close(got[:, 0, 0], b0.expand(3, -1))
    finally:
        torch.set_default_dtype(saved)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("letters,bound", KINDS)
def test_generated_pool_rates_and_pullbacks(monkeypatch, letters, bound, device):
    from mrlang import _formula

    # Both close and widely separated eigenvalues in one unaligned batch.
    near, far = (voxels(letters, bound, close, device) for close in (True, False))
    tissue = {
        k: torch.cat((near.get(k, torch.zeros_like(v))[:8], v[:11]))
        for k, v in far.items()
    }
    g = torch.Generator().manual_seed(151)
    along = {
        k: v * 0.1 * torch.randn(19, generator=g).to(device) for k, v in tissue.items()
    }
    grad = torch.randn(
        2, len(LENGTHS) + 2, _pools.entries_of(letters, bound), 32, generator=g
    ).to(device)
    args = tissue, LENGTHS, letters, bound, [along]
    native = _pools._compiled(*args, rates=True)
    derivatives = _pools._compiled(*args, rates=True, grad=grad)
    run = _formula.Formula._run
    called = []

    def record(self, op, *a, **kw):
        called.append(op)
        return run(self, op, *a, **kw)

    monkeypatch.setattr(_formula.Formula, "_run", record)
    monkeypatch.setattr(
        _pools, "pools_library", lambda *_: pytest.fail("handwritten pool sweep")
    )
    with torch.inference_mode():
        tables = _pools._compiled(*args, rates=True, generated=True)
    grad[:, -1] = torch.nan
    grad[..., 19:] = torch.nan
    with torch.no_grad():
        pulled = _pools._compiled(*args, rates=True, grad=grad, generated=True)
    assert {_formula.SIGNAL, _formula.PRODUCT, _formula.ADJOINT} <= set(called)
    assert tables.shape == native.shape
    assert pulled.shape == derivatives.shape
    for a, b in zip(tables.chunk(2, dim=1), native.chunk(2, dim=1), strict=True):
        # Check intervals separately from the much larger rates.
        for part in (slice(None, -1), -1):
            assert (a[part] - b[part]).abs().max() <= 2e-5 * b[part].abs().max()
    for a, b in zip(pulled, derivatives, strict=True):
        assert (a - b).abs().max() <= 2e-5 * b.abs().max()


@pytest.mark.parametrize("device", DEVICES)
def test_generated_pool_tables_in_epg(monkeypatch, device):
    from functools import partial

    maps = {k: v[:19] for k, v in voxels("BC", 1, False, device).items()}
    sequence = mr.MRF(torch.linspace(10, 60, 11), torch.linspace(12, 15, 11), TI=90.0)
    model = sequence.operator(
        (19,),
        "T1",
        "T2",
        known={k: v for k, v in maps.items() if k not in ("T1", "T2")},
    )
    x = model.initial(1.0, T1=maps["T1"], T2=maps["T2"])
    monkeypatch.setattr(_epg, "FORMED", False)
    expected = model._simulate(x, True)
    monkeypatch.setattr(_pools, "_compiled", partial(_pools._compiled, generated=True))
    monkeypatch.setattr(
        _pools, "pools_library", lambda *_: pytest.fail("handwritten pool sweep")
    )
    got = model._simulate(x, True)
    for a, b in zip(got.unbind(1), expected.unbind(1), strict=True):
        assert (a - b).norm() <= 2e-5 * b.norm()
