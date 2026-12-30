"""Accuracy and retained payload for fixed Cartesian map selection."""

import gc

import mrlang as mr
import pytest
import torch
from test_precond import disc, smooth_maps
from torch.multiprocessing.reductions import StorageWeakRef


def problem(n=16):
    maps = smooth_maps(4, n, n)
    mask = (torch.arange(n) % 2 == 1)[:, None]
    a = mr.Sense(maps, mask=mask)
    return mr.LeastSquares(a, a(disc(n)), 0.5), maps, mask


@pytest.mark.parametrize(
    "accuracy,storage,size",
    [(0.02, "int8", 2336), (0.001, "fp16", 4368), (1e-5, "fp32", 8464)],
)
def test_admission_and_snapshot(accuracy, storage, size):
    p, maps, mask = problem()
    source = StorageWeakRef(maps.untyped_storage())
    example = StorageWeakRef(p.data.untyped_storage())
    plan = mr.tune_sense_storage(p, accuracy=accuracy, max_storage_bytes=size)
    assert plan.storage == storage and plan.retained_bytes == size
    kept = plan._maps
    assert (
        sum(
            t.untyped_storage().nbytes()
            for t in (kept.mask, kept.codes, kept.scales)
            if t is not None
        )
        + 16
        == size
    )
    assert plan.original_relative_residual <= plan.calibration_bound <= accuracy
    data = p.data.clone()
    out = plan.solve(data)
    assert out.relative_bound == plan.calibration_bound and out.products > 0
    a = p.encoding
    actual = a.H(a(out.x) - data) + p.damp**2 * out.x
    assert float(actual.norm() / a.H(data).norm()) <= accuracy
    maps.zero_()
    mask.zero_()
    p.data.zero_()
    del p, maps, a
    gc.collect()
    assert source.expired() and example.expired()
    assert torch.equal(out.x, plan.solve(data).x)


@pytest.mark.parametrize("storage", ["int8", "fp16", "fp32"])
@pytest.mark.parametrize("masked", [False, True])
def test_dense_replay(storage, masked):
    g = torch.Generator().manual_seed(254)
    maps = torch.randn((4, 5, 6), generator=g, dtype=torch.complex64)
    maps[0].zero_()
    mask = torch.rand((5, 6), generator=g) < 0.6
    if not masked:
        mask.fill_(True)
    a = mr.Sense(maps, mask=mask if masked else None)
    b = torch.randn(maps.shape, generator=g, dtype=maps.dtype)
    p = mr.LeastSquares(a, b, 1)
    plan = mr.tune_sense_storage(p, storage=storage, accuracy=0.1)
    dims = (-2, -1)
    basis = torch.eye(30, dtype=torch.complex128).view(30, 1, 5, 6) * maps
    k = torch.fft.fft2(torch.fft.ifftshift(basis, dim=dims), norm="ortho")
    mat = (mask * torch.fft.fftshift(k, dim=dims)).flatten(1).T
    for data in (b, b.flip(1), b.conj()):
        out = plan.solve(data)
        x = out.x.cdouble().flatten()
        rhs = mat.mH @ data.cdouble().flatten()
        gradient = mat.mH @ (mat @ x) + x - rhs
        relative = float(gradient.norm() / rhs.norm())
        assert relative <= out.relative_bound + 1e-12
        assert out.relative_bound <= 0.1
        if data is b:
            assert relative == pytest.approx(plan.original_relative_residual, abs=1e-12)


def test_pins_budget_and_replay_refusal():
    p, _, _ = problem()
    with pytest.raises(MemoryError):
        mr.tune_sense_storage(p, accuracy=0.1, max_storage_bytes=2335)
    with pytest.raises(FloatingPointError, match="int8"):
        mr.tune_sense_storage(p, accuracy=1e-5, storage="int8")
    with pytest.raises(FloatingPointError, match="fp32 needs"):
        mr.tune_sense_storage(p, accuracy=1e-5, max_storage_bytes=8463)
    with pytest.raises(FloatingPointError):
        mr.tune_sense_storage(p, accuracy=1e-5, iters=1)
    plan = mr.tune_sense_storage(p, accuracy=0.02)
    with pytest.raises(FloatingPointError):
        plan.solve(torch.zeros_like(p.data))
    # The last coil has zero sensitivity. Large data there make the
    # replay estimate inconclusive even though the RHS is unchanged.
    maps = smooth_maps(4, 16, 16)
    maps[-1].zero_()
    extra = mr.LeastSquares(mr.Sense(maps), p.data, 0.5)
    guarded = mr.tune_sense_storage(extra, accuracy=0.1, storage="int8")
    noisy = p.data.clone()
    noisy[-1].fill_(1e5)
    with pytest.raises(FloatingPointError, match="lower bound"):
        guarded.solve(noisy)
    for bad in (p.data[0], p.data.requires_grad_(), p.data.cdouble()):
        with pytest.raises(ValueError):
            plan.solve(bad)


def test_guards():
    p, maps, _ = problem()
    for opts in (dict(storage="half"), dict(max_storage_bytes=True)):
        with pytest.raises(ValueError):
            mr.tune_sense_storage(p, accuracy=0.1, **opts)
    for mask in (torch.full((16, 16), 0.5), torch.arange(4).view(4, 1, 1) % 2):
        bad = mr.Sampling(mask, maps.shape) @ mr.Sense(maps)
        with pytest.raises(ValueError, match="binary"):
            mr.tune_sense_storage(mr.LeastSquares(bad, p.data, 0.5), accuracy=0.1)
    with pytest.raises(ValueError, match="positive"):
        mr.tune_sense_storage(mr.LeastSquares(p.encoding, p.data, 0), accuracy=0.1)
    with pytest.raises(ValueError, match="fixed"):
        mr.tune_sense_storage(
            mr.LeastSquares(p.encoding, p.data.requires_grad_(), 1), accuracy=0.1
        )


def test_unrepresentable_half_and_impossible_budget(monkeypatch):
    from mrlang import _sense_storage as mod

    p, maps, _ = problem()
    maps[0, 0, 0] = 100000
    with pytest.raises(FloatingPointError, match="overflow"):
        mr.tune_sense_storage(p, accuracy=0.1, storage="fp16")

    def unexpected(*args):
        raise AssertionError("an impossible payload should skip FFTs")

    monkeypatch.setattr(mod, "_transform", unexpected)
    with pytest.raises(MemoryError):
        mr.tune_sense_storage(p, accuracy=0.1, storage="fp16", max_storage_bytes=4367)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("n", [6, 8, 9])
@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("change", ["none", "hole", "off_axis"])
def test_normal_projector(axis, n, offset, change, monkeypatch):
    from mrlang import _sense_storage as mod

    shape = (n, 7) if axis == 0 else (7, n)
    lines = torch.arange(n) % 2 == offset
    mask = lines.unsqueeze(1 - axis).expand(shape).clone()
    if change == "hole":
        mask.select(axis, offset).zero_()
    elif change == "off_axis":
        mask.select(axis, offset)[0] = False
    x = torch.randn(
        shape, dtype=torch.complex64, generator=torch.Generator().manual_seed(254)
    )
    ref = mod._transform(mod._transform(x.cdouble()) * mask, inverse=True)
    calls = []
    fft = torch.fft.fftn

    def counted(x, *, dim, norm):
        calls.append(dim)
        return fft(x, dim=dim, norm=norm)

    monkeypatch.setattr(torch.fft, "fftn", counted)
    result = mod._projector(mask)(x)
    torch.testing.assert_close(result.cdouble(), ref, atol=1e-6, rtol=2e-6)
    if change == "off_axis":
        assert calls == [(0, 1)]
    elif n % 2 or change == "hole":
        assert calls == [(axis,)]
    else:
        assert not calls


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize("n", [2, 6, 32, 34])
def test_int8_pair_normal(axis, offset, n):
    from mrlang import _sense_storage as mod

    g = torch.Generator().manual_seed(254)
    shape = (n, 7) if axis == 0 else (7, n)
    maps = torch.randn(5, *shape, dtype=torch.complex64, generator=g)
    maps[0].zero_()
    maps[2].mul_(0.001)
    line = torch.arange(n) % 2 == offset
    mask = line.unsqueeze(1 - axis).expand(shape)
    packed, _, _ = mod._pack(maps, mask, "int8")
    fold = mod._projector(mask)
    fused = mod._fused_pairs(packed, fold)
    if fused is None:
        pytest.skip("rebuild CPU formula with INT8 pairs")
    x = torch.randn(*reversed(shape), dtype=torch.complex64, generator=g).T.conj()
    before = x.clone()
    out = fused(x)
    torch.testing.assert_close(x, before)
    # Independent reference, including ordinary-order parity for n = 2 mod 4.
    ref = torch.zeros_like(x, dtype=torch.complex128)
    for i in range(len(maps)):
        c = packed.coil(i).cdouble()
        ref += c.conj() * mod._transform(mod._transform(c * x) * mask, inverse=True)
    torch.testing.assert_close(out.cdouble(), ref, atol=2e-6, rtol=2e-6)
    with pytest.raises(ValueError):
        fused(x.cdouble())


def test_int8_pair_dispatch(monkeypatch):
    from mrlang import _sense_storage as mod

    p, _, _ = problem()
    plan = mr.tune_sense_storage(p, accuracy=0.02, storage="int8")
    packed = plan._maps
    fold = mod._projector(packed.mask)
    assert (
        mod._fused_pairs(packed, mod._projector(torch.ones_like(packed.mask))) is None
    )
    if mod._fused_pairs(packed, fold) is not None:
        with monkeypatch.context() as native:
            native.setattr(
                mod._Maps, "normal", lambda *_: pytest.fail("unfused normal")
            )
            result = plan.solve(p.data)
            assert result.relative_bound <= 0.02
    monkeypatch.setattr(mod, "formula_library", lambda _: None)
    assert mod._fused_pairs(packed, fold) is None
    old = plan.solve(p.data)
    assert old.relative_bound <= 0.02
