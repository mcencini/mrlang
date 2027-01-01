"""Declared workspace, estimated slabs and re-use under solver reservations."""

from types import SimpleNamespace

import mrlang as mr
import pytest
import torch
from mrlang import _composed, _stream

CPU = torch.device("cpu")


def test_nested_reservations_invalidate_cached_passes(monkeypatch):
    x = torch.zeros(4, dtype=torch.complex64)
    monkeypatch.setattr(_stream, "free_memory", lambda _: 1 << 20)
    cap = _stream.Limit(4096, 0, 256)
    passes = _stream.Passes(None, 200, cap)
    with mr.memory(budget=256):
        assert passes.whole(CPU)
        with mr.reserve(x, 1):
            assert _stream.share(CPU, None) == 224
            assert passes.whole(CPU)
            with mr.reserve(x, 1):
                assert _stream.share(CPU, None) == 192
                assert not passes.whole(CPU)  # search again
                assert _stream.manual(torch.device("cuda:0")) == 256
                new = _stream.Passes(None, 200, _stream.Limit(4096, 0, 192))
                with pytest.raises(MemoryError, match="200 bytes.*192 bytes"):
                    new.whole(CPU)
            assert passes.whole(CPU)
        assert _stream.manual(CPU) == 256
    assert _stream.manual(CPU) is None


def test_charged_passes_distinguish_ends_from_scratch(monkeypatch):
    monkeypatch.setattr(_stream, "find_split", lambda _: None)
    op = SimpleNamespace(ishape=(2, 4), oshape=(4, 3), _kept={}, _spends=True)
    passes = _composed.allowed(op, SimpleNamespace(work=4), CPU)
    assert passes.work == 32 + 96
    with mr.memory(budget=128):
        assert passes.whole(CPU)
    with mr.memory(budget=32), pytest.warns(RuntimeWarning, match="128 bytes"):
        assert passes.whole(CPU)
    with mr.memory(budget=31), pytest.raises(MemoryError, match="32 bytes"):
        passes.whole(CPU)


def test_divisible_minimum_is_reported():
    split = SimpleNamespace(count=4, core=[SimpleNamespace(oshape=(4, 8))])
    assert _stream.least(split) == 64
    with mr.memory(budget=32):
        assert not _stream.Passes(split, 65).whole(CPU)
        with pytest.raises(_stream.WorkspaceError, match="64 bytes.*32 bytes"):
            _stream.Passes(split, 64).whole(CPU)
        with pytest.warns(RuntimeWarning, match="64 bytes.*32 bytes"):
            assert _stream.Passes(split, 64, scratch=16).whole(CPU)


def test_stage_limit_before_any_device_allocation(monkeypatch):
    # The source maps are expanded views, but their staging slots are dense.
    maps = torch.ones(1, dtype=torch.complex64).expand(4, 2, 3)
    x = torch.zeros(4, 2, 3, dtype=torch.complex64)
    card = torch.device("cuda:0")
    choice = _stream.Choice(card, 2, 2, 2, [maps], True, 900, 383, 4096, 0, "")
    monkeypatch.setattr(_stream, "find_split", lambda _: object())
    monkeypatch.setattr(_stream, "choose", lambda *_: choice)
    with (
        mr.memory(budget=383),
        pytest.raises(MemoryError, match="384 bytes.*383 bytes"),
    ):
        _stream.run(SimpleNamespace(), x, None)


def test_single_buffer_before_exceeding_limit(monkeypatch):
    maps = torch.ones(4, 8, 8, dtype=torch.complex64)
    op = mr.Sense(maps, mask=torch.ones(8, 8)).N
    split = _stream.find_split(op)
    assert split is not None
    monkeypatch.setattr(_stream, "free_memory", lambda _: 1 << 30)
    monkeypatch.setattr(_stream, "_own", lambda _: 0)
    monkeypatch.setattr(_stream, "_lock", lambda _: True)
    with mr.memory(budget=1, device="cuda:0"):
        plan = _stream.choose(split, CPU)
        assert plan.streams == 1
        assert "exceeds remaining budget" in plan.why
        with mr.memory(streams=2):
            assert _stream.choose(split, CPU).streams == 2


def test_required_room_fails_before_allocation_and_preserves_peak(monkeypatch):
    from mrlang import _runtime

    x = torch.zeros(4, dtype=torch.complex64)
    with mr.memory(budget=96), mr.reserve(x, 2), _runtime.measuring_room(CPU) as peak:
        assert _runtime.room(32, CPU).numel() == 32
        assert peak() == 32

        def refused(*args, **kwargs):
            pytest.fail("over-budget allocation attempted")

        monkeypatch.setattr(torch, "empty", refused)
        with pytest.raises(_stream.WorkspaceError, match="33 bytes.*32 bytes"):
            _runtime.room(33, CPU)
        assert peak() == 32


def test_lower_a_cached_limit_even_below_a_single_slab(monkeypatch):
    split = SimpleNamespace(count=4, core=[SimpleNamespace(oshape=(4, 8))])
    monkeypatch.setattr(_stream, "free_memory", lambda _: 1 << 20)
    limit = _stream.Limit(1024, 64, 48)
    with mr.memory(budget=32):
        assert _stream.share(CPU, split) == 32
        assert limit.passed(48, CPU)
        assert not limit.passed(32, CPU)


def test_cartesian_basis_below_minimum_rechecks_retained_launch(monkeypatch):
    # Isolate the passes from optional whole-product kernels and timing.
    from mrlang import _choices

    monkeypatch.setattr(_choices, "tries", lambda: False)
    monkeypatch.setattr(_composed, "_apart_from", lambda *args: None)
    g = torch.Generator().manual_seed(151)
    shape = 24, 32
    basis = torch.randn(3, 7, dtype=torch.complex64, generator=g)
    maps = torch.randn(6, *shape, dtype=torch.complex64, generator=g)
    mask = (torch.rand(7, *shape, generator=g) < 0.4).float()
    normal = mr.Sense(maps, mask=mask, basis=basis).N
    x = torch.randn(normal.ishape, dtype=torch.complex64, generator=g)
    want = normal(x)
    passes = normal._kept.get(("composed", CPU))
    if passes is None:
        pytest.skip("needs native CPU line passes")
    assert passes.work > 0
    with mr.memory(budget=1), pytest.raises(_stream.WorkspaceError, match="1 bytes"):
        normal(x)
    torch.testing.assert_close(normal(x), want, rtol=2e-5, atol=1e-4)
