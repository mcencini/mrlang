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


@pytest.mark.parametrize("device", ["cpu"] + ["cuda"] * torch.cuda.is_available())
@pytest.mark.parametrize("role", ["forward", "adjoint", "normal"])
def test_cartesian_basis_below_minimum_rechecks_retained_launch(
    monkeypatch, role, device
):
    # Isolate the passes from optional whole-product kernels and timing.
    from mrlang import _choices

    monkeypatch.setattr(_choices, "tries", lambda: False)
    monkeypatch.setattr(_composed, "_apart_from", lambda *args: None)
    g = torch.Generator().manual_seed(151)
    shape = 24, 32
    basis = torch.randn(3, 7, dtype=torch.complex64, generator=g)
    maps = torch.randn(6, *shape, dtype=torch.complex64, generator=g)
    mask = (torch.rand(7, *shape, generator=g) < 0.4).float()
    encoding = mr.Sense(maps.to(device), mask=mask.to(device), basis=basis.to(device))
    op = {"forward": encoding, "adjoint": encoding.H, "normal": encoding.N}[role]
    x = torch.randn(op.ishape, dtype=torch.complex64, generator=g)
    dims = (-2, -1)

    def centred(fn, z):
        return torch.fft.fftshift(
            fn(torch.fft.ifftshift(z, dims), dim=dims, norm="ortho"), dims
        )

    # Independent coil, basis and Fourier products, always in CPU complex128.
    want = x.cdouble()
    if role != "adjoint":
        frames = torch.einsum("cf,cyx->fyx", basis.cdouble(), want)
        want = centred(torch.fft.fft2, maps[:, None] * frames) * mask
    if role != "forward":
        images = centred(torch.fft.ifft2, want * mask)
        frames = (images * maps[:, None].conj()).sum(0)
        want = torch.einsum("cf,fyx->cyx", basis.cdouble().conj(), frames)
    x = x.to(device)

    def run():
        if x.is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        result = op(x)
        if x.is_cuda:
            torch.cuda.synchronize()
            print(
                role,
                "PyTorch peak above baseline including result",
                torch.cuda.max_memory_allocated() - base,
                "result bytes",
                result.nbytes,
            )
        assert (result.cpu().cdouble() - want).norm() < 2e-5 * want.norm()

    run()
    passes = op._kept.get(("composed", x.device))
    if passes is None:
        pytest.skip("needs native line passes")
    # An alternative with zero scratch also meets this limit. Do not treat
    # allocator rounding or the returned image as proof of scratch use.
    for left in (1, max(1, 8 * passes.work // 16)):
        with mr.memory(budget=left):
            try:
                run()
            except _stream.WorkspaceError as err:
                assert "bytes" in str(err)
                print(role, err)
            else:
                selected = op._kept.get(("composed", x.device))
                assert selected is not None and 8 * selected.work <= left
    run()


@pytest.mark.parametrize("planned,count", [(True, 13), (False, 13), (False, 80)])
def test_gridded_sort_then_one_coil_workspace(monkeypatch, planned, count):
    """Charge max(sort, grid + samples), never just the larger live view."""
    from mrlang import _nufft, _runtime

    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=42)
    )
    sorted_at, submitted = [], []

    def sort(_, ptr, stream):
        if ptr:
            sorted_at.append(ptr)
        return 0

    plan = SimpleNamespace(
        device=CPU,
        handle=None,
        grid=lambda: ((2, 3, 5), ()),
        count=count,
        version=0,
        private_on=None,
        places=torch.empty(count, 3),
        _look=lambda _: (None, False),
        lib=SimpleNamespace(
            mrlang_cuda_nufft_planned=lambda _: planned,
            mrlang_cuda_nufft_plan=sort,
            mrlang_cuda_nufft_samples=lambda *args: submitted.append(args[-1]) or 1,
        ),
    )
    plan._sorted = lambda *args: _nufft._Points._sorted(plan, *args)
    for both in (True, False):
        sorted_at.clear()
        submitted.clear()
        need = max(0 if planned else 12 * count, 240 + 8 * count * both)
        with _runtime.measuring_room(CPU) as peak:
            with (
                mr.memory(budget=need - 1),
                pytest.raises(MemoryError, match=f"{need} bytes"),
            ):
                _nufft._Points.between(plan, both)
            assert not sorted_at and not submitted and peak() == 0
            with mr.memory(budget=need):
                told, held = _nufft._Points.between(plan, both)
            assert peak() == need and submitted == [42]
            assert len(held) == 1 and held[0].numel() == need
            assert told.grid == held[0].data_ptr()
            assert sorted_at == ([] if planned else [told.grid])
            assert told.between == (told.grid + 240 if both else None)
