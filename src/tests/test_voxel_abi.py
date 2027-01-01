"""Native single-precision series and checkpoint storage contracts."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from mrlang import _joint, _native
from mrlang._precond import Gradient, WithinVoxels, _symbol


@pytest.mark.parametrize("default", [torch.float16, torch.float64])
def test_voxel_buffers_follow_native_precision(default, monkeypatch):
    x = torch.randn(3, 5, 17, dtype=torch.complex64)
    coils = SimpleNamespace(ishape=x.shape, at=x, there=lambda t: t)
    monkeypatch.setattr(_joint, "_within", lambda normal, rss, *args: rss)
    model = _joint.LookLocker([0.12345, 0.4321, 0.55555], x.shape[1:])
    grad = Gradient(x.shape, axes=(1, 2))
    expected = _symbol(grad, x.shape, 2, x.device)

    def normal(v):
        assert v.dtype == torch.complex64
        return v

    encoding = SimpleNamespace(_slab=lambda *a: SimpleNamespace(N=normal))
    frames = SimpleNamespace(
        _density=None, few=None, shape=x.shape, y=x, terms=[(1, encoding)]
    )
    want = model._evaluate(x)
    prior = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default)
        rss = _joint._CoilByCoil.within(coils, None, 0, False)
        y, _ = model._evaluate_and_linearize(x)
        factors, _ = model._made_of(x)
        assert _joint.FrameByFrame.density(frames) == pytest.approx([1.0])
        symbol = _symbol(grad, x.shape, 2, x.device)
    finally:
        torch.set_default_dtype(prior)
    torch.testing.assert_close(symbol, expected, rtol=0, atol=0)
    torch.testing.assert_close(rss, x.abs().square().sum(0))
    torch.testing.assert_close(y, want, atol=0, rtol=0)
    torch.testing.assert_close(factors.b[:, 0].real, model.times, atol=0, rtol=0)


def test_voxel_pass_refuses_invalid_descriptors(monkeypatch):
    B = torch.ones((3, 5, 17), dtype=torch.float32)
    scale = B[0].to(torch.complex64)
    kwargs = dict(shape=(2, 5, 17), B=B, order=[0, 1], reals=1, scale=scale, other=1.0)

    def forbidden(*args):
        pytest.fail("invalid inputs reached the native call")

    monkeypatch.setattr("mrlang._precond._run_within", forbidden)
    for patch in (
        dict(B=B.half()),
        dict(B=B[:2]),
        dict(order=[1, 1]),
        dict(reals=3),
        dict(scale=B[0]),
        dict(rss=B[0].half()),
        dict(rss=B[0, :4]),
        dict(order=[0, 2]),
        dict(shape=(1, 5, 17)),
        dict(B=B.transpose(1, 2)),
    ):
        with pytest.raises(ValueError, match="voxel"):
            WithinVoxels(**(kwargs | patch))


def test_program_records_borrowed_arrays_on_its_launch_stream(monkeypatch):
    stream = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    seen = []

    class Borrower:
        def _record_stream(self, where):
            seen.append(where)

    pool = SimpleNamespace(_kernel_stream=None)
    program = SimpleNamespace(
        device=torch.device("cuda"), steps=[], _kept=[], pool=pool
    )
    for keep in (Borrower(), (object(), Borrower())):
        _native.Program.call(program, None, [0] * 4, 2, -1, -2, keep=keep)
    assert seen == [stream, stream]
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: object())
    with pytest.raises(RuntimeError, match="stream"):
        _native.Program.call(program, None, [0] * 4, 2, -1, -2, keep=Borrower())


def test_native_steps_record_retained_and_per_run_weights(monkeypatch):
    stream = object()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    cached, ephemeral, compiled = (
        Mock(spec=torch.Tensor, is_cuda=True) for _ in range(3)
    )

    def words(device, held):
        held.append(ephemeral)
        return [0] * (_native.MAX_ARGS + 1), 2

    step = SimpleNamespace(weights=[], made=[cached, 17], words=words, op=None, fn=None)
    program = SimpleNamespace(
        device=torch.device("cuda"),
        steps=[],
        _kept=[],
        pool=SimpleNamespace(_kernel_stream=None),
        _through=lambda *a: None,
    )
    _native.Program._kernel(program, step, -1, -2)
    op = object.__new__(_native._composed.Composed)
    whole = object.__new__(_native._composed.Composed)
    whole._held = [compiled]
    op._held = [whole]
    _native.Program.call(program, None, [0] * 4, 2, -1, -2, keep=(op, None))
    for weight in (cached, ephemeral, compiled):
        weight.record_stream.assert_called_once_with(stream)


def test_packed_history_layout_and_conjugate():
    x = torch.randn((7, 43), dtype=torch.complex64)
    packed = _native.halve(x.conj())
    assert packed.numel() == x.numel() + 2
    torch.testing.assert_close(
        _native.unhalve(packed, x.shape), x.conj(), rtol=1e-3, atol=1e-5
    )
    with pytest.raises(ValueError, match="complex64"):
        _native.halve(x.real)
    for bad in (packed[:-1], packed.half()):
        with pytest.raises(ValueError, match="packed"):
            _native.unhalve(bad, x.shape)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_voxel_and_history_borrow_from_producer():
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    shape = (1, 17, 31)
    with torch.cuda.stream(producer):
        x = torch.full(shape, 1 + 2j, dtype=torch.complex64, device="cuda")
        scale = torch.ones(shape[1:], dtype=x.dtype, device=x.device)
        B = torch.ones(shape, dtype=torch.float32, device=x.device)
        M = WithinVoxels(shape, B, [0], 0, scale, 1.0, rss=B[0])
        packed = _native.halve(x)
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        torch.cuda._sleep(10000000)
        out = M._apply_native(x)
        restored = _native.unhalve(packed, shape)
    del M, x, scale, packed
    with torch.cuda.stream(producer):
        for dtype in (torch.complex64, torch.float32, torch.bfloat16):
            scratch = [torch.zeros(shape, dtype=dtype, device="cuda") for _ in range(8)]
            del scratch
    consumer.synchronize()
    expected = torch.full(shape, 1 + 2j, dtype=torch.complex64)
    torch.testing.assert_close(out.cpu(), expected)
    torch.testing.assert_close(restored.cpu(), expected, rtol=1e-3, atol=1e-5)
