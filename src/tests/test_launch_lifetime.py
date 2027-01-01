"""Allocator lifetime and ordering at the packed generated launch boundary."""

import contextlib
import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import mrlang as mr
import pytest
import torch
from mrlang import _call, _stream


def test_native_launch_records_on_each_replay_and_unwinds_on_failure():
    module = _call.extension()
    if module is None or not hasattr(module.Launch, "borrow"):
        pytest.skip("rebuild the call extension for the launch hook")
    x = torch.arange(7, dtype=torch.float32).to(torch.complex64)
    words = _call.blank(x.shape)

    @ctypes.CFUNCTYPE(None, *([ctypes.c_int64] * (2 * len(words))))
    def copy(*args):
        ctypes.memmove(args[len(words)], args[0], x.numel() * x.element_size())

    launch = _call.launch(
        [(copy, words * 2, len(words), x.shape)], x.shape, x.dtype, x.device
    )
    events = []

    def before(source, out):
        events.append(("begin", source, out))
        return lambda result: events.append(("end", result))

    launch.borrow(before)
    attempt = _call.ready(launch, [], None, _stream._SETTINGS, _stream._SOLVE)
    assert attempt(x[:3]) is None and not events
    out = torch.empty_like(x)
    for result in (launch.run(x, out, False, False), launch.attempt(x), attempt(x)):
        torch.testing.assert_close(result, x)
    assert events[0][2] is out and events[1][1] is out
    assert len(events) == 6
    with pytest.raises(AttributeError):
        launch.run(object(), None, False, False)
    assert events[-1] == ("end", None)
    with pytest.raises(RuntimeError, match="bound"):
        launch.borrow(before)


@pytest.mark.parametrize("line,fail", [(False, False), (False, True), (True, False)])
def test_stream_handoff_on_foreign_device(monkeypatch, line, fail):
    device = torch.device("cuda:1")
    caller = SimpleNamespace(cuda_stream=27, wait_stream=Mock())
    default = SimpleNamespace(cuda_stream=0, wait_stream=Mock())
    active = []

    @contextlib.contextmanager
    def entered(value):
        active.append(value)
        try:
            yield
        finally:
            assert active.pop() is value

    monkeypatch.setattr(_call, "current_card", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device", entered)
    monkeypatch.setattr(torch.cuda, "stream", entered)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: caller)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda dev: default)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    x, w, out = (Mock(spec=torch.Tensor, is_cuda=True, device=device) for _ in range(3))

    def invoke(fn, given, kind):
        assert active == ([device] if line else [device, default])
        if fail:
            raise RuntimeError("launch failed")

    monkeypatch.setattr(_call, "_invoke", invoke)
    fn = (
        SimpleNamespace(lines=SimpleNamespace(plain=None, other=None))
        if line
        else object()
    )
    with (
        pytest.raises(RuntimeError, match="launch failed")
        if fail
        else contextlib.nullcontext()
    ):
        _call.call(fn, x, w, out, kind="cuda")
    assert not active
    for tensor in (x, w, out):
        tensor.record_stream.assert_called_once_with(caller if line else default)
    if line:
        caller.wait_stream.assert_not_called()
        default.wait_stream.assert_not_called()
    else:
        caller.wait_stream.assert_called_once_with(default)
        default.wait_stream.assert_called_once_with(caller)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("composed", ["0", "1"])
def test_side_stream_replay_after_releasing_input_and_weights(monkeypatch, composed):
    monkeypatch.setenv("MRLANG_COMPOSED", composed)
    producer, caller = torch.cuda.Stream(), torch.cuda.Stream()
    shape = (37, 53)
    x = torch.randn(shape, dtype=torch.complex64)
    weights = torch.randn(shape, dtype=torch.complex64)
    with torch.cuda.stream(producer):
        given = x.cuda()
        op = mr.Diagonal(weights.cuda(), shape)
        op(given)
    caller.wait_stream(producer)
    with torch.cuda.stream(caller):
        torch.cuda._sleep(10000000)
        given.mul_(2)
        y = op(given)
        answer = y + 1
    del op, given, y
    with torch.cuda.stream(producer):
        scratch = [
            torch.zeros(shape, dtype=torch.complex64, device="cuda") for _ in range(12)
        ]
        del scratch
    caller.synchronize()
    torch.testing.assert_close(answer.cpu(), 2 * x * weights + 1, rtol=2e-6, atol=2e-6)
