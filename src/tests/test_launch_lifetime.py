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


def test_solver_marks_only_steps_requiring_the_default_stream(monkeypatch):
    from mrlang import _native

    queue = SimpleNamespace(cuda_stream=7)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: queue)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    library = SimpleNamespace()
    monkeypatch.setattr(_native, "solver_library", lambda *a: library)
    pool = SimpleNamespace(dtype=torch.complex64, _kernel_stream=None)
    plan = SimpleNamespace(pool=pool, device=torch.device("cuda:0"), _kept=[], steps=[])

    def submit(driver):
        _native.Program.call(plan, None, [0] * 4, 2, -1, -2, driver=driver)
        return plan.steps[-1].how

    assert submit(False) == 0
    with pytest.raises(RuntimeError, match="rebuild"):
        submit(True)
    library.mrlang_cuda_solver_orders_driver = lambda: 1
    assert submit(True) == _native.DEFAULT_STREAM
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="capture"):
        submit(True)
    queue.cuda_stream = 0
    assert submit(True) == 0


def test_native_solver_event_protocol(tmp_path):
    """Trace device API calls, including errors after a partially submitted kernel."""
    import pathlib
    import runpy
    import shutil

    if not (shutil.which("c++") or shutil.which("g++")):
        pytest.skip("needs a C++ compiler")
    diagnostics = (
        pathlib.Path(__file__).resolve().parents[2] / "verification" / "diagnostics"
    )
    probe = runpy.run_path(str(diagnostics / "check_solver_order.py"))
    assert len(list(probe["native"](tmp_path))) == 768
    assert len(list(probe["direct"]())) == 64


@pytest.mark.parametrize("private_cpp", [False, True])
def test_foreign_exception_restores_gil_and_launch_guard(tmp_path, private_cpp):
    import shutil
    import subprocess
    import sys

    cxx = shutil.which("c++") or shutil.which("g++")
    module = _call.extension()
    if (
        sys.platform != "linux"
        or cxx is None
        or module is None
        or not hasattr(module.Launch, "borrow")
    ):
        pytest.skip("requires a Linux C++ compiler and rebuilt call extension")
    source = tmp_path / "fail.cpp"
    library = tmp_path / "libfail.so"
    source.write_text(
        """
#include <cstdint>
#include <stdexcept>
using I = int64_t;
extern "C" void fail(I,I,I,I,I, I,I,I,I,I) {
  throw std::runtime_error("generated kernel failed after enqueue");
}
"""
    )
    flags = (
        ["-static-libstdc++", "-shared-libgcc", "-Wl,--exclude-libs,ALL"]
        if private_cpp
        else []
    )
    subprocess.run(
        [cxx, "-std=c++17", "-fPIC", "-shared", *flags, source, "-o", library],
        check=True,
    )
    fn = ctypes.CDLL(str(library)).fail
    x = torch.ones(7, dtype=torch.complex64)
    words = _call.blank(x.shape)
    launch = _call.launch(
        [(fn, words * 2, len(words), x.shape)], x.shape, x.dtype, x.device
    )
    events = []

    def finish(result):
        events.append(result)
        raise ValueError("cleanup failed as well")

    launch.borrow(lambda given, out: finish)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="failed after enqueue"):
            launch.run(x, None, False, False)
    assert events == [None, None]
    with pytest.raises(RuntimeError, match="failed after enqueue"):
        _call.call(fn, x, x, kind="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_side_stream_native_cg(monkeypatch):
    monkeypatch.setenv("MRLANG_COMPOSED", "0")
    shape = (23, 37)
    w = torch.rand(shape, dtype=torch.float32) + 1
    b = torch.randn(shape, dtype=torch.complex64)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        normal = mr.Diagonal(w.cuda(), shape)
        rhs = b.cuda()
        torch.cuda._sleep(10000000)
        rhs.mul_(2)
        result = mr.cg(normal, rhs, lam=0.25, iters=24, tol=1.0e-6)
    stream.synchronize()
    torch.testing.assert_close(
        result.cpu(), 2 * b / (w + 0.25), atol=2.0e-5, rtol=2.0e-5
    )


def test_packed_few_keeps_nested_arrays(monkeypatch):
    from mrlang import _composed

    weight = Mock(spec=torch.Tensor, is_cuda=True)
    whole = object.__new__(_composed.Composed)
    whole._held = [weight, None]
    plan = object.__new__(_composed.Few)
    plan.ishape = plan.oshape = (4, 7)
    plan._held = [whole]
    plan._sorts = []
    plan._lib = SimpleNamespace()
    plan._passes = SimpleNamespace(at=42)
    plan._size = 1
    monkeypatch.setattr(_call, "extension", lambda: object())
    monkeypatch.setattr(_call, "passes_launch", lambda *a, owners: tuple(owners))
    assert plan.launch_of(torch.device("cuda:1")) == (weight,)


def test_native_ready_excludes_temporary_bindings():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, RLock

    from mrlang import _composed

    module = _call.extension()
    if module is None or not hasattr(module.Launch, "borrow"):
        pytest.skip("rebuild the call extension for the launch hook")
    x = torch.ones(5, dtype=torch.complex64)
    locked, encountered = RLock(), Event()

    class Binding:
        def acquire(self):
            encountered.set()
            return locked.acquire()

        def release(self):
            locked.release()

    plan = object.__new__(_composed.Composed)
    plan.ishape = plan.oshape = x.shape
    plan._sorts = []
    seen = []

    @ctypes.CFUNCTYPE(ctypes.c_int, *([ctypes.c_int64] * 5))
    def run(start, _, handle, end, _out):
        if start and end:  # skip the planning query with null operands
            seen.append((handle, locked._is_owned()))
        return 0

    plan._lib = SimpleNamespace(
        mrlang_lines_any_call=run, mrlang_lines_any_drop=lambda *_: None
    )
    plan._passes = _composed._Passes(plan._lib, 42)
    plan._passes.binding = Binding()
    launch = plan.launch_of(x.device)
    ready = _call.ready(launch, [], None, _stream._SETTINGS, _stream._SOLVE)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with locked:
            job = pool.submit(ready, x)
            assert encountered.wait(5)
            assert not seen
        assert job.result().shape == x.shape
    assert seen == [(42, True)]
