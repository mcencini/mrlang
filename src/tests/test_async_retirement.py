"""Replay checkpoint dependencies without a driver, then with the CUDA allocator."""

import contextlib

import pytest
import torch

from mrlang import _stream


@pytest.mark.parametrize("room", [False, True])
@pytest.mark.parametrize("how", ["fetch", "prefetch", "discard"])
def test_copy_edges(room, how, monkeypatch):
    # A queue knows only operations that precede it in the stream DAG.
    class Queue:
        def __init__(self):
            self.known = set()

        def wait_stream(self, other):
            self.known.update(other.known)

        def record_event(self):
            return Event(self)

        def wait_event(self, event):
            self.known.update(event.done)

    class Event:
        def __init__(self, queue):
            self.done = queue.known.copy()

        def query(self):
            return self.done <= retired

        def synchronize(self):
            retired.update(self.done)

    class Buffer:
        is_cuda, shape, dtype = True, (32,), torch.float32
        device = torch.device("cuda:0")

        def __init__(self, address):
            self.address, self.uses = address, set()

        def data_ptr(self):
            return self.address

        def untyped_storage(self):
            return Buffer(self.address // 256 * 256)

        def record_stream(self, other):
            self.uses.add(other)

        def copy_(self, source, non_blocking):
            assert non_blocking
            if source is original:
                assert "written" in current.known
                current.known.add("offloaded")
            else:
                assert "offloaded" in current.known
                current.known.add("reloaded")
            return self

        def to(self, device, non_blocking, copy):
            assert copy
            return Buffer(1024).copy_(self, non_blocking)

    @contextlib.contextmanager
    def stream(queue):
        nonlocal current
        previous, current = current, queue
        try:
            yield
        finally:
            current = previous

    producer, copies, allocate, consumer = Queue(), Queue(), Queue(), Queue()
    current, retired = producer, set()
    original = Buffer(516)
    monkeypatch.setattr(_stream, "_COPIES", {original.device: copies})
    monkeypatch.setattr(_stream, "_LEAVING", {})
    monkeypatch.setattr(_stream, "_roomy", lambda *_: room)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: current)
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch, "empty", lambda *a, **k: Buffer(768))
    producer.known.add("written")
    held = _stream.aside(original, _stream._LARGE)
    assert (copies in original.uses) == room
    assert _stream.leaving(Buffer(520))
    assert not _stream.leaving(Buffer(1024))

    if how == "fetch":
        with stream(consumer):
            _stream.fetched(held, original.device)
    else:
        with stream(allocate):
            early = _stream.Early(held, original.device)
        if how == "discard":
            del early
            assert "reloaded" in retired
            assert not _stream.leaving(original)
            return
        with stream(consumer):
            result = early.take()
            assert consumer in result.uses
        del early
    assert "reloaded" in consumer.known
    assert not retired
    retired.update(consumer.known)
    assert not _stream.leaving(original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA streams")
@pytest.mark.parametrize("room", [False, True])
@pytest.mark.parametrize("early", [False, True])
def test_allocator_reuse(room, early, monkeypatch):
    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setattr(_stream, "_roomy", lambda *_: room)
    monkeypatch.setattr(_stream, "_COPIES", {})
    monkeypatch.setattr(_stream, "_LEAVING", {})
    create, allocate, consume = [torch.cuda.Stream(device) for _ in range(3)]
    with torch.cuda.stream(create):
        original = torch.arange(131073, device=device, dtype=torch.float32)
        held = _stream.aside(original, _stream._LARGE)
        assert held is not None
        del original
        torch.zeros(131073, device=device)
    if early:
        with torch.cuda.stream(allocate):
            start = _stream.Early(held, device)
    with torch.cuda.stream(consume):
        result = start.take() if early else _stream.fetched(held, device)
        if early:
            del start
        saved = result.clone()
        del result
    with torch.cuda.stream(allocate):
        torch.full((131073,), -1.0, device=device)
    consume.synchronize()
    assert torch.equal(saved.cpu(), torch.arange(131073, dtype=torch.float32))
