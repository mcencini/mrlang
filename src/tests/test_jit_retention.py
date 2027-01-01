"""Bounded cache publication must not evict an in-flight load."""

import concurrent.futures
import threading
from types import SimpleNamespace

import pytest
from mrlang import _runtime as rt


@pytest.mark.parametrize("limit", [0, 1])
def test_concurrent_publication(tmp_path, monkeypatch, limit):
    barrier = threading.Barrier(4)
    monkeypatch.setenv("MRLANG_CACHE", str(tmp_path))
    monkeypatch.setenv("MRLANG_CACHE_KERNELS", str(limit))
    monkeypatch.setattr(rt, "_JIT", {})
    monkeypatch.setattr(rt, "_JIT_COMPILES", 0)
    monkeypatch.setattr(rt, "_SUFFIX", ".so")
    monkeypatch.setattr(rt, "cpu_level", lambda: "test")

    def build(forms, kind, output, levels):
        name = rt.symbol(*forms[0])
        rt.leveled(output, levels[0]).write_text(name)
        # Multiple threads building the same form may finish together.
        barrier.wait(timeout=10)

    def load(path):
        name = rt.pathlib.Path(path).read_text()
        return SimpleNamespace(**{name: name})

    monkeypatch.setattr(rt, "build_library", build)
    monkeypatch.setattr(rt, "ctypes", SimpleNamespace(CDLL=load))
    forms = ["alpha", "beta", "alpha", "gamma"]
    with concurrent.futures.ThreadPoolExecutor(4) as threads:
        actual = list(threads.map(lambda text: rt._jit(text, True, "cpu"), forms))
    assert actual == [rt.symbol(text, True) for text in forms]
    assert len(list(tmp_path.glob("mrlang_k_*.so"))) == limit
    assert rt._jit("alpha", True, "cpu") == actual[0]
    assert rt._JIT_COMPILES == 4


def test_cache_entry_disappears_during_pruning(tmp_path, monkeypatch):
    old = tmp_path / "old"
    monkeypatch.setattr(type(tmp_path), "glob", lambda self, pattern: iter([old]))
    rt._trim_jit(tmp_path, 0)
