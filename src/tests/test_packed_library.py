"""A library kept packed in the repository (tools/pack_library.py)."""

import lzma
import os

from mrlang import _runtime


def test_it_is_unpacked_once_and_again_when_it_is_newer(tmp_path, monkeypatch):
    monkeypatch.setattr(_runtime, "_KERNEL_DIR", tmp_path)
    packed, name = tmp_path / "some_cuda.so.xz", "some_cuda.so"
    packed.write_bytes(lzma.compress(b"first"))
    path = _runtime.kernel_path(name)
    assert path == tmp_path / name and path.read_bytes() == b"first"
    path.write_bytes(b"built here")
    assert _runtime.kernel_path(name).read_bytes() == b"built here"
    packed.write_bytes(lzma.compress(b"second"))
    later = path.stat().st_mtime + 5
    os.utime(packed, (later, later))
    assert _runtime.kernel_path(name).read_bytes() == b"second"
    assert _runtime.card_libraries() == [path]


def test_a_folder_that_cannot_be_written(tmp_path, monkeypatch):
    kernels, cache = tmp_path / "kernels", tmp_path / "cache"
    kernels.mkdir()
    (kernels / "some_cuda.so.xz").write_bytes(lzma.compress(b"library"))
    monkeypatch.setattr(_runtime, "_KERNEL_DIR", kernels)
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    replace = os.replace

    def refused(source, target):
        if kernels in target.parents:
            raise PermissionError(target)
        replace(source, target)

    monkeypatch.setattr(os, "replace", refused)
    path = _runtime.kernel_path("some_cuda.so")
    assert cache in path.parents and path.read_bytes() == b"library"
    assert _runtime.kernel_path("some_cuda.so") == path
    assert [p.name for p in kernels.iterdir()] == ["some_cuda.so.xz"]
