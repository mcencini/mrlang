"""Where a card's libraries are found: beside the package, or in mrlang-cuda's."""

import lzma

import pytest
from mrlang import _runtime


@pytest.fixture
def bare(tmp_path, monkeypatch):
    """mrlang without card libraries, and no mrlang-cuda installed."""
    monkeypatch.delenv("MRLANG_KERNELS", raising=False)
    monkeypatch.setattr(_runtime, "_KERNEL_DIR", tmp_path / "own")
    monkeypatch.setattr(_runtime, "_cuda_packages", lambda: ())
    monkeypatch.setattr(_runtime, "_RUNTIMES", {})
    return tmp_path


def test_a_missing_card_runtime_says_what_to_install(bare, monkeypatch):
    monkeypatch.setattr(_runtime.sys, "platform", "linux")
    monkeypatch.setattr(_runtime.platform, "machine", lambda: "x86_64")
    with pytest.raises(RuntimeError, match=r"pip install mrlang\[cuda\]"):
        _runtime.runtime("cuda")
    assert _runtime.card_libraries() == []
    monkeypatch.setattr(_runtime.sys, "platform", "win32")
    assert "Linux x86-64 only" in _runtime.card_hint("cuda")
    assert _runtime.card_hint("cpu") == ""


def test_card_libraries_are_found_in_their_packages(bare, monkeypatch):
    theirs, lines = bare / "theirs", bare / "lines"
    for folder, name in ((theirs, "runtime_cuda.so"), (lines, "lines_cuda.so")):
        folder.mkdir()
        (folder / name).touch()
    monkeypatch.setattr(_runtime, "_cuda_packages", lambda: (theirs, lines))
    assert _runtime.kernel_path("runtime_cuda.so") == theirs / "runtime_cuda.so"
    assert _runtime.kernel_path("lines_cuda.so") == lines / "lines_cuda.so"
    both = {theirs / "runtime_cuda.so", lines / "lines_cuda.so"}
    assert set(_runtime.card_libraries()) == both
    # One beside the package comes first, and CPU libraries are only there.
    own = bare / "own"
    own.mkdir()
    (own / "runtime_cuda.so").touch()
    assert _runtime.kernel_path("runtime_cuda.so") == own / "runtime_cuda.so"
    assert _runtime.kernel_path("lines_cpu_x.so") == own / "lines_cpu_x.so"


def test_a_packed_library_in_a_package(bare, monkeypatch):
    """The wheel holds lines_cuda.so.xz; the library is made at first use."""
    lines = bare / "lines"
    lines.mkdir()
    (lines / "lines_cuda.so.xz").write_bytes(lzma.compress(b"kernels"))
    monkeypatch.setattr(_runtime, "_cuda_packages", lambda: (lines,))
    assert set(_runtime.card_libraries()) == {lines / "lines_cuda.so"}
    assert _runtime.kernel_path("lines_cuda.so").read_bytes() == b"kernels"
