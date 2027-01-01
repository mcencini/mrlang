"""A library kept packed in the repository (tools/pack_library.py)."""

import lzma
import os
import pathlib
import shutil
import subprocess
import warnings

import pytest
from mrlang import _packed, _runtime

NAME = "some_cuda.so"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    folder = tmp_path / "kernels"
    folder.mkdir()
    monkeypatch.setattr(_runtime, "_KERNEL_DIR", folder)
    # Nor those of an installed mrlang-cuda.
    monkeypatch.setattr(_runtime, "_cuda_packages", list)
    monkeypatch.setattr(_packed, "_FOUND", {})
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return folder


def pack(folder, text):
    (folder / f"{NAME}.xz").write_bytes(lzma.compress(text))


def read():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path = _runtime.kernel_path(NAME)
    assert _runtime.card_libraries() == [path]
    return path.read_bytes()


def test_it_is_unpacked_once(folder):
    pack(folder, b"first")
    assert read() == b"first"
    made = (folder / NAME).stat()
    _packed._FOUND.clear()  # another process
    assert read() == b"first" and (folder / NAME).stat().st_ino == made.st_ino


def test_the_processors_libraries_are_unpacked_too(folder):
    """The wheels pack them where they are large (tools/build_wheel.py)."""
    path = folder / _runtime._file("some", "cpu").name
    path.with_name(f"{path.name}.xz").write_bytes(lzma.compress(b"for a processor"))
    _packed._FOUND.clear()
    assert _runtime._file("some", "cpu").read_bytes() == b"for a processor"


@pytest.mark.parametrize("kind", ["cuda", "cpu"])
def test_another_build_is_another_identity(folder, kind):
    """What was timed with a library is not taken for one built since (``_choices``)."""
    identity = _runtime.identity.__wrapped__
    path = folder / (NAME if kind == "cuda" else _runtime._file("some", kind).name)
    seen, page = [], bytes(4096)
    for made in b"first", b"other", page + b"a" + page, page + b"b" + page, b"first":
        path.write_bytes(made)
        seen.append(identity(kind))
    assert seen[0] == seen[4] and len(set(seen)) == 4
    # Packed it is the same library, and one for other devices does not count.
    path.with_name(f"{path.name}.xz").write_bytes(lzma.compress(b"first"))
    path.unlink()
    (folder / {"cuda": "some_cpu.so.txt", "cpu": NAME}[kind]).write_bytes(b"else")
    _packed._FOUND.clear()
    assert identity(kind) == seen[0]


def test_an_old_library_with_a_newer_time_is_not_used(folder, monkeypatch):
    """A folder copied with ``cp -r`` before the packed library was."""
    pack(folder, b"first")
    assert read() == b"first"
    copy = folder.with_name("copy")
    shutil.copytree(folder, copy, copy_function=shutil.copyfile)
    pack(copy, b"other")
    past = (copy / NAME).stat().st_mtime - 1000
    os.utime(copy / f"{NAME}.xz", (past, past))
    monkeypatch.setattr(_runtime, "_KERNEL_DIR", copy)
    assert read() == b"other"
    # And one copied after it was unpacked is used as it is.
    again = folder.with_name("again")
    shutil.copytree(copy, again, copy_function=shutil.copyfile)
    monkeypatch.setattr(_runtime, "_KERNEL_DIR", again)
    made = (again / NAME).stat().st_ino
    assert read() == b"other" and (again / NAME).stat().st_ino == made
    # Its bytes are read once for that, not by every process.
    _packed._FOUND.clear()
    hashed, real = [], _packed._hash
    monkeypatch.setattr(_packed, "_hash", lambda p: hashed.append(p.name) or real(p))
    assert read() == b"other" and set(hashed) == {f"{NAME}.xz"}


def test_a_process_that_has_it_loaded_keeps_it(folder):
    pack(folder, b"first")
    read()
    with (folder / NAME).open("rb") as loaded:
        pack(folder, b"later")
        assert read() == b"later" and loaded.read() == b"first"


def test_a_library_of_unknown_origin_is_put_aside(folder):
    pack(folder, b"packed")
    (folder / NAME).write_bytes(b"from somewhere")
    with pytest.warns(RuntimeWarning, match="is not used"):
        assert _runtime.kernel_path(NAME).read_bytes() == b"packed"
    assert (folder / f"{NAME}.unknown").read_bytes() == b"from somewhere"
    # The same bytes without a note are only noted.
    (folder / f"{NAME}.from").unlink()
    _packed._FOUND.clear()
    assert read() == b"packed"


def test_a_library_built_here_is_used_until_another_is_packed(folder):
    pack(folder, b"packed")
    (folder / NAME).write_bytes(b"built here")
    _packed.belongs(folder / NAME)
    assert read() == b"built here"
    pack(folder, b"packed later")
    assert read() == b"packed later"


def test_a_folder_that_cannot_be_written(folder, monkeypatch):
    pack(folder, b"library")
    (folder / NAME).write_bytes(b"an older one")
    replace, cache = os.replace, folder.with_name("cache")

    def refused(source, target):
        if folder in target.parents:
            raise PermissionError(target)
        replace(source, target)

    monkeypatch.setattr(os, "replace", refused)
    assert read() == b"library" and cache in _runtime.kernel_path(NAME).parents
    assert {p.name for p in folder.iterdir()} == {NAME, f"{NAME}.xz"}


def test_where_nothing_can_be_written_the_old_one_is_not_used(folder, monkeypatch):
    pack(folder, b"library")
    (folder / NAME).write_bytes(b"an older one")

    def refused(source, target):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", refused)
    with pytest.warns(RuntimeWarning, match="No space left"):
        assert not _runtime.kernel_path(NAME).is_file()
    with pytest.warns(RuntimeWarning):
        assert _runtime.card_libraries() == []


def test_no_kernel_asks_for_a_newer_card_than_it_is_written_for(monkeypatch):
    """Kernels are shipped as text for the oldest cards. nvcc copies what stands in an
    ``asm`` without a look, and a driver refuses the whole file for one instruction."""
    tools = pathlib.Path(__file__).resolve().parents[2] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    build_lines = pytest.importorskip("build_lines")
    old = b".target sm_60\n ld.relaxed.gpu.global.v2.f32 {a, b}, [c];"
    assert build_lines.too_new(old) == "ld.relaxed.gpu.global.v2.f32"
    assert not build_lines.too_new(old.replace(b"sm_60", b"sm_70"))
    # Installed cards live in two separate distributions. Checking only
    # mrlang/_kernels silently misses every shipped CUDA library.
    for path in _runtime.card_libraries():
        assert not build_lines.too_new(path.read_bytes()), path.name


def test_windows_is_told_all_that_line_kernels_call(monkeypatch):
    """A DLL has no undefined symbols: what the kernels call in the runtime is named
    where they are linked, and one name less is a library that is not built."""
    tools = pathlib.Path(__file__).resolve().parents[2] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    build_lines = pytest.importorskip("build_lines")
    nm = shutil.which("nm")
    built = [*_runtime._KERNEL_DIR.glob("lines_cpu_*.so")]
    if not nm or not built:
        pytest.skip("needs nm and the line kernels of a processor")
    run = subprocess.run(
        [nm, "-D", "--undefined-only", str(built[0])], capture_output=True, text=True
    )
    called = {word for word in run.stdout.split() if word.startswith("mrlang_")}
    assert called and called <= set(build_lines.runtime_calls())


def test_who_has_a_generated_kernel(monkeypatch, tmp_path):
    """Processors have a way of their own for some headers and leave the plain passes
    out; a card has all but the maps made for a processor and its planes of places."""
    tools = pathlib.Path(__file__).resolve().parents[2] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    build_lines = pytest.importorskip("build_lines")

    def kernel(text, form=""):
        unit = tmp_path / f"{len(list(tmp_path.iterdir()))}.cu"
        unit.write_text(text)
        unit.with_suffix(".mlir").write_text(form)
        return unit

    names = "fold", "turns", "columns", "made", "series", "lined"
    own = [kernel(f'#include "{n}.cuh"') for n in names]
    assert all(map(build_lines.for_processors, own))
    assert not build_lines.for_processors(kernel('#include "lines.cuh"'))
    assert build_lines.for_cards(own) == own
    made = kernel('#include "made.cuh"\nMade maps;')
    kept = [kernel(f'#include "{n}.cuh"\nMade maps;') for n in ("columns", "lined")]
    assert build_lines.for_cards([made, *kept, kernel("fold_planes(")]) == kept


@pytest.mark.skipif(shutil.which("nm") is None, reason="needs nm")
def test_a_process_shares_nothing_of_our_c_plus_plus_library():
    """A symbol marked unique is one for a whole process, however a library is opened:
    NVIDIA's cuDNN took those of ours and crashed."""
    folder = pathlib.Path(_runtime._KERNEL_DIR)
    cpu = {p.name.removesuffix(".xz") for p in folder.glob("*_cpu*.so*")}
    libraries = [_packed.unpacked(folder / n) for n in sorted(cpu) if n.endswith(".so")]
    libraries += _runtime.card_libraries()
    if not libraries:
        pytest.skip("no libraries of ELF here")
    for path in libraries:
        read = ["nm", "-D", "--defined-only", str(path)]
        done = subprocess.run(read, capture_output=True, text=True, check=True)
        names = [line.split() for line in done.stdout.splitlines()]
        shared = [name for _, kind, name in names if kind == "u"]
        assert not [name for name in shared if "mrlang" not in name], path.name


def test_release_check_covers_all_fast_signatures(monkeypatch):
    tools = pathlib.Path(__file__).resolve().parents[2] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    build_lines = pytest.importorskip("build_lines")
    check = pytest.importorskip("check_precision_cuda")
    assert sorted(check.fast_forms()) == sorted(build_lines.FAST)
