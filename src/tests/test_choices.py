"""The choice between ways to run an operator: counted, measured, remembered."""

import json
import os
import pathlib
import subprocess
import sys

import mrlang as mr
import pytest
import torch
from mrlang import _choices, _counts, _wisdom
from mrlang._linop import FFT, Coils, Diagonal, Pad, Sampling, _Compose

HOST = torch.device("cpu")


def spread(*shape, dtype=torch.complex64):
    return torch.ones((), dtype=dtype).expand(shape)


def cartesian(coils, *n):
    shape = (coils, *n)
    C, F = Coils(spread(*shape), n), FFT(shape, axes=range(1, 1 + len(n)))
    S = Sampling(spread(*n, dtype=torch.float32), shape)
    return _Compose([C.H, F.H, S.H, S, F, C])


def zero_filled(coils, *n):
    small, big = (coils, *n), (coils, *(2 * m for m in n))
    C, Z = Coils(spread(*small), n), Pad(small, big, corner=True)
    F = FFT(big, axes=range(1, 1 + len(n)), centred=False)
    D = Diagonal(spread(*big[1:], dtype=torch.float32), big)
    return _Compose([C.H, Z.H, F.H, D, F, Z, C])


def test_the_passes_of_a_plain_kernel():
    """A transform along each axis, a loop before, between and after them,
    and the mask read once for ``M^H M``."""
    coils, n = 2, (8, 16, 4)
    v = coils * 8 * 16 * 4
    found = _counts.plain(cartesian(coils, *n))
    assert [p.library for p in found] == [False, *[True] * 3, False, *[True] * 3, False]
    assert [p.work for p in found if p.library] == [v * 3, v * 4, v * 2] * 2
    assert found[4].moved == 2 * 8 * v + 4 * v
    assert found[0].moved == 8 * (v // coils) + 8 * v + 8 * v


def test_the_passes_of_a_line_kernel():
    """One an axis, but one for the two of the axis where the transforms
    meet; what is known to be zero is neither read nor written."""
    coils, n = 1, (8, 16, 4)
    found = _counts.lines(zero_filled(coils, *n))
    assert len(found) == 5
    v = 8 * 16 * 4
    # Along the first axis: the image and its maps in, twice as many out.
    assert found[0].moved == 8 * v + 8 * 2 * v + 8 * v
    assert found[1].moved == 8 * 2 * v + 8 * 4 * v
    # The middle one: lines of the image's length in and out, the function.
    assert found[2].moved == 2 * 8 * 4 * v + 4 * 8 * v
    assert found[2].work == 2 * (8 * v) * 3
    # Volumes one after the other, the inner passes in slabs.
    assert [p.calls for p in found] == [1, 4, 4, 4, 1]
    assert sum(p.calls for p in _counts.lines(zero_filled(3, *n))) == 3 * 14


def test_a_wave_leaves_lines_out_between_its_transforms():
    """Transforms that do not cancel: axes that are not finished."""
    coils, z, y, x, long = 2, 8, 8, 16, 48
    psf = torch.ones(z, y, long, dtype=torch.complex64)
    maps = torch.ones(coils, z, y, x, dtype=torch.complex64)
    N = mr.Wave(maps, long, psf, mask=torch.ones(z, y, long)).N
    plain, lines = _counts.plain(N), _counts.lines(N)
    assert len(lines) == 5 and sum(p.apart for p in plain) == 4
    assert sum(p.moved for p in lines) < 0.6 * sum(p.moved for p in plain)


def test_calls_against_the_cache():
    """What the fixed size of 160 x 160 stood for: many small calls cost
    launches, one large one falls out of the cache."""
    card = _choices.Machine(4e11, 2e12, 6 * 2**20, 1e13, 1e11, 4e11, 7e-6)

    def seconds(n, frames):
        op = _choices._items(8, frames, 1, (n, n), False, HOST, _choices._spread)
        return 20 // frames * _choices.seconds(_counts.plain(op), card)

    assert seconds(96, 20) < seconds(96, 1)
    assert seconds(256, 20) > seconds(256, 1)


def test_a_new_machine_is_asked_once(tmp_path, monkeypatch):
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "w.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    monkeypatch.setattr(_choices, "_name", lambda kind, index: "nobody knows|1")
    m = _choices.raw(HOST)
    assert m.cache > 0 and m.lines > 0 and m.launch > 0
    monkeypatch.setattr(_choices, "measured", lambda device: pytest.fail("again"))
    monkeypatch.setattr(_wisdom, "_KNOWN", None)  # as another process would
    assert _choices.raw(HOST) == m


def test_close_ways_are_tried_and_remembered(tmp_path, monkeypatch):
    import time

    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "w.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    ways = {"a": lambda: time.sleep(4e-3), "b": lambda: time.sleep(1e-3)}

    def pick(costs, runs=lambda: ways, case=(1,)):
        return _choices.pick("test", case, costs, runs, HOST)

    never = lambda: pytest.fail("not to be tried")  # noqa: E731
    # Far apart: the formula is enough.  Close: they run, and the formula's
    # favourite loses.
    assert pick({"a": 0.1, "b": 0.3}, never) == "a"
    assert pick({"a": 0.1, "b": 0.11}) == "b"
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    assert pick({"a": 0.1, "b": 0.11}, never) == "b"
    (entry,) = json.loads((tmp_path / "w.json").read_text())["winners"].values()
    assert entry["pick"] == "b" and entry["ms"]["a"] > entry["ms"]["b"] > 0.9
    # Another case, and a trial that would take minutes.
    assert pick({"a": 50.0, "b": 51.0}, never, case=(2,)) == "a"
    # Off: nothing is read, tried or written.
    _wisdom.use(False)
    assert pick({"a": 0.1, "b": 0.11}, never) == "a"


def test_wisdom_by_hand(tmp_path, monkeypatch):
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "mine.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    _wisdom.put("winners", "k", {"pick": "x", "what": "this", "ms": {"x": 1.0}})
    assert "this: x" in mr.wisdom.table()
    given = mr.wisdom.save(tmp_path / "given.json")
    mr.wisdom.forget()
    assert not (tmp_path / "mine.json").exists()
    assert _wisdom.get("winners", "k") is None
    assert mr.wisdom.load(given) == 1
    assert _wisdom.get("winners", "k")["pick"] == "x"
    # A damaged file, one of another format and a missing one.
    (tmp_path / "mine.json").write_text('{"format": 1, "winners": {"k"')
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    assert _wisdom.get("winners", "k") is None
    (tmp_path / "mine.json").write_text('{"format": 99, "winners": {"k": {}}}')
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    assert _wisdom.get("winners", "k") is None
    with pytest.raises(FileNotFoundError):
        mr.wisdom.load(tmp_path / "none.json")


def test_processes_write_one_file(tmp_path):
    """Several at once, as the ranks of ``mr.distribute``: nothing is lost."""
    file = tmp_path / "w.json"
    code = (
        "import sys; from mrlang import _wisdom as w\n"
        "for i in range(8): w.put('winners', f'{sys.argv[1]}.{i}', {'pick': 'x'})"
    )
    paths = [str(pathlib.Path(mr.__file__).parents[1]), os.environ.get("PYTHONPATH")]
    env = {
        **os.environ,
        "MRLANG_WISDOM": str(file),
        "PYTHONPATH": os.pathsep.join(p for p in paths if p),
    }
    running = [
        subprocess.Popen([sys.executable, "-c", code, str(k)], env=env)
        for k in range(3)
    ]
    assert [p.wait() for p in running] == [0, 0, 0]
    assert len(json.loads(file.read_text())["winners"]) == 24
    assert os.listdir(tmp_path) == ["w.json"]


def test_a_folder_that_cannot_be_written(tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "file" / "w.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    _wisdom.put("winners", "k", {"pick": "x"})
    assert _wisdom.get("winners", "k")["pick"] == "x"  # for this process


def test_both_kernels_of_an_operator_agree(monkeypatch):
    """The choice is one of speed: the answer is the same."""
    g = torch.Generator().manual_seed(4)
    n, frames = (32, 48), 6
    maps = torch.randn(3, *n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(frames, *n, generator=g) < 0.4).float()
    x = torch.randn(frames, *n, dtype=torch.complex64, generator=g)
    found = []
    for asked in ("0", "1"):
        monkeypatch.setenv("MRLANG_LINES", asked)
        found.append(mr.Sense(maps, mask=mask, basis=(None,)).N(x))
    assert (found[0] - found[1]).norm() < 1e-6 * found[0].norm()


def test_a_scaled_normal_of_coefficients_runs():
    """The number in front is a step of its own, not part of the kernel."""
    g = torch.Generator().manual_seed(5)
    traj = 32 * torch.rand(8, 1, 64, 2, generator=g) - 16
    basis = torch.linalg.qr(torch.randn(8, 3, generator=g))[0].mT.contiguous()
    N = mr.NUFFT(traj, (2, 3, 32, 32), basis=basis).N
    x = torch.randn(N.ishape, dtype=torch.complex64, generator=g)
    wanted = 0.5 * N(x)
    assert ((0.5 * N)(x) - wanted).norm() < 1e-6 * wanted.norm()
