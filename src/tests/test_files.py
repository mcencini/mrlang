"""Series of frames from a file to a file, in the memory of a few frames."""

import math
import subprocess
import sys

import mrlang as mr
import numpy as np
import pytest
import torch

SHAPE, COILS, FRAMES = (4, 16, 12), 6, 11


def _scan():
    g = torch.Generator().manual_seed(5)
    maps = torch.randn(COILS, *SHAPE, dtype=torch.complex64, generator=g)
    maps /= maps.abs().square().sum(0).sqrt()
    mask = torch.zeros(4, 16, 1)
    mask[:, ::2] = 1
    A = mr.Sense(maps, mask=mask)
    x = torch.randn(FRAMES, *SHAPE, dtype=torch.complex64, generator=g)
    return A, A(x)


@pytest.mark.parametrize("together", [None, 1, 4, 100])
@pytest.mark.parametrize("source", ["tensor", "mapped tensor", "array", "npy"])
def test_a_series_is_its_frames(source, together, tmp_path):
    A, y = _scan()
    want = torch.stack([mr.cg(A.N, A.H(v), lam=0.1, iters=5) for v in y])
    given = y
    if source == "mapped tensor":
        name = str(tmp_path / "y.bin")
        given = torch.from_file(name, True, y.numel(), dtype=y.dtype).view(y.shape)
        given.copy_(y)
    elif source == "array":
        given = y.numpy()
    elif source == "npy":
        np.save(tmp_path / "y.npy", y.numpy())
        given = np.load(tmp_path / "y.npy", mmap_mode="r")

    def solve(b):
        return mr.cg(A.N, b, lam=0.1, iters=5)

    how = {"together": together}
    assert torch.equal(mr.series(solve, given, prepare=A.H, **how), want)
    assert torch.equal(mr.series(lambda y: solve(A.H(y)), given, **how), want)
    mr.series(solve, given, tmp_path / "x.npy", prepare=A.H, **how)
    assert np.array_equal(np.load(tmp_path / "x.npy"), want.numpy())
    out = torch.zeros_like(want)
    assert mr.series(solve, given, out, prepare=A.H, **how) is out
    assert torch.equal(out, want) and torch.equal(torch.as_tensor(np.asarray(given)), y)


@pytest.mark.parametrize("together", [1, 3])
@pytest.mark.parametrize("prepare", [None, lambda y: y, lambda y: y[1:]])
def test_answers_that_look_into_the_frames(prepare, together, tmp_path):
    """The frames' arrays are used again, and not before they are written."""
    _, y = _scan()
    np.save(tmp_path / "y.npy", y.numpy())
    given = np.load(tmp_path / "y.npy", mmap_mode="r")
    got = mr.series(lambda b: b, given, prepare=prepare, together=together)
    assert torch.equal(got, y if prepare is None else torch.stack([*map(prepare, y)]))


def test_a_part_of_a_file(tmp_path):
    """Frames that begin anywhere, every second one, and in Fortran's order."""
    y = torch.randn(9, 5, 7001, dtype=torch.complex64)
    with open(tmp_path / "y.bin", "wb") as f:
        f.write(b"header.." * 20001 + y.numpy().tobytes())
    given = np.memmap(tmp_path / "y.bin", "c8", "r", 8 * 20001, tuple(y.shape))
    for part in (slice(None), slice(3, 8), slice(None, None, 2)):
        assert torch.equal(mr.series(lambda b: b + 0, given[part]), y[part])
    assert torch.equal(mr.series(lambda b: b + 0, given[:, 1:3]), y[:, 1:3])
    assert torch.equal(mr.series(lambda b: b + 0, given[:, :, ::3]), y[:, :, ::3])
    np.save(tmp_path / "y.npy", np.asfortranarray(y.numpy()))
    turned = np.load(tmp_path / "y.npy", mmap_mode="r")
    assert torch.equal(mr.series(lambda b: b + 0, turned), y)
    own = np.load(tmp_path / "y.npy", mmap_mode="c")
    own[2] = 7  # not in the file
    assert torch.equal(mr.series(lambda b: b + 0, own), torch.tensor(np.array(own)))


def test_datasets_of_h5py(tmp_path):
    h5py = pytest.importorskip("h5py")
    A, y = _scan()
    with h5py.File(tmp_path / "scan.h5", "w") as f:
        f["y"] = y.numpy()
        out = f.create_dataset("x", (FRAMES, *SHAPE), "c8")
        mr.series(A.H, f["y"], out)
        assert np.array_equal(out[()], A.H(y).numpy())


def test_mistakes_are_named(tmp_path):
    A, y = _scan()
    with pytest.raises(ValueError, match="at least one frame"):
        mr.series(A.H, y[:0])
    with pytest.raises(ValueError, match="at least 1"):
        mr.series(A.H, y, together=0)
    with pytest.raises(ValueError, match="an image for every frame"):
        mr.series(lambda y: y[:0], y)
    with pytest.raises(ValueError, match="the images are"):
        mr.series(A.H, y, torch.zeros(FRAMES + 1, *SHAPE, dtype=y.dtype))

    class Broken:
        def __len__(self):
            return 3

        def __getitem__(self, i):
            if i == 2:
                raise OSError("the disk is gone")
            return y[i]

    with pytest.raises(OSError, match="the disk is gone"):
        mr.series(A.H, Broken())


_LONG = """
import sys, numpy as np, torch, mrlang as mr
shape, count, name = (8, 64, 64), int(sys.argv[1]), sys.argv[2]
maps = torch.ones(8, *shape, dtype=torch.complex64)
A = mr.Sense(maps, mask=torch.ones(8, 64, 1))
y = np.lib.format.open_memmap(name + "y.npy", "w+", "c8", (count, 8, *shape))
del y
y = np.load(name + "y.npy", mmap_mode="r")
def run(y):
    mr.series(lambda b: mr.cg(A.N, b + 1, iters=3), y, name + "x.npy", prepare=A.H)
run(y[:4])
open("/proc/self/clear_refs", "w").write("5")
def status(key):
    line = next(l for l in open("/proc/self/status") if key in l)
    return int(line.split()[1])
before = status("VmRSS")
run(y)
print((status("VmHWM") - before) // 1024)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
def test_the_memory_does_not_grow_with_the_series(tmp_path):
    """2 MiB of data a frame: 400 MiB in all, and the images 50."""
    peaks = [
        int(
            subprocess.run(
                [sys.executable, "-c", _LONG, str(count), str(tmp_path / f"{count}")],
                capture_output=True,
                check=True,
                text=True,
            ).stdout
        )
        for count in (20, 200)
    ]
    assert peaks[1] < peaks[0] + 12 and peaks[1] < 60, peaks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize("together", [1, 4])
@pytest.mark.parametrize("ahead", [0.0, 1.0])
@pytest.mark.parametrize("source", ["tensor", "npy"])
def test_a_card_is_brought_the_next_frame_while_it_computes(
    source, ahead, together, tmp_path, monkeypatch
):
    from mrlang import _files

    monkeypatch.setattr(_files, "_AHEAD", ahead)
    A, y = _scan()
    want = torch.stack([A.H(v) for v in y])
    B = mr.Sense(A._factors()[-1].weights.cuda(), mask=torch.ones(4, 16, 1).cuda())
    given = y
    if source == "npy":
        np.save(tmp_path / "y.npy", y.numpy())
        given = np.load(tmp_path / "y.npy", mmap_mode="r")
    out = mr.series(
        B.H, given, prepare=lambda v: v * 1, together=together, device="cuda"
    )
    assert out.device.type == "cpu"
    assert float((out - want).norm() / want.norm()) < 1e-6


def _on_the_grid(way):
    """An operator from k-space on the whole grid, and frames for it."""
    g = torch.Generator().manual_seed(9)
    shape = (4, 24, 20)
    maps = torch.randn(4, *shape, dtype=torch.complex64, generator=g)
    k = torch.randn(3, 4, *shape, dtype=torch.complex64, generator=g)
    mask = torch.zeros(shape)
    if way == "slice grappa":
        mask, k = torch.zeros(24, 20), k[:, :, 0].contiguous()
        mask[1::2] = 1
        phase = torch.exp(1j * torch.arange(4)[:, None] * torch.arange(24) * torch.pi)
        single = torch.randn(4, *shape, dtype=torch.complex64, generator=g)
        S = mr.SliceGrappa(single, phase, mask, (3, 3))
        C = mr.Coils(maps, shape)
        return C.H @ mr.FFT(S.oshape, axes=(2, 3)).H @ S, k
    for z in range(4):
        mask[z, 2 * (z % 2) :: 4] = 1
    if way == "a pattern without a rule":
        mask = (torch.rand(4, 24, 1, generator=g) < 0.4).float()
    if way == "sense" or "rule" in way:
        return mr.Sense(maps, mask=mask[:, :, :1]).H, k
    G = mr.Grappa(k[0], mask, (3, 5, 3))
    return mr.Coils(maps, shape).H @ mr.FFT(k[0].shape, axes=(1, 2, 3)).H @ G, k


def _lines_read(monkeypatch):
    from mrlang import _files

    shapes, read = [], _files._Frames.read
    monkeypatch.setattr(_files, "_WHOLE", 0)

    def watched(self, i):
        shapes.append(tuple((frame := read(self, i)).shape))
        return frame

    monkeypatch.setattr(_files._Frames, "read", watched)
    return shapes


WAYS = "grappa", "slice grappa", "sense", "a pattern without a rule"


@pytest.mark.parametrize("at_hand", [True, False])
@pytest.mark.parametrize("source", ["npy", "mapped tensor", "tensor", "order"])
@pytest.mark.parametrize("way", WAYS)
def test_only_the_acquired_lines_are_read(way, source, at_hand, tmp_path, monkeypatch):
    """Where the pattern allows it, whatever the other lines have; otherwise whole."""
    from mrlang import _files

    shapes = _lines_read(monkeypatch)
    monkeypatch.setattr(_files, "_PIECE", 5000)
    monkeypatch.setattr(_files, "_at_hand", lambda *_: at_hand)
    A, k = _on_the_grid(way)
    want = torch.stack([A(v) for v in k])
    given = k
    if source == "mapped tensor":
        name = str(tmp_path / "k.bin")
        given = torch.from_file(name, True, k.numel(), dtype=k.dtype).view(k.shape)
        given.copy_(k)
    elif source != "tensor":
        np.save(
            tmp_path / "k.npy", np.asarray(k, order="F" if source == "order" else "C")
        )
        given = np.load(tmp_path / "k.npy", mmap_mode="r")
    for how in ({}, {"prepare": A, "together": 2}):
        got = mr.series(A if not how else lambda b: b, given, **how)
        assert float((got - want).norm() / want.norm()) < 1e-6
    some = "rule" not in way and source in ("npy", "mapped tensor")
    assert len(shapes) == 6
    assert all((shape != tuple(k[0].shape)) == some for shape in shapes)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize("source", ["tensor", "array", "npy"])
@pytest.mark.parametrize("way", WAYS)
def test_only_the_acquired_lines_go_to_a_card(way, source, tmp_path, monkeypatch):
    from mrlang import _files

    shapes = _lines_read(monkeypatch)
    A, k = _on_the_grid(way)
    want = torch.stack([A(v) for v in k])
    given = k if source == "tensor" else k.numpy()
    if source == "npy":
        np.save(tmp_path / "k.npy", k.numpy())
        given = np.load(tmp_path / "k.npy", mmap_mode="r")
    got = mr.series(A.to("cuda"), given, device="cuda")
    assert float((got - want).norm() / want.norm()) < 1e-6
    some = "rule" not in way
    # All three at once, small as they are; one by one where that is asked for.
    assert [shape[0] for shape in shapes] == [3]
    shapes[:] = [shape[1:] for shape in shapes]
    assert all((shape != tuple(k[0].shape)) == some for shape in shapes)
    monkeypatch.setattr(_files, "_GROUP", 2 * 8 * math.prod(shapes[0]))
    shapes.clear()
    got = mr.series(A.to("cuda"), given, device="cuda")
    assert float((got - want).norm() / want.norm()) < 1e-6
    assert [shape[0] for shape in shapes] == [2, 1]
    shapes.clear()
    got = mr.series(A.to("cuda"), given, device="cuda", together=1)
    assert float((got - want).norm() / want.norm()) < 1e-6
    assert len(shapes) == 3
    assert all((shape != tuple(k[0].shape)) == some for shape in shapes)
