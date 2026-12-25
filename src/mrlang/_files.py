"""A series of frames that does not fit in memory, from a file to a file.

``series`` holds the data of the frame at hand and of the next one, and a few
images, however long the series is.  Reading, computing and writing go on at the
same time: a thread reads one frame ahead, another writes what is done.

Images are solved for a few together, so that a solver which goes through the coil
maps a few places at a time brings them once for all of these images
(``_places.Places.solve``).  There are as many as take the memory of one frame's
data, which for many coils is several images and for one coil is one.
"""

from __future__ import annotations

import mmap
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import torch

#: Images solved for together at most.  Bringing the maps is a fifth of a short
#: solve (10 iterations), so that eight images leave little to gain.
_MOST = 8


def series(
    solve: Callable[[torch.Tensor], torch.Tensor],
    y,
    out=None,
    *,
    prepare: Callable[[torch.Tensor], torch.Tensor] | None = None,
    together: int | None = None,
    device: torch.device | str | None = None,
):
    """``solve`` for every frame of a series, which may lie in a file::

        y = np.load("kspace.npy", mmap_mode="r")      # (frames, coils, z, y, x)
        mr.series(lambda b: mr.cg(A.N, b, iters=10), y, "images.npy", prepare=A.H)
        mr.series(unfold, y, "images.npy")            # GRAPPA: no solve, one product

    The memory taken is that of a few frames, whatever their number.

    Parameters
    ----------
    solve : function
        From ``(n, ...)``, ``n`` of what ``prepare`` gives (without it, of the
        frames), to ``(n, ...)`` images.  Operators and solvers of mrlang take such
        a stack as it is.
    y : tensor, array or dataset ``(frames, ...)``
        What gives a frame for ``y[i]``: a tensor, a NumPy array or memory map, an
        HDF5 dataset.
    out : like ``y``, or a path, optional
        Where the images go: what takes them by ``out[i:j] = images``, or the name of
        a ``.npy`` file to write.  By default a new tensor in host memory.
    prepare : function, optional
        Applied to one frame at a time as soon as it is read, typically ``A.H``: then
        the data of one frame are in use and not of ``n``.
    together : int, optional
        ``n``.  By default as many images as take the memory of one frame, up to 8,
        with ``prepare``, and 1 without.
    device : optional
        Where the frames go before ``prepare`` or ``solve``.  Images come back.

    The arrays ``prepare`` and ``solve`` are given are used again for later frames: to
    keep one, copy it.

    Returns ``out``; for a path, the memory map of the file.  Nothing is recorded for
    a derivative: with one, a series has to be in memory.
    """
    count = len(y)
    if count == 0:
        raise ValueError("a series has at least one frame")
    if together is not None and together < 1:
        raise ValueError(f"together is at least 1, not {together}")
    with (
        torch.no_grad(),
        ThreadPoolExecutor(1, "mrlang-read") as reader,
        ThreadPoolExecutor(1, "mrlang-write") as writer,
    ):
        source = _Frames(y)
        ahead = reader.submit(source.read, 0)
        held, taken, first, written = [], [], 0, None
        for i in range(count):
            frame = ahead.result()
            if i + 1 < count:
                ahead = reader.submit(source.read, i + 1)
            size = frame.numel() * frame.element_size()
            taken.append(frame)
            frame = frame if device is None else frame.to(device)
            held.append(frame if prepare is None else prepare(frame))
            del frame
            if not _shared(held[-1], taken[-1]):
                source.back(taken.pop())
            if together is None:
                together = 1
                if prepare is not None:
                    # An image and its solution.
                    image = 2 * held[0].numel() * held[0].element_size()
                    together = min(_MOST, max(1, size // max(1, image)))
            if len(held) < together and i + 1 < count:
                continue
            stack = held[0][None] if len(held) == 1 else torch.stack(held)
            if len(held) > 1:
                source.back(*taken)
                taken.clear()
            held.clear()
            images = solve(stack)
            if len(images) != len(stack):
                raise ValueError(
                    f"solve made {tuple(images.shape)} of {tuple(stack.shape)}: an "
                    "image for every frame, along the first axis"
                )
            del stack
            images = images.cpu()
            if any(_shared(images, frame) for frame in taken):
                images = images.clone()
            source.back(*taken)
            taken.clear()
            if written is not None:
                written.result()
            else:
                out = _made(out, count, images)
            written = writer.submit(_write, out, first, images)
            first = i + 1
            del images
        written.result()
    return out


def _shared(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.device == b.device and (
        a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    )


class _Frames:
    """The frames of ``y`` in host memory.  Arrays that a frame was read into are
    used again: new memory costs as much time as the reading."""

    def __init__(self, y) -> None:
        self.y, self.spare, self.lent = y, [], set()

    def read(self, i: int) -> torch.Tensor:
        import numpy as np

        part = self.y[i]
        if isinstance(part, torch.Tensor):
            if part.device.type != "cpu" or part.untyped_storage().filename is None:
                return part
            # In a file: read here, and not in the solve.
            return self._array(lambda: torch.empty_like(part)).copy_(part)
        mapped = isinstance(part, np.memmap)
        if not mapped and part.flags.writeable and part.flags.c_contiguous:
            return torch.from_numpy(part)
        into = self._array(lambda: torch.from_numpy(np.empty(part.shape, part.dtype)))
        target = into.numpy()
        if not (mapped and _read_from_file(part, target)):
            np.copyto(target, part)
        return into

    def _array(self, new: Callable[[], torch.Tensor]) -> torch.Tensor:
        into = self.spare.pop() if self.spare else new()
        self.lent.add(into.untyped_storage().data_ptr())
        return into

    def back(self, *frames: torch.Tensor) -> None:
        """What nobody looks into any more."""
        for frame in frames:
            if frame.untyped_storage().data_ptr() in self.lent:
                self.spare.append(frame)


def _made(out, count: int, images: torch.Tensor):
    """What takes the images of all frames."""
    shape = (count, *images.shape[1:])
    if out is None:
        return torch.empty(shape, dtype=images.dtype)
    if isinstance(out, str | os.PathLike):
        import numpy as np

        dtype = images[:0].numpy().dtype
        return np.lib.format.open_memmap(out, "w+", dtype, shape)
    if tuple(out.shape) != shape:
        raise ValueError(f"out is {tuple(out.shape)}, the images are {shape}")
    return out


def _write(out, first: int, images: torch.Tensor) -> None:
    last = first + len(images)
    if isinstance(out, torch.Tensor):
        out[first:last] = images
        return
    out[first:last] = images.resolve_conj().numpy()
    if hasattr(out, "_mmap"):
        _forget(out[first:last])


def _place(part) -> int | None:
    """Where ``part`` of a mapped file begins in the mapping; None if it is not one
    piece, or a private copy ("c"), which has what is not in the file."""
    import numpy as np

    held = getattr(part, "_mmap", None)
    if held is None or part.mode not in ("r", "r+", "w+"):
        return None
    if not part.flags.c_contiguous:
        return None
    return part.ctypes.data - np.frombuffer(held, np.uint8).ctypes.data


def _read_from_file(part, target) -> bool:
    """``part`` of a mapped file by reading the file, not through the mapping, whose
    pages come one by one and count as this program's memory: 156 ms a frame for 277
    with GRAPPA at 40 x 270 x 310, 38 for 44 with a solve at 4 x 240 x 240."""
    begin = _place(part)
    if begin is None or part.filename is None or not part.nbytes:
        return False
    # The mapping begins at a multiple of this (numpy/_core/memmap.py).
    begin += part.offset - part.offset % mmap.ALLOCATIONGRANULARITY
    into = memoryview(target).cast("B")
    with open(part.filename, "rb", buffering=0) as f:
        f.seek(begin)
        done = 0
        while done < len(into):
            got = f.readinto(into[done:])
            if not got:
                raise OSError(f"{part.filename} ends before its frame does")
            done += got
    return True


def _forget(part) -> None:
    """Pages of a mapped file that were written count as this program's memory until
    the system wants them back.  They stay in its file cache."""
    begin, page = _place(part), mmap.PAGESIZE
    if begin is None or not hasattr(mmap, "MADV_DONTNEED"):
        return
    # Those at the ends belong to its neighbours too.
    low, high = -(-begin // page) * page, (begin + part.nbytes) // page * page
    if high > low:
        part._mmap.madvise(mmap.MADV_DONTNEED, low, high - low)
