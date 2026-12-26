"""A series of frames that does not fit in memory, from a file to a file.

``series`` holds the data of the frame at hand and of the next one, and a few
images, however long the series is.  Reading, computing and writing go on at the
same time: a thread reads one frame ahead, another writes what is done.

Images are solved for a few together, so that a solver which goes through the coil
maps a few places at a time brings them once for all of these images
(``_places.Places.solve``).  There are as many as take the memory of one frame's
data, which for many coils is several images and for one coil is one.

An operator that is applied to the frames themselves (GRAPPA, slice GRAPPA, ``A.H``)
multiplies the lines that were not acquired by zero.  Where it can do without them
(``_lattice.from_lines``) they are neither read from a file nor brought to a card.
"""

from __future__ import annotations

import ctypes
import itertools
import math
import mmap
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import torch

from . import _lattice
from ._call import extension
from ._linop import LinearOperator

#: Part of a card's free memory that the next frame may take, brought while the one at
#: hand is computed.
_AHEAD = 1 / 32

#: Bytes of a file read in one go where only some lines of them are kept.
_PIECE = 4 << 20

#: Frames of a file that a processor reads whole although some lines would do: they
#: take little memory, and the reading is no longer than the choosing.
_WHOLE = 16 << 20

#: Frames in memory up to this size are copied to a page-locked array by the reader,
#: from which a card reads them: 59 MiB, 14.2 ms a frame of GRAPPA without and 9.3 with.
_LOCKED = 128 << 20

#: Small frames go to a card and back several at a time, up to this much of them, where
#: an operator makes the images.  Slice GRAPPA of 1.5 MiB a frame on an A40: 1.09 ms a
#: frame one at a time, 0.86 in groups of 4 MiB, 0.68 in groups of 8.
_GROUP = 8 << 20

#: Threads that copy small frames in host memory, and the least a thread is woken for.
#: PyTorch's copies wake all cores: on a server of 96 a frame of 1.6 MB took 0.4 ms.
_TEAM = 8
_LEAST = 64 << 10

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
        with ``prepare``, and 1 without; where ``solve`` is an operator on a card, as
        many frames as take 8 MiB, up to 8.
    device : optional
        Where the frames go before ``prepare`` or ``solve``.  Images come back.  A
        card is brought the next frame while it computes, where that takes no more
        than a 32nd of its free memory.

    Frames on the full k-space grid are read from a file, or brought to a card, by
    their acquired lines alone, where ``prepare`` or else ``solve`` is an operator with
    a regular pattern: the other lines are multiplied by zero there.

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
        asked = solve if prepare is None else prepare
        source, back = _Frames(y, device, asked), _Back()
        if together is None and prepare is None and isinstance(solve, LinearOperator):
            source.join(count)
        group = source.group
        steps = -(-count // group)
        ahead = reader.submit(source.bring, 0)
        held, taken, first, written = [], [], 0, None
        for i in range(steps):
            frame, there = ahead.result()
            if i + 1 < steps:
                ahead = reader.submit(source.bring, i + 1)
            taken.append(frame)
            if there is not None:  # made by the reader's stream
                there.record_stream(torch.cuda.current_stream(there.device))
                frame = there
            elif device is not None:
                frame = frame.to(device)
            del there
            held.append(frame if prepare is None else source.way(frame)(frame))
            del frame
            if not _shared(held[-1], taken[-1]):
                source.back(taken.pop())
            if together is None:
                together = 1
                if prepare is not None:
                    # An image and its solution.
                    image = 2 * held[0].numel() * held[0].element_size()
                    together = min(_MOST, max(1, source.size // max(1, image)))
            if len(held) < together and i + 1 < steps:
                continue
            if group > 1:
                stack = held[0]
            else:
                stack = held[0][None] if len(held) == 1 else torch.stack(held)
            if len(held) > 1:
                source.back(*taken)
                taken.clear()
            held.clear()
            images = (solve if prepare is not None else source.way(stack[0]))(stack)
            if len(images) != len(stack):
                raise ValueError(
                    f"solve made {tuple(images.shape)} of {tuple(stack.shape)}: an "
                    "image for every frame, along the first axis"
                )
            done = first + len(stack)
            del stack
            images = back.host(images)
            if any(_shared(images, frame) for frame in taken):
                images = images.clone()
            source.back(*taken)
            taken.clear()
            if written is not None:
                written.result()
            else:
                out = _made(out, count, images)
            written = writer.submit(_write, out, first, images)
            first = done
            del images
        written.result()
    return out


def _shared(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.device == b.device and (
        a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    )


class _Frames:
    """The frames of ``y`` in host memory.  Arrays that a frame was read into are
    used again: new memory costs as much time as the reading.  ``asked`` is applied to
    them, and may be satisfied with some lines of each."""

    def __init__(self, y, device=None, asked=None) -> None:
        self.y, self.spare, self.lent = y, [], set()
        self.device = None if device is None else torch.device(device)
        self.stream = None
        # A card reads such memory by itself, at twice the speed or more.
        self.pinned = self.device is not None and self.device.type == "cuda"
        self.size = 0  # of a frame as it was given, on a card as it goes there
        self.group = 1  # frames read in one go
        self.asked, self.few, self.rows = asked, None, None
        in_file = getattr(y, "_mmap", None) is not None or (
            isinstance(y, torch.Tensor)
            and y.device.type == "cpu"
            and y.untyped_storage().filename is not None
        )
        # What lies in memory is not copied to be read by a processor.
        if isinstance(asked, LinearOperator) and (self.pinned or in_file):
            there = torch.empty(0, device=self.device or "cpu").device
            found = _lattice.from_lines(asked, there)
            if found is not None:
                self.few, self.rows = found

    def join(self, count: int) -> None:
        """Small frames are read several at a time from here on."""
        if not self.pinned or count == 1:
            return
        part = self.y[0]
        shape = tuple(part.shape)
        if shape != self.asked.ishape or not self._plain(part):
            return
        size = part.nbytes if self.few is None else 8 * math.prod(self.few.ishape)
        self.group = min(_MOST, count, max(1, _GROUP // max(1, size)))
        self.count = count

    @staticmethod
    def _plain(part) -> bool:
        """Whether a frame lies in host memory or a file, one line behind the other."""
        if isinstance(part, torch.Tensor):
            here = part.device.type == "cpu" and part.dtype == torch.complex64
            return here and not part.is_conj() and part.is_contiguous()
        return part.dtype.str == "<c8" and part.flags.c_contiguous

    def _several(self, i: int) -> torch.Tensor:
        shape = self.asked.ishape if self.few is None else self.few.ishape
        new = partial(
            torch.empty, (self.group, *shape), dtype=torch.complex64, pin_memory=True
        )
        into = self._array(new)
        first = i * self.group
        into = into[: min(self.group, self.count - first)]
        parts = [self.y[first + j] for j in range(len(into))]
        if any(hasattr(part, "_mmap") for part in parts):
            for part, one in zip(parts, into, strict=True):
                self._fill(part, one)
        else:  # in one go
            _gather(parts, self.rows, into, _TEAM)
        return into

    def way(self, frame: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """What is applied to a frame as it was read."""
        few = self.few
        return self.asked if few is None or frame.shape != few.ishape else few

    def bring(self, i: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Frame ``i``, and its copy on the card, there when this returns; None where
        nothing is to be copied, or a frame more would be much for the card."""
        frame, device = self.read(i), self.device
        if device is None or device.type != "cuda" or frame.device.type != "cpu":
            return frame, None
        free = torch.cuda.mem_get_info(device)[0]
        free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        if frame.numel() * frame.element_size() > _AHEAD * free:
            return frame, None
        if self.stream is None:
            self.stream = torch.cuda.Stream(device)
        with torch.no_grad(), torch.cuda.stream(self.stream):
            there = frame.to(device, non_blocking=True)
        self.stream.synchronize()
        return frame, there

    def read(self, i: int) -> torch.Tensor:
        import numpy as np

        if self.group > 1:
            return self._several(i)
        part = self.y[i]
        self.size = part.nbytes
        if self.pinned and self.few is not None:
            self.size = 8 * math.prod(self.few.ishape)
        if (lines := self._lines(part)) is not None:
            return lines
        if isinstance(part, torch.Tensor):
            if part.device.type != "cpu":
                return part
            if part.untyped_storage().filename is None and not self._through(part):
                return part
            # In a file: read here, and not in the solve.
            new = partial(torch.empty_like, part, pin_memory=self.pinned)
            return self._array(new).copy_(part)
        mapped = isinstance(part, np.memmap)
        if not mapped and part.flags.writeable and part.flags.c_contiguous:
            if not self._through(part):
                return torch.from_numpy(part)
        dtype = torch.from_numpy(np.empty(0, part.dtype)).dtype
        into = self._array(
            lambda: torch.empty(part.shape, dtype=dtype, pin_memory=self.pinned)
        )
        target = into.numpy()
        if not (mapped and _read_from_file(part, target)):
            np.copyto(target, part)
        return into

    def _through(self, part) -> bool:
        """Whether a frame in memory goes to the card through a page-locked array."""
        if not self.pinned or part.nbytes > _LOCKED:
            return False
        return not (isinstance(part, torch.Tensor) and part.is_pinned())

    def _lines(self, part) -> torch.Tensor | None:
        """The lines of a frame that ``few`` takes; None where it is read whole."""
        if self.few is None or tuple(part.shape) != self.asked.ishape:
            return None
        if not self.pinned and self.size < _WHOLE:
            return None
        if not self._plain(part):
            return None
        new = partial(
            torch.empty, self.few.ishape, dtype=torch.complex64, pin_memory=self.pinned
        )
        into = self._array(new)
        self._fill(part, into)
        return into

    def _fill(self, part, into: torch.Tensor) -> None:
        """``into`` from a frame: the lines that ``few`` takes, or all of it."""
        if isinstance(part, torch.Tensor):
            whole = part
        else:
            # Not from_numpy, which warns of an array that cannot be written to.
            memory = (ctypes.c_char * part.nbytes).from_address(part.ctypes.data)
            whole = torch.frombuffer(memory, dtype=torch.complex64)
        if self.few is None:
            if not (hasattr(part, "_mmap") and _read_from_file(part, into.numpy())):
                _gather([whole], None, into, _TEAM)
            return
        n = part.shape[-1]
        whole, few = whole.view(-1, n), into.view(-1, n)
        # On a processor by one thread, the others being at work on the frame before.
        team = _TEAM if self.pinned else 1
        if not _lines_from_file(part, whole, self.rows, few, team):
            _gather([whole], self.rows, few, team)

    def _array(self, new: Callable[[], torch.Tensor]) -> torch.Tensor:
        into = self.spare.pop() if self.spare else new()
        self.lent.add(into.untyped_storage().data_ptr())
        return into

    def back(self, *frames: torch.Tensor) -> None:
        """What nobody looks into any more."""
        for frame in frames:
            if frame.untyped_storage().data_ptr() in self.lent:
                self.spare.append(frame)


class _Back:
    """Images on their way from a card, through two page-locked arrays in turn: one is
    filled while the other is written.  New memory for every image costs ten times what
    bringing it does."""

    def __init__(self) -> None:
        self.arrays: list[torch.Tensor] = []

    def host(self, images: torch.Tensor) -> torch.Tensor:
        """In host memory, until the call after the next."""
        if images.device.type != "cuda":
            return images.cpu()
        images = images.resolve_conj().resolve_neg()
        if len(self.arrays) < 2:
            shape, dtype = images.shape, images.dtype
            into = torch.empty(shape, dtype=dtype, pin_memory=True)
        else:
            into = self.arrays.pop(0)
            if into.shape[1:] != images.shape[1:] or len(into) < len(images):
                into = torch.empty(images.shape, dtype=images.dtype, pin_memory=True)
        self.arrays.append(into)
        return into[: len(images)].copy_(images)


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
        there, plain = out[first:last], _Frames._plain
        if plain(images) and plain(there) and images.shape == there.shape:
            _gather([images], None, there, _TEAM)
        else:
            there.copy_(images)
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


def _offset(part) -> int | None:
    """Where ``part`` of a mapped file begins in the file."""
    begin = _place(part)
    if begin is None or part.filename is None or not part.nbytes:
        return None
    # The mapping begins at a multiple of this (numpy/_core/memmap.py).
    return begin + part.offset - part.offset % mmap.ALLOCATIONGRANULARITY


def _gather(parts, rows, into: torch.Tensor, team: int) -> None:
    """The lines ``rows`` of every part, or all of them, one behind the other in
    ``into``, by at most ``team`` threads."""
    size = into.nbytes // len(parts)
    if not size:
        return
    line = 8 * into.shape[-1]
    if rows is None and size % _LEAST == 0:
        line = _LEAST
    at = tuple(
        p.data_ptr() if isinstance(p, torch.Tensor) else p.ctypes.data for p in parts
    )
    team = max(1, min(team, torch.get_num_threads(), into.nbytes // _LEAST))
    extension().gather(at, rows, size // line, line, into, team, False)


def _lines_from_file(part, whole, rows, into, team) -> bool:
    """``into = whole[rows]``, ``whole`` being ``part`` of a mapped file as a tensor.
    What the system has of the file is taken through the mapping, 13 ms of a frame of
    32 x 432 x 496 and 12 coils.  The rest is read whole, a piece at a time (230 ms):
    a disk asked for the lines page by page takes twice as long."""
    begin = _offset(part)
    if begin is None:
        return False
    line = whole.shape[1] * whole.element_size()
    piece = max(1, _PIECE // line)
    edges = torch.arange(0, len(whole) + piece, piece)
    ends = torch.searchsorted(rows, edges).tolist()
    space = None
    with open(part.filename, "rb", buffering=0) as f:
        for k, (i, j) in enumerate(itertools.pairwise(ends)):
            if i == j:
                continue
            first, count = k * piece, min(piece, len(whole) - k * piece)
            at = begin + first * line
            if _at_hand(f, at, count * line):
                held = whole[first : first + count]
            else:
                if space is None:
                    space = whole.new_empty((piece, whole.shape[1]))
                held = space[:count]
                _read(f, at, memoryview(held.numpy()).cast("B"))
            _gather([held], rows[i:j] - first, into[i:j], team)
    _forget(part)
    return True


def _at_hand(f, begin: int, size: int) -> bool:
    """Whether the system has this piece of a file in memory, by its ends and three
    places between them."""
    if not hasattr(os, "RWF_NOWAIT"):
        return False
    byte = [bytearray(1)]
    try:
        return all(
            os.preadv(f.fileno(), byte, begin + (size - 1) * k // 4, os.RWF_NOWAIT) == 1
            for k in range(5)
        )
    except OSError:  # it would wait for the disk, or cannot tell
        return False


def _read(f, begin: int, into: memoryview) -> None:
    f.seek(begin)
    done = 0
    while done < len(into):
        got = f.readinto(into[done:])
        if not got:
            raise OSError(f"{f.name} ends before its frame does")
        done += got


def _read_from_file(part, target) -> bool:
    """``part`` of a mapped file by reading the file, not through the mapping, whose
    pages come one by one and count as this program's memory: 156 ms a frame for 277
    with GRAPPA at 40 x 270 x 310, 38 for 44 with a solve at 4 x 240 x 240."""
    begin = _offset(part)
    if begin is None:
        return False
    with open(part.filename, "rb", buffering=0) as f:
        _read(f, begin, memoryview(target).cast("B"))
    return True


def _forget(part) -> None:
    """Pages of a mapped file that were used count as this program's memory until
    the system wants them back.  They stay in its file cache."""
    begin, page = _place(part), mmap.PAGESIZE
    if begin is None or not hasattr(mmap, "MADV_DONTNEED"):
        return
    # Those at the ends belong to its neighbours too.
    low, high = -(-begin // page) * page, (begin + part.nbytes) // page * page
    if high > low:
        part._mmap.madvise(mmap.MADV_DONTNEED, low, high - low)
