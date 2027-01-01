"""Priors that look across the frames of a series that does not fit in memory.

Where the encoding leaves the places along the readout apart (``_layout._flat``), all
frames of a few places are a problem of their own if the prior leaves them apart too
(total variation in time): each is solved to the end, and then the next.

Blocks of locally low rank join the places of a block, and where the grid of blocks
moves at random, other places in every iteration.  Still a place needs from the
iteration before only its own block.  So ``_Sweep`` goes along the readout once and lets
every block do an iteration as soon as all of its places have done the one before.
What is in memory are the places between the first that is not finished and the last
that was brought.  The order is the wavefront of temporal blocking for stencils
(Lamport, CACM 17, 83, 1974; Wolf and Lam, PLDI 1991), and the iterates are those of
``mr.fista`` on the whole series.  Where the memory allowed is less, the iterations are
shared out over several such passes, with the solver's two vectors in a file between.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import torch

from . import _files, _items, _layout, _places, _stream

#: Of the free memory, what a series takes when no ``memory`` is given.
SHARE = 4

#: Frames written to a file together take so many bytes.
CHUNK = 32 << 20


def joint_series(
    normal,
    y,
    priors,
    out=None,
    *,
    prepare=None,
    iters: int = 30,
    step: float | None = None,
    memory: int | None = None,
    scratch: str | None = None,
    device: torch.device | str | None = None,
    **how,
):
    """Every frame of a series, under priors that look across the frames, where the
    images of all frames do not fit in memory::

        y = np.load("kspace.npy", mmap_mode="r")            # (frames, coils, z, y, x)
        low = mr.priors.LocallyLowRank((-3, -2, -1), 1e-3)  # frames by voxels
        mr.joint_series(A.N, y, low, "images.npy", prepare=A.H, iters=30)
        tv = mr.priors.TotalVariation(0, 1e-3)              # along time
        mr.joint_series(A.N, y, tv, "images.npy", prepare=A.H, rho=0.5)

    The image is that of ``mr.fista(A.N, b, prior)``, or of ``mr.admm(A.N, b, priors)``
    where a prior has a transform or there are several, for ``b`` of ``(frames, z, y,
    x)``.  It needs an encoding that leaves the places along the readout apart: a
    volume, or slices excited together, with a mask over the phase encodes.  With a
    prior that joins places along the readout other than ``LocallyLowRank``, or that
    one in ``admm``, it raises ``ValueError``.

    Parameters
    ----------
    normal : operator
        ``A.N``, the same for all frames.
    y : tensor, array or dataset ``(frames, ...)``, and ``out``, as in ``mr.series``
    priors : a prior or several, whose axes are those of ``(frames, z, y, x)``
    prepare : function, optional
        From a frame to ``b``, typically ``A.H``.
    step : float, optional
        As in ``mr.fista``; by default from the largest eigenvalue of ``normal``.
    memory : int, optional
        Bytes for the images in work, by default a quarter of what is free.
        ``LocallyLowRank`` takes more passes over the files in less memory.
    scratch : str, optional
        The folder of the files in between, by default the system's.  They take the
        space of the images once, or three times where there are several passes.
    how
        For ``mr.fista`` (``pqr``, ``continuation``, ``hogwild``) or ``mr.admm``.

    Nothing is recorded for a derivative.
    """
    from . import _solvers  # made on top of _files
    from .priors import LocallyLowRank

    several = isinstance(priors, Sequence)
    given = list(priors) if several else [priors]
    count, shape = len(y), tuple(normal.ishape)
    if count == 0:
        raise ValueError("a series has at least one frame")
    inner, *ends = _layout.about_image(normal)
    flat = _layout._flat(inner)
    if flat is None or len(shape) != 3:
        raise ValueError(
            "joint_series needs an encoding of a volume, or of slices excited "
            "together, that leaves the places along the readout apart"
        )
    order = (0, *(1 + a for a in flat.order))
    whole = (count, *shape)
    transformed = several or given[0].transform(whole) is not None
    turned = [_layout.moved(p, order) for p in given]
    low = not transformed and type(given[0]) is LocallyLowRank
    if low:
        if given[0].overlapping or given[0].window is not None:
            raise ValueError("joint_series: LocallyLowRank without overlap or window")
        joint, axes = turned[0].joint_axes, [a % 4 for a in turned[0].axes]
        if 1 not in axes if joint is None else 1 in [a % 4 for a in joint]:
            raise ValueError(
                f"joint_series: the matrices of LocallyLowRank go through axis "
                f"{order[1] - 4}, the readout: joint_axes=0 takes frames by voxels"
            )
    elif not all(p is not None and _apart(p) for p in turned):
        raise ValueError(
            "joint_series takes priors that leave the places along axis "
            f"{order[1] - 4} apart, or one LocallyLowRank"
        )
    device = torch.device("cpu" if device is None else device)
    memory = _stream.free_memory(torch.device("cpu")) // SHARE if not memory else memory
    image = tuple(whole[a] for a in order)
    with torch.no_grad(), ThreadPoolExecutor(1, "mrlang-read") as reader:
        with _Turned(image, scratch) as b, _Turned(image, scratch) as x:
            like = _bring(y, prepare, b, reader, flat.order, shape)
            if step is None and not transformed:
                step = 0.95 / _solvers.top(normal, like)
            if low:
                allowed = {"continuation": 1.0, "hogwild": False}
                pqr = how.pop("pqr", (1.0, 1.0, 4.0))
                if set(how) - set(allowed):
                    raise TypeError(
                        f"not for LocallyLowRank: {set(how) - set(allowed)}"
                    )
                steps = _solvers._steps(step, iters, **(allowed | how))
                few = _few(flat, ends, like, device)
                _Sweep(few, turned[0], image, steps, pqr).run(b, x, memory, scratch)
            else:
                size = max(1, memory // (8 * count * math.prod(image[2:]) * 6))
                size = min(size, image[1], 4 * torch.get_num_threads())
                few = _few(flat, ends, like, device, size)
                again = _places.replay(turned)

                def run_at(at, owned, index):

                    few._open(at)
                    again()
                    c = b.read(at, size).to(device)
                    if transformed:
                        ps = turned if several else turned[0]
                        c = _solvers.admm(few.normal, c, ps, iters=iters, **how)
                    else:
                        options = how | {"step": step, "iters": iters}
                        c = _solvers.fista(few.normal, c, turned[0], **options)
                    x.write(at, c.cpu())

                _items.visit(few, run_at)
            out = _files._made(out, count, like[None])
            back = [flat.order.index(a) for a in range(3)]
            for t in range(count):
                _files._write(out, t, x.frame(t).permute(back)[None].contiguous())
    return out


def _apart(prior) -> bool:
    """Whether a prior leaves the places, axis 1 of ``(frames, x, z, y)``, apart."""
    axes = _places._axes(prior)
    return axes is not None and all(a % 4 != 1 for a in axes)


def _few(flat, ends, like, device, size: int = 1) -> _places.Places:
    return _places.Places(flat, [], like, device, size, *(ends or ()))


def _bring(y, prepare, into, reader, order, shape) -> torch.Tensor:
    """``b`` of every frame, places first, to a file; the first frame's as it is."""
    source, like = _files._Frames(y), None
    ahead = reader.submit(source.read, 0)
    some = max(1, min(len(y), CHUNK // (8 * math.prod(shape))))
    room = torch.empty((some, *(shape[a] for a in order)), dtype=torch.complex64)
    for i in range(len(y)):
        frame = ahead.result()
        if i + 1 < len(y):
            ahead = reader.submit(source.read, i + 1)
        b = (frame if prepare is None else prepare(frame)).cpu()
        if tuple(b.shape) != shape:
            raise ValueError(f"a frame gives {tuple(b.shape)}, and not {shape}")
        like = b.clone() if like is None else like
        room[i % some].copy_(b.permute(order))
        del b
        source.back(frame)
        if (i + 1) % some == 0 or i + 1 == len(y):
            into.frames(i - i % some, room[: i % some + 1])
    return like


class _Turned:
    """An array ``(frames, places, ...)`` in a file without a name, of which a few
    places of all frames are read or written together."""

    def __init__(self, shape, folder) -> None:
        self.shape, self.place = tuple(shape), 8 * math.prod(shape[2:])
        self.file = tempfile.TemporaryFile(dir=folder, buffering=0)

    def __enter__(self) -> _Turned:
        return self

    def __exit__(self, *_) -> None:
        self.file.close()

    def _go(self, t: int, at: int, part: torch.Tensor, write: bool) -> None:
        self.file.seek((t * self.shape[1] + at) * self.place)
        left = memoryview(part.numpy()).cast("B")
        while len(left):
            done = self.file.write(left) if write else self.file.readinto(left)
            if not done:
                raise OSError("a file of joint_series ends too early")
            left = left[done:]

    def frames(self, first: int, some: torch.Tensor) -> None:
        self._go(first, 0, some, True)

    def frame(self, t: int) -> torch.Tensor:
        out = torch.empty(self.shape[1:], dtype=torch.complex64)
        self._go(t, 0, out, False)
        return out

    def read(self, at: int, count: int) -> torch.Tensor:
        shape = (self.shape[0], count, *self.shape[2:])
        out = torch.empty(shape, dtype=torch.complex64)
        for t, part in enumerate(out):
            self._go(t, at, part, False)
        return out

    def write(self, at: int, some: torch.Tensor) -> None:
        for t, part in enumerate(some.contiguous()):
            self._go(t, at, part, True)


class _Sweep:
    """FISTA with blocks of locally low rank over ``image``, ``(frames, x, z, y)``."""

    def __init__(self, few, prior, image, steps, pqr) -> None:
        self.few, self.prior, self.image, self.steps = few, prior, image, steps
        self.block, self.sizes, self.weight = prior._grid(image)
        self.axes = [a % 4 for a in prior.axes]
        n = image[1]
        self.along = self.axes.index(1) if 1 in self.axes else None
        if self.along is None:  # every place by itself, some of them together
            self.width, self.wide = min(8, n), -(-n // min(8, n)) * min(8, n)
        else:
            self.width, self.wide = self.block[self.along], self.sizes[self.along]
        random = prior.randshift
        zero = [0] * len(self.block)
        self.shifts = [
            prior._shifts(self.block, image) if random else zero for _ in steps
        ]
        p, q, r = pqr
        t, self.momenta = (p + math.sqrt(q + r)) / 2, []
        for _ in steps:
            longer = (p + math.sqrt(q + r * t * t)) / 2
            self.momenta.append((t - 1) / longer)
            t = longer
        few.size, few.maps = self.width, few.flat.room(self.width, few.device)
        few.normal = few.flat.around(few.maps, few.between)
        if few.phase is not None:
            few.normal = _layout.real_around(few.normal, few.device)

    def blocks(self, i: int) -> list[list[int]]:
        """The places of every block in iteration ``i``; from ``image[1]`` on, those
        at the image's beginning once more."""
        move = 0 if self.along is None else self.shifts[i][self.along]
        starts = range(0, self.wide, self.width)
        return [[(s - move + j) % self.wide for j in range(self.width)] for s in starts]

    def order(self, first: int, last: int):
        """What to do one after the other for the iterations from ``first`` to before
        ``last``: ``("bring", places)``, ``("step", i, places)`` and ``("done",
        places)``."""
        n, done = self.image[1], [first - 1] * self.wide
        left = {i: self.blocks(i) for i in range(first, last)}
        stepped = {i: set() for i in left}  # beginnings that a last block may need
        for at in range(0, n, self.width):
            some = list(range(at, min(at + self.width, n)))
            for p in some:
                done[p] = first
            yield "bring", some
            again = True
            while again:
                again = False
                for i, blocks in left.items():
                    for places in list(blocks):
                        real = [p for p in places if p < n]
                        beyond = {p - n for p in places if p >= n} - set(real)
                        if any(done[p] != i for p in real) or beyond - stepped[i]:
                            continue
                        blocks.remove(places)
                        again = True
                        for p in real:
                            done[p] = i + 1
                            if p < self.wide - n:
                                stepped[i].add(p)
                        yield "step", i, places
                        if i + 1 == last and real:
                            yield "done", real

    def held(self, first: int, last: int) -> int:
        """The most places in memory at a time."""
        most = now = 0
        for what, *_, places in self.order(first, last):
            if what != "step":
                now += len(places) if what == "bring" else -len(places)
            most = max(most, now)
        return most

    def passes(self, memory: int) -> list[tuple[int, int]]:
        """The iterations of every pass over the files, as many as fit."""
        one = 8 * self.image[0] * math.prod(self.image[2:])
        room = max(1, memory // one)
        out, first, count = [], 0, len(self.steps)
        while first < count:
            last = first + 1
            # b, x and z of the places in work, and the step's own arrays.
            while last < count and 3 * self.held(first, last + 1) + self._own() <= room:
                last += 1
            out.append((first, last))
            first = last
        return out

    def _own(self) -> int:
        return 3 * self.width

    def run(self, b: _Turned, x: _Turned, memory: int, scratch) -> None:
        passes = self.passes(memory)
        if len(passes) < 2:
            for first, last in passes:
                self._pass(b, x, None, first, last)
            return
        with _Turned(self.image, scratch) as z:
            for first, last in passes:
                self._pass(b, x, z, first, last)

    def _pass(self, b, x, z, first: int, last: int) -> None:
        held, kept = {}, {}
        for what, *i, places in self.order(first, last):
            if what == "bring":
                at, many = places[0], len(places)
                got = [b.read(at, many)]
                for file in (x, z):
                    got.append(
                        file.read(at, many) if first else torch.zeros_like(got[0])
                    )
                for j, p in enumerate(places):
                    held[p] = [a[:, j].clone() for a in got]
            elif what == "step":
                self._step(i[0], places, held, kept)
            else:
                for start, many in _runs(places):
                    for file, j in (x, 1), (z, 2):
                        if file is not None and (j == 1 or last < len(self.steps)):
                            some = [held[start + k][j] for k in range(many)]
                            file.write(start, torch.stack(some, 1))
                for p in places:
                    del held[p]

    def _step(self, i: int, places: list[int], held: dict, kept: dict) -> None:
        """An iteration of ``_solvers._fista`` on the places of a block."""
        n, few = self.image[1], self.few
        step, count = self.steps[i][0], len(self.steps)
        shape = (self.image[0], self.width, *self.image[2:])
        v = torch.zeros(shape, dtype=torch.complex64, device=few.device)
        real = [(j, p) for j, p in enumerate(places) if p < n]
        for j, p in real:
            v[:, j].copy_(held[p][2])
        # The operator has ``width`` places that follow each other.
        for start, many in _runs([p for _, p in real]):
            at = min(start, n - self.width)
            few._open(at)
            inside = slice(start - at, start - at + many)
            j = places.index(start)
            some = v
            if many < self.width:
                some = torch.zeros_like(v)
                some[:, inside] = v[:, j : j + many]
            v[:, j : j + many].sub_(few.normal(some)[:, inside], alpha=step)
            del some
        for j, p in real:
            v[:, j].add_(held[p][0].to(few.device), alpha=step)
            if p < self.wide - n:  # a last block may take it once more
                kept[i, p] = v[:, j].clone()
        for j, p in enumerate(places):
            if p >= n:
                v[:, j].copy_(kept[i, p - n])
        block, sizes = list(self.block), [shape[a] for a in self.axes]
        shifts = list(self.shifts[i])
        for k, a in enumerate(self.axes):
            sizes[k] = self.sizes[k] if a != 1 else self.width
            shifts[k] = shifts[k] if a != 1 else 0
        shrink = self.weight * self.steps[min(i + 1, count - 1)][1]
        moved = shifts if self.prior.randshift else None
        v = self.prior._blockwise(v, shrink, block, sizes, moved)
        m = self.momenta[i]
        for j, p in real:
            x, z = held[p][1:]
            new = v[:, j]
            if i + 1 < count:
                x.mul_(-m).add_(new.to(x.device), alpha=1 + m)
            z.copy_(new)
            held[p][1:] = z, x


def _runs(places: Sequence[int]):
    """Places that follow each other: where they start, and how many they are."""
    start = many = 0
    for p in places:
        if many and p == start + many:
            many += 1
            continue
        if many:
            yield start, many
        start, many = p, 1
    if many:
        yield start, many
