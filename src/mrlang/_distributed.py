"""One operator over several cards or several processes.

    A = mr.distribute(mr.Sense(maps, traj=traj))
    x = mr.cg(A.N, A.H(y))

An encoding is cut along its coils (or along frames, slices, shots: whatever
the parts are built from) and every part is an ordinary operator, planned,
fused and run in slabs where it lies.  The parts are in one process, one to a
card, or in the processes of ``torch.distributed``, or both.

The layout is BART's (``--mpi``: src/num/vptr.c, src/num/mpi_ops.c), the one
in which nothing but an image ever crosses: k-space stays where it is
computed, a part to a process, and the image is held whole by everybody.  What
``A^H`` and ``A^H A`` add up over the parts is the one communication, an
all-reduce of the image (``mpi_reduce_sum_vector``); parts of the image
itself, frames say, are exchanged instead.  So the solvers, the priors and the
gradients, which only see images, run unchanged and make the same steps in
every process.

The communication is PyTorch's own (NCCL between cards, Gloo between CPUs).
The two rules for gradients are those of Megatron-LM's ``mappings.py``: what
everybody holds enters a part with a sum on the way back, and a sum over the
parts goes back to each of them as it is.
"""

from __future__ import annotations

import contextlib
import dataclasses
import socket
import warnings
from collections.abc import Callable, Sequence

import torch
import torch.distributed as dist

from . import _origin, _stream
from ._autograd import live, recorded, remember
from ._coils import CoilKernels
from ._linop import LinearOperator, Multiply, _product, bare

# --- between processes ------------------------------------------------------------


def _add_up(t: torch.Tensor, group) -> torch.Tensor:
    """``t`` summed over the processes, in place."""
    flat = torch.view_as_real(t) if t.is_complex() else t
    dist.all_reduce(flat, group=group)
    return t


class _Enter(torch.autograd.Function):
    """What every process holds, as this one uses it: its gradient is the sum
    of what they all make of it."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return _Leave.apply(g, ctx.group), None  # recorded, for a second derivative

    @staticmethod
    def jvp(ctx, dx, _):
        return dx.view_as(dx)


class _Leave(torch.autograd.Function):
    """The sum over the processes, held by all of them."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        x = x.resolve_conj().clone(memory_format=torch.contiguous_format)
        return _add_up(x, group)

    @staticmethod
    def backward(ctx, g):
        return _Enter.apply(g, ctx.group), None

    @staticmethod
    def jvp(ctx, dx, _):
        dx = dx.resolve_conj().clone(memory_format=torch.contiguous_format)
        return _add_up(dx, ctx.group)


# --- a part -----------------------------------------------------------------------


class Part:
    """One of ``count`` parts of an encoding, as the function given to
    :func:`distribute` sees it.

    ``part(t, axis=0)`` is its share of a tensor, ``part.whole(t)`` a tensor
    that all parts need, both on ``part.device``; ``part.range(n)`` the slice
    of ``n`` entries that is its own, for reading no more than that from a
    file.
    """

    def __init__(self, index: int, count: int, device=None, group=None) -> None:
        self.index, self.count = index, count
        self.device = None if device is None else torch.device(device)
        self._group = group
        self.seen: dict = {}  # the counters of the tensors it was asked for

    def range(self, n: int) -> slice:
        if n < self.count:
            raise ValueError(
                f"{n} entries cannot be shared by {self.count} parts: "
                "use fewer cards or processes, or cut along another axis"
            )
        return slice(n * self.index // self.count, n * (self.index + 1) // self.count)

    def __call__(self, t: torch.Tensor, axis: int = 0) -> torch.Tensor:
        mine = self.range(t.shape[axis])
        here = self._entered(t).narrow(axis, mine.start, mine.stop - mine.start)
        if self.device is not None and self.device != t.device:
            return here.to(self.device)
        # A copy, so that the whole can go once the parts are made.
        return here if self.count == 1 or recorded(t) else here.clone()

    def whole(self, t: torch.Tensor) -> torch.Tensor:
        t = self._entered(t)
        return t if self.device is None else t.to(self.device)

    def _entered(self, t: torch.Tensor) -> torch.Tensor:
        if (origin := _origin.of(self, (t,), {}, held=False)) is not None:
            self.seen.update(origin.counts)
        return _Enter.apply(t, self._group) if self._group and recorded(t) else t

    def __repr__(self) -> str:
        where = "" if self.device is None else f" on {self.device}"
        return f"part {self.index + 1} of {self.count}{where}"


def _cut(op: LinearOperator, part: Part) -> LinearOperator:
    """The share of ``op`` along the axis its factors never mix, the coils: how
    the memory planner takes a slab of it (``_stream._restrict``)."""
    from ._nufft import NUFFT

    order = list(reversed(op._factors()))
    # At the maps that give the image a leading axis, or at an input with one.
    makes = (
        k
        for k, f in enumerate(order)
        if isinstance(f, Multiply) and len(f.ishape) < len(f.oshape)
    )
    first = next(makes, 0 if order and order[0].ishape else None)
    builders, present = [], False
    for f in order[first:] if first is not None else []:
        got = _stream._restrict(f, present)
        if got is None and present and isinstance(f, NUFFT):
            got = True, f._slab  # a series' transforms, coils first
        if got is None:
            builders = []
            break
        present = got[0]
        builders.append(got[1])
    if not builders or not present or first == len(order):
        raise ValueError(
            f"{op!r} has no axis along which it falls into independent parts. "
            "Give a function that builds a part instead: "
            "mr.distribute(lambda part: mr.Sense(part(maps), ...))"
        )
    mine = part.range(op.oshape[0])
    taken: dict = {}

    def once(w, make):
        # A weight that several factors share stays one array.
        if id(w) not in taken:
            taken[id(w)] = make()
        return taken[id(w)]

    def take(w):
        return once(w, lambda: part(w))

    take.whole = lambda w: once(w, lambda: part.whole(w))
    take.rows, take.device = take, part.device
    n = mine.stop - mine.start
    front = order[:first]
    if part.device is not None:
        for f in front:
            if any(isinstance(v, torch.Tensor) for v in f.__dict__.values()):
                raise ValueError(
                    f"{f!r} in front of the coils cannot be moved to a card: "
                    "distribute the encoding, then multiply"
                )
    try:
        return _product([*[b(n, take) for b in reversed(builders)], *reversed(front)])
    finally:
        # It knows itself: the arrays, and the group with its threads, would stay
        # until Python looks for such circles, after the group was ended.
        del take.rows


# --- the function of a normal operator, divided --------------------------------------


def _toeplitz_parts(op: LinearOperator):
    """``(transform, maps)`` where ``op`` is a NUFFT of coil images and nothing
    of it is being differentiated, else None."""
    from ._linop import Coils
    from ._nufft import NUFFT

    f = op._factors()
    if (
        len(f) == 2
        and isinstance(f[0], NUFFT)
        and isinstance(f[1], Coils)
        and not f[0].adjoint
        and not live(op)
    ):
        return f[0], f[1]
    return None


def _held(C) -> torch.Tensor:
    """What the maps are kept as, coils first: themselves, or their k-space
    kernels.  Asking kernels for ``weights`` would make every map."""
    return C.kernels if isinstance(C, CoilKernels) else C.weights


def _with_maps(C, held: torch.Tensor) -> LinearOperator:
    """``C`` with the maps, or the kernels, of other coils."""
    if isinstance(C, CoilKernels):
        return CoilKernels(held, C.ishape, C.oversampling, C.scale)
    return _stream._restrict(C, False)[1](held.shape[0], lambda _: held)


def _wish(ops, count: int, low_memory: bool | None) -> tuple | None:
    """What this process would do about the function of ``A^H A``, and what
    must be the same in all of them for it to be divided."""
    found = [_toeplitz_parts(op) for op in ops]
    if any(f is None for f in found):
        return None
    keys = {T._samples_key()[:3] for T, _ in found}
    kinds = {
        (type(C).__name__, _held(C).dtype, _held(C).shape[1:], C.pairs)
        for _, C in found
    }
    if len(keys) > 1 or len(kinds) > 1:
        return None
    T, C = found[0]
    one = _held(C)[0]
    maps = one.numel() * one.element_size() * count
    maps *= max(_held(c).shape[0] for _, c in found)
    return T._divides(count, maps, low_memory), (keys.pop(), str(kinds.pop()))


def _by_host(t: torch.Tensor, group) -> bool:
    """Whether ``t`` goes between two processes by way of the host: Gloo adds
    up and broadcasts arrays on a card, but sends only the host's."""
    return t.device.type == "cuda" and dist.get_backend(group) == "gloo"


def _neighbours_maps(mine: dict, coils: list, teams: list, here: int, group) -> dict:
    """For each part ``k`` of this process, the maps of all the coils of its
    team, on its device.  ``mine`` are its own by ``k``, ``coils`` how many
    every part has, ``teams`` the range of parts each part belongs to."""
    rank = 0 if group is None else dist.get_rank(group)
    size = 1 if group is None else dist.get_world_size(group)
    out, waiting, sent, landed = {}, [], [], []

    def flat(t):
        t = t.contiguous()
        t = torch.view_as_real(t) if t.is_complex() else t
        # Bytes, as neither Gloo nor NCCL is sure to know bfloat16.
        return t.view(torch.uint8) if t.dtype == torch.bfloat16 else t

    for k, w in mine.items():
        n = sum(coils[j] for j in teams[k])
        out[k] = torch.empty((n, *w.shape[1:]), dtype=w.dtype, device=w.device)
    # In one order in all processes, by receiver and then by sender, since
    # what goes between two of them is matched in order.
    for k in range(size * here):
        at = 0
        for j in teams[k]:
            to, source = k // here, j // here
            if to == rank:
                place = out[k].narrow(0, at, coils[j])
                if source == rank:
                    place.copy_(mine[j])
                else:
                    peer = dist.get_global_rank(group, source)
                    into = flat(place)
                    if _by_host(into, group):
                        landed.append((into, torch.empty_like(into, device="cpu")))
                        into = landed[-1][1]
                    waiting.append(dist.P2POp(dist.irecv, into, peer, group))
            elif source == rank:
                peer = dist.get_global_rank(group, to)
                given = flat(mine[j])
                sent.append(given.cpu() if _by_host(given, group) else given)
                waiting.append(dist.P2POp(dist.isend, sent[-1], peer, group))
            at += coils[j]
    if waiting:
        for work in dist.batch_isend_irecv(waiting):
            work.wait()
    for into, host in landed:
        into.copy_(host)
    return out


def _divided(ops, first: int, count: int, coils: list, splits: int, group):
    """The parts with the function of ``A^H A`` divided: ``(parts, normals)``.

    Neighbouring parts make teams of ``2^splits``.  In a team everybody has
    the coils of all, and one of the parts of the function by parity
    (``NUFFT._units``); the coils a part encodes with are a view of these."""
    team = 2**splits
    teams = [range(k // team * team, k // team * team + team) for k in range(count)]
    found = {first + i: _toeplitz_parts(op) for i, op in enumerate(ops)}
    maps = _neighbours_maps(
        {k: _held(C) for k, (_, C) in found.items()}, coils, teams, len(ops), group
    )
    parts, makers = [], []
    for k, (T, C) in found.items():
        w, n = maps[k], maps[k].shape[0]
        at = sum(coils[j] for j in teams[k] if j < k)
        parts.append(T @ _with_maps(C, w.narrow(0, at, coils[k])))
        unit = T._slab(n, None)
        bits = k % team
        unit._part = tuple(bits >> (splits - 1 - a) & 1 for a in range(splits))
        makers.append(unit @ _with_maps(C, w))
    return parts, makers


# --- the operator -------------------------------------------------------------------


@dataclasses.dataclass
class _Side:
    """How the parts lie in an image, or in the samples.

    ``axis`` None: every part has all of it, and as a result they add up.
    Otherwise the parts follow one another along ``axis``: ``places`` are
    those of this process, and ``ranks`` for every process where its parts
    are, if everybody holds the whole of it, or None where each process has
    only its own."""

    shape: tuple[int, ...]
    axis: int | None = None
    places: list[tuple[int, int]] = dataclasses.field(default_factory=list)
    ranks: list[list[tuple[int, int]]] | None = None

    @property
    def shared(self) -> bool:
        """Whether every process holds all of it."""
        return self.axis is None or self.ranks is not None

    def of(self, x: torch.Tensor, k: int) -> torch.Tensor:
        return x if self.axis is None else x.narrow(self.axis, *self.places[k])


class Distributed(LinearOperator):
    """See :func:`distribute`."""

    _native = True
    _into = True  # writes where a solver wants it
    adjoint = False
    toeplitz = True  # A^H A in a product is the parts' own normal operators
    _total = None  # where this process's samples lie in those of all
    _makers = None  # what the normals are made from, if not the parts: _divided

    def __init__(self, parts, inputs: _Side, outputs: _Side, group, share: int):
        self.parts = parts  # [(operator, device or None), ...]
        self._inputs, self._outputs = inputs, outputs
        self.group, self._share = group, share
        self.ishape, self.oshape = inputs.shape, outputs.shape
        if any(live(op) for op, _ in parts):
            self._live = True  # recorded part by part: _apply_live

    def _other(self, parts, inputs, outputs) -> Distributed:
        return Distributed(parts, inputs, outputs, self.group, self._share)

    def _reversed(self) -> LinearOperator:
        new = self._other(
            [(op.H, d) for op, d in self.parts], self._outputs, self._inputs
        )
        new.adjoint = not self.adjoint
        return new

    def _normal(self) -> LinearOperator:
        if self.adjoint:  # A A^H couples the parts
            return self._squared()
        with self._planned():  # how much memory a function may take
            of = self._makers or [op for op, _ in self.parts]
            normals = [(op.N, d) for op, (_, d) in zip(of, self.parts, strict=True)]
        new = _Normal(
            normals,
            self._inputs,
            self._inputs,
            self.group,
            self._share,
        )
        return remember(new, "product", [bare(self.H), bare(self)])

    # --- running --------------------------------------------------------------------

    def _planned(self):
        """Processes that run on one computer's processor each plan with
        their share of the memory that is free there."""
        s = _stream._SETTINGS.get()
        if self._share == 1:
            return contextlib.nullcontext()
        return _stream.memory(headroom=1.0 - (1.0 - s.headroom) / self._share)

    def _apply_native(self, x: torch.Tensor, into=None) -> torch.Tensor:
        from ._algebra import _owns_result
        from ._apply import _run

        home, side = x.device, self._outputs
        laid = side.axis is not None
        out = into
        if laid and out is None:
            out = torch.empty(self.oshape, dtype=x.dtype, device=home)
        pieces = []
        # Every card is given its work before the first result is waited for.
        with self._planned():
            for k, (op, device) in enumerate(self.parts):
                device = home if device is None else device
                given = self._inputs.of(x, k)
                target = None
                if device == home and (laid or k == 0):
                    target = side.of(out, k) if out is not None else None
                    if target is not None and not target.is_contiguous():
                        target = None
                with _on(device):
                    y = _run(op, given.to(device, non_blocking=True), out=target)
                if not laid and y is not target and not _owns_result(op):
                    y = y.clone()
                pieces.append(y)
                del y, given
        total = None
        for k in range(len(pieces)):
            y, pieces[k] = pieces[k], None
            if laid:
                target = side.of(out, k)
                if y.data_ptr() != target.data_ptr() or y.device != home:
                    target.copy_(y)
            elif total is None:
                total = y.to(home)
            else:
                total.add_(y.to(home))
            del y
        out = out if laid else total
        if self.group is None:
            return out
        if not laid:
            out = out if out.is_contiguous() else out.contiguous()
            return _add_up(out, self.group)
        if side.ranks is not None:
            _exchange(out, side, self.group)
        return out

    def _apply_live(self, x: torch.Tensor, _: bool) -> torch.Tensor:
        """The same, recorded for what the parts are made of too."""
        side = self._outputs
        if self.group is not None and self._inputs.shared:
            x = _Enter.apply(x, self.group)
        pieces = []
        for k, (op, device) in enumerate(self.parts):
            given = self._inputs.of(x, k)
            pieces.append(
                op(given if device is None else given.to(device)).to(x.device)
            )
        if side.axis is None:
            out = sum(pieces[1:], start=pieces[0])
            return out if self.group is None else _Leave.apply(out, self.group)
        if side.ranks is None:
            return torch.cat(pieces, side.axis)
        # Parts of an image everybody holds: zero elsewhere, and added up.
        out, at = [], 0
        for (start, n), y in [
            *zip(side.places, pieces, strict=True),
            ((self.oshape[side.axis], 0), None),
        ]:
            gap = list(self.oshape)
            gap[side.axis] = start - at
            out.append(torch.zeros(gap, dtype=x.dtype, device=x.device))
            at = start + n
            if y is not None:
                out.append(y)
        return _Leave.apply(torch.cat(out, side.axis), self.group)

    def _circulant(self, floor: float) -> dict:
        """What ``mr.Circulant`` holds: ``A^H A`` is the sum of the parts', and
        so is its nearest circulant matrix."""
        from ._precond import Circulant

        if self._inputs.axis is not None:
            raise NotImplementedError(
                "a preconditioner for parts along an axis of the image"
            )
        found = None
        with torch.no_grad():
            for op, _ in self.parts:
                one = Circulant(op, floor=floor)
                if found is None:
                    found, one = one, None
                else:
                    found.spectrum.add_(one.spectrum.to(found.spectrum.device))
            if self.group is not None:
                _add_up(found.spectrum, self.group)
        found.largest = float(found._diagonal().max())
        return dict(found.__dict__)

    def share(self, y: torch.Tensor) -> torch.Tensor:
        """This process's part of all the samples ``y``."""
        side = self._outputs
        if tuple(y.shape) == self.oshape:
            return y
        if self.adjoint or self._total is None or tuple(y.shape) != self._total[2]:
            raise ValueError(f"{tuple(y.shape)} are not the samples of all processes")
        first, last = self._total[0], self._total[1]
        return y.narrow(side.axis, first, last - first)

    # --- describing -----------------------------------------------------------------

    @property
    def terms(self) -> list:
        return [(1.0, op) for op, _ in self.parts]

    @property
    def _label(self) -> str:
        text = []
        if len(self.parts) > 1:
            text.append(
                f"{len(self.parts)} parts on "
                + ", ".join(str(d or "the input's device") for _, d in self.parts)
            )
        if self.group is not None:
            rank, size = dist.get_rank(self.group), dist.get_world_size(self.group)
            text.append(
                f"process {rank + 1} of {size} ({dist.get_backend(self.group)}, "
                f"{torch.get_num_threads()} threads)"
            )
        side = self._outputs
        if side.axis is None:
            text.append("results added up")
        elif side.ranks is not None and self.group is not None:
            text.append(f"results exchanged along axis {side.axis}")
        return "; ".join(text)

    def _name(self) -> str:
        return f"Distributed[{self.parts[0][0]._name()}]"


class _Normal(Distributed):
    """``A^H A``: the sum of the parts' own, or their block diagonal."""

    toeplitz = False

    @property
    def H(self) -> LinearOperator:
        return self


def _on(device: torch.device):
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()  # fmt: skip # noqa: E501


def _exchange(out: torch.Tensor, side: _Side, group) -> None:
    """Every process's parts of ``out`` to all the others, in place: a
    broadcast of each, which takes parts of unequal size and no memory."""
    waiting = []
    for rank, places in enumerate(side.ranks):
        source = dist.get_global_rank(group, rank)
        mine = rank == dist.get_rank(group)
        for at, n in places:
            piece = out.narrow(side.axis, at, n)
            packed = piece if piece.is_contiguous() else piece.contiguous()
            work = dist.broadcast(
                torch.view_as_real(packed), source, group=group, async_op=True
            )
            waiting.append((work, None if mine else piece, packed))
    for work, piece, packed in waiting:
        work.wait()
        if piece is not None and packed is not piece:
            piece.copy_(packed)


# --- making one ---------------------------------------------------------------------


def distribute(
    encoding: LinearOperator | Callable[[Part], LinearOperator],
    *,
    devices: Sequence[torch.device | str] | None = None,
    group=None,
    axis: int = 0,
    image_axis: int | None = None,
    low_memory: bool | None = None,
) -> LinearOperator:
    """An encoding whose parts run on several cards or in several processes.

    In a program started with ``torchrun`` (``torch.distributed`` initialised),
    every process computes one part, on the device its tensors are on.
    Otherwise the parts go to the cards of this computer, one each; with one
    card or none the encoding is returned as it is.

    Parameters
    ----------
    encoding : operator, or function of a :class:`Part`
        An operator is cut along its coils (its leading output axis).  A
        function builds a part, along any axis::

            mr.distribute(lambda part: mr.Sense(part(maps), traj=part.whole(traj)))

        ``part(t)`` is the part's share of a tensor along its first axis and
        ``part.whole(t)`` a tensor that all parts use.  A process that reads
        only ``maps[part.range(coils)]`` from its file never holds the rest.
    devices : sequence of devices, optional
        Those that this process computes on, a part to each.
    group : optional
        The processes that share the encoding, if not all of them
        (``torch.distributed.new_group``).
    axis : int
        The axis of the samples the parts lie along.
    image_axis : int, optional
        The axis of the image the parts lie along, for frames or slices that
        are encoded independently.  By default every part encodes the whole
        image, and ``A.H`` adds up what the parts make of it.
    low_memory : bool, optional
        For non-Cartesian samples ``A.N`` is a convolution with a function
        that can be larger than all the maps.  By default pairs of
        neighbouring devices divide it where that leaves each with less, and
        more of them where it would not fit otherwise.  True divides it as
        far as the number of devices allows (a multiple of 2, 4 or 8), which
        is slower; False gives every device all of it, for its own coils.

    Every process holds the whole image and only its own samples: ``A(x)`` and
    the ``y`` of ``A.H(y)`` are this process's (``A.share(y)`` cuts them out of
    all of them), while images are equal in all processes.  All processes
    therefore apply the operator, and run the solvers on it, the same number
    of times.  A loss on the samples is this process's share of the whole loss;
    the gradient of an image is that of the sum of the shares.  Tensors that
    require a gradient and are cut by ``part`` get their whole gradient in
    every process.
    """
    if group is None and dist.is_available() and dist.is_initialized():
        group = dist.group.WORLD
    if group is not None and dist.get_world_size(group) == 1:
        group = None
    if devices is None:
        cards = torch.cuda.device_count() if group is None else 0
        devices = [f"cuda:{i}" for i in range(cards)] if cards > 1 else [None]
    devices = [None if d is None else torch.device(d) for d in devices]
    if not devices:
        raise ValueError("devices is empty")
    rank, size = 0, 1
    if group is not None:
        rank, size = dist.get_rank(group), dist.get_world_size(group)
    here, count = len(devices), size * len(devices)

    seen: dict = {}

    def make(k: int, encoding) -> LinearOperator:
        part = Part(rank * here + k, count, devices[k], group)
        part.seen = seen
        if isinstance(encoding, LinearOperator):
            return encoding if count == 1 else _cut(encoding, part)
        op = encoding(part)
        if not isinstance(op, LinearOperator):
            raise TypeError(f"the function made {type(op).__name__}, not an operator")
        return op

    ops, error = [], None
    try:
        ops = [make(k, encoding) for k in range(here)]
    except Exception as e:
        if group is None:
            raise
        error = e
    if count == 1:
        return ops[0]
    mine = {
        "error": None if error is None else f"{type(error).__name__}: {error}",
        "shapes": [(op.ishape, op.oshape) for op in ops],
        "where": (socket.gethostname(), *_places(ops, devices)),
        "code": _code(),
        "wish": None,
    }
    if error is None and axis == 0 and image_axis is None:
        mine["wish"] = _wish(ops, count, low_memory)
    known = [mine]
    if group is not None:
        # So that a process that failed, or was given something else, is an
        # error in all of them and not a wait that never ends.
        known = [None] * size
        dist.all_gather_object(known, mine, group=group)
        if error is not None:
            raise error
        for r, other in enumerate(known):
            if other["error"] is not None:
                raise RuntimeError(f"process {r} could not make its part: {other['error']}")  # fmt: skip # noqa: E501
        if len({k["code"] for k in known}) > 1:
            warnings.warn(
                "the processes run on different processors or versions of PyTorch: "
                "their images may drift apart by rounding, and a solver with a "
                "tolerance may stop at different iterations. Give it iters alone.",
                stacklevel=2,
            )
    images = _laid([[i for i, _ in k["shapes"]] for k in known], image_axis, "images")
    samples = _laid([[o for _, o in k["shapes"]] for k in known], axis, "samples")
    inputs = _side(images, image_axis, rank, whole=True)
    outputs = _side(samples, axis, rank, whole=group is None)
    share = max(
        sum(k["where"].count(w) for k in known if k["where"][0] == mine["where"][0])
        for w in mine["where"][1:]
    )
    makers, wishes = None, [k["wish"] for k in known]
    if all(w is not None and w[1] == wishes[0][1] for w in wishes):
        splits = max(w[0] for w in wishes)
        if splits and all(w[0] for w in wishes):
            coils = [o[0] for k in known for _, o in k["shapes"]]
            ops, makers = _divided(ops, rank * here, count, coils, splits, group)
    parts = list(zip(ops, devices, strict=True))
    out = Distributed(parts, inputs, outputs, group, share)
    out._makers = makers
    if group is not None:
        at, n = samples[1][rank][0][0], outputs.shape[outputs.axis]
        out._total = (at, at + n, samples[2])
    how = {"axis": axis, "image_axis": image_axis, "low_memory": low_memory}
    return _noticing(out, encoding, make, seen, how)


def _noticing(out: Distributed, encoding, make, seen: dict, how: dict) -> Distributed:
    """``out``, which notices what is written into the tensors its parts were made from
    (``seen``: their counters): a process then makes its own parts again, without the
    others."""
    if _origin._off():
        return out
    counts, loose = dict(seen), []
    given = _origin._noted(encoding, counts, loose)
    for op, _ in out.parts:
        if (origin := op.__dict__.get("_origin")) is not None:
            counts.update(origin.counts)
    if not counts:
        return out
    learned = live(out)
    # Otherwise not kept: the whole may go once the parts are made.
    for kept, whole in loose if learned else ():
        kept.held = whole
    devices, shared = [d for _, d in out.parts], out._makers is not None
    inputs, outputs, group = out._inputs, out._outputs, out.group
    share, total = out._share, out._total

    def again(encoding) -> Distributed:
        if group is None:
            return distribute(encoding, devices=devices, **how)
        if shared:  # a function that all processes made together
            raise _origin._Lost
        seen.clear()
        parts = [(make(k, encoding), d) for k, d in enumerate(devices)]
        new = Distributed(parts, inputs, outputs, group, share)
        new._total = total
        return _noticing(new, encoding, make, seen, how)

    out._origin = _origin.Origin((again, (given,), {}), counts, learned, learned)
    return out


def _places(ops, devices) -> list[str]:
    """What the parts run on, a card by the name no other card has: processes
    that see one card each all call it cuda:0."""
    from ._precond import _device

    names = []
    for op, d in zip(ops, devices, strict=False):
        d = _device(op, None) if d is None else d
        if d.type == "cuda":
            names.append(str(torch.cuda.get_device_properties(d).uuid))
        else:
            names.append(d.type)
    return names


def _code() -> tuple:
    from ._runtime import cpu_level

    return torch.__version__, cpu_level()


def _laid(shapes: list[list[tuple]], axis: int | None, what: str):
    """``(axis, places of every process's parts, whole shape)``."""
    first = shapes[0][0]
    if axis is not None:
        if not -len(first) <= axis < len(first):
            raise ValueError(f"axis {axis} is out of range for {what} of {first}")
        axis %= len(first)
    places, at = [], 0
    for one in shapes:
        places.append([])
        for s in one:
            same = len(s) == len(first) and all(
                a == b
                for d, (a, b) in enumerate(zip(s, first, strict=True))
                if d != axis
            )
            if not same:
                raise ValueError(f"the parts have {what} that do not fit: {first} and {s}")  # fmt: skip # noqa: E501
            if axis is not None:
                places[-1].append((at, s[axis]))
                at += s[axis]
    whole = first if axis is None else (*first[:axis], at, *first[axis + 1 :])
    return axis, places, tuple(whole)


def _side(laid, axis: int | None, rank: int, whole: bool) -> _Side:
    axis, places, shape = laid
    if axis is None:
        return _Side(shape)
    if whole:
        return _Side(shape, axis, places[rank], places)
    mine, start = places[rank], places[rank][0][0]
    n = sum(m for _, m in mine)
    return _Side(
        (*shape[:axis], n, *shape[axis + 1 :]), axis, [(a - start, m) for a, m in mine]
    )
