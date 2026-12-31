"""Cartesian k-space read at a table of positions rather than under a mask.

A port of bartorch's ``_CartesianSampled`` (src/bartorch/linop/_mri.py) and of
the kernel it builds in src/csrc/ops/grid.c (``grid_kernel``,
``grid_compress``, ``points_host_normal``): the samples are a list, nothing
the size of the grid is held for them, and the normal operator never looks at
the list again.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Sequence

import torch

from ._autograd import constant, live, recorded
from ._linop import (
    _DERIVED,
    Diagonal,
    LinearOperator,
    Mix,
    _once,
    _tensor_type,
    as_given,
    bare,
)


def _checked(positions: torch.Tensor, frames: int | None, spatial: tuple[int, ...]):
    """Positions as int64, checked as bartorch's ``_checked_positions`` does."""
    if positions.is_floating_point() or positions.is_complex():
        raise ValueError("positions are integer indices on the grid")
    pos = positions.to(torch.int64)
    if pos.dim() < 2:
        raise ValueError(f"positions are ([frames,] shots, d), not {tuple(pos.shape)}")
    lead = tuple(pos.shape[:-2])
    if frames is None and lead:
        raise ValueError(f"positions over frames {lead} need a basis to contract them")
    if frames is not None and lead != (frames,):
        raise ValueError(f"positions over frames {lead}, and a basis of {frames}")
    d = int(pos.shape[-1])
    if not 1 <= d <= len(spatial):
        raise ValueError(f"positions of {d} indices, for a grid of {spatial}")
    padding = (pos == -1).all(-1)
    sizes = torch.tensor(spatial[:d], device=pos.device)
    inside = ((pos >= 0) & (pos < sizes)).all(-1)
    if not bool((padding | inside).all()):
        raise ValueError(
            f"a position lies outside the grid {spatial[:d]}, and is not padding"
        )
    return pos


class _Problem(ctypes.Structure):
    """``Problem`` of runtime/sampled.h."""

    _fields_ = [
        *[(n, ctypes.c_void_p) for n in ("x", "out", "place", "weights", "basis")],
        *[(n, ctypes.c_void_p) for n in ("reached", "start", "entries")],
        *[
            (n, ctypes.c_int64)
            for n in (
                "coils",
                "coefficients",
                "places",
                "readout",
                "frames",
                "shots",
                "reached_count",
            )
        ],
        ("adjoint", ctypes.c_int32),
    ]


_GRAM_AXES = 8  # runtime/sampled.h


class _GramProblem(ctypes.Structure):
    """The strided sample weights and the packed output of GramProblem."""

    _fields_ = [
        *[
            (n, ctypes.c_void_p)
            for n in (
                "weights",
                "basis",
                "between",
                "reached",
                "start",
                "entries",
                "out",
                "table",
            )
        ],
        *[
            (n, ctypes.c_int64)
            for n in ("places", "readout", "frames", "shots", "coefficients", "U")
        ],
        ("sizes", ctypes.c_int64 * _GRAM_AXES),
        ("strides", ctypes.c_int64 * _GRAM_AXES),
        *[(n, ctypes.c_int32) for n in ("entry_rank", "rank", "real", "wide")],
    ]


def _checked_places(place: torch.Tensor, frames: int | None, spatial: tuple[int, ...]):
    """Places given flat, in 32 bits where that is enough."""
    if place.is_floating_point() or place.is_complex():
        raise ValueError("places are integer indices on the grid")
    if frames is not None and (place.dim() < 2 or place.shape[0] != frames):
        raise ValueError(f"places over {tuple(place.shape)}, and a basis of {frames}")
    if place.numel():
        low, high = torch.aminmax(place)
        if int(low) < -1 or int(high) >= math.prod(spatial):
            raise ValueError(f"a place lies outside the grid {spatial}")
    small = max(math.prod(spatial), place.numel()) < 2**31
    return place.to(torch.int32 if small else torch.int64)


def _problem(x, out, place, w, B, reached, start, entries, **sizes):
    at = lambda t: None if t is None else t.data_ptr()  # noqa: E731
    frames = 1 if B is None else B.shape[0]
    return _Problem(
        *(at(t) for t in (x, out, place, w, B, reached, start, entries)),
        sizes["coils"],
        1 if B is None else B.shape[1],
        sizes["places"],
        sizes["readout"],
        frames,
        (w if place is None else place).numel() // frames,
        len(reached),
        sizes["adjoint"],
    )


def _launch(lib, x, out, place, w, B, reached, start, entries, **sizes) -> None:
    """One gather or scatter of runtime/sampled.h, on the device of ``x``."""
    problem = _problem(x, out, place, w, B, reached, start, entries, **sizes)
    kind, last = x.device.type, ()
    if kind == "cuda":
        last = (ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream),)
    if getattr(lib, f"mrlang_{kind}_sampled")(ctypes.byref(problem), *last):
        raise RuntimeError("the card refused the gather or scatter of the samples")


class Lines(LinearOperator):
    """Whole readouts of k-space ``(coils, partitions, y, x)`` as ``(coils, lines, x)``,
    line ``l`` the row ``at[l]`` of ``partitions * y`` times ``weights[l]``; -1 is
    padding.  For a kernel of maps, transforms along the two outer axes and this
    (``mri.lines``, runtime/cuda/lines/lined.cuh); a transform along the readout is
    taken on the lines."""

    def __init__(self, at: torch.Tensor, weights: torch.Tensor, ishape) -> None:
        self.at, self.weights = at.to(torch.int32), weights.to(torch.complex64)
        self.ishape = tuple(ishape)
        self.oshape = (*self.ishape[:-3], at.numel(), self.ishape[-1])

    def _emit(self, e) -> str:
        i, w = _tensor_type(1, torch.int32), _tensor_type(1, torch.complex64)
        given = f"{e.weight(self.at, i)}, {e.weight(self.weights, w)}"
        return e.emit(f"mri.lines {given} : {i}, {w} as {self.type}")


class Sampled(LinearOperator):
    """K-space on a grid, read at the positions that were sampled.

    Parameters
    ----------
    positions : integer tensor ``([frames,] shots, d)``
        Indices along the first ``d`` spatial axes; a row of ``-1`` is
        padding.  With ``d`` the number of spatial axes every position is a
        single sample on the grid, as non-Cartesian samples are once they are
        gridded (iGROG), and the output is ``(*batch, [frames,] shots)``.
        With fewer -- ``(y,)`` in 2-D, ``(z, y)`` in 3-D -- each position is a
        phase encode with its whole readout:
        ``(*batch, [frames,] shots, x)``.
    shape : ``(*batch, [coefficients,] *spatial)``
        The k-space the positions index.
    ndim : int
        Number of spatial axes; by default the number of indices.
    weights : tensor ``([frames,] shots)``, optional
        Applied to the samples, conjugated on the adjoint.
    basis : tensor ``(coefficients, frames)``, optional
        Frame ``t`` reads ``sum_a basis[a, t] x[a]``.
    flat : bool
        ``positions`` are single numbers ``([frames,] *samples)``: places in
        the grid ravelled with its last axis fastest, -1 for padding.  In 32
        bits they are used as they lie, without a copy.

    ``N`` is a function on the grid, summed from the samples once: the number
    of samples at each place (their weights squared), or with a basis the
    upper triangle of a matrix across the coefficients, real when the basis
    is.  ``Sampled @ FFT @ Coils`` therefore has the normal of a Cartesian
    scan, on the image's own grid: one set, not the eight of a NUFFT.
    """

    _on_grid = True  # for the planner: all threads work on one coil
    _native = True
    toeplitz = True

    _learns = "weights", "basis"

    def __init__(
        self,
        positions: torch.Tensor,
        shape: Sequence[int],
        ndim: int | None = None,
        weights: torch.Tensor | None = None,
        basis: torch.Tensor | None = None,
        storage: torch.dtype | None = None,
        *,
        flat: bool = False,
    ) -> None:
        shape = tuple(int(n) for n in shape)
        if not isinstance(positions, torch.Tensor):
            # It would take a tensor to PyTorch's default device.
            positions = torch.as_tensor(positions)
        if flat and ndim is None:
            raise ValueError("flat places need ndim, the number of spatial axes")
        d = int(ndim) if flat else int(positions.shape[-1])
        ndim = d if ndim is None else int(ndim)
        if basis is not None and basis.dim() != 2:
            raise ValueError(
                f"a basis is (coefficients, frames), not {tuple(basis.shape)}"
            )
        lead = len(shape) - ndim - (basis is not None)
        if lead < 0:
            raise ValueError(f"{shape} has no room for {ndim} spatial axes")
        self.spatial = shape[len(shape) - ndim :]
        frames = None if basis is None else int(basis.shape[1])
        check = _checked_places if flat else _checked
        positions = check(positions, frames, self.spatial)
        self._entries = tuple(positions.shape if flat else positions.shape[:-1])
        self._made = positions.device  # where the normal's function is made
        if basis is not None and shape[lead] != basis.shape[0]:
            raise ValueError(
                f"a basis of {basis.shape[0]} coefficients, for {shape[lead]} of them"
            )
        if weights is not None and tuple(weights.shape) != self._entries:
            raise ValueError(
                f"weights of {tuple(weights.shape)}, "
                f"for positions of {tuple(positions.shape)}"
            )
        self.weights, self.basis, self.storage = weights, basis, storage
        if recorded(*(t for t in (weights, basis) if t is not None)):
            self._live = weights, basis
            self.weights, self.basis = (
                None if t is None else constant(t) for t in (weights, basis)
            )
        self.batch, self.d = shape[:lead], d
        self.rest = self.spatial[d:]
        self.ishape = shape
        self.oshape = (*self.batch, *self._entries, *self.rest)
        self.adjoint = False
        # For the compiled gather and scatter (runtime/sampled.h, bartorch's
        # sampled_gather and sampled_scatter): an entry's place, one index
        # along the positions' axes or -1 for padding, and the entries of
        # every place the table reaches (bartorch's csr).  Made where the
        # positions are, in 32 bits; the positions are not kept beside it.
        places, count = math.prod(self.spatial[:d]), math.prod(self._entries)
        kind = torch.int32 if max(places, count) < 2**31 else torch.int64
        if flat:
            place = positions
        else:
            place = torch.zeros(self._entries, dtype=kind, device=positions.device)
            for a in range(d):
                place.mul_(self.spatial[a]).add_(positions[..., a])
            place.masked_fill_(positions[..., 0] < 0, -1)
        place = place.contiguous().reshape(-1)
        order = torch.argsort(place, stable=True)
        padding = int((place < 0).sum())  # sorted to the front
        order = order[padding:].to(kind, copy=True)
        reached, counts = torch.unique_consecutive(place[order], return_counts=True)
        start = torch.zeros(len(reached) + 1, dtype=kind, device=place.device)
        torch.cumsum(counts, 0, out=start[1:])
        self._table = (place, reached, start, order)
        self._compiled: dict = {}

    @property
    def positions(self) -> torch.Tensor:
        """The table of positions, from the places kept of it."""
        place = self._table[0].reshape(self._entries).to(torch.int64)
        axes, rest = [], place.clamp(min=0)
        for n in reversed(self.spatial[: self.d]):
            axes.append(rest % n)
            rest = rest // n
        out = torch.stack(axes[::-1], -1)
        return out.masked_fill_((place < 0)[..., None], -1)

    def _reversed(self) -> LinearOperator:
        return self._turned()

    def _unitary(self):
        """Reading back what was laid at places of their own."""
        place, reached = self._table[:2]
        if self.weights is not None or self.basis is not None:
            return None
        if len(reached) != place.numel():
            return None
        this = (Sampled, self.batch, id(self._table))
        turned = self.adjoint
        return (*this, turned), (*this, not turned), turned, not turned

    def _split(self, present: bool):
        """Along the coils: the same table for every one."""
        if not present or not self.batch:
            return None

        def build(n, take):
            other = object.__new__(Sampled)
            other.__dict__.update(
                {k: v for k, v in self.__dict__.items() if k not in _DERIVED}
            )
            other.batch = (n, *self.batch[1:])
            other.ishape = (n, *self.ishape[1:])
            other.oshape = (n, *self.oshape[1:])
            device = getattr(take, "device", None)
            if device is not None:
                other._made = torch.empty(0, device=device).device
            return other

        return True, build

    def _here(self, device):
        """The table, the weights and the basis (frames first) on ``device``."""
        if device not in self._compiled:
            w = B = None
            if self.weights is not None:
                w = self.weights.detach().to(device, torch.complex64).contiguous()
            if self.basis is not None:
                B = self.basis.detach().to(device, torch.complex64).T.contiguous()
            self._compiled[device] = (*(t.to(device) for t in self._table), w, B)
        return self._compiled[device]

    def _solver_step(self, program, x, y):
        """Keep the table alive when the solver binds its buffers per product."""
        from ._runtime import sampled_library

        kind = program.device.type
        fn = getattr(sampled_library(kind), f"mrlang_{kind}_sampled_step", None)
        if fn is None or self._table[0].dtype != torch.int32:
            return False
        table = self._here(program.device)
        place, reached, start, entries, weights, basis = table
        problem = _problem(
            None,
            None,
            place,
            weights,
            basis,
            reached,
            start,
            entries,
            coils=math.prod(self.batch),
            places=math.prod(self.spatial[: self.d]),
            readout=math.prod(self.rest),
            adjoint=int(self.adjoint),
        )
        words = [0, 0, 0, 0, ctypes.addressof(problem)]
        if kind == "cuda":
            words.append(torch.cuda.current_stream(program.device).cuda_stream)
        program.call(
            ctypes.cast(fn, ctypes.c_void_p), words, 2, x, y, keep=(table, problem)
        )
        return True

    def _run_compiled(self, x: torch.Tensor) -> torch.Tensor | None:
        """Through the module of runtime/sampled.h, where it is built."""
        from ._runtime import sampled_library

        kind = x.device.type
        lib = sampled_library(kind) if x.dtype == torch.complex64 else None
        place, reached, start, entries, w, B = self._here(x.device)
        if lib is None or place.dtype != torch.int32:
            return None
        x = x.resolve_conj().contiguous()
        # On the host the adjoint is handed zeros nobody has touched yet.
        zeros = self.adjoint and kind == "cpu"
        make = torch.zeros if zeros else torch.empty
        out = make(self.oshape, dtype=x.dtype, device=x.device)
        _launch(
            lib,
            *(x, out, place, w, B, reached, start, entries),
            coils=math.prod(self.batch),
            places=math.prod(self.spatial[: self.d]),
            readout=math.prod(self.rest),
            adjoint=2 if zeros else int(self.adjoint),
        )
        return out

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        out = self._run_compiled(x)
        if out is not None:
            return out
        place, *_, w, B = self._here(x.device)
        flat, B = place.clamp(min=0), None if B is None else B.T
        nb, places = len(self.batch), math.prod(self.spatial[: self.d])
        table = self._entries
        valid = (place >= 0).to(torch.complex64)  # padding: place zero, times 0
        w = valid if w is None else valid * w.reshape(-1)
        w = w.reshape(*table, *(1,) * len(self.rest))
        if not self.adjoint:
            out = torch.empty(self.oshape, dtype=x.dtype, device=x.device)
            if B is None:
                grid = x.reshape(*self.batch, places, *self.rest)
                out.copy_(grid.index_select(nb, flat).reshape(self.oshape))
            else:
                # A coefficient at a time: nothing of coefficients x frames x
                # shots is made.
                out.zero_()
                grid = x.reshape(*self.batch, B.shape[0], places, *self.rest)
                lift = (-1, *(1,) * (len(table) - 1 + len(self.rest)))
                for a in range(B.shape[0]):
                    picked = grid.select(nb, a).index_select(nb, flat)
                    out.addcmul_(picked.reshape(self.oshape), B[a].reshape(lift))
            return out.mul_(w)
        y = x * w.conj()
        if B is None:
            grid = torch.zeros(
                (*self.batch, places, *self.rest), dtype=x.dtype, device=x.device
            )
            grid.index_add_(nb, flat, y.reshape(*self.batch, -1, *self.rest))
            return grid.reshape(self.oshape)
        grid = torch.zeros(
            (*self.batch, B.shape[0], places, *self.rest),
            dtype=x.dtype,
            device=x.device,
        )
        lift = (-1, *(1,) * (len(table) - 1 + len(self.rest)))
        for a in range(B.shape[0]):
            part = (y * B[a].conj().reshape(lift)).reshape(*self.batch, -1, *self.rest)
            grid.select(nb, a).index_add_(nb, flat, part)
        return grid.reshape(self.oshape)

    def _apply_live(self, x: torch.Tensor, _: bool) -> torch.Tensor:
        """The same with every operation recorded, a coefficient at a time."""
        weights, B = self._live
        place = self._table[0].to(x.device)
        flat, valid = place.clamp(min=0).long(), (place >= 0).to(torch.complex64)
        nb, table, ones = len(self.batch), self._entries, (1,) * len(self.rest)
        w = valid if weights is None else valid * weights.to(x.device).reshape(-1)
        w = w.reshape(*table, *ones)
        rows = [None]
        if B is not None:
            lift = (-1, *(1,) * (len(table) - 1), *ones)
            rows = [row.to(x.device).reshape(lift) for row in B]
        places = math.prod(self.spatial[: self.d])
        grid = (*self.batch, places, *self.rest)
        out = []
        for a, row in enumerate(rows):
            if self.adjoint:
                y = x * (w if row is None else w * row).conj()
                zero = torch.zeros(grid, dtype=x.dtype, device=x.device)
                part = y.reshape(*self.batch, -1, *self.rest)
                out.append(zero.index_add(nb, flat, part))
            else:
                one = x if row is None else x.select(nb, a)
                read = one.reshape(grid).index_select(nb, flat)
                read = read.reshape(self.oshape)
                out.append(read if row is None else read * row)
        if not self.adjoint:
            return sum(out[1:], start=out[0]) * w
        return (out[0] if B is None else torch.stack(out, nb)).reshape(self.oshape)

    def _between(self, weights: LinearOperator) -> torch.Tensor | None:
        """Real weights of the samples, alike over coils, possibly varying
        along the readout. Retain the singleton dimensions as given."""
        w = as_given(bare(weights))
        if self.adjoint or w.is_complex():
            return None
        w = _once(w.expand(self.oshape))
        back = len(self.oshape) - len(self.rest)
        lead = len(self.batch)
        if any(n > 1 for n in w.shape[:lead]):
            return None
        if any(n > 1 for n in w.shape[back:]):
            w = w.reshape(w.shape[lead:])
            return w if w.dim() <= _GRAM_AXES else None
        return w.reshape(w.shape[lead:back]).expand(self._entries)

    def _readout_layout(self, between: torch.Tensor, real: bool, room: int) -> int:
        """The native byte-count decision for the readout-dependent function."""
        from ._runtime import sampled_library

        lib = sampled_library("cpu")
        if lib is None or sampled_library(self._made.type) is None:
            return 0
        coefficients = 1 if self.basis is None else self.basis.shape[0]
        converted = (
            2
            if real and self.basis is not None and self.storage is torch.bfloat16
            else 0
        )
        return lib.mrlang_cpu_sampled_gram_plan(
            math.prod(self.batch),
            coefficients,
            math.prod(self.spatial[: self.d]),
            math.prod(self.rest),
            len(self._table[1]),
            4 if real else 8,
            converted,
            (
                4 * between.numel()
                if between.device != self._made or between.dtype != torch.float32
                else 0
            ),
            room,
        )

    def _takes(self, weights: LinearOperator) -> bool:
        if live(self) or (w := self._between(weights)) is None:
            return False
        if w.dim() == len(self._entries):
            return True
        from ._stream import budget

        # A complex basis may yield real matrices, but counting complex entries
        # first is conservative and doesn't need to read the basis to plan.
        real = self.basis is None or not self.basis.is_complex()
        return bool(self._readout_layout(w, real, budget(self._made)))

    def _taken(self, weights: LinearOperator) -> LinearOperator:
        return self._normal(self._between(weights))

    def _readout_normal(self, between: torch.Tensor, real: bool) -> LinearOperator:
        """The same carried weights with a readout-dependent function on the
        grid. Let sampled.h sum the packed Gram directly, not the coil images."""
        from ._runtime import sampled_library

        device = self._made
        place, reached, start, entries, w, B = self._here(device)
        places, readout = math.prod(self.spatial[: self.d]), math.prod(self.rest)
        rank = 1 if B is None else B.shape[1]
        pairs = rank * (rank + 1) // 2
        # CarryWeights already admitted the peak under the budget; choose the
        # actual layout by bytes (a complex basis may have proved real).
        layout = self._readout_layout(between, real, 2**63 - 1)
        if not layout:
            raise RuntimeError("no sampled Gram layout after CarryWeights")
        dtype = torch.float32 if real else torch.complex64
        table = None
        if layout == 2:
            table = torch.full(self.spatial, -1, dtype=torch.int32, device=device)
            K = torch.empty((pairs, len(reached) * readout), dtype=dtype, device=device)
        else:
            K = torch.zeros((pairs, *self.spatial), dtype=dtype, device=device)
        # Conversion may copy the compact weight tensor only; expand is a view.
        weight = between.to(device, torch.float32)
        weight = weight.expand(*self._entries, *self.rest)

        def at(t):
            return None if t is None else t.data_ptr()

        frames = 1 if B is None else B.shape[0]
        problem = _GramProblem(
            *(at(t) for t in (w, B, weight, reached, start, entries, K, table)),
            places,
            readout,
            frames,
            place.numel() // frames,
            rank,
            len(reached),
            (ctypes.c_int64 * _GRAM_AXES)(*weight.shape),
            (ctypes.c_int64 * _GRAM_AXES)(*weight.stride()),
            len(self._entries),
            weight.dim(),
            real,
            place.dtype == torch.int64,
        )
        kind = device.type
        last = (
            (ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream),)
            if kind == "cuda"
            else ()
        )
        if getattr(sampled_library(kind), f"mrlang_{kind}_sampled_gram")(
            ctypes.byref(problem), *last
        ):
            raise RuntimeError("the device refused the sampled Gram function")
        if self.basis is None:
            out = Diagonal(K[0], self.ishape)
        else:
            out = Mix(
                K,
                self.ishape,
                axis=len(self.batch),
                packed=True,
                storage=self.storage if real else None,
                places=table,
            )
        out._why = "readout-dependent sample weights summed once on the grid"
        return out

    def _energy_at_places(
        self, device: torch.device, real: bool, between: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``sum conj(B[i]) B[j] |w|^2``, times what is ``between``, over the
        entries of every place the
        table reaches, ``(pairs, reached)``, the pairs i <= j in the order of
        :func:`_linop.pack_upper`.  It is the scatter of the weights
        themselves, with the products of the basis for a basis, on a grid of
        the places reached: no array of the whole grid is made."""
        from ._runtime import sampled_library

        place, reached, start, entries, w, B = self._here(device)
        U, count = len(reached), place.numel()
        lib = sampled_library(device.type) if place.dtype == torch.int32 else None
        if w is None:
            w = torch.ones(count, dtype=torch.complex64, device=device)
        w = w.reshape(-1)
        x = w if between is None else w * between.to(device).reshape(-1)
        near = torch.arange(U, dtype=place.dtype, device=device)
        slim = None
        if device.type == "cpu" or lib is None:  # an entry's place among them
            slim = torch.full_like(place, -1)
            slim[entries.long()] = near.repeat_interleave(torch.diff(start))
        ranks = 1 if B is None else B.shape[1]
        pairs = [(i, j) for j in range(ranks) for i in range(j + 1)]
        kind = torch.float32 if real else torch.complex64
        K = torch.empty((len(pairs), U), dtype=kind, device=device)
        # A pair at a time on a card, as many as there are threads on the host.
        some = torch.get_num_threads() if device.type == "cpu" else 1
        for first in range(0, len(pairs), some):
            part = pairs[first : first + some]
            G = torch.ones((1, 1), dtype=torch.complex64, device=device)
            if B is not None:  # the scatter takes the conjugate of its basis
                G = torch.stack([B[:, i] * B[:, j].conj() for i, j in part], 1)
                G = G.resolve_conj().contiguous()
            out = torch.empty((len(part), U), dtype=torch.complex64, device=device)
            if lib is not None:
                _launch(
                    lib,
                    *(x, out, slim, w, G, near, start, entries),
                    **{"coils": 1, "places": U, "readout": 1, "adjoint": 1},
                )
            else:
                kept, frame = slim >= 0, count // len(G)
                energy = (x * w.conj()).reshape(len(G), frame)
                for k, line in enumerate(out):
                    each = (energy * G[:, k, None].conj()).reshape(-1)
                    line.zero_().index_add_(0, slim[kept].long(), each[kept])
            K[first : first + some] = out.real if real else out
        return K

    def _on_encodes(self) -> torch.Tensor:
        """The packed matrix of the normal over ``(entries, *phase encodes)``."""
        from ._nufft import _basis_is_real

        real = self.basis is None or _basis_is_real(self.basis)
        K = self._energy_at_places(self._made, real)
        encodes = self.spatial[: self.d]
        whole = K.new_zeros((K.shape[0], math.prod(encodes)))
        return whole.index_copy_(1, self._table[1].to(K.device).long(), K).reshape(
            -1, *encodes
        )

    def _normal(self, between: torch.Tensor | None = None) -> LinearOperator:
        """The function of the grid this reading has as its normal: bartorch's
        ``grid_kernel`` summed from the samples, kept as ``grid_compress``
        keeps it (the upper triangle, and real where the basis is)."""
        from ._nufft import _basis_is_real

        if self.adjoint:
            return self._squared()
        places = math.prod(self.spatial[: self.d])
        kshape = (*self.spatial[: self.d], *(1,) * len(self.rest))
        device = self._made
        reached = self._table[1].to(device)
        real = self.basis is None or _basis_is_real(self.basis)
        if between is not None and between.dim() > len(self._entries):
            return self._readout_normal(between, real)
        K = self._energy_at_places(device, real, between)
        # Only the places that were sampled hold a matrix, and with whole
        # readouts a place stands for its readout: the matrix is kept there
        # alone and read through a table of places (bartorch keeps the plane
        # alone, grid.c ``varying``, and only where it is not zero,
        # ``compress_psf``).  The table is 4 bytes a voxel, so it is used where
        # that is less than what it saves.
        storage = self.storage if real else None
        element = (2 if storage is torch.bfloat16 else 4) * (1 if real else 2)
        voxels = math.prod(self.spatial)
        saved = (voxels - len(reached)) * K.shape[0] * element
        table = None
        if self.basis is not None and saved > 4 * voxels:
            table = torch.full((places,), -1, dtype=torch.int32, device=device)
            table[reached.long()] = torch.arange(
                len(reached), dtype=torch.int32, device=device
            )
            table = table.reshape(kshape).expand(self.spatial).contiguous()
        else:
            whole = K.new_zeros((K.shape[0], places))
            K = whole.index_copy_(1, reached.long(), K).reshape(-1, *kshape)
        if self.basis is None:
            out = Diagonal(K[0], self.ishape)
        else:
            if table is None:
                K = K.expand(-1, *self.spatial).contiguous()
            out = Mix(
                K,
                self.ishape,
                axis=len(self.batch),
                packed=True,
                storage=storage,
                places=table,
            )
        out._why = (
            "samples given on the grid: one function on the image's own "
            "grid, summed from them once"
        )
        return out

    @property
    def _label(self) -> str:
        shots = math.prod(self._entries)
        what = (
            "single samples on the grid"
            if not self.rest
            else "phase encodes with their readouts"
        )
        return (
            f"{shots} {what}; normal by one function on the grid "
            f"{self.spatial[: self.d]}, no samples at run time"
        )

    def _name(self) -> str:
        return f"Sampled{'.H' if self.adjoint else ''}"
