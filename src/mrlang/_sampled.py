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

from ._linop import _DERIVED, Diagonal, LinearOperator, Mix


def _checked(positions: torch.Tensor, frames: int | None, spatial: tuple[int, ...]):
    """Positions as int64, checked as bartorch's ``_checked_positions`` does."""
    pos = torch.as_tensor(positions)
    if pos.is_floating_point() or pos.is_complex():
        raise ValueError("positions are integer indices on the grid")
    pos = pos.to(torch.int64)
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

    ``N`` is a function on the grid, summed from the samples once: the number
    of samples at each place (their weights squared), or with a basis the
    upper triangle of a matrix across the coefficients, real when the basis
    is.  ``Sampled @ FFT @ Coils`` therefore has the normal of a Cartesian
    scan, on the image's own grid: one set, not the eight of a NUFFT.
    """

    _native = True
    toeplitz = True

    def __init__(
        self,
        positions: torch.Tensor,
        shape: Sequence[int],
        ndim: int | None = None,
        weights: torch.Tensor | None = None,
        basis: torch.Tensor | None = None,
        storage: torch.dtype | None = None,
    ) -> None:
        shape = tuple(int(n) for n in shape)
        d = int(torch.as_tensor(positions).shape[-1])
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
        self.positions = _checked(positions, frames, self.spatial)
        if basis is not None and shape[lead] != basis.shape[0]:
            raise ValueError(
                f"a basis of {basis.shape[0]} coefficients, for {shape[lead]} of them"
            )
        if weights is not None and tuple(weights.shape) != tuple(
            self.positions.shape[:-1]
        ):
            raise ValueError(
                f"weights of {tuple(weights.shape)}, "
                f"for positions of {tuple(self.positions.shape)}"
            )
        self.weights, self.basis, self.storage = weights, basis, storage
        self.batch, self.d = shape[:lead], d
        self.rest = self.spatial[d:]
        self.ishape = shape
        self.oshape = (*self.batch, *self.positions.shape[:-1], *self.rest)
        self.adjoint = False
        # One index along the positions' axes, ravelled; padding reads place
        # zero and is weighted by nothing.
        strides = [math.prod(self.spatial[a + 1 : d]) for a in range(d)]
        host = self.positions.cpu()  # the table is worked out on the host
        valid = (host >= 0).all(-1)
        flat = (host.clamp(min=0) * torch.tensor(strides, device="cpu")).sum(-1)
        w = valid.to(torch.complex64)
        if weights is not None:
            w = w * weights.detach().to("cpu", torch.complex64)
        self._flat, self._w = flat.reshape(-1), w
        self._on: dict = {}
        # For the compiled gather and scatter (runtime/sampled.h, bartorch's
        # sampled_gather and sampled_scatter): an entry's place, or -1, and
        # the entries of every place the table reaches (bartorch's csr).
        place = torch.where(valid.reshape(-1), self._flat, -1)
        order = torch.argsort(place, stable=True)
        order = order[place[order] >= 0]
        reached, counts = torch.unique_consecutive(place[order], return_counts=True)
        start = torch.zeros(len(reached) + 1, dtype=torch.int64)
        start[1:] = torch.cumsum(counts, 0)
        self._table = (place.contiguous(), reached, start, order.contiguous())
        self._compiled: dict = {}

    def _reversed(self) -> LinearOperator:
        return self._turned()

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
            if device is not None:  # where the normal's function is made
                other.positions = self.positions.to(device)
            return other

        return True, build

    def _here(self, device):
        if device not in self._on:
            B = None if self.basis is None else self.basis.to(device, torch.complex64)
            self._on[device] = (self._flat.to(device), self._w.to(device), B)
        return self._on[device]

    def _run_compiled(self, x: torch.Tensor) -> torch.Tensor | None:
        """Through the module of runtime/sampled.h, where it is built."""
        from ._runtime import sampled_library

        kind = x.device.type
        lib = sampled_library(kind) if x.dtype == torch.complex64 else None
        if lib is None:
            return None
        if x.device not in self._compiled:
            w = None
            if self.weights is not None:
                w = self.weights.detach().to(x.device, torch.complex64).contiguous()
            B = None
            if self.basis is not None:  # (frames, coefficients), as it is read
                B = self.basis.detach().to(x.device, torch.complex64).T.contiguous()
            self._compiled[x.device] = (*(t.to(x.device) for t in self._table), w, B)
        place, reached, start, entries, w, B = self._compiled[x.device]
        x = x.resolve_conj().contiguous()
        # On the host the adjoint is handed zeros nobody has touched yet.
        zeros = self.adjoint and kind == "cpu"
        make = torch.zeros if zeros else torch.empty
        out = make(self.oshape, dtype=x.dtype, device=x.device)
        table = tuple(self.positions.shape[:-1])
        at = lambda t: None if t is None else t.data_ptr()  # noqa: E731
        problem = _Problem(
            x.data_ptr(),
            out.data_ptr(),
            *(at(t) for t in (place, w, B, reached, start, entries)),
            math.prod(self.batch),
            1 if B is None else B.shape[1],
            math.prod(self.spatial[: self.d]),
            math.prod(self.rest),
            table[0] if B is not None else 1,
            table[-1],
            len(reached),
            2 if zeros else int(self.adjoint),
        )
        fn = getattr(lib, f"mrlang_{kind}_sampled")
        last = ()
        if kind == "cuda":
            last = (ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream),)
        if fn(ctypes.byref(problem), *last):
            raise RuntimeError("the card refused the gather or scatter of the samples")
        return out

    def _apply_native(self, x: torch.Tensor) -> torch.Tensor:
        out = self._run_compiled(x)
        if out is not None:
            return out
        flat, w, B = self._here(x.device)
        nb, places = len(self.batch), math.prod(self.spatial[: self.d])
        table = tuple(self.positions.shape[:-1])  # ([frames,] shots)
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

    def _normal(self) -> LinearOperator:
        """The function of the grid this reading has as its normal: bartorch's
        ``grid_kernel`` summed from the samples, kept as ``grid_compress``
        keeps it (the upper triangle, and real where the basis is)."""
        from ._linop import keep_places, pack_upper
        from ._nufft import _basis_is_real

        if self.adjoint:
            return self._squared()
        places = math.prod(self.spatial[: self.d])
        flat, w = self._flat.to("cpu"), self._w.to("cpu")  # it may have moved to a card
        energy = (w.real**2 + w.imag**2).to(torch.float64)
        kshape = (*self.spatial[: self.d], *(1,) * len(self.rest))
        device = self.positions.device
        if self.basis is None:
            K = torch.zeros(places, dtype=torch.float64)
            K.index_add_(0, flat, energy.reshape(-1))
            K = K.to(torch.float32).reshape(kshape).to(device)
            out = Diagonal(K, self.ishape)
        else:
            B = self.basis.detach().to("cpu", torch.complex128)
            real = _basis_is_real(self.basis)
            R = B.shape[0]
            K = torch.zeros((R, R, places), dtype=torch.complex128)
            for i in range(R):
                for j in range(i, R):
                    pair = (B[i].conj() * B[j])[:, None] * energy
                    K[i, j].index_add_(0, flat, pair.reshape(-1))
            # Only the places that were sampled hold a matrix, and with
            # whole readouts a place stands for its readout: the matrix
            # is kept there alone and read through a table of places
            # (bartorch keeps the plane alone, grid.c ``varying``, and
            # only where it is not zero, ``compress_psf``).  The table
            # is 4 bytes a voxel, so it is used where that is less than
            # what it saves.
            K = pack_upper(K)
            K = K.real.to(torch.float32) if real else K.to(torch.complex64)
            sampled = torch.zeros(places, dtype=torch.bool)
            sampled[flat] = True
            storage = self.storage if real else None
            element = (2 if storage is torch.bfloat16 else 4) * (1 if real else 2)
            voxels = math.prod(self.spatial)
            saved = (voxels - int(sampled.sum())) * K.shape[0] * element
            table = None
            if saved > 4 * voxels:
                K, table = keep_places(K, sampled)
                table = table.reshape(kshape).expand(self.spatial).contiguous()
                table = table.to(device)
            else:
                K = K.reshape(-1, *kshape).expand(-1, *self.spatial).contiguous()
            out = Mix(
                K.to(device),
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
        shots = math.prod(self.positions.shape[:-1])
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
