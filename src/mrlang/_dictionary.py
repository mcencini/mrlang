"""Matching voxels with a dictionary of signals: an equation of one voxel in PyTorch,
whose best row of a table is a step of the runtime (runtime/formula.h, cones.h)."""

from __future__ import annotations

from typing import NamedTuple

import torch

from . import _formula
from ._runtime import card_hint, formula_library

_SINGLE = {torch.float64: torch.float32, torch.complex128: torch.complex64}


class Match(NamedTuple):
    """What ``Dictionary.match`` finds for every voxel."""

    index: torch.Tensor  #: which atom, int32
    scale: torch.Tensor  #: what it is multiplied by: the proton density, and its phase
    values: torch.Tensor | None  #: ``(n_values, *space)``, those of the atom


class Dictionary:
    """Signals to match voxels with, such as those of fingerprinting for a grid of T1
    and T2.

    Each voxel ``s`` gets the atom ``d`` with the largest ``|<d, s>| / ||d||``, whatever
    its size and phase, and of equal ones the first.  Every atom counts: those that are
    not looked at cannot win, by a bound.  The scores are in single precision, for
    images in double precision too.

    Parameters
    ----------
    atoms : ``(n_atoms, K)``, real or complex
        In the basis of the images: ``K`` coefficients, or as many echoes.  The basis is
        the caller's.
    values : ``(n_atoms, n_values)``, optional
        What each atom stands for: T1, T2, ...
    """

    def __init__(self, atoms: torch.Tensor, values: torch.Tensor | None = None) -> None:
        atoms = torch.as_tensor(atoms).detach()
        if atoms.ndim != 2 or 0 in atoms.shape:
            raise ValueError(f"atoms: (n_atoms, K), not {tuple(atoms.shape)}")
        if not (atoms.is_complex() or atoms.is_floating_point()):
            raise TypeError(f"atoms: real or complex numbers, not {atoms.dtype}")
        if values is not None:
            values = torch.as_tensor(values).detach()
            if values.ndim != 2 or len(values) != len(atoms):
                raise ValueError(
                    f"values: a row for each of {len(atoms)} atoms, not "
                    f"{tuple(values.shape)}"
                )
        self.atoms, self.values = atoms.cpu(), values
        wide = torch.complex128 if atoms.is_complex() else torch.float64
        unit = self.atoms.to(wide)
        size = torch.linalg.vector_norm(unit, dim=1, keepdim=True)
        bad = ~((size > 0) & torch.isfinite((1 / size).float() * size))
        if bad.any():
            raise ValueError(f"atom {int(bad.nonzero()[0, 0])} is zero or not finite")
        self._unit, self._over = unit / size, 1 / size
        self._matched = _formula.Along(self._match)
        self._projected = _formula.Along(self._project)
        self._projected_by = _formula.Along(self._project_by)

    def __len__(self) -> int:
        return len(self.atoms)

    def __repr__(self) -> str:
        return f"Dictionary({len(self)} atoms of {self.atoms.shape[1]})"

    # --- the equations of a voxel's numbers `s`, which come last ----------------------

    def _best(self, s: torch.Tensor) -> torch.Tensor:
        return (s @ self._unit.mH.to(s.dtype)).abs().argmax(-1)

    def _match(self, s: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Which atom, and the scale."""
        index = self._best(s)
        by = (self._unit[index].to(s.dtype).conj() * s).sum(-1, keepdim=True)
        return index[..., None], by * self._over[index]

    def _project(self, s: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The best atom times its scale, and which it is."""
        index = self._best(s)
        return self._times(s, index), index[..., None]

    def _project_by(self, s: torch.Tensor, place=None) -> torch.Tensor:
        """The best atom times its scale, or that of ``place``."""
        if place is None:
            return self._times(s, self._best(s))
        # Nothing is added: it makes `place` a number of the voxel, like `s`.
        return self._times(s, (place[..., 0] + 0 * s[..., 0].real).long())

    def _times(self, s: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        atom = self._unit[index].to(s.dtype)
        return atom * (atom.conj() * s).sum(-1, keepdim=True)

    # --- on images --------------------------------------------------------------------

    def _run(self, along: _formula.Along, x: torch.Tensor, axis: int, **asked) -> None:
        """What is ``asked`` for of a contiguous image ``x`` in single precision."""
        if formula_library(x.device.type) is None:
            hint = card_hint(x.device.type)
            raise NotImplementedError(f"matching has no module for {x.device}{hint}")
        along.run(_formula.SIGNAL, x, axis, **asked)

    def _taken(self, x: torch.Tensor, axis: int) -> tuple[torch.Tensor, int]:
        """``x`` in one piece of memory, and the axis counted from the first."""
        shape, axis = tuple(x.shape), axis % x.dim()
        K = self.atoms.shape[1]
        if x.real.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"matching takes single or double precision, not {x.dtype}")
        if shape[axis] != K:
            raise ValueError(
                f"axis {axis} of {shape} has not the {K} numbers of an atom"
            )
        if self.atoms.is_complex() and not x.is_complex():
            raise ValueError("a real image takes a dictionary of real atoms")
        return x.resolve_conj().contiguous(), axis

    def _places(self, x: torch.Tensor, axis: int, scale=None) -> torch.Tensor:
        """Which atom every voxel gets, as floats, and the ``scale`` where asked for."""
        space = (*x.shape[:axis], *x.shape[axis + 1 :])
        place = torch.empty(space, device=x.device)
        if scale is None:
            scale = torch.empty(space, dtype=x.dtype, device=x.device)
        self._run(self._matched, x, axis, y=(place, scale))
        return place

    def _along_atoms(self, x: torch.Tensor, axis: int, index: torch.Tensor):
        """``<d, s>`` for the atoms ``index`` in double precision."""
        out = torch.zeros(index.shape, dtype=x.dtype, device=x.device)
        for d, s in zip(self._unit.mT.to(x.device), x.unbind(axis), strict=True):
            out += d.conj()[index] * s
        return out

    @torch.no_grad()
    def match(self, x: torch.Tensor, axis: int = 0) -> Match:
        """The best atom of every voxel of ``x``, whose axis ``axis`` has its ``K``
        numbers.  A voxel of zeros gets atom 0 and scale 0."""
        x, axis = self._taken(x, axis)
        space = (*x.shape[:axis], *x.shape[axis + 1 :])
        scale = torch.empty(space, dtype=x.dtype, device=x.device)
        if x.dtype in _SINGLE:
            index = _whole(self._places(x.to(_SINGLE[x.dtype]), axis))
            scale = self._along_atoms(x, axis, index)
            scale *= self._over[:, 0].to(x.device)[index]
        else:
            index = _whole(self._places(x, axis, scale))
        values = self.values
        if values is not None:
            values = values.to(x.device).mT.index_select(1, index.view(-1))
            values = values.view(-1, *space)
        return Match(index, scale, values)

    def project(self, v: torch.Tensor, axis: int = 0) -> torch.Tensor:
        """Every voxel's best atom times its scale, in the memory of ``v`` where that
        is contiguous."""
        x, axis = self._taken(v, axis)
        self._onto(x, axis, x, told=False)
        return x if x is v or x.data_ptr() == v.data_ptr() else v.copy_(x)

    def _onto(self, x, axis: int, out, place=None, told=True) -> torch.Tensor | None:
        """Projects ``x`` into ``out``, which may be ``x``; returns which atoms where
        that is ``told``, or takes those of ``place``, as floats."""
        if x.dtype in _SINGLE:
            if place is None:
                place = self._places(x.to(_SINGLE[x.dtype]), axis)
            index = place.long()
            by = self._along_atoms(x, axis, index)
            for d, to in zip(self._unit.mT.to(x.device), out.unbind(axis), strict=True):
                torch.mul(d[index], by, out=to)
            return place
        if place is not None or not told:
            self._run(self._projected_by, x, axis, known=place, onto=out)
            return place
        space = (*x.shape[:axis], *x.shape[axis + 1 :])
        place = torch.empty(space, device=x.device)
        self._run(self._projected, x, axis, onto=out, y=(place,))
        return place


def _whole(place: torch.Tensor) -> torch.Tensor:
    """Whole numbers below 2^24 as int32, in the same memory."""
    return place.view(torch.int32).copy_(place)


class Projected(torch.autograd.Function):
    """``Dictionary.project`` in new memory, with its derivative where the atom stays
    the same: the projection onto that atom, which is linear and its own adjoint.  Only
    the place of each voxel's atom is kept."""

    @staticmethod
    def forward(ctx, v, dictionary, axis, place):
        x, axis = dictionary._taken(v, axis)
        out = torch.empty_like(x)
        place = dictionary._onto(x, axis, out, place)
        ctx.how = dictionary, axis
        ctx.save_for_backward(place)
        ctx.save_for_forward(place)
        return out

    @staticmethod
    def backward(ctx, g):
        return Projected.apply(g, *ctx.how, *ctx.saved_tensors), None, None, None

    @staticmethod
    def jvp(ctx, t, *_):
        return Projected.apply(t, *ctx.how, *ctx.saved_tensors)
