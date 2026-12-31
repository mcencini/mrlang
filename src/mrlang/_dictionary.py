"""Matching voxels with a dictionary of signals: an equation of one voxel in PyTorch,
whose best row of a table is a step of the runtime (runtime/formula.h, cones.h)."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from . import _formula
from ._runtime import card_hint, formula_library

_DOUBLE = torch.float64, torch.complex128
#: Voxels of such images worked on at once.
_VOXELS = 1 << 16


class Match(NamedTuple):
    """What ``Dictionary.match`` finds for every voxel."""

    index: torch.Tensor  #: which atom, int32
    scale: torch.Tensor  #: what it is multiplied by: the proton density, and its phase
    values: torch.Tensor | None  #: ``(n_values, *space)``, those of the atom


class _Directions:
    """Bind the equations to just their tensors, keeping no cycle through
    the owning Dictionary and its prepared Along tables."""

    def __init__(self, unit, over):
        self._unit, self._over = unit, over

    def _find(self, s):
        return self._best(s)[..., None]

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


class _PreparedDictionary:
    """Formula execution on normalized rows, either ordinary or decoded."""

    def _bind(self, unit, over):
        directions = self._directions = _Directions(unit, over)
        self._found = _formula.Along(directions._find)
        self._matched = _formula.Along(directions._match, immutable_rows=unit)
        self._projected = _formula.Along(directions._project, immutable_rows=unit)
        self._projected_by = _formula.Along(directions._project_by, immutable_rows=unit)

    @property
    def _unit(self):
        return self._directions._unit

    @_unit.setter
    def _unit(self, value):
        self._directions._unit = value

    @property
    def _over(self):
        return self._directions._over

    # --- on images --------------------------------------------------------------------

    def _run(self, along: _formula.Along, x: torch.Tensor, axis: int, **asked) -> None:
        """What is ``asked`` for of a contiguous image ``x``."""
        if formula_library(x.device.type) is None:
            hint = card_hint(x.device.type)
            raise NotImplementedError(f"matching has no module for {x.device}{hint}")
        along.run(_formula.SIGNAL, x, axis, **asked)

    def _taken(self, x: torch.Tensor, axis: int) -> tuple[torch.Tensor, int]:
        """``x`` in one piece of memory, and the axis counted from the first."""
        shape, axis = tuple(x.shape), axis % x.dim()
        K = self._unit.shape[1]
        if x.real.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"matching takes single or double precision, not {x.dtype}")
        if shape[axis] != K:
            raise ValueError(
                f"axis {axis} of {shape} has not the {K} numbers of an atom"
            )
        if self._unit.is_complex() and not x.is_complex():
            raise ValueError("a real image takes a dictionary of real atoms")
        return x.resolve_conj().contiguous(), axis

    def _room(self, x: torch.Tensor, axis: int) -> torch.Tensor:
        """For which atom every voxel gets, as floats whatever PyTorch's default is."""
        space = (*x.shape[:axis], *x.shape[axis + 1 :])
        return torch.empty(space, dtype=torch.float32, device=x.device)

    def _of_atoms(self, x, axis: int, place, scale=None, onto=None) -> None:
        """What images in double precision make of the atoms at ``place``: the ``scale``
        of each, or the atom times it in ``onto``.  Some voxels at a time, so that next
        to nothing is held."""
        K, shape = x.shape[axis], x.shape
        outer, inner = math.prod(shape[:axis]), math.prod(shape[axis + 1 :])
        atoms, over = self._unit.mT.to(x.device), self._over[:, 0].to(x.device)
        x, place = x.view(outer, K, inner), place.view(outer, inner)
        rows = max(1, _VOXELS // max(1, inner))
        for a in range(0, outer, rows):
            for b in range(0, inner, _VOXELS):
                here = slice(a, a + rows), slice(b, b + _VOXELS)
                s, index = x[here[0], :, here[1]], place[here].long()
                by = torch.zeros(index.shape, dtype=x.dtype, device=x.device)
                for d, one in zip(atoms, s.unbind(1), strict=True):
                    by += d[index].conj() * one
                if scale is not None:
                    scale.view(place.shape)[here] = by * over[index]
                if onto is not None:
                    to = onto.view(x.shape)[here[0], :, here[1]]
                    for d, one in zip(atoms, to.unbind(1), strict=True):
                        torch.mul(d[index], by, out=one)

    @torch.no_grad()
    def match(self, x: torch.Tensor, axis: int = 0) -> Match:
        """The best atom of every voxel of ``x``, whose axis ``axis`` has its ``K``
        numbers.  A voxel of zeros gets atom 0 and scale 0."""
        x, axis = self._taken(x, axis)
        place = self._room(x, axis)
        scale = torch.empty(place.shape, dtype=x.dtype, device=x.device)
        if x.dtype in _DOUBLE:
            self._run(self._found, x, axis, y=(place,))
            self._of_atoms(x, axis, place, scale=scale)
        else:
            self._run(self._matched, x, axis, y=(place, scale))
        index = _whole(place)
        values = self.values
        if values is not None:
            values = values.to(x.device).mT.index_select(1, index.view(-1))
            values = values.view(values.shape[0], *place.shape)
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
        if x.dtype in _DOUBLE:
            if place is None:
                place = self._room(x, axis)
                self._run(self._found, x, axis, y=(place,))
            self._of_atoms(x, axis, place, onto=out)
            return place
        if place is not None or not told:
            self._run(self._projected_by, x, axis, known=place, onto=out)
            return place
        place = self._room(x, axis)
        self._run(self._projected, x, axis, onto=out, y=(place,))
        return place


class Dictionary(_PreparedDictionary):
    """Signals to match voxels with, such as those of fingerprinting for a grid of T1
    and T2.

    Each voxel ``s`` gets the atom ``d`` with the largest ``|<d, s>| / ||d||``, whatever
    its size and phase, and of equal ones the first.  Every atom counts: those that are
    not looked at cannot win, by a bound.  Images in double precision are scored in it.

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
        # Normalize this private conversion in place. A wide source may
        # already match the target dtype and must remain caller-owned.
        unit = self.atoms.to(wide, copy=True)
        size = torch.linalg.vector_norm(unit, dim=1, keepdim=True)
        bad = ~((size > 0) & torch.isfinite((1 / size).float() * size))
        if bad.any():
            raise ValueError(f"atom {int(bad.nonzero()[0, 0])} is zero or not finite")
        self._bind(unit.div_(size), 1 / size)

    def __len__(self) -> int:
        return len(self.atoms)

    def __repr__(self) -> str:
        return f"Dictionary({len(self)} atoms of {self.atoms.shape[1]})"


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
