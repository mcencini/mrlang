"""Matching voxels with a dictionary of signals (runtime/dictionary.h)."""

from __future__ import annotations

import ctypes
import math
from typing import NamedTuple

import torch

from ._runtime import card_hint, dictionary_library

GROUP = 64  # as in runtime/dictionary.h
_COMPLEX = {torch.float32: torch.complex64, torch.float64: torch.complex128}


class _Problem(ctypes.Structure):
    """Mirrors ``Problem`` in runtime/dictionary.h."""

    _fields_ = [
        *(
            (n, ctypes.c_void_p)
            for n in "atoms centres reach tops spans over order image place index "
            "scale".split()
        ),
        *((n, ctypes.c_int64) for n in ("outer", "inner", "groups", "first")),
        *(
            (n, ctypes.c_int32)
            for n in ("K", "parts", "paired", "project", "known", "whole")
        ),
    ]


class _Atoms(ctypes.Structure):
    """Mirrors ``Atoms`` in runtime/dictionary.h."""

    _fields_ = [
        ("given", ctypes.c_void_p),
        *((n, ctypes.c_int64) for n in ("count", "groups", "first")),
        *((n, ctypes.c_int32) for n in ("K", "parts")),
        *(
            (n, ctypes.c_void_p)
            for n in "atoms centres reach tops spans over order".split()
        ),
    ]


class Match(NamedTuple):
    """What ``Dictionary.match`` finds for every voxel."""

    index: torch.Tensor  #: which atom, int32
    scale: torch.Tensor  #: what it is multiplied by: the proton density, and its phase
    values: torch.Tensor | None  #: ``(n_values, *space)``, those of the atom


def _library(kind: str) -> ctypes.CDLL:
    lib = dictionary_library(kind)
    if lib is None:
        raise NotImplementedError(f"matching has no module for {kind}{card_hint(kind)}")
    return lib


def _entry(device: torch.device):
    """The matching on a device, as a function of a problem and its precision."""
    run = getattr(_library(device.type), f"mrlang_{device.type}_dictionary")
    if device.type == "cpu":
        return run

    def queued(problem, twice):
        with torch.cuda.device(device):
            return run(problem, twice, torch.cuda.current_stream().cuda_stream)

    return queued


def _by_atom(device: torch.device) -> bool:
    """Whether an atom's numbers are together there, and not those of a group."""
    return device.type != "cpu"


class Dictionary:
    """Signals to match voxels with, such as those of fingerprinting for a grid of T1
    and T2.

    Each voxel ``s`` gets the atom ``d`` with the largest ``|<d, s>| / ||d||``, whatever
    its size and phase, and of equal ones the first.  Every atom counts: those that are
    not looked at cannot win, by a bound.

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
        # What is made of them, for each precision, and for each device it is used on.
        self._made: dict[tuple, dict] = {}
        self._on(torch.device("cpu"), atoms.real.dtype)

    def __len__(self) -> int:
        return len(self.atoms)

    def __repr__(self) -> str:
        return f"Dictionary({len(self)} atoms of {self.atoms.shape[1]})"

    def _on(self, device: torch.device, real: torch.dtype) -> dict:
        """The groups of atoms on ``device``, for images in the precision ``real``."""
        if real not in _COMPLEX:
            raise TypeError(f"matching takes single or double precision, not {real}")
        if (device, real) in self._made:
            return self._made[device, real]
        host = torch.device("cpu")
        made = self._grouped(real) if device == host else dict(self._on(host, real))
        if _by_atom(device):
            for name in ("atoms", "centres", "tops"):
                made[name] = made[name].flatten(1, 2).mT.contiguous()
        if device != host:
            made = {
                n: t.to(device) if torch.is_tensor(t) else t for n, t in made.items()
            }
        self._made[device, real] = made
        return made

    def _grouped(self, real: torch.dtype) -> dict:
        atoms, (count, K) = self.atoms, self.atoms.shape
        parts = 2 if atoms.is_complex() else 1
        given = atoms.to(_COMPLEX[real] if parts == 2 else real)
        given = given.resolve_conj().contiguous()
        groups = -(-count // GROUP)
        panels = -(-groups // GROUP)
        tops = -(-panels // GROUP)
        made = {
            "atoms": torch.empty((groups, parts, K, GROUP), dtype=real),
            "centres": torch.empty((panels, parts, K, GROUP), dtype=real),
            "reach": torch.empty((2, panels * GROUP), dtype=real),
            "tops": torch.empty((tops, parts, K, GROUP), dtype=real),
            "spans": torch.empty((2, tops * GROUP), dtype=real),
            "over": torch.empty((groups, GROUP), dtype=real),
            "order": torch.empty((groups, GROUP), dtype=torch.int32),
        }
        a = _Atoms(given=given.data_ptr(), count=count, groups=groups, K=K, parts=parts)
        for name, t in made.items():
            setattr(a, name, t.data_ptr())
        twice = real == torch.float64
        bad = _library("cpu").mrlang_cpu_dictionary_atoms(ctypes.byref(a), twice)
        if bad:
            raise ValueError(f"atom {bad - 1} is zero or not finite")
        made["first"] = a.first
        return made

    def _run(self, x: torch.Tensor, axis: int, **asked) -> None:
        """What is ``asked`` for of a contiguous image ``x``, which ``project``
        overwrites."""
        shape, axis = x.shape, axis % x.dim()
        K = self.atoms.shape[1]
        if shape[axis] != K:
            raise ValueError(
                f"axis {axis} of {tuple(shape)} has not the {K} numbers of an atom"
            )
        if self.atoms.is_complex() and not x.is_complex():
            raise ValueError("a real image takes a dictionary of real atoms")
        made = self._on(x.device, x.real.dtype)
        if not x.numel():
            return
        p = _Problem(
            image=x.data_ptr(),
            outer=math.prod(shape[:axis]),
            inner=math.prod(shape[axis + 1 :]),
            groups=len(made["atoms"]),
            K=K,
            parts=2 if self.atoms.is_complex() else 1,
            paired=x.is_complex(),
        )
        for name, value in {**made, **asked}.items():
            value = value.data_ptr() if isinstance(value, torch.Tensor) else value
            setattr(p, name, value)
        if _entry(x.device)(ctypes.byref(p), x.real.dtype == torch.float64):
            raise RuntimeError("the matching failed")

    @torch.no_grad()
    def match(self, x: torch.Tensor, axis: int = 0) -> Match:
        """The best atom of every voxel of ``x``, whose axis ``axis`` has its ``K``
        numbers.  A voxel of zeros gets atom 0 and scale 0."""
        x = x.resolve_conj().contiguous()
        axis %= x.dim()
        space = (*x.shape[:axis], *x.shape[axis + 1 :])
        index = torch.empty(space, dtype=torch.int32, device=x.device)
        scale = torch.empty(space, dtype=x.dtype, device=x.device)
        self._run(x, axis, index=index, scale=scale)
        values = self.values
        if values is not None:
            values = values.to(x.device).mT.index_select(1, index.view(-1))
            values = values.view(-1, *space)
        return Match(index, scale, values)

    def project(self, v: torch.Tensor, axis: int = 0) -> torch.Tensor:
        """Every voxel's best atom times its scale, in the memory of ``v`` where that
        is contiguous."""
        x = v.resolve_conj().contiguous()
        self._run(x, axis, project=1)
        return x if x is v or x.data_ptr() == v.data_ptr() else v.copy_(x)


class Projected(torch.autograd.Function):
    """``Dictionary.project`` in new memory, with its derivative where the atom stays
    the same: the projection onto that atom, which is linear and its own adjoint.  Only
    the place of each voxel's atom is kept."""

    @staticmethod
    def forward(ctx, v, dictionary, axis, place):
        out = v.resolve_conj().clone(memory_format=torch.contiguous_format)
        known = place is not None
        if not known:
            axis %= v.dim()
            space = (*v.shape[:axis], *v.shape[axis + 1 :])
            place = torch.empty(space, dtype=torch.int32, device=v.device)
        dictionary._run(out, axis, project=1, place=place, known=known)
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
