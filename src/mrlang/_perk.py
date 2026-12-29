"""PERK: tissue parameters by regression with kernels, for :mod:`mrlang.tools`.

The method, its random features and their training are BlochSim's
(src/blochsim/estimators/_perk.py).  Mapping is an equation of one voxel in PyTorch
(:meth:`PERK._equation`), which the runtime's programs work out (``_formula.py``), with
its gradient: the features, too many for single steps, are a table's rows there.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from . import _equation, _formula
from ._runtime import card_hint, formula_library

BATCH = 4096  # training signals whose features are held together


class Estimate(NamedTuple):
    """What a :class:`PERK` finds for every voxel."""

    values: torch.Tensor  #: ``(n_values, *space)``
    scale: torch.Tensor  #: what a signal of the training is multiplied by: the density


class PERK:
    """Tissue parameters from signals, learned from simulated ones: kernel ridge
    regression with random features (Nataraj et al., IEEE Trans Med Imaging 37, 2103,
    2018).  A voxel's time does not depend on how many parameters there are, or on how
    finely the training covers them, as it does for a dictionary::

        train = tools.PERK(signals, torch.stack([T1, T2], 1), noise=0.01)
        T1, T2 = train(images).values

    Density and phase of a voxel take no part: a signal is divided by its length and
    turned so that its product with the training's main signal is real, for training as
    for mapping.  The density comes back as ``scale``.

    Parameters
    ----------
    signals : ``(n, K)``, real or complex
        One for each draw of the parameters, for a density of one: ``K`` contrasts, or
        coefficients of a basis, as the images have them.  Some ten thousand, drawn from
        the range that the tissue may have; they are where the training runs.
    values : ``(n, n_values)``
        What each signal stands for: T1, T2, ...
    known : ``(n, n_known)``, optional
        What will be known of each voxel, such as B1.
    noise : float or ``(n,)``
        The standard deviation of the noise in the images, of a real number and for a
        density of one.
    features : int
        Random features.  More follow the signals more closely.
    ridge : float
        What is added to the variance of the features.
    width : float or ``(n_inputs,)``, optional
        Of the kernel, for signals of length one: the real numbers of the signal, or the
        real parts and then the imaginary ones, and then what is known.  By default the
        standard deviation of each times the root of their number.
    seed : int
        Of features and noise.
    """

    def __init__(
        self,
        signals: torch.Tensor,
        values: torch.Tensor,
        known: torch.Tensor | None = None,
        *,
        noise: float | torch.Tensor = 0.0,
        features: int = 1000,
        ridge: float = 1e-5,
        width: float | torch.Tensor | None = None,
        seed: int = 0,
    ) -> None:
        s, values = torch.as_tensor(signals).detach(), torch.as_tensor(values).detach()
        values = values[:, None] if values.dim() == 1 else values
        if s.dim() != 2 or values.dim() != 2 or len(s) != len(values) or len(s) < 2:
            raise ValueError(
                f"signals (n, K) and values (n, n_values), not {tuple(s.shape)} and "
                f"{tuple(values.shape)}"
            )
        if features < 1 or not ridge >= 0:
            raise ValueError("features: at least 1; ridge: not below 0")
        self.K, self.complex = s.shape[1], s.is_complex()
        s = s.to(torch.complex128 if self.complex else torch.float64)
        device, count = s.device, len(s)
        self.values = values.shape[1]
        if known is not None:
            known = torch.as_tensor(known, dtype=torch.float64, device=device)
            known = known[:, None] if known.dim() == 1 else known
            if known.dim() != 2 or len(known) != count:
                raise ValueError(f"known: (n, n_known), not {tuple(known.shape)}")
        self.known = 0 if known is None else known.shape[1]
        # The main signal whatever the phases: the first eigenvector of S^H S.
        main = torch.linalg.eigh(s.mT @ s.conj())[1][:, -1]
        # Drawn on the host, so that they are the same wherever the training runs.
        host = torch.Generator().manual_seed(seed)
        noise = torch.as_tensor(noise, dtype=torch.float64, device=device)
        noise = noise.reshape(-1, 1) if noise.dim() else noise

        def noisy() -> torch.Tensor:
            shape = (*s.shape, 1 + self.complex)
            drawn = torch.randn(shape, generator=host).to(device, torch.float64)
            drawn = torch.view_as_complex(drawn) if self.complex else drawn[..., 0]
            return s + noise * drawn

        x = noisy() if bool((noise != 0).any()) else s
        clean = torch.linalg.vector_norm(s, dim=1)
        length = torch.linalg.vector_norm(x, dim=1)
        if not bool((clean > 0).all()) or not bool(torch.isfinite(clean).all()):
            raise ValueError("a training signal is zero or not finite")
        with_main = x @ main.conj()
        size = with_main.abs()
        turn = torch.where(size > 0, with_main / size, 1)
        x = turn.conj()[:, None] * x / length[:, None]
        z = torch.cat([x.real, x.imag], 1) if self.complex else x
        z = z if known is None else torch.cat([z, known], 1)
        # The density is n p times the last.
        target = torch.cat([values.to(device, torch.float64), 1 / length[:, None]], 1)

        inputs = z.shape[1]
        if width is None:
            # What stays the same tells nothing but its rounding: no turns by it.
            spread, size = z.std(0), z.square().mean(0).sqrt()
            size[: x.shape[1] * (1 + self.complex)] = 1
            changes = spread > 1e-4 * size
            width = torch.where(changes, spread * math.sqrt(inputs), math.inf)
        width = torch.as_tensor(width, dtype=torch.float64, device=device)
        if width.numel() not in (1, inputs) or not bool((width > 0).all()):
            raise ValueError(f"width: above 0, one or {inputs} of them")
        turns = torch.randn(features, inputs, generator=host).to(device, torch.float64)
        turns = turns / (2 * math.pi * width.reshape(1, -1))
        shift = torch.rand(features, generator=host).to(device, torch.float64)

        height = math.sqrt(2 / features)
        first = torch.zeros(features, dtype=torch.float64, device=device)
        second = torch.zeros(features, features, dtype=torch.float64, device=device)
        cross = torch.zeros(
            features, target.shape[1], dtype=torch.float64, device=device
        )
        centre = target.mean(0)
        for some, wanted in zip(z.split(BATCH), target.split(BATCH), strict=True):
            f = torch.cos(2 * math.pi * (some @ turns.mT + shift)).mul_(height)
            first += f.sum(0)
            second.addmm_(f.mT, f)
            cross.addmm_(f.mT, wanted - centre)
        first /= count
        second.sub_(count * torch.outer(first, first)).div_(count - 1)
        second.diagonal().add_(ridge)
        weight = torch.linalg.solve(second, cross / (count - 1))
        # The features' mean belongs to the centre, and their height to the weights.
        centre = centre - first @ weight
        self._made = {
            "main": main.to(torch.complex128 if self.complex else torch.float64),
            "turns": turns,
            "shift": shift,
            "weight": height * weight,
            "centre": centre,
        }
        self._made = {n: t.cpu() for n, t in self._made.items()}
        self._read: dict = {}

    def __repr__(self) -> str:
        return f"PERK({self.values} values from {self.K} numbers)"

    def _equation(self, s: torch.Tensor, known=None) -> tuple[torch.Tensor, ...]:
        """Values and density of signals ``(..., K)`` with ``known`` ``(..., n)``."""
        made = self._made

        def squared(v):
            return v.real**2 + v.imag**2 if v.is_complex() else v * v

        square = squared(s).sum(-1, keepdim=True)
        none = square == 0  # air
        n = torch.sqrt(torch.where(none, 1.0, square))
        with_main = (s * made["main"].conj().to(s.device)).sum(-1, keepdim=True)
        size = squared(with_main)
        nought = size == 0
        p = torch.where(
            nought, 1.0, with_main / torch.sqrt(torch.where(nought, 1.0, size))
        )
        x = s * (torch.where(none, 0.0, 1 / n) * p.conj())
        if self.complex:
            x = torch.cat([x.real, x.imag], -1)
        elif x.is_complex():
            x = x.real
        z = x if known is None else torch.cat([x, known], -1)
        angle = 2 * math.pi * (z @ made["turns"].to(z).mT + made["shift"].to(z))
        y = torch.cos(angle) @ made["weight"].to(z) + made["centre"].to(z)
        return y[..., :-1], torch.where(none, 0.0, n) * p * y[..., -1:]

    def _formula(self, x: torch.Tensor, known) -> _formula.Formula:
        """The equation as the runtime's steps, for images ``(outer, inner, K)`` and
        ``known`` of the same voxels, which it takes where they lie."""
        key = x.shape, x.dtype, x.device, known is not None
        if known is not None or key not in self._read:
            nodes, outputs = _equation.read(lambda s: self._equation(s, known), x)
            if not nodes.tables and len(self._made["shift"]) >= _equation.LONG:
                raise AssertionError("the features are no table's rows")
            made = _formula.Formula(nodes, outputs, self.K, 1 + x.is_complex())
            for t, kept in zip(made.tables, self._read.get("tables", ()), strict=False):
                t._held = kept._held  # the same numbers
            self._read["tables"] = made.tables
            if known is not None:
                return made
            self._read[key] = made
        return self._read[key]

    def __call__(
        self, x: torch.Tensor, axis: int = 0, known: torch.Tensor | None = None
    ) -> Estimate:
        """The parameters of every voxel of ``x``, whose axis ``axis`` has its ``K``
        numbers, and its density.  ``known``: ``(n_known, *space)``, or ``space`` for
        one.  Complex images may have a training with real signals.  Differentiable by
        ``x``."""
        axis %= x.dim()
        if x.shape[axis] != self.K:
            raise ValueError(
                f"axis {axis} of {tuple(x.shape)} is to have {self.K} numbers"
            )
        if self.complex and not x.is_complex():
            raise ValueError("a complex image, as the training's signals were")
        space = (*x.shape[:axis], *x.shape[axis + 1 :])
        if (known is None) != (self.known == 0):
            raise ValueError(f"{self.known} numbers of every voxel are to be known")
        if known is not None:
            known = known.detach().to(x.device, torch.float32)
            known = known.expand(self.known, *space).contiguous()
        x = x.to(torch.complex64 if x.is_complex() else torch.float32)
        if formula_library(x.device.type) is None:
            hint = card_hint(x.device.type)
            raise NotImplementedError(f"PERK has no module for {x.device.type}{hint}")
        return Estimate(
            *_Mapped.apply(x.resolve_conj().contiguous(), self, axis, known)
        )


class _Mapped(torch.autograd.Function):
    """The mapping, which keeps only the image and what is known of it."""

    @staticmethod
    def forward(ctx, x, perk, axis, known):
        ctx.how = perk, axis
        ctx.save_for_backward(x, known)
        space = (*x.shape[:axis], *x.shape[axis + 1 :])
        values = torch.empty((perk.values, *space), device=x.device)
        density = torch.empty(space, dtype=x.dtype, device=x.device)
        _run(_formula.SIGNAL, x, known, *ctx.how, y=(values, density))
        return values, density

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, values, density):
        out = torch.empty_like(ctx.saved_tensors[0])
        given = values.contiguous(), density.resolve_conj().contiguous()
        _run(_formula.ADJOINT, *ctx.saved_tensors, *ctx.how, v=given, g=out)
        return out, None, None, None


def _run(what: int, x, known, perk: PERK, axis: int, **arrays) -> None:
    if not x.numel():
        return
    outer, inner = math.prod(x.shape[:axis]), math.prod(x.shape[axis + 1 :])
    voxels = outer, inner

    def last(t):  # (outer, K, inner) with K last
        return t.view(outer, perk.K, inner).movedim(1, -1)

    for name in "yv":
        if name in arrays:
            values, density = arrays[name]
            each = [*values.view(-1, *voxels), density.view(voxels)]
            arrays[name] = each
    if "g" in arrays:
        arrays["g"] = last(arrays["g"])
    x = last(x)
    if known is not None:
        known = known.view(-1, *voxels).movedim(0, -1)
    formula = perk._formula(x, known)
    formula._run(what, 0, formula.contrasts, voxels, x=x, **arrays)
