"""The transform of total generalized variation, whose field is solved for
beside the image (BART's ``tgv_reg``, src/iter/tgv.c)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ._linop import Gradient


def refuse(G, solver: str) -> None:
    """An error where a transform in ``G`` has a field."""
    if any(type(g) is Strained for g in G):
        raise ValueError(
            f"{solver} has no place for the field of total generalized variation: "
            "solve with mr.admm"
        )


class Strained:
    """``(x, v) -> (grad x + v, E v)`` for a field ``v`` of ``D`` images, one a
    differentiated axis, with ``E`` the symmetrized differences, half of
    ``d_k v_l + d_l v_k`` at ``(k, l)``.  Of its two equal halves one is kept,
    times root 2: the norm of ``D + D (D + 1) / 2`` images is that of BART's.

    A solver sees the map from ``x`` alone, ``(grad x, 0)``.  ``move`` brings
    the field nearer to its best place for an image, as the C++ loop does
    (runtime/common/differences.h).
    """

    def __init__(self, shape: Sequence[int], axes: Sequence[int]) -> None:
        self.gradient = Gradient(shape, axes)
        self.axes, self.ishape = self.gradient.axes, self.gradient.ishape
        D = len(self.axes)
        self.pairs = [(k, k) for k in range(D)]
        self.pairs += [(k, m) for k in range(D) for m in range(k + 1, D)]
        self.oshape = (D + len(self.pairs), *self.ishape)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        out = x.new_zeros(self.oshape)
        for k in range(len(self.axes)):
            out[k] = self._ahead(x, k)
        return out

    def H(self, w: torch.Tensor) -> torch.Tensor:
        return sum(self._behind(w[k], k) for k in range(len(self.axes)))

    def N(self, x: torch.Tensor) -> torch.Tensor:
        return self.H(self(x))

    def _ahead(self, x: torch.Tensor, k: int) -> torch.Tensor:
        return torch.roll(x, -1, self.axes[k]).sub_(x)

    def _behind(self, x: torch.Tensor, k: int) -> torch.Tensor:
        return torch.roll(x, 1, self.axes[k]).sub_(x)

    def add(self, v: torch.Tensor, out: torch.Tensor, factor=1.0) -> torch.Tensor:
        """``out + factor (v, E v)``, in place."""
        D = len(self.axes)
        out[:D].add_(v, alpha=factor)
        for e, (k, m) in zip(out[D:], self.pairs, strict=True):
            e.add_(
                self._ahead(v[m], k), alpha=factor * (1 if k == m else math.sqrt(0.5))
            )
            if k != m:
                e.add_(self._ahead(v[k], m), alpha=factor * math.sqrt(0.5))
        return out

    def move(self, v: torch.Tensor, x, target, back: bool) -> None:
        """One step for each direction of ``v``, in place, down the slope of
        ``|(grad x + v, E v) - target|^2 / 2``."""
        D = len(self.axes)
        rest = self.add(v, self(x), 1.0).neg_().add_(target)
        for m in reversed(range(D)) if back else range(D):
            slope = rest[m].clone()
            for e, (k, j) in zip(rest[D:], self.pairs, strict=True):
                if m in (k, j):
                    other, f = k + j - m, 1 if k == j else math.sqrt(0.5)
                    slope.add_(self._behind(e, other), alpha=f)
            slope.mul_(1.0 / (2 * D + 3))
            v[m] += slope
            rest[m] -= slope
            for e, (k, j) in zip(rest[D:], self.pairs, strict=True):
                if m in (k, j):
                    other, f = k + j - m, 1 if k == j else math.sqrt(0.5)
                    e.sub_(self._ahead(slope, other), alpha=f)

    def order(self, there: Strained, axes: Sequence[int]) -> list[int]:
        """Where each image of a split is in one of ``there``, whose image has
        axis ``axes[i]`` of this one as axis ``i``."""
        to = [there.axes.index(axes.index(a)) for a in self.axes]
        D = len(to)
        return [
            *to,
            *(
                D + there.pairs.index(tuple(sorted((to[k], to[m]))))
                for k, m in self.pairs
            ),
        ]
