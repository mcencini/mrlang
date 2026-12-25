"""The transform of total generalized variation, whose field is solved for
beside the image (BART's ``tgv_reg``, src/iter/tgv.c)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ._linop import Gradient


class Strained:
    """``(x, v) -> (grad x + v, E v)`` for a field ``v`` of ``D`` images, one a
    differentiated axis, with ``E`` the symmetrized differences, half of
    ``d_k v_l + d_l v_k`` at ``(k, l)``.  Of its two equal halves one is kept,
    times root 2: the norm of ``D + D (D + 1) / 2`` images is that of BART's.
    ``scales`` multiplies ``d_k`` in both, as BART's ``--tvscales``.

    A solver sees the map from ``x`` alone, ``(grad x, 0)``.  ``move`` brings
    the field nearer to its best place for an image, as the C++ loop does
    (runtime/common/differences.h).
    """

    def __init__(self, shape: Sequence[int], axes: Sequence[int], scales=None) -> None:
        self.gradient = Gradient(shape, axes, scales)
        self.axes, self.ishape = self.gradient.axes, self.gradient.ishape
        self.scales = self.gradient.scales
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
        return self.scales[k] * (torch.roll(x, -1, self.axes[k]) - x)

    def _behind(self, x: torch.Tensor, k: int) -> torch.Tensor:
        return self.scales[k] * (torch.roll(x, 1, self.axes[k]) - x)

    def add(self, v: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """``out + (v, E v)``, in place."""
        D, half = len(self.axes), math.sqrt(0.5)
        out[:D] += v
        for i, (k, m) in enumerate(self.pairs):
            f = 1.0 if k == m else half
            out[D + i] += f * self._ahead(v[m], k)
            if k != m:
                out[D + i] += f * self._ahead(v[k], m)
        return out

    def full(self, x: torch.Tensor | None, v: torch.Tensor | None) -> torch.Tensor:
        """The map from both, or from one of them."""
        some = v[0] if x is None else x
        out = some.new_zeros(self.oshape) if x is None else self(x)
        return out if v is None else self.add(v, out)

    def pull(self, w: torch.Tensor) -> torch.Tensor:
        """The adjoint of ``full`` for the field."""
        D, out = len(self.axes), []
        for m in range(D):
            s = w[m]
            for e, (k, j) in zip(w[D:], self.pairs, strict=True):
                if m in (k, j):
                    f = 1.0 if k == j else math.sqrt(0.5)
                    s = s + f * self._behind(e, k + j - m)
            out.append(s)
        return torch.stack(out)

    def gram(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """The adjoint of ``full`` after it, the image first and then the field, from
        one component of what is between them at a time."""
        D = len(self.axes)
        out = x.new_zeros((1 + D, *self.ishape))
        for k in range(D):
            out[1 + k] = self._ahead(x, k).add_(v[k])
            out[0] += self._behind(out[1 + k], k)
        for k, m in self.pairs:
            e = self._ahead(v[m], k)
            if k != m:  # both by root 1/2, there and back
                e = e.add_(self._ahead(v[k], m)).mul_(0.5)
                out[1 + k] += self._behind(e, m)
            out[1 + m] += self._behind(e, k)
        return out

    def sweep(self, r: torch.Tensor, back: bool) -> torch.Tensor:
        """Each direction once towards ``p`` with ``(1 + E^H E) p = r``, from
        zero; ``back`` begins with the last.  Its adjoint is that the other way."""
        D = len(self.axes)
        p: dict[int, torch.Tensor] = {}
        for m in reversed(range(D)) if back else range(D):
            s = r[m]
            for k, q in p.items():
                s = s - 0.5 * self._behind(self._ahead(q, m), k)
            # By the largest eigenvalue that its own part of the system can have.
            squares = [a * a for a in self.scales]
            p[m] = s / (1 + 2 * squares[m] + 2 * sum(squares))
        return torch.stack([p[m] for m in range(D)])

    def move(self, v: torch.Tensor, x, target, back: bool) -> None:
        """One step for each direction of ``v``, in place, down the slope of
        ``|(grad x + v, E v) - target|^2 / 2``."""
        v += self.sweep(self.pull(target - self.full(x, v)), back)

    def __repr__(self) -> str:
        return f"Strained({self.ishape} -> {self.oshape})"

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
