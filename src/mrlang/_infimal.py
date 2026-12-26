"""Infimal convolution, ``min_z p1(x - z) + p2(z)``: the second image taken out of
the linear system (BART's ``ictv_reg`` and ``ictgv_reg``, src/iter/tgv.c, which has
conjugate gradients look for both)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from ._field import Strained
from ._linop import Gradient, LinearOperator

#: Entries of a spectrum that are worked out at a time, at least.
_ENTRIES = 1 << 20


class _Symbol(LinearOperator):
    """``F^H d F``, with ``d`` a function of the eigenvalues ``a`` and ``b`` of two
    differences' ``G^H G``: periodic, so that the transform along their axes makes
    both of them diagonal.  ``d`` is made while it is applied, from one table an
    axis, and never held."""

    _native = _any_precision = _into = True

    def __init__(self, shape: Sequence[int], first, second, kind: str) -> None:
        self.ishape = self.oshape = tuple(shape)
        self.kind, self._scales = kind, []
        for g in (first, second):
            squares = [0.0] * len(self.ishape)
            for a, s in () if g is None else zip(g.axes, g.scales, strict=True):
                squares[a] += s * s
            self._scales.append((float(g is None), squares))
        used = zip(self._scales[0][1], self._scales[1][1], strict=True)
        self.axes = tuple(k for k, both in enumerate(used) if any(both))
        self._label = f"{len(self.axes)} transforms there and back"

    @property
    def H(self) -> LinearOperator:
        return self

    def _name(self) -> str:
        return f"F.H {self.kind} F"

    def _tables(self, x: torch.Tensor) -> list:
        """The eigenvalues of both along every axis, to be added up."""
        out, rank = [], len(self.ishape)
        for one, squares in self._scales:
            parts = [x.new_tensor(one).real]
            for k in self.axes:
                n = self.ishape[k]
                f = torch.arange(n, device=x.device, dtype=torch.float64) * math.pi / n
                q = (4.0 * squares[k] * f.sin().square()).to(parts[0].dtype)
                parts.append(q.view(-1, *[1] * (rank - 1 - k)))
            out.append(parts)
        return out

    def _multiply(self, y: torch.Tensor, tables, at: slice) -> None:
        a, b = (
            sum(
                p[at] if p.dim() == len(self.ishape) and len(p) > 1 else p
                for p in parts
            )
            for parts in tables
        )
        both = a + b
        under = torch.where(both > 0, both, 1.0)
        if self.kind == "a b / (a + b)":
            d = a * b / under
        else:
            d = (a if self.kind == "a / (a + b)" else (both > 0)) / under
        y.mul_(d)

    def _apply_native(self, x: torch.Tensor, out=None) -> torch.Tensor:
        y = torch.fft.fftn(x, dim=self.axes) if self.axes else x.clone()
        tables, n = self._tables(x), self.ishape[0]
        step = max(1, n // 8, math.ceil(_ENTRIES * n / max(x.numel(), 1)))
        for at in range(0, n, step):
            part = slice(at, at + step)
            self._multiply(y[part], tables, part)
        if not self.axes:
            return y if out is None else out.copy_(y)
        if out is None or not out.is_contiguous():
            back = torch.fft.ifftn(y, dim=self.axes, out=y)
            return back if out is None else out.copy_(back)
        return torch.fft.ifftn(y, dim=self.axes, out=out)


class Pair:
    """The transforms ``G1`` and ``G2`` of ``p1(G1 (x - z)) + p2(G2 z)``.

    ADMM's linear system for both images, with ``a = G1^H G1``, ``b = G2^H G2`` and
    ``c_j`` the split less its dual, is

        (N + rho a) x - rho a z = rhs + rho G1^H c1
              - a x + (a + b) z = G2^H c2 - G1^H c1

    The differences commute, so the second line gives ``z``, and what is left for
    the image is ``N + rho a b / (a + b)``: this object stands for the transform it
    would come from, whose ``N`` that is.
    """

    def __init__(self, shape: Sequence[int], first, second) -> None:
        for g in (first, second):
            if g is not None and type(g) not in (Gradient, Strained):
                raise TypeError(
                    "infimal convolution takes total variation, total generalized "
                    f"variation and priors on the image itself, not one of {g!r}"
                )
        self.first, self.second = self.parts = [first, second]
        self.N = _Symbol(shape, first, second, "a b / (a + b)")
        self.share = _Symbol(shape, first, second, "a / (a + b)")
        self.rest = _Symbol(shape, first, second, "1 / (a + b)")

    def __repr__(self) -> str:
        return f"Pair({self.first!r}, {self.second!r})"
