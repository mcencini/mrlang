"""Vector and symmetric tensor operators made of the CPU scalar stencils."""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from itertools import combinations

import torch

from ._differences import difference
from ._stencil import _REAL


class GridDifferences:
    """Channel order follows axes. Grid axes exclude the leading channel.

    Symmetric matrices use the diagonal followed by the strict upper
    triangle in row order, scaled by sqrt(2) off the diagonal. The packed
    Euclidean product is the full Frobenius product, as in Strained.
    """

    def __init__(
        self,
        axes: Sequence[int],
        *,
        spacing: Sequence[float] | torch.Tensor,
        boundary: Sequence[str],
        scheme: str,
    ):
        self.boundary = tuple(boundary)
        rank = len(self.boundary)
        axes = tuple(axes)
        if not axes or any(
            isinstance(a, bool) or not -rank <= operator.index(a) < rank for a in axes
        ):
            raise ValueError("specify one or more axes within the grid")
        self.axes = tuple(operator.index(a) % rank for a in axes)
        if len(set(self.axes)) != len(axes):
            raise ValueError("vector axes must be distinct")
        self.spacing = spacing
        self.scheme = scheme
        channels = range(len(axes))
        self.pairs = tuple((k, k) for k in channels) + tuple(combinations(channels, 2))

    def _check(self, x, channels=None):
        if channels is None:
            if x.ndim != len(self.boundary):
                raise ValueError("expected one scalar field on the grid")
        elif x.ndim != len(self.boundary) + 1 or x.shape[0] != channels:
            raise ValueError(f"expected {channels} channels before the grid axes")

    def _d(self, x, axes, adjoint):
        return difference(
            x,
            axes,
            spacing=self.spacing,
            boundary=self.boundary,
            scheme=self.scheme,
            adjoint=adjoint,
        )

    def gradient(self, x: torch.Tensor, *, adjoint=False) -> torch.Tensor:
        """Stack directional differences. The adjoint is minus divergence."""
        self._check(x, len(self.axes) if adjoint else None)
        if adjoint:
            return sum(self._d(v, a, True) for v, a in zip(x, self.axes, strict=True))
        return torch.stack([self._d(x, a, False) for a in self.axes])

    def symmetric_gradient(self, x: torch.Tensor, *, adjoint=False) -> torch.Tensor:
        """Map vector fields to packed symmetric gradients or apply E.H."""
        self._check(x, len(self.pairs) if adjoint else len(self.axes))
        result = [self._d(x[i], a, adjoint) for i, a in enumerate(self.axes)]
        for k, (i, j) in enumerate(self.pairs[len(self.axes) :], len(self.axes)):
            a, b = self.axes[i], self.axes[j]
            if adjoint:
                result[i] = result[i] + self._d(x[k], b, True) / math.sqrt(2)
                result[j] = result[j] + self._d(x[k], a, True) / math.sqrt(2)
            else:
                result.append(
                    (self._d(x[j], a, False) + self._d(x[i], b, False)) / math.sqrt(2)
                )
        return torch.stack(result)

    def hessian(self, x: torch.Tensor, *, adjoint=False) -> torch.Tensor:
        """Packed pure and mixed derivatives, using direct second stencils."""
        self._check(x, len(self.pairs) if adjoint else None)
        terms = []
        for k, (i, j) in enumerate(self.pairs):
            axes = self.axes[i], self.axes[j]
            term = self._d(x[k] if adjoint else x, axes, adjoint)
            terms.append(term if i == j else math.sqrt(2) * term)
        return sum(terms) if adjoint else torch.stack(terms)

    def laplacian(self, x: torch.Tensor, *, adjoint=False) -> torch.Tensor:
        """Trace of the discrete Hessian, with the same boundary extension."""
        self._check(x)
        return sum(self._d(x, (a, a), adjoint) for a in self.axes)

    def flux(
        self, x: torch.Tensor, matrix: torch.Tensor, *, adjoint=False
    ) -> torch.Tensor:
        """G.H W G with shared or spatial W. The adjoint uses W.H."""
        self._check(x)
        n = len(self.axes)
        if matrix.shape not in ((n, n), (n, n, *x.shape)):
            raise ValueError("matrix must be square over channels, shared or per point")
        if (
            matrix.device != x.device
            or matrix.layout != torch.strided
            or matrix.dtype not in (x.dtype, _REAL.get(x.dtype, x.dtype))
        ):
            raise TypeError("matrix must match the field or its real component")
        if adjoint:
            matrix = matrix.transpose(0, 1).conj()
        g = self.gradient(x)
        # One channel at a time avoids a temporary of size n*n*grid.
        return sum(
            self._d(sum(row[j] * g[j] for j in range(n)), a, True)
            for row, a in zip(matrix, self.axes, strict=True)
        )
