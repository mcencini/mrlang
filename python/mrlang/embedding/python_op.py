"""PythonOperator and PythonSolver — wrappers for user-supplied callables."""

from __future__ import annotations

from collections.abc import Callable

import torch

from mrlang.iter.base import Solver
from mrlang.linop.base import LinOp


class PythonOperator(LinOp):
    """Wrap arbitrary Python callables as a :class:`~mrlang.linop.base.LinOp`.

    This is the "low-performance" path: when a ``PythonOperator`` participates
    in a solver loop, each iteration crosses the C++/Python boundary.  Use
    this for rapid prototyping or to integrate existing Python code that has
    no mrlang-native equivalent.

    Parameters
    ----------
    forward_fn : callable
        ``(x: Tensor) -> Tensor``.
    adjoint_fn : callable
        ``(x: Tensor) -> Tensor``.

    Examples
    --------
    >>> import torch, mrlang
    >>> from mrlang.embedding import PythonOperator
    >>> A = PythonOperator(
    ...     forward_fn=lambda x: 2 * x,
    ...     adjoint_fn=lambda x: 2 * x,
    ... )
    >>> A.forward(torch.ones(3))
    tensor([2., 2., 2.])
    """

    def __init__(
        self,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        adjoint_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        self._forward_fn = forward_fn
        self._adjoint_fn = adjoint_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_fn(x)

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        return self._adjoint_fn(x)


class PythonSolver(Solver):
    """Wrap an arbitrary Python callable as a :class:`~mrlang.iter.base.Solver`.

    Use this when you have a solver implementation in pure Python (e.g.,
    a research prototype) that you want to plug into an mrlang pipeline.

    Parameters
    ----------
    solve_fn : callable
        ``(y: Tensor, x0: Tensor | None) -> Tensor``.

    Examples
    --------
    >>> import torch
    >>> from mrlang.embedding import PythonSolver
    >>> solver = PythonSolver(solve_fn=lambda y, x0: y)  # trivial solver
    >>> solver.run(torch.ones(3))
    tensor([1., 1., 1.])
    """

    def __init__(
        self,
        solve_fn: Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor],
    ) -> None:
        self._solve_fn = solve_fn

    def run(
        self,
        y: torch.Tensor,
        x0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._solve_fn(y, x0)
