"""PythonOperator and PythonSolver — wrappers for user-supplied callables."""

from __future__ import annotations

from collections.abc import Callable

import torch

from mrlang.iter import Solver
from mrlang.linop import LinOp


class PythonOperator(LinOp):
    """Wrap arbitrary Python callables as a :class:`LinOp`.

    This is the "low-performance" path: when a ``PythonOperator``
    participates in a solver loop the C++ runtime calls back into
    Python at each iteration via the pybind11 trampoline.  Use this for
    rapid prototyping or to integrate Python code with no C++ equivalent.

    Parameters
    ----------
    forward_fn : callable
        ``(x: Tensor) -> Tensor``.
    adjoint_fn : callable
        ``(x: Tensor) -> Tensor``.
    """

    def __init__(
        self,
        forward_fn: Callable[[torch.Tensor], torch.Tensor],
        adjoint_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        super().__init__()
        self._forward_fn = forward_fn
        self._adjoint_fn = adjoint_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_fn(x)

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        return self._adjoint_fn(x)


class PythonSolver(Solver):
    """Wrap an arbitrary Python callable as a :class:`Solver`.

    Parameters
    ----------
    solve_fn : callable
        ``(y: Tensor, x0: Tensor | None) -> Tensor``.
    """

    def __init__(
        self,
        solve_fn: Callable[
            [torch.Tensor, torch.Tensor | None], torch.Tensor
        ],
    ) -> None:
        super().__init__()
        self._solve_fn = solve_fn

    def run(
        self,
        y: torch.Tensor,
        x0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._solve_fn(y, x0)
