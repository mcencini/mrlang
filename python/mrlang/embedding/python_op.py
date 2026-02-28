"""PythonOperator and PythonSolver — user-callable wrappers.

These are the **embedding bridge** classes described in AGENT.md § 3.4.
They subclass the C++ ``LinOp`` / ``Solver`` base classes via the pybind11
trampoline mechanism, allowing arbitrary Python callables to participate
in the mrlang C++ pipeline.

**Fast path vs slow path**:

When a solver uses only native C++ operators (``Diagonal``, ``Stack``, etc.),
the entire ``.run()`` loop executes in C++ with zero Python round-trips.

When a ``PythonOperator`` is mixed in, the C++ solver still drives the loop,
but each ``forward()`` / ``adjoint()`` call crosses back into Python via the
pybind11 trampoline.  This is transparent but slower ("embedding slow path").

Example — fast path (all C++):

    A = mrlang.Diagonal(torch.tensor([1.0, 2.0, 3.0]))
    x = CG(A, niter=50).run(y)
    # ↑ entire CG loop runs in C++, no Python round-trips

Example — slow path (Python callback per iteration):

    custom = PythonOperator(forward_fn=my_fwd, adjoint_fn=my_adj)
    x = CG(custom, niter=50).run(y)
    # ↑ CG loop in C++, but forward/adjoint cross to Python each iter
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from mrlang._mrlang_C.linop import LinOp
from mrlang._mrlang_C.solvers import Solver


class PythonOperator(LinOp):
    """Wrap arbitrary Python callables as a C++ :class:`LinOp`.

    The C++ solver can call ``forward()`` and ``adjoint()`` on this object;
    each call crosses back into Python via the pybind11 trampoline.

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
    """Wrap an arbitrary Python callable as a C++ :class:`Solver`.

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
