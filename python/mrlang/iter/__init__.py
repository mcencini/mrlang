"""Iterative solvers — thin wrappers around C++ implementations.

When ``solver.run(y)`` is called, the entire solver loop (all iterations,
operator applications, proximal steps) executes in C++ with no return to
Python until the result is ready.  This is the "fast path" described in
AGENT.md § 3.4.
"""

from mrlang._mrlang_C import solvers as _solvers

Solver = _solvers.Solver
CG = _solvers.CG
LSQR = _solvers.LSQR
LSMR = _solvers.LSMR
FISTA = _solvers.FISTA
PowerIteration = _solvers.PowerIteration

__all__ = [
    "Solver",
    "CG",
    "LSQR",
    "LSMR",
    "FISTA",
    "PowerIteration",
]
