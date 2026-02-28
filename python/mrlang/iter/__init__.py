"""Iterative solvers."""

try:
    from mrlang._mrlang_C import solvers as _solvers

    Solver = _solvers.Solver
    CG = _solvers.CG
    LSQR = _solvers.LSQR
    LSMR = _solvers.LSMR
    FISTA = _solvers.FISTA
    PowerIteration = _solvers.PowerIteration
except ImportError:
    from mrlang.iter.base import Solver
    from mrlang.iter.cg import CG
    from mrlang.iter.fista import FISTA
    from mrlang.iter.lsmr import LSMR
    from mrlang.iter.lsqr import LSQR
    from mrlang.iter.power import PowerIteration

__all__ = [
    "Solver",
    "CG",
    "LSQR",
    "LSMR",
    "FISTA",
    "PowerIteration",
]
