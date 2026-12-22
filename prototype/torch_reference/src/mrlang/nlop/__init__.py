"""Nonlinear operators.

A nonlinear operator has a value and, at each point, a linearisation (its
Jacobian) that is an ordinary :class:`mrlang.linop.Linop`.  There is no
global adjoint.  ``linop @ nlop`` composes a linear operator after a
nonlinear one, e.g. an encoding operator after a signal model.
"""

from ._base import Function, Nlop
from ._signal import SignalModel

__all__ = ["Nlop", "Function", "SignalModel"]
