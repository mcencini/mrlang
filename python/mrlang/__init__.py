"""mrlang package."""

from . import apps, backends, iter, linop, prox
from .core import (
    Add,
    Compose,
    Diag,
    LinOp,
    OffResonanceOp,
    Prox,
    Scale,
    SensitivityOp,
    Solver,
    with_offres,
    with_sens,
)

__all__ = [
    # Core base classes
    'LinOp',
    'Prox',
    'Solver',
    # Operator algebra
    'Compose',
    'Add',
    'Scale',
    'Diag',
    # Decorator system
    'SensitivityOp',
    'OffResonanceOp',
    'with_sens',
    'with_offres',
    # Sub-modules
    'linop',
    'prox',
    'iter',
    'apps',
    'backends',
]
