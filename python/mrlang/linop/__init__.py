"""Linear operators and operator algebra — thin wrappers around C++ core.

All operator objects are C++ objects held via ``shared_ptr``.  Operator
algebra (``@``, ``+``, ``*``, ``.H``) creates new C++ objects, keeping the
entire operator graph in C++.
"""

from mrlang._mrlang_C import basic_ops as _bo
from mrlang._mrlang_C import linop as _lo

LinOp = _lo.LinOp
AdjointLinOp = _lo.AdjointLinOp
ComposeLinOp = _lo.ComposeLinOp
SumLinOp = _lo.SumLinOp
ScaledLinOp = _lo.ScaledLinOp
Identity = _bo.Identity
Diagonal = _bo.Diagonal
Scaling = _bo.Scaling
Masking = _bo.Masking
Zero = _bo.Zero
Stack = _bo.Stack
Concat = _bo.Concat
BlockDiag = _bo.BlockDiag

__all__ = [
    "LinOp",
    "AdjointLinOp",
    "ComposeLinOp",
    "SumLinOp",
    "ScaledLinOp",
    "Identity",
    "Zero",
    "Diagonal",
    "Scaling",
    "Masking",
    "Stack",
    "Concat",
    "BlockDiag",
]
