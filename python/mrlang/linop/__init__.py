"""Linear operators and operator algebra."""

from mrlang.linop.base import AdjointLinOp, ComposeLinOp, LinOp, ScaledLinOp, SumLinOp
from mrlang.linop.basic import (
    BlockDiag,
    Concat,
    Diagonal,
    Identity,
    Masking,
    Scaling,
    Stack,
    Zero,
)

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
