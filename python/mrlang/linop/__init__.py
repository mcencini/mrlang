"""Linear operators and operator algebra."""

try:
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
except ImportError:
    from mrlang.linop.base import (
        AdjointLinOp,
        ComposeLinOp,
        LinOp,
        ScaledLinOp,
        SumLinOp,
    )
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
