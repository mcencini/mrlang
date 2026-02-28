"""MRLang — A domain-specific language for MRI reconstruction.

The core computation is implemented in C++ (libtorch).  This Python
package provides thin bindings assembled at runtime.
"""

# Try importing the compiled C++ extension; fall back to pure-Python
# stubs when building docs or when the extension is not yet compiled.
try:
    from mrlang._mrlang_C import basic_ops as _basic_ops
    from mrlang._mrlang_C import linop as _linop

    LinOp = _linop.LinOp
    Identity = _basic_ops.Identity
    Diagonal = _basic_ops.Diagonal
    Scaling = _basic_ops.Scaling
    Masking = _basic_ops.Masking
    Zero = _basic_ops.Zero
    Stack = _basic_ops.Stack
    Concat = _basic_ops.Concat
    BlockDiag = _basic_ops.BlockDiag

    _HAS_C_EXT = True
except ImportError:
    # Pure-Python fallback (for development / doc builds)
    from mrlang.linop.base import LinOp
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

    _HAS_C_EXT = False

from mrlang.prox import L1, L2, ProxOp

__all__ = [
    "LinOp",
    "Identity",
    "Zero",
    "Diagonal",
    "Scaling",
    "Masking",
    "Stack",
    "Concat",
    "BlockDiag",
    "ProxOp",
    "L1",
    "L2",
]
