"""MRLang — A domain-specific language for MRI reconstruction.

All core computation is implemented in C++ (libtorch) and exposed via
pybind11.  This Python package provides thin bindings that assemble
C++ operator graphs at runtime.  When ``solver.run(y)`` is called, the
entire solver loop executes in C++ — no per-iteration round-trips to
Python (see AGENT.md § 3.4).

The only exception is :class:`~mrlang.embedding.PythonOperator`, which
subclasses the C++ ``LinOp`` via a pybind11 trampoline.  When a
``PythonOperator`` participates in a solver loop, each
``forward()``/``adjoint()`` call crosses back into Python ("slow path").
"""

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
