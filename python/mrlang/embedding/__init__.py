"""Embedding classes for custom Python/MATLAB functions.

When the user inserts a custom Python function into an mrlang pipeline, the
solver loop can no longer execute entirely in C++ — it must cross the
language boundary at every iteration.  The ``PythonOperator`` and
``PythonSolver`` classes make this transparent: they wrap arbitrary callables
so that mrlang knows to fall back to the per-iteration "low-performance" path.

See Also
--------
AGENT.md § 3.4 for the high-performance execution model and its graceful
degradation when custom scripting-language functions are mixed in.
"""

from mrlang.embedding.python_op import PythonOperator, PythonSolver

__all__ = ["PythonOperator", "PythonSolver"]
