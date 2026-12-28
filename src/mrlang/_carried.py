"""Settings for what runs inside a ``with``, the backward passes started there included.

PyTorch runs the backward pass of what lies on a card in a thread of its own, and so
that of passes nested deeply on a processor.  A ``contextvars.ContextVar`` has its
default there.  PyTorch carries its own settings over (``torch.no_grad``), and objects
of Python that are kept beside them, as ``torch.compile`` does with its own.
"""

from __future__ import annotations

import contextlib
from typing import Any

import torch


class Carried:
    """As ``contextvars.ContextVar``, by thread, and carried to backward passes."""

    def __init__(self, name: str, default: Any) -> None:
        self.name, self.default = f"mrlang.{name}", default

    def get(self) -> Any:
        # Asked for first: PyTorch takes a name it does not know for a fault of its own.
        if torch._C._is_key_in_tls(self.name):
            return torch._C._get_obj_in_tls(self.name)
        return self.default

    def set(self, value: Any) -> Any:
        """Returns what it was, for ``reset``."""
        old = self.get()
        torch._C._stash_obj_in_tls(self.name, value)
        return old

    def reset(self, old: Any) -> None:
        torch._C._stash_obj_in_tls(self.name, old)


WITHIN = Carried("solves_within", default=0.0)


@contextlib.contextmanager
def within(tol: float):
    """Linear solves in here stop at ``tol``, where their own tolerance is tighter:
    for who knows that fewer digits are enough this time."""
    token = WITHIN.set(float(tol))
    try:
        yield
    finally:
        WITHIN.reset(token)
