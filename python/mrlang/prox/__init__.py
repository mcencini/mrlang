"""Proximal operators — thin wrappers around C++ implementations."""

from mrlang._mrlang_C import prox as _prox

ProxOp = _prox.ProxOp
L1 = _prox.L1Prox
L2 = _prox.L2Prox

__all__ = ["ProxOp", "L1", "L2"]
