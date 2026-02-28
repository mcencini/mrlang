"""Proximal operators."""

try:
    from mrlang._mrlang_C import prox as _prox

    ProxOp = _prox.ProxOp
    L1 = _prox.L1Prox
    L2 = _prox.L2Prox
except ImportError:
    from mrlang.prox.base import ProxOp
    from mrlang.prox.basic import L1, L2

__all__ = ["ProxOp", "L1", "L2"]
