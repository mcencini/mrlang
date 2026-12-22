"""Registry of device-specific kernels.

A *kernel* is a factory that builds a :class:`mrlang.linop.Linop` with the
same meaning as the portable PyTorch implementation, but faster on some
device kinds (for example FINUFFT on CPU, cuFINUFFT on CUDA or a Metal
NUFFT on Apple GPUs).  mrlang ships the portable kernels; packages or users
register the others.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch

__all__ = ["register_kernel", "select_kernel", "kernels"]


@dataclass(frozen=True)
class _Kernel:
    op: str
    name: str
    factory: Callable
    device_kinds: tuple[str, ...]
    priority: int


_REGISTRY: dict[str, dict[str, _Kernel]] = {}


def register_kernel(
    op: str,
    name: str,
    factory: Callable,
    device_kinds: Iterable[str],
    priority: int = 0,
) -> None:
    """Register ``factory`` as implementation ``name`` of operator ``op``.

    Parameters
    ----------
    op : str
        Operator name, e.g. ``"nufft"``.
    name : str
        Backend name users pass as ``backend=name``.
    factory : callable
        Called with the same arguments as the portable operator; returns a
        :class:`~mrlang.linop.Linop`.
    device_kinds : iterable of str
        PyTorch device types it supports (``"cpu"``, ``"cuda"``, ``"mps"``,
        ``"xpu"``).
    priority : int
        With ``backend="auto"`` the highest priority kernel for the device
        wins.  The portable kernel has priority below zero.
    """
    if name in ("auto", "torch"):
        raise ValueError(f"{name!r} is reserved")
    _REGISTRY.setdefault(op, {})[name] = _Kernel(
        op, name, factory, tuple(device_kinds), int(priority)
    )


def select_kernel(op: str, device, backend: str = "auto") -> Callable | None:
    """Return the factory to use, or ``None`` for the portable kernel."""
    kind = torch.device(device).type
    table = _REGISTRY.get(op, {})
    if backend == "torch":
        return None
    if backend == "auto":
        fits = [k for k in table.values() if kind in k.device_kinds and k.priority >= 0]
        if not fits:
            return None
        return max(fits, key=lambda k: k.priority).factory
    if backend not in table:
        known = ["torch", *sorted(table)]
        raise ValueError(f"unknown {op} backend {backend!r}; registered: {known}")
    kernel = table[backend]
    if kind not in kernel.device_kinds:
        raise ValueError(
            f"{op} backend {backend!r} supports {kernel.device_kinds}, not {kind!r}"
        )
    return kernel.factory


def kernels(op: str | None = None) -> dict:
    """Registered kernels as ``{op: {name: device_kinds}}``."""
    ops = [op] if op is not None else sorted(_REGISTRY)
    return {
        o: {
            "torch": ("any",),
            **{n: k.device_kinds for n, k in _REGISTRY.get(o, {}).items()},
        }
        for o in ops
    }
