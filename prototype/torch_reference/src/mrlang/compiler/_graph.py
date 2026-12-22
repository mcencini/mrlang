# ruff: noqa: B023, E501, F821, UP038
"""Graph traversal, IR dump and static verification."""

from __future__ import annotations

import torch

from mrlang.linop._base import Linop

IR_VERSION = 1


def nodes(root: Linop) -> list[Linop]:
    """Unique nodes in post-order (operands before the nodes that use them)."""
    seen: set[int] = set()
    order: list[Linop] = []

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        for child in node.children:
            visit(child)
        order.append(node)

    visit(root)
    return order


def describe(root: Linop) -> list[dict]:
    """The graph as a list of plain dictionaries (one per unique node)."""
    order = nodes(root)
    ids = {id(n): i for i, n in enumerate(order)}
    out = []
    for i, n in enumerate(order):
        out.append(
            {
                "id": i,
                "op": n.opname,
                "ishape": list(n.ishape),
                "oshape": list(n.oshape),
                "attrs": {k: _plain(v) for k, v in n._attrs().items()},
                "inputs": [ids[id(c)] for c in n.children],
            }
        )
    return out


def _plain(value):
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, complex):
        return {"re": value.real, "im": value.imag}
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def dump_ir(root: Linop) -> str:
    """Human readable listing, one line per node, in evaluation order."""
    lines = []
    for d in describe(root):
        args = ", ".join(f"%{i}" for i in d["inputs"])
        attrs = ", ".join(f"{k}={v}" for k, v in d["attrs"].items())
        inner = ", ".join(p for p in (args, attrs) if p)
        lines.append(
            f"%{d['id']} = {d['op']}({inner}) : "
            f"{tuple(d['ishape'])} -> {tuple(d['oshape'])}"
        )
    return "\n".join(lines)


def resources(root: Linop) -> list[torch.Tensor]:
    """Every tensor held by the nodes of the graph."""
    out = []
    for n in nodes(root):
        for value in vars(n).values():
            if isinstance(value, torch.Tensor):
                out.append(value)
            elif isinstance(value, (list, tuple)):
                out.extend(v for v in value if isinstance(v, torch.Tensor))
    return out


def verify(root: Linop) -> dict:
    """Static checks that need no kernel execution.

    Shapes are already enforced when operators are combined.  This adds
    checks on the tensors the graph holds: one device, one floating point
    precision.

    Returns
    -------
    dict
        ``{"ok": bool, "issues": [{"code", "message"}], "devices": [...],
        "precisions": [...]}``.  Codes are stable identifiers:
        ``MR001`` mixed devices, ``MR002`` mixed precision.
    """
    devices, precisions = set(), set()
    for t in resources(root):
        devices.add(str(t.device))
        if t.is_complex():
            precisions.add("double" if t.dtype == torch.complex128 else "single")
        elif t.is_floating_point():
            precisions.add("double" if t.dtype == torch.float64 else "single")
    issues = []
    if len(devices) > 1:
        issues.append(
            {
                "code": "MR001",
                "message": f"operator tensors live on several devices: {sorted(devices)}; "
                "move the operator with .to(device)",
            }
        )
    if len(precisions) > 1:
        issues.append(
            {
                "code": "MR002",
                "message": "operator tensors mix single and double precision; "
                "results are promoted to double and fail on devices without float64",
            }
        )
    return {
        "ok": not issues,
        "issues": issues,
        "devices": sorted(devices),
        "precisions": sorted(precisions),
        "ishape": list(root.ishape),
        "oshape": list(root.oshape),
    }
