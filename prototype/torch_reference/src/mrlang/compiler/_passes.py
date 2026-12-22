"""Rewrite passes over the operator graph.

Every pass is directional and terminating: it only ever removes nodes or
replaces them by cheaper equivalents, and logs each rewrite it performs.
None of them changes the mathematical operator beyond floating point
reassociation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from mrlang.linop._base import Adjoint, Compose, Linop, Normal, Scale, Sum
from mrlang.linop._basic import Diagonal, Identity

__all__ = [
    "Rewrite",
    "Pass",
    "Canonicalize",
    "FuseDiagonals",
    "EliminateUnitary",
    "MatchNormal",
]


@dataclass(frozen=True)
class Rewrite:
    """One applied rule."""

    rule: str
    detail: str

    def to_dict(self) -> dict:
        return {"rule": self.rule, "detail": self.detail}


class Pass:
    """Base class: rewrite each node bottom-up with :meth:`visit`."""

    name = "pass"

    def visit(self, node: Linop, log: list[Rewrite]) -> Linop:
        """Return ``node`` or an equivalent replacement."""
        return node

    def run(self, root: Linop, log: list[Rewrite]) -> Linop:
        memo: dict[int, tuple[Linop, Linop]] = {}
        budget = [10_000]
        return self._rewrite(root, log, memo, budget)

    def _rewrite(self, node, log, memo, budget):
        # memo maps id(node) -> (node, result); keeping ``node`` alive stops
        # Python from reusing its id for another object during the pass.
        original = node
        hit = memo.get(id(original))
        if hit is not None:
            return hit[1]
        children = node.children
        if children:
            new_children = [self._rewrite(c, log, memo, budget) for c in children]
            if any(a is not b for a, b in zip(children, new_children, strict=False)):
                node = node._with_children(new_children)
        new = self.visit(node, log)
        if new is not node and budget[0] > 0:
            budget[0] -= 1
            new = self._rewrite(new, log, memo, budget)
        memo[id(original)] = (original, new)
        memo[id(new)] = (new, new)
        return new

    def _log(self, log, rule, detail):
        log.append(Rewrite(f"{self.name}.{rule}", detail))


def _conj(s):
    return s.conjugate() if isinstance(s, complex) else s


class Canonicalize(Pass):
    """Normal form: flat products and sums, adjoints on leaves, scalars outside.

    Rules: ``(A @ B).H -> B.H @ A.H``; ``(A + B).H -> A.H + B.H``;
    ``(s A).H -> conj(s) A.H``; leaf adjoints with a closed form
    (``Identity``, square ``Diagonal``, ``Normal``); nested ``Compose`` and
    ``Sum`` are flattened; ``Identity`` factors are dropped; scalars are
    collected in front of products.
    """

    name = "canonicalize"

    def visit(self, node, log):
        if isinstance(node, Adjoint):
            return self._adjoint(node, log)
        if isinstance(node, Compose):
            return self._compose(node, log)
        if isinstance(node, Sum):
            return self._sum(node, log)
        if isinstance(node, Scale):
            return self._scale(node, log)
        return node

    def _adjoint(self, node, log):
        op = node.op
        if isinstance(op, Compose):
            self._log(log, "adjoint-of-product", f"{len(op.ops)} factors reversed")
            return Compose([c.H for c in reversed(op.ops)])
        if isinstance(op, Sum):
            self._log(log, "adjoint-of-sum", f"{len(op.ops)} terms")
            return Sum([c.H for c in op.ops])
        if isinstance(op, Scale):
            self._log(log, "adjoint-of-scale", f"scalar {op.scalar}")
            return Scale(op.op.H, _conj(op.scalar))
        leaf = op._adjoint_leaf()
        if leaf is not None:
            self._log(log, "adjoint-of-leaf", op.opname)
            return leaf
        return node

    def _compose(self, node, log):
        ops, scalar, changed = [], 1.0, False
        for op in node.ops:
            if isinstance(op, Compose):
                ops.extend(op.ops)
                changed = True
                self._log(log, "flatten-product", f"{len(op.ops)} factors inlined")
            elif isinstance(op, Scale):
                scalar = scalar * op.scalar
                ops.append(op.op)
                changed = True
                self._log(log, "hoist-scalar", f"scalar {op.scalar}")
            else:
                ops.append(op)
        kept = [op for op in ops if not isinstance(op, Identity)]
        if len(kept) != len(ops):
            self._log(log, "drop-identity", f"{len(ops) - len(kept)} removed")
            changed = True
            ops = kept or [Identity(node.ishape)]
        if not changed and len(ops) > 1:
            return node
        if len(ops) > 1:
            out = Compose(ops)
        else:
            out = ops[0]
            if not changed:
                self._log(log, "unwrap-product", "single factor")
        return Scale(out, scalar) if scalar != 1.0 else out

    def _sum(self, node, log):
        ops, changed = [], False
        for op in node.ops:
            if isinstance(op, Sum):
                ops.extend(op.ops)
                changed = True
                self._log(log, "flatten-sum", f"{len(op.ops)} terms inlined")
            else:
                ops.append(op)
        if len(ops) == 1:
            self._log(log, "unwrap-sum", "single term")
            return ops[0]
        return Sum(ops) if changed else node

    def _scale(self, node, log):
        if isinstance(node.op, Scale):
            self._log(log, "merge-scalars", f"{node.scalar} * {node.op.scalar}")
            return Scale(node.op.op, node.scalar * node.op.scalar)
        if node.scalar == 1.0:
            self._log(log, "drop-unit-scalar", "")
            return node.op
        return node


class FuseDiagonals(Pass):
    """``Diagonal(a) @ Diagonal(b) -> Diagonal(a * b)``.

    Applied only when the fused weights are no larger than the larger of
    the two factors, so fusion never increases memory.
    """

    name = "fuse-diagonals"

    def visit(self, node, log):
        if not isinstance(node, Compose):
            return node
        ops, changed = list(node.ops), False
        i = 0
        while i < len(ops) - 1:
            left, right = ops[i], ops[i + 1]
            if isinstance(left, Diagonal) and isinstance(right, Diagonal):
                wl, wr = left.weights, right.weights
                try:
                    shape = torch.broadcast_shapes(tuple(wl.shape), tuple(wr.shape))
                except RuntimeError:
                    shape = None
                if shape is not None and math.prod(shape) <= max(
                    wl.numel(), wr.numel()
                ):
                    fused = Diagonal(wl * wr, ishape=right.ishape)
                    if fused.oshape == left.oshape:
                        ops[i : i + 2] = [fused]
                        changed = True
                        self._log(
                            log,
                            "fuse",
                            f"weights {tuple(wl.shape)} * {tuple(wr.shape)}",
                        )
                        continue
            i += 1
        if not changed:
            return node
        return Compose(ops) if len(ops) > 1 else ops[0]


def _is_adjoint_pair(left: Linop, right: Linop) -> bool:
    return isinstance(left, Adjoint) and left.op is right


class EliminateUnitary(Pass):
    """``U.H @ U -> I`` and ``U @ U.H -> I`` for operators declared unitary."""

    name = "eliminate-unitary"

    def visit(self, node, log):
        if not isinstance(node, Compose):
            return node
        ops, changed = list(node.ops), False
        i = 0
        while i < len(ops) - 1:
            left, right = ops[i], ops[i + 1]
            pair = _is_adjoint_pair(left, right) or _is_adjoint_pair(right, left)
            inner = left.op if isinstance(left, Adjoint) else left
            if pair and inner.unitary:
                del ops[i : i + 2]
                changed = True
                self._log(log, "cancel", inner.opname)
                i = max(i - 1, 0)
                continue
            i += 1
        if not changed:
            return node
        if not ops:
            return Identity(node.ishape)
        return Compose(ops) if len(ops) > 1 else ops[0]


class MatchNormal(Pass):
    """``A.H @ A -> Normal(A)`` when both factors are the same instance.

    ``Normal(A)`` calls ``A``'s own normal kernel, which is cheaper than
    adjoint-after-forward for operators that provide one.  The match is by
    identity, never by value, so no approximation is introduced.
    """

    name = "match-normal"

    def visit(self, node, log):
        if not isinstance(node, Compose):
            return node
        ops, changed = list(node.ops), False
        i = 0
        while i < len(ops) - 1:
            if _is_adjoint_pair(ops[i], ops[i + 1]):
                inner = ops[i + 1]
                ops[i : i + 2] = [Normal(inner)]
                changed = True
                kind = (
                    "fast kernel" if inner.has_fast_normal else "adjoint after forward"
                )
                self._log(log, "normal", f"{inner.opname} ({kind})")
            i += 1
        if not changed:
            return node
        return Compose(ops) if len(ops) > 1 else ops[0]
