# ruff: noqa: B023, E501, F821, UP038
"""Operator graph compiler: verify, rewrite and explain.

``compile(A)`` runs a pipeline of rewrite passes over the graph of ``A``
and returns a :class:`Compiled` operator that computes the same map.  The
report lists every rule that fired, so the chosen execution path is never
implicit:

>>> compiled = compiler.compile(A.N)
>>> print(compiled.explain())

The compiler rewrites *structure* and selects kernels.  It does not
generate machine code; kernels are PyTorch operations or registered native
kernels (see :mod:`mrlang.runtime`).
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence

from mrlang.linop._base import Linop

from ._graph import IR_VERSION, describe, dump_ir, nodes, verify
from ._passes import (
    Canonicalize,
    EliminateUnitary,
    FuseDiagonals,
    MatchNormal,
    Pass,
    Rewrite,
)

__all__ = [
    "compile",
    "Compiled",
    "Pipeline",
    "Pass",
    "Rewrite",
    "Canonicalize",
    "FuseDiagonals",
    "EliminateUnitary",
    "MatchNormal",
    "verify",
    "explain",
    "describe",
    "dump_ir",
    "IR_VERSION",
]


class Pipeline:
    """An ordered list of passes, repeated until nothing changes.

    Parameters
    ----------
    passes : sequence of Pass
    max_rounds : int
        Upper bound on repetitions of the whole list; compilation time is
        bounded by construction.
    """

    def __init__(self, passes: Sequence[Pass], max_rounds: int = 8):
        self.passes = list(passes)
        self.max_rounds = int(max_rounds)

    @classmethod
    def default(cls) -> Pipeline:
        return cls([Canonicalize(), FuseDiagonals(), EliminateUnitary(), MatchNormal()])

    def run(self, root: Linop) -> tuple[Linop, list[Rewrite], int]:
        log: list[Rewrite] = []
        rounds = 0
        for _ in range(self.max_rounds):
            rounds += 1
            before = len(log)
            for p in self.passes:
                root = p.run(root, log)
            if len(log) == before:
                break
        return root, log, rounds


class Compiled(Linop):
    """Result of :func:`compile`; behaves like the operator it came from.

    Attributes
    ----------
    graph : Linop
        The rewritten operator graph that is executed.
    source : Linop
        The operator as written by the user.
    rewrites : list of Rewrite
        Every rule that fired, in order.
    """

    opname = "compiled"

    def __init__(self, graph, source, rewrites, rounds, seconds):
        super().__init__(graph.ishape, graph.oshape)
        self.graph = graph
        self.source = source
        self.rewrites = list(rewrites)
        self.rounds = rounds
        self.compile_seconds = seconds

    @property
    def children(self):
        return (self.graph,)

    def _with_children(self, children):
        (graph,) = children
        return Compiled(
            graph, self.source, self.rewrites, self.rounds, self.compile_seconds
        )

    @property
    def unitary(self):
        return self.graph.unitary

    @property
    def has_fast_normal(self):
        return self.graph.has_fast_normal

    def _apply(self, x):
        return self.graph._apply(x)

    def _adjoint(self, y):
        return self.graph._adjoint(y)

    def _normal(self, x):
        return self.graph._normal(x)

    @property
    def plan(self):
        return self.explain()

    def dump_ir(self) -> str:
        """Listing of the executed graph."""
        return dump_ir(self.graph)

    def explain(self, format: str = "text"):
        """Report what the compiler did.

        Parameters
        ----------
        format : {"text", "json", "dict"}
        """
        report = {
            "ir_version": IR_VERSION,
            "ishape": list(self.ishape),
            "oshape": list(self.oshape),
            "nodes_before": len(nodes(self.source)),
            "nodes_after": len(nodes(self.graph)),
            "rounds": self.rounds,
            "compile_ms": round(self.compile_seconds * 1e3, 3),
            "rewrites": [r.to_dict() for r in self.rewrites],
            "graph": describe(self.graph),
            "verify": verify(self.graph),
        }
        if format == "dict":
            return report
        if format == "json":
            return json.dumps(report, indent=2)
        if format != "text":
            raise ValueError("format must be 'text', 'json' or 'dict'")
        lines = [
            f"mrlang plan: {tuple(self.ishape)} -> {tuple(self.oshape)}",
            f"nodes: {report['nodes_before']} written, {report['nodes_after']} executed "
            f"({report['compile_ms']} ms, {self.rounds} rounds)",
        ]
        if self.rewrites:
            lines.append("rewrites:")
            lines += [
                f"  {i + 1}. {r.rule}" + (f": {r.detail}" if r.detail else "")
                for i, r in enumerate(self.rewrites)
            ]
        else:
            lines.append("rewrites: none")
        lines.append("graph:")
        lines += ["  " + line for line in self.dump_ir().splitlines()]
        for issue in report["verify"]["issues"]:
            lines.append(f"warning {issue['code']}: {issue['message']}")
        return "\n".join(lines)


def compile(op: Linop, pipeline: Pipeline | None = None) -> Compiled:
    """Rewrite the graph of ``op`` and return an equivalent operator.

    Parameters
    ----------
    op : Linop
    pipeline : Pipeline, optional
        Defaults to :meth:`Pipeline.default`.
    """
    source = op.source if isinstance(op, Compiled) else op
    pipeline = Pipeline.default() if pipeline is None else pipeline
    start = time.perf_counter()
    graph, log, rounds = pipeline.run(source)
    return Compiled(graph, source, log, rounds, time.perf_counter() - start)


def explain(op: Linop, format: str = "text"):
    """Shorthand for ``compile(op).explain(format)``."""
    compiled = op if isinstance(op, Compiled) else compile(op)
    return compiled.explain(format)
