"""Historical source-control-flow diagnostic for #151 seed 724055 (stdlib only).

Run against the historical source:
    python setwalk_dispatch_diagnostic.py --source src/mrlang/_nufft.py

This executes the original _SetWalk._apply_native and _adds from the source
AST. Tensors, crossings, kernels, and the budget-selected dispatch are doubles,
not a real CPU or GPU execution of mrlang. The expected historical exception is
a successful diagnostic result, not a passing GPU regression. Run only on
trusted repository source; selected methods are executed as Python.
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import sys
import types
from dataclasses import dataclass

PACKAGE = "_setwalk_diagnostic_package"
HISTORICAL_ERROR = "a unit did not add into the answer"


@dataclass
class Tensor:
    value: int = 0
    device = types.SimpleNamespace(type="cuda")

    def is_contiguous(self):
        return True

    def add_(self, other):
        self.value += other.value
        return self


@dataclass
class Term:
    value: int
    slabs: int = 1

    def _factors(self):
        return (self,)


class Dispatch:
    """Models only the public identity/count/add contracts of dispatch."""

    def __init__(self):
        self.counts = {"fused": 0, "plain": 0}
        self.keep = 0
        self.log = []
        self.waits = []

    def run(self, term, x, out=None, add=False):
        self.log.append((term.value, term.slabs, add, self.keep, out is not None))
        self.counts["fused"] += term.slabs
        if out is None:
            return Tensor(term.value)
        # Whole kernel honours the optimistic keep. For the split path,
        # explicit add is the reliable interface; the actual global keep
        # behaviour of CUDA kernels is deliberately not modelled.
        if add or (term.slabs == 1 and self.keep):
            out.value += term.value
        else:
            out.value = term.value
        return out

    def tune(self, keep):
        self.keep = keep

    def hand(self, event):
        pass

    def mark(self):
        pass

    def marked(self, stream=None):
        return True

    def crossing(self, host, device, state):
        return Crossing(host, state, self.waits)


class Crossing:
    def __init__(self, host, state, waits):
        self.host, self.state, self.waits = host, state, waits

    def turns(self):
        order = list(range(len(self.host)))
        if self.state.get("reverse"):
            order.reverse()
        self.state["reverse"] = not self.state.get("reverse", False)
        for i in order:
            def wait(hand=None):
                self.waits.append("main" if hand is None else "kernel")
                if hand is not None:
                    hand(None)

            def done(marked=None):
                pass

            yield i, None, wait, done
            done()


def historical_methods(source, dispatch):
    tree = ast.parse(source.read_text())
    original = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_SetWalk"
    )
    methods = [
        node
        for node in original.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("_adds", "_apply_native")
    ]
    assert len(methods) == 2

    package = types.ModuleType(PACKAGE)
    package.__path__ = []
    apply = types.ModuleType(PACKAGE + "._apply")
    runtime = types.ModuleType(PACKAGE + "._runtime")
    apply._run = dispatch.run
    # A one-step plan may still be dispatched as multiple slabs by _run.
    apply.one_kernel = lambda op, x: True
    runtime.LINE_CALLS = dispatch.counts
    runtime.tune_lines = dispatch.tune
    runtime.lines_wait = dispatch.hand
    runtime.lines_mark = dispatch.mark
    runtime.lines_marked = dispatch.marked
    sys.modules[PACKAGE] = package
    sys.modules[apply.__name__] = apply
    sys.modules[runtime.__name__] = runtime
    package._runtime = runtime

    module = ast.Module(
        body=[*ast.parse("from __future__ import annotations").body, *methods],
        type_ignores=[],
    )
    namespace = {"__package__": PACKAGE, "_Crossing": dispatch.crossing}
    exec(compile(module, str(source), "exec"), namespace)
    return type(
        "HistoricalSetWalk",
        (),
        {name: namespace[name] for name in ("_adds", "_apply_native")},
    )


def instance(cls, state=None, slab_count=1):
    op = cls()
    op.around = (None, Term(0))
    op.state = {} if state is None else state
    op.device = Tensor.device
    op.terms = [(1.0, Term(i, slab_count)) for i in (1, 2)]
    op.host = [None, None]
    return op


def expect_historical_failure(op, dispatch, label):
    before = len(dispatch.log)
    try:
        op._apply_native(Tensor())
    except RuntimeError as err:
        assert str(err) == HISTORICAL_ERROR, str(err)
    else:
        raise AssertionError(f"{label}: expected the historical exception")
    calls = dispatch.log[before:]
    assert calls[-1][1:] == (2, False, 1, True), calls
    assert dispatch.keep == 0
    print(f"{label}: {HISTORICAL_ERROR}; calls={calls}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=pathlib.Path, required=True)
    source = parser.parse_args().source
    dispatch = Dispatch()
    cls = historical_methods(source, dispatch)
    op = instance(cls)

    # Prime the single-kernel cache with an actual whole application.
    answer = op._apply_native(Tensor())
    assert answer.value == 3 and op.state[op._adds] is True
    print(f"whole: sum={answer.value}; cache={op._adds}: True")

    # The same expression can execute in slabs under other memory settings.
    # Both terms now return the caller's output on the second turn and perform
    # two fused calls. The old cached yes is not revalidated.
    for _, term in op.terms:
        term.slabs = 2
    expect_historical_failure(op, dispatch, "whole -> slabs")

    # Independent operator identity, equal right-factor count, shared state.
    # This models _SetWalk._around sharing self.state (not a real product).
    other = instance(cls, op.state, slab_count=2)
    assert other is not op and other._adds == op._adds
    expect_historical_failure(other, dispatch, "shared count-keyed cache")

    # Diagnostic control: ordinary route, pre-wait and explicit add. This
    # is not a proposed production patch or proof of real numerical accuracy.
    op.state[op._adds] = False
    before, waits = len(dispatch.log), len(dispatch.waits)
    answer = op._apply_native(Tensor())
    calls = dispatch.log[before:]
    assert answer.value == 3 and dispatch.waits[waits:] == ["main", "main"]
    assert calls[-1][1:] == (2, True, 0, True), calls
    print(f"ordinary control: sum={answer.value}; calls={calls}")


if __name__ == "__main__":
    main()
