"""CPU PyTorch diagnostic for Noisy.draw's explicit destination contract.

Pass actual uncertainty.py files to exercise its AST-selected draw/_run/_Draw.
The launch is a controlled raw-storage mock, NOT the native RNG or package.
Only valid, small float32 contiguous CPU destinations reach the mock.

Reproduced 29 December 2026 on PyTorch 2.10.0+cpu, using verbatim
transcriptions of the selected definitions from main abb8d322
(uncertainty.py blob 4a028949ae817ff14b901d0f1a9971ef31b449f4)
and shape/dtype guard candidate 1834fe28 (blob d414594003e64b4486fa8b0b92a20b7bfce372c2).
Both silently produce [10,12,14,16] instead of the original forward's
[2,4,6,8]. Explicit increment_version before the mock write causes both
to correctly refuse backward. This is a counterexample reproducer, not
a passing regression test for repaired production code.
"""
import ast
import ctypes
import sys
from pathlib import Path

import torch


def load(path):
    tree = ast.parse(Path(path).read_text())
    desc = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_Draw")
    noisy = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Noisy")
    noisy.body = [n for n in noisy.body if isinstance(n, ast.FunctionDef) and n.name in {"draw", "_run"}]

    def launch(entry, device, p, how):
        assert entry == "draws" and device.type == "cpu" and how == 0
        assert (p.outer, p.inner, p.C, p.parts) == (1, 4, 1, 1)
        array = (ctypes.c_float * 4).from_address(p.out)
        array[:] = [5.0, 6.0, 7.0, 8.0]

    scope = dict(ctypes=ctypes, torch=torch, _launch=launch)
    exec(compile(ast.Module(body=[desc, noisy], type_ignores=[]), str(path), "exec"), scope)
    return scope["Noisy"]


def instance(cls):
    noise = cls()
    noise.data = torch.zeros(4)
    noise._lay, noise._by, noise._factor = (1, 1, 4), 1.0, None
    noise._step, noise._scale = (0, 0, 0), None
    return noise


def run(cls, repair=False):
    noise = instance(cls)
    x = torch.tensor([1., 2., 3., 4.], requires_grad=True)
    y = x.square().sum()
    into = x.detach()
    before = x._version
    if repair:
        torch.autograd.graph.increment_version(into)
    assert noise.draw(1, 2, 3, into) is into
    after = x._version
    try:
        y.backward()
    except RuntimeError as err:
        assert "modified by an inplace operation" in str(err)
        print("version", before, after, "backward correctly refused")
        return True
    print("version", before, after, "gradient", x.grad.tolist(), "expected for original forward [2, 4, 6, 8]")
    assert x.grad.tolist() == [10., 12., 14., 16.]
    return False


def main():
    print(torch.__version__)
    for path in sys.argv[1:]:
        cls = load(path)
        print(path)
        assert not run(cls)
        assert run(cls, repair=True)
        # Ordinary explicit destinations still work and the repair is observable
        # through all normal PyTorch aliases of the destination.
        noise = instance(cls)
        x = torch.zeros(6)
        into = x[1:-1]
        v = x._version
        torch.autograd.graph.increment_version(into)
        assert noise.draw(1, 2, 3, into) is into
        assert x.tolist() == [0., 5., 6., 7., 8., 0.]
        assert x._version == v + 1
    print("PASS: raw-write counterexample and explicit version-notification control")


if __name__ == "__main__":
    main()
