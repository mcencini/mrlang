"""CPU PyTorch correspondence for explicit noise destinations and forward AD.

Usage: python check_draw_dual.py OLD_SOURCE CANDIDATE_SOURCE
Only the draw method is AST-extracted. A controlled raw storage write replaces
_run to isolate PyTorch metadata; no native RNG or installed MRLang is tested.
"""

import ast
import ctypes
import sys
from pathlib import Path

import torch


def load(path):
    tree = ast.parse(Path(path).read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Noisy"
    )
    cls.body = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "draw"
    ]
    scope = {"torch": torch}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), scope)
    return scope["Noisy"]


def check(cls, corrected):
    fw = torch.autograd.forward_ad
    cases = 0
    for dtype in (torch.float32, torch.complex64):
        for mode in (torch.enable_grad, torch.no_grad, torch.inference_mode):
            for value in (0, 3):
                noise = cls()
                noise.data = torch.zeros(4, dtype=dtype)
                noise._scale = noise._factor = None
                launches = []

                def raw(into, *_, launches=launches):
                    launches.append(1)
                    ctypes.memset(
                        into.data_ptr(), 0, into.numel() * into.element_size()
                    )
                    return into

                noise._run = raw
                with fw.dual_level():
                    x = torch.full((4,), 5, dtype=dtype)
                    tangent = torch.full_like(x, value)
                    dual = fw.make_dual(x, tangent)
                    version = x._version
                    with mode():
                        if corrected:
                            try:
                                noise.draw(1, 2, 3, dual)
                            except ValueError as err:
                                assert "forward-mode tangent" in str(err)
                            else:
                                raise AssertionError("accepted dual destination")
                            assert not launches and x._version == version
                            assert torch.all(x == 5)
                        else:
                            noise.draw(1, 2, 3, dual)
                            assert len(launches) == 1 and torch.all(x == 0)
                    assert torch.equal(fw.unpack_dual(dual).tangent, tangent)
                    if corrected:
                        with mode():
                            into = dual.detach()
                            assert noise.draw(1, 2, 3, into) is into
                            assert torch.all(into == 0)
                            assert fw.unpack_dual(into).tangent is None
                            fresh = noise.draw(1, 2, 3)
                            assert torch.all(fresh == 0)
                            assert fw.unpack_dual(fresh).tangent is None
                        assert x._version == version + 1 and len(launches) == 2
                    cases += 1
    return cases


if __name__ == "__main__":
    print(torch.__version__)
    print(f"OLD: {check(load(sys.argv[1]), False)} dual destinations accepted")
    refused = check(load(sys.argv[2]), True)
    print(f"NEW: {refused} refused before raw write; detached/fresh passed")
