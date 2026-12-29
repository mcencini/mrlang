"""Focused CPU PyTorch + native-draw regression for a guarded source candidate.

Usage: python check_noisy_draw_native_version.py moments.so uncertainty.py
The classes are AST-extracted; the installed package's loader is replaced
by direct ctypes CPU calls. All invalid outputs must be rejected before native
launch; no invalid native pointers are deliberately executed.

29 December 2026: G++ 14.2 -std=c++17 -O2 -fPIC -shared -fopenmp
-fsanitize=undefined -fno-sanitize-recover=all runtime/cpu/moments.cpp.
All four source blobs (moments.cpp, moments.h, lanes.h, complex.h) verified
against main 2758b61d. PyTorch 2.10.0+cpu. Selected Python definitions
transcribed from the verified source and candidate method; 128 valid native
cases and 34 pre-launch rejection checks passed, plus 12 full/partial/disjoint
shared-allocation checks for scale aliases. Before the alias guard, an actual
one-thread native draw into its scale produced different values from the same
seed's separately allocated draw. This is not a full installed
package test, GPU run, or cross-platform ABI test.
"""

import ast
import ctypes
import sys
from pathlib import Path

import torch


def load(path, lib, threads):
    tree = ast.parse(Path(path).read_text())
    desc = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_Draw"
    )
    noisy = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Noisy"
    )
    noisy.body = [
        n
        for n in noisy.body
        if isinstance(n, ast.FunctionDef) and n.name in {"draw", "_run"}
    ]
    call = lib.mrlang_cpu_draws
    call.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    call.restype = ctypes.c_int64
    launches = []

    def launch(entry, device, p, how):
        assert entry == "draws" and device.type == "cpu" and how == 0
        assert (p.outer, p.inner, p.C) == (1, 4, 1)
        assert p.parts in (1, 2)
        launches.append(1)
        assert call(ctypes.byref(p), how, threads) == 0

    scope = dict(ctypes=ctypes, torch=torch, _launch=launch)
    exec(
        compile(ast.Module(body=[desc, noisy], type_ignores=[]), str(path), "exec"),
        scope,
    )
    return scope["Noisy"], launches


def instance(cls, dtype):
    noise = cls()
    noise.data = torch.zeros(4, dtype=dtype)
    noise._lay, noise._by, noise._factor = (1, 1, 4), 1.0, None
    noise._step, noise._scale = (0, 0, 0), None
    return noise


def check(noise, dtype, seed):
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype, requires_grad=True)
    if dtype.is_complex:
        y = (x.real.square() + x.imag.square()).sum()
    else:
        y = x.square().sum()
    expected_draw = noise.draw(seed, 2, 3)
    into = x.detach()
    v = x._version
    assert noise.draw(seed, 2, 3, into) is into
    assert torch.equal(into, expected_draw)
    assert x._version == v + 1
    try:
        y.backward()
    except RuntimeError as err:
        assert "modified by an inplace operation" in str(err)
    else:
        raise AssertionError("backward accepted stale saved storage")
    backing = torch.full((6,), 17, dtype=dtype)
    into = backing[1:-1]
    v = backing._version
    assert noise.draw(seed, 2, 3, into) is into
    assert torch.equal(into, expected_draw)
    assert backing[0] == 17 and backing[-1] == 17
    assert backing._version == v + 1
    with torch.inference_mode():
        inference = torch.zeros(4, dtype=dtype)
        assert noise.draw(seed, 2, 3, inference) is inference
        assert torch.equal(inference, expected_draw)


def check_invalid(noise, dtype, launches):
    with torch.inference_mode():
        inference = torch.zeros(4, dtype=dtype)
    invalid = [
        torch.zeros(4, dtype=dtype, requires_grad=True),
        inference,
        torch.zeros(3, dtype=dtype),
        torch.zeros(4, dtype=torch.float16),
        torch.zeros(4, dtype=dtype, device="meta"),
        torch.zeros(8, dtype=dtype)[::2],
        torch.zeros(1, dtype=dtype).expand(4),
        torch._neg_view(torch.zeros(4, dtype=dtype)),
    ]
    if dtype.is_complex:
        invalid.append(torch.zeros(4, dtype=dtype).conj())
    for into in invalid:
        n = len(launches)
        try:
            noise.draw(1, 2, 3, into)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted invalid destination")
        assert len(launches) == n
    assert torch.count_nonzero(inference).item() == 0
    return len(invalid)


def check_scale_alias(cls, dtype, launches):
    for offset in (0, 2, 4):
        storage = torch.arange(1, 17, dtype=torch.float32)
        noise = instance(cls, dtype)
        noise._scale, noise._step = storage[:4], (4, 4, 1)
        if dtype.is_complex:
            into = torch.view_as_complex(storage[offset : offset + 8].view(4, 2))
        else:
            into = storage[offset : offset + 4]
        before = storage.clone()
        expected = noise.draw(1, 2, 3)
        n = len(launches)
        if offset < 4:
            try:
                noise.draw(1, 2, 3, into)
            except ValueError as err:
                assert "overlaps noise scale" in str(err)
            else:
                raise AssertionError("accepted aliased scale")
            assert len(launches) == n
            assert torch.equal(storage, before)
        else:
            assert noise.draw(1, 2, 3, into) is into
            assert torch.equal(into, expected)
            assert torch.equal(storage[:4], before[:4])
    return 3


def main():
    print(torch.__version__)
    lib = ctypes.CDLL(sys.argv[1])
    valid = invalid = aliases = 0
    for threads in [1, 4]:
        cls, launches = load(sys.argv[2], lib, threads)
        for dtype in [torch.float32, torch.complex64]:
            noise = instance(cls, dtype)
            for seed in range(32):
                check(noise, dtype, seed)
                valid += 1
            invalid += check_invalid(noise, dtype, launches)
            aliases += check_scale_alias(cls, dtype, launches)
    print(
        f"PASS: {valid} valid native cases with checked stale backward, "
        f"normal/offset/inference reuse; {invalid} invalid destinations refused "
        f"before launch; {aliases} shared-allocation cases"
    )


if __name__ == "__main__":
    main()
