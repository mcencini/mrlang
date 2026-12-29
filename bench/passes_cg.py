"""One iteration of conjugate gradients of a plain volume: the general passes against the
kernels a card takes by default, and the operator alone beside it.

    python bench/passes_cg.py            (128, 192 and 256 cubed, 8 coils, one card)

ms an iteration from solves of 10 and 40 steps without a tolerance, MiB beside the data.
``sums`` tells in how many products the last store made the solver's sums."""

import contextlib
import gc
import os
import time

import mrlang as mr
import torch
from mrlang import _composed, _lattice, _loops, _native

print(mr.__file__)
dev = torch.device("cuda", torch.cuda.current_device())


def took(f, times=5):
    f()
    gc.collect()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    said = []
    for _ in range(times):
        t = time.perf_counter()
        x = f()
        torch.cuda.synchronize()
        said.append((time.perf_counter() - t) * 1e3)
        del x
    return sorted(said)[times // 2], (torch.cuda.max_memory_allocated() - before) / 2**20


for n in (128, 192, 256):
    g = torch.Generator().manual_seed(0)
    maps = torch.randn(8, n, n, n, dtype=torch.complex64, generator=g).to(dev)
    maps /= maps.abs().square().sum(0, keepdim=True).sqrt()
    mask = (torch.rand(n, n, n, generator=g) < 0.4).float().to(dev)
    A = mr.Sense(maps, mask=mask)
    b = A.N(torch.randn(n, n, n, dtype=torch.complex64, device=dev))
    passes = _composed.composed(_lattice.stand_in(A.N, dev), dev)
    if isinstance(passes, str):
        raise SystemExit(f"no passes: {passes}")
    answers = {}
    for name, N in ("kernels", A.N), ("passes", passes):
        if name == "kernels":
            os.environ["MRLANG_COMPOSED"] = "0"
        else:
            os.environ.pop("MRLANG_COMPOSED", None)
        done, asked = [], _native.lines_ends

        @contextlib.contextmanager
        def seen(ends):
            with asked(ends):
                yield
            done.append(ends is not None and bool(getattr(ends, "done", False)))

        def solve(k, N=N):
            return _loops.cg(N, b, 0.1, None, k, 0.0, 1)

        _native.lines_ends = seen
        answers[name] = solve(10)
        _native.lines_ends = asked
        alone, _ = took(lambda: N(b))
        (few, _), (many, held) = took(lambda: solve(10)), took(lambda: solve(40))
        print(
            f"{n}^3 {name:8} product {alone:6.2f} ms, an iteration {(many - few) / 30:6.2f} ms, "
            f"{held:5.0f} MiB; sums in {sum(done)} of {len(done)} products",
            flush=True,
        )
    off = (answers["passes"] - answers["kernels"]).norm() / answers["kernels"].norm()
    print(f"  {float(off):.0e} apart")
    del maps, mask, A, b, passes, answers, N
