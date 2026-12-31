"""One product ``J^H E^H E J`` of the fits in ``whole.py``, as one and as three.

    python paper/mrm/fit_products.py recovery|echoes [cpu|cuda] [small]

``mr.irgnm`` gives its solver the first, the stage ``kernels`` calls the second.  Each
is printed with its plan, its time and how far its result is from the other's."""

import statistics
import sys
import time

import torch
import whole

name = sys.argv[1]
device = "cuda" if "cuda" in sys.argv else "cpu"


def ms(call, times=30):
    def once():
        start = time.perf_counter()
        call()
        if device == "cuda":
            torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - start)

    for _ in range(5):
        once()
    return statistics.median(once() for _ in range(times))


with torch.no_grad():
    p = whole.inputs(name, device, small="small" in sys.argv)
    E, M, x = whole.encoding(p), whole.signal(name, p), p["start"]
    exact, half, N = M.linearize(x), M._approximate(x, None)[1], E.N
    want = exact.H(N(exact(x)))
    s = half(x)
    ways = {
        "three kernels, J as the user gets it": lambda: exact.H(N(exact(x))),
        "three kernels, J as the solver has it": lambda: half.H(N(half(x))),
        "J alone": lambda: half(x),
        "E^H E alone": lambda: N(s),
        "J^H alone": lambda: half.H(s),
    }
    one = half.H @ N @ half
    ways["one operator"] = lambda: one(x)
    for said, call in ways.items():
        out, took = call(), ms(call)
        far = "" if "alone" in said else f"{(out - want).norm() / want.norm():.1e}"
        print(f"{said:40s}{took:9.3f} ms   {far}", flush=True)
    for op in (one, N, half):
        print(op.plan(device) if hasattr(op, "plan") else op)
