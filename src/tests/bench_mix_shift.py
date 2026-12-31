"""One-worker setup and solve times for two fixed dense Mix encodings."""

import json
import statistics
import time

import mrlang as mr
import torch
from mrlang._mix_solve import shifted

SHIFT, TOL = 1.0, 1e-5


def cases():
    gen = torch.Generator().manual_seed(259)

    def draw(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.complex64)

    yield "shared", draw(8, 4) / 8**0.5, draw(4, 48, 48)
    yield "spatial", draw(6, 3, 32, 32) / 6**0.5, draw(4, 3, 32, 32)


def compare(name, w, b, repeats=6):
    """Time fresh setup plus solve. Check the original operator after each call."""
    axis = b.ndim - 3
    # The global condition number uses extrema across all blocks.
    s = torch.linalg.svdvals(w.cdouble().movedim((0, 1), (-2, -1)))
    condition = float((s.max() ** 2 + SHIFT) / (s.min() ** 2 + SHIFT))
    times = {"cg": [], "direct": []}
    worst = dict.fromkeys(times, 0.0)
    for i in range(repeats + 1):
        for method in reversed(times) if i % 2 else times:
            start = time.perf_counter()
            a = mr.Mix(w, b.shape, axis=axis)
            if method == "direct":
                x = shifted(a, b, lam=SHIFT, tol=TOL)
            else:
                x = mr.cg(a.N, b, lam=SHIFT, tol=TOL, iters=100)
            elapsed = time.perf_counter() - start
            error = float((a.H(a(x)) + SHIFT * x - b).norm() / b.norm())
            if not error <= TOL:
                raise RuntimeError(f"{method} missed the original residual: {error}")
            worst[method] = max(worst[method], error)
            if i:
                times[method].append(elapsed * 1000)
            del a, x
    return dict(
        name=name,
        weights=list(w.shape),
        rhs=list(b.shape),
        axis=axis,
        condition=condition,
        samples_ms=times,
        worst_residual=worst,
        median_ms={k: statistics.median(v) for k, v in times.items()},
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for case in cases():
        print(json.dumps(compare(*case), allow_nan=False), flush=True)
