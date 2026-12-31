"""One-thread CPU checks of generated and existing weighted gradient normals."""

import os
import statistics
import tempfile
import time
from pathlib import Path

import mrlang as mr
import torch
from bench_stencil_plan import StoragePeak


def measured(x, w, name, fn, expected):
    times = []
    for _ in range(12):
        start = time.perf_counter()
        actual = fn(x, w)
        times.append(1000 * (time.perf_counter() - start))
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    with StoragePeak(x, w) as payload:
        fn(x, w)
    print(
        f"{list(x.shape)} {name} visible_B={payload.peak} "
        f"first_ms={times[0]:.3f} warm_ms={statistics.median(times[1:]):.3f} "
        f"max_error={(actual-expected).abs().max().item():.3g}",
        flush=True,
    )


def rolls(x, w):
    return sum(
        c * (x - x.roll(-1, a)) + c.roll(1, a) * (x - x.roll(1, a))
        for a, c in enumerate(w)
    )


def run(shape):
    g = torch.Generator().manual_seed(287)
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    mask = torch.rand(shape, generator=g) > 0.1
    w = torch.rand(x.ndim, *shape, generator=g)
    for a, c in enumerate(w):
        c.mul_(mask & mask.roll(-1, a))
    expected = rolls(x.cdouble(), w.double()).to(x.dtype)
    gradient = mr.Gradient(shape)
    op = mr.as_stencil(gradient)
    measured(x, w, "roll", rolls, expected)
    measured(x, w, "Gradient", lambda a, b: gradient.H(b * gradient(a)), expected)
    with tempfile.TemporaryDirectory() as path:
        root = Path(path) / "bank"
        start = time.perf_counter()
        with mr.build_stencils(root):
            op.weighted_normal(x, w)
        print(f"bundle_s={time.perf_counter()-start:.3f}", flush=True)
        os.environ["MRLANG_JIT"] = "0"
        try:
            with mr.use_stencils(root):
                measured(x, w, "generated", op.weighted_normal, expected)
        finally:
            os.environ["MRLANG_JIT"] = "1"


if __name__ == "__main__":
    torch.set_num_threads(1)
    run((257, 255))
    run((17, 31, 37))
