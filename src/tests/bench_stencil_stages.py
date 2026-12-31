"""One-thread anisotropic robust diffusion with a final energy reduction."""

import os
import statistics
import tempfile
import time
from pathlib import Path

import mrlang as mr
import torch
from bench_stencil_plan import StoragePeak


def response(u):
    return u / torch.sqrt(1 + u.square())


def reference(x):
    gx, gy = (response(x.roll(-1, a) - x) for a in range(2))
    return (gx.roll(1, 0) - gx + gy.roll(1, 1) - gy).square().sum() / 2


def stages(x):
    w = x.new_tensor([1.0, -1.0])
    edges = ("periodic",) * 2
    return [
        mr.StencilStage(
            w,
            [(1, 0), (0, 0), (0, 1), (0, 0)],
            boundary=edges,
            channels=(1, 2),
            routes=((0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 0, 1)),
            response=response,
        ),
        mr.StencilStage(
            w,
            [(-1, 0), (0, 0), (0, -1), (0, 0)],
            boundary=edges,
            channels=(2, 1),
            routes=((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1)),
        ),
    ]


def measure(x, fn):
    times = []
    for _ in range(12):
        start = time.perf_counter()
        y = fn(x)
        times.append(1000 * (time.perf_counter() - start))
    torch.testing.assert_close(y, reference(x[0]), rtol=1e-12, atol=1e-12)
    with StoragePeak(x) as payload:
        fn(x)
    print(
        f"first_ms={times[0]:.3f} warm_ms={statistics.median(times[1:]):.3f} "
        f"visible_B={payload.peak}",
        flush=True,
    )


def run(root):
    x = torch.randn(
        1, 129, 128, generator=torch.Generator().manual_seed(287), dtype=torch.double
    )
    chain = stages(x)
    measure(x, lambda v: reference(v[0]))
    caps = (None, 128 << 10)
    start = time.perf_counter()
    with mr.build_stencils(root):
        for cap in caps:
            with mr.memory(budget=cap):
                mr.plan_stencil_stages(x, chain, reduction="energy")(x)
    print(f"bundle_s={time.perf_counter()-start:.3f}", flush=True)
    os.environ["MRLANG_JIT"] = "0"
    with mr.use_stencils(root):
        for cap in caps:
            with mr.memory(budget=cap):
                start = time.perf_counter()
                p = mr.plan_stencil_stages(x, chain, reduction="energy")
                print(
                    f"cap={cap} plan_ms={1000*(time.perf_counter()-start):.3f} "
                    f"{p.chosen}",
                    flush=True,
                )
                measure(x, p)


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as path:
        run(Path(path) / "stages")
