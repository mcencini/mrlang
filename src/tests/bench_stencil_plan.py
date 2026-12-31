"""One-thread synthetic CPU comparisons of mathematically equal schedules."""

import itertools
import os
import resource
import statistics
import tempfile
import time
from pathlib import Path

import mrlang as mr
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves


class StoragePeak(TorchDispatchMode):
    """Visible live tensor payload during execution, distinct from RSS."""

    def __init__(self, *inputs):
        super().__init__()
        self.exclude = {StorageWeakRef(t.untyped_storage()) for t in inputs}
        self.live = {}
        self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.live = {s: n for s, n in self.live.items() if not s.expired()}
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor):
                storage = t.untyped_storage()
                key = StorageWeakRef(storage)
                if key not in self.exclude:
                    self.live[key] = storage.nbytes()
        self.peak = max(self.peak, sum(self.live.values()))
        return out


def bench(x, w, offsets, steps, options):
    with tempfile.TemporaryDirectory() as path:
        root = Path(path) / "bundle"
        start = time.perf_counter()
        with mr.build_stencils(root):
            for cap, kwargs in options:
                with mr.memory(budget=cap):
                    plan = mr.plan_stencil_steps(
                        x, w, offsets, boundary=("periodic",) * 2, steps=steps, **kwargs
                    )
                    plan(x)
        print(f"bundle_s={time.perf_counter()-start:.3f}", flush=True)
        os.environ["MRLANG_JIT"] = "0"
        try:
            with mr.use_stencils(root):
                replay(x, w, offsets, steps, options)
        finally:
            os.environ["MRLANG_JIT"] = "1"


def replay(x, w, offsets, steps, options):
    ref = x
    for _ in range(steps):
        ref = sum(
            t * ref.roll((-i, -j), (0, 1)) for t, (i, j) in zip(w, offsets, strict=True)
        )
    for cap, kwargs in options:
        with mr.memory(budget=cap):
            start = time.perf_counter()
            plan = mr.plan_stencil_steps(
                x, w, offsets, boundary=("periodic",) * 2, steps=steps, **kwargs
            )
            preview = time.perf_counter() - start
            times = []
            for _ in range(12):
                start = time.perf_counter()
                y = plan(x)
                times.append(1000 * (time.perf_counter() - start))
            expected = ref.square().sum() / 2 if plan.reduction == "energy" else ref
            torch.testing.assert_close(y, expected, rtol=1e-12, atol=1e-12)
            with StoragePeak(x, w) as payload:
                measured = plan(x)
            torch.testing.assert_close(measured, expected, rtol=1e-12, atol=1e-12)
            c = plan.chosen
            print(
                f"{list(x.shape)} {kwargs} cap={cap} "
                f"{c.representation} {c.parts}x{c.block} "
                f"peak={c.peak_bytes} visible={payload.peak} "
                f"halo={c.halo_bytes} traffic={c.traffic_bytes} "
                f"plan_ms={1000*preview:.3f} first_ms={times[0]:.3f} "
                f"warm_ms={statistics.median(times[1:]):.3f} "
                f"rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}",
                flush=True,
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(287)
    v = torch.tensor([1, 4, 6, 4, 1], dtype=torch.double) / 16
    for shape in [(65, 97), (256, 256)]:
        x = torch.randn(*shape, dtype=torch.double, generator=g)
        bench(
            x,
            torch.outer(v, v).flatten(),
            list(itertools.product(range(-2, 3), repeat=2)),
            2,
            [
                (None, dict(representation="direct", parts=1)),
                (None, dict(representation="separable")),
                (None, dict(representation="fft")),
                (None, dict(representation="auto")),
            ],
        )
    x = torch.randn(257, 128, dtype=torch.double, generator=g)
    bench(
        x,
        x.new_tensor([0.75, 0.125, 0.125]),
        [(0, 0), (-1, 0), (1, 0)],
        4,
        [
            (None, dict(parts=1, reduction="energy")),
            (128 << 10, dict(reduction="energy")),
        ],
    )
