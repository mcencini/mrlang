"""Warm two-process CPU halo cost using fixed kernels and equal update counts."""

import os
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

import mrlang as mr
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

BLOCKS = (1, 2, 4)
STEPS = 8
SIZE = 257


def problem():
    gen = torch.Generator().manual_seed(258)
    return torch.randn(SIZE, 128, generator=gen, dtype=torch.double)


def run(x, block, **kwargs):
    return mr.stencil_steps(
        x,
        x.new_tensor([0.5] + [0.125] * 4),
        [(0, 0), (0, 1), (0, -1), (-1, 0), (1, 0)],
        boundary=("periodic", "clamp"),
        steps=STEPS,
        block=block,
        **kwargs,
    )


def worker(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=f"file://{root}/store"
    )
    try:
        x = problem()
        ref = x
        for _ in range(STEPS):
            ref = 0.5 * ref + 0.125 * (
                ref.roll(1, 0)
                + ref.roll(-1, 0)
                + torch.cat((ref[:, :1], ref[:, :-1]), 1)
                + torch.cat((ref[:, 1:], ref[:, -1:]), 1)
            )
        own = slice(rank * SIZE // 2, (rank + 1) * SIZE // 2)
        x = x[own].clone()
        with mr.use_stencils(root / "bundle"):
            for block in BLOCKS:
                times = []
                for _ in range(22):
                    dist.barrier()
                    start = time.perf_counter()
                    result = run(x, block, group=dist.group.WORLD)
                    elapsed = torch.tensor(
                        (time.perf_counter() - start) * 1000, dtype=torch.double
                    )
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                    times.append(elapsed.item())
                torch.testing.assert_close(result.x, ref[own], atol=1e-14, rtol=1e-14)
                work = torch.tensor([result.sent_bytes, result.evaluated_sites])
                dist.all_reduce(work)
                peak = torch.tensor(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                if rank == 0:
                    print(
                        f"block={block} rounds={result.field_exchanges} "
                        f"bytes={work[0]} sites={work[1]} first_ms={times[0]:.3f} "
                        f"median_ms={statistics.median(times[1:]):.3f} peak_rss={peak}"
                    )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as path:
        root = Path(path)
        start = time.perf_counter()
        with mr.build_stencils(root / "bundle"):
            for block in BLOCKS:
                run(problem(), block, parts=2)
        print(f"bundle_s={time.perf_counter()-start:.3f}")
        os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
        os.environ["MRLANG_JIT"] = "0"
        mp.spawn(worker, args=(root,), nprocs=2)
