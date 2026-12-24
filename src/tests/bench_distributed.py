# ruff: noqa: B023, E402, E501, F821, UP038
"""An encoding shared by processes: the time of its normal operator and of CG,
and what every process holds.

    python tests/bench_distributed.py                      # 1, 2, 4 processes on the CPU
    python tests/bench_distributed.py --device cuda        # a card each, NCCL
    python tests/bench_distributed.py --device cuda --one-card   # all on cuda:0, Gloo
    python tests/bench_distributed.py --threads 4          # threads in all, not in each
    python tests/bench_distributed.py --each 1             # as many again with every process
"""

import argparse
import gc
import json
import math
import os
import resource
import statistics
import tempfile
import time

os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")

import mrlang as mr
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from mrlang._distributed import Part

CASES = {  # kind, spatial, coils, rank
    "cartesian": ("cartesian", (48, 256, 192), 16, 1),
    "subspace": ("subspace", (64, 160, 128), 8, 4),
    "large": ("subspace", (192, 192, 192), 8, 4),
    "large kernels": ("kernels", (192, 192, 192), 8, 4),
    "small kernels": ("kernels", (16, 32, 24), 8, 4),
    "small": ("subspace", (16, 32, 24), 8, 4),
}


def rand(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def encoding(kind, spatial, coils, rank, device):
    """A part of it: its coils are made here, the others nowhere."""
    if kind == "cartesian":
        mask = (rand(*spatial[:2], 1, seed=1).real > 0.5).float().to(device)

        def make(part):
            mine = range(coils)[part.range(coils)]
            maps = torch.stack([rand(*spatial, seed=c) for c in mine]).to(device)
            return mr.Sense(maps, mask=mask)

        return make, spatial
    frames, spokes, samples = 48, 40, max(spatial)
    g = torch.Generator().manual_seed(2)
    way = torch.randn(frames, spokes, 1, 3, generator=g)
    way = way / way.norm(dim=-1, keepdim=True)
    r = (torch.arange(samples) / samples - 0.5).reshape(-1, 1)
    traj = (r * way * torch.tensor([float(n) for n in reversed(spatial)])).to(device)
    basis = torch.linalg.qr(torch.randn(frames, rank, generator=g))[0].T.contiguous()

    def make(part):
        mine = range(coils)[part.range(coils)]
        if kind == "kernels":  # the maps in k-space, never made whole
            maps = torch.stack([rand(12, 12, 12, seed=c) for c in mine]).to(device)
            more = dict(image_shape=(rank, *spatial), kernels=True)
        else:
            maps = torch.stack([rand(*spatial, seed=c) for c in mine]).to(device)
            more = {}
        return mr.Sense(maps, traj=traj, basis=basis.to(device), **more)

    return make, (rank, *spatial)


def process(rank, size, folder, args, name, out):
    torch.set_num_threads(args.each or max(args.threads // size, 1))
    cuda = args.device == "cuda"
    device = torch.device("cpu")
    if cuda:
        device = torch.device("cuda", 0 if args.one_card else rank)
        torch.cuda.set_device(device)
    if size > 1:
        backend = "nccl" if cuda and not args.one_card else "gloo"
        dist.init_process_group(
            backend,
            init_method=f"file://{folder}/s{size}{name}",
            rank=rank,
            world_size=size,
        )

    def held():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    wait = torch.cuda.synchronize if cuda else (lambda: None)
    before = held()
    make, shape = encoding(*CASES[name], device)
    low = {"auto": None, "yes": True, "no": False}[args.low_memory]
    A = mr.distribute(make, devices=[device], low_memory=low)
    x = rand(*shape, seed=9).to(device)
    start = time.perf_counter()
    A.N(x)
    wait()
    first = time.perf_counter() - start

    def timed(f, times):
        found = []
        for _ in range(times):
            if size > 1:
                dist.barrier()
            start = time.perf_counter()
            f()
            wait()
            found.append(time.perf_counter() - start)
        return statistics.median(found)

    gc.collect()
    normal = timed(lambda: A.N(x), args.times)
    solve = timed(lambda: mr.cg(A.N, x, iters=5, lam=0.1), 2)
    share = 0.0
    if size > 1:  # the sum of the image alone
        flat = torch.view_as_real(x.clone())
        share = timed(lambda: dist.all_reduce(flat), args.times)
    peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else held() - before
    reserved = torch.cuda.max_memory_reserved() / 2**20 if cuda else 0.0
    wrong = {}
    if size > 1 and args.check:  # against all the coils in the first process
        mine = {"N": A.N(x), "cg": mr.cg(A.N, x, iters=5, lam=0.1)}
        if rank == 0:
            whole = make(Part(0, 1, device))
            all_of_it = {"N": whole.N(x), "cg": mr.cg(whole.N, x, iters=5, lam=0.1)}
            wrong = {
                f"error_{k}": f"{float((v - all_of_it[k]).norm() / all_of_it[k].norm()):.1e}"
                for k, v in mine.items()
            }
        dist.barrier()
    row = dict(
        divided=getattr(A, "_makers", None) is not None,
        reserved_mib=reserved,
        **wrong,
        case=name,
        low_memory=args.low_memory,
        processes=size,
        threads=torch.get_num_threads(),
        first_ms=first * 1e3,
        normal_ms=normal * 1e3,
        sum_ms=share * 1e3,
        cg5_ms=solve * 1e3,
        peak_mib=peak,
        image_mib=math.prod(shape) * 8 / 2**20,
    )
    if size > 1:
        peaks = [None] * size
        dist.all_gather_object(peaks, peak)
        row["peak_mib"] = max(peaks)
        row["peaks_mib"] = [round(p) for p in peaks]
    if rank == 0:
        print(
            json.dumps(
                {k: round(v, 1) if isinstance(v, float) else v for k, v in row.items()}
            ),
            flush=True,
        )
    if size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--one-card", action="store_true")
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--threads", type=int, default=os.cpu_count())
    p.add_argument(
        "--each", type=int, help="threads in each process, whatever their number"
    )
    p.add_argument("--low-memory", choices=("auto", "yes", "no"), default="auto")
    p.add_argument("--check", action="store_true", help="compare with one process")
    p.add_argument("--times", type=int, default=7)
    p.add_argument(
        "--cases", nargs="+", default=["cartesian", "subspace"], choices=CASES
    )
    args = p.parse_args()
    for name in args.cases:
        for size in args.sizes:
            with tempfile.TemporaryDirectory() as folder:
                mp.spawn(process, (size, folder, args, name, None), size)
