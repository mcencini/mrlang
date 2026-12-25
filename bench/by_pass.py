# ruff: noqa: E501
"""Every kernel of a Toeplitz normal on a card, with its time, threads and shape of block.

    python by_pass.py 192 octet            # or pairs, lines, lines/2, lines/4 (~: function in host memory)
    python by_pass.py 192 lines --sweep    # block shapes, pass by pass
"""

import argparse
import collections
import json
import os
import statistics
import tempfile
import time

import mrlang as mr
import torch
from mrlang import _runtime

p = argparse.ArgumentParser()
p.add_argument("n", type=int)
p.add_argument("how")
p.add_argument("--rank", type=int, default=0)
p.add_argument("--coils", type=int, default=4)
p.add_argument("--half", action="store_true", help="the function in bfloat16")
p.add_argument("--sweep", action="store_true")
p.add_argument("--threads", default="128,192,256,320,384,512", help="for the sweep")
p.add_argument(
    "--shapes", default="4x1,8x2,16x4,16x8", help="lines x rows, for the sweep"
)
p.add_argument("--tune", default="", help="threads=256,strided=8,inner=2,bare=1")
a = p.parse_args()
n, dev = a.n, torch.device("cuda")
g = torch.Generator().manual_seed(7)
traj = ((torch.rand(40 * n * n, 3, generator=g) - 0.5) * n).to(dev)
maps = torch.randn(a.coils, n, n, n, dtype=torch.complex64, generator=g)
maps = (maps / maps.norm(dim=0)).to(dev)
more, shape = {}, (n, n, n)
if a.rank:
    traj = traj.reshape(16, -1, 3)
    more["basis"] = torch.randn(a.rank, 16, generator=g).to(dev)
    shape = (a.rank, *shape)
x = torch.randn(shape, dtype=torch.complex64, generator=g).to(dev)
name, _, units = a.how.rstrip("~").partition("/")
E = mr.Sense(maps, traj=traj, toeplitz=name, **more)
f = next(f for f in E._factors() if isinstance(f, mr.NUFFT))
f._splits = {"": 0, "2": 1, "4": 2, "8": 3}[units]
f._stream_pairs = a.how == "pairs~"
if a.half:
    f.storage = torch.bfloat16
N = E.N
for _ in range(3):
    N(x)
torch.cuda.synchronize()


def kernels(times=4):
    """[(name, arguments, [us]), ...] of one application, in the order they ran."""
    A = torch.profiler.ProfilerActivity
    with torch.profiler.profile(activities=[A.CPU, A.CUDA]) as prof:
        for _ in range(times):
            N(x)
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as d:
        prof.export_chrome_trace(d + "/t.json")
        events = json.load(open(d + "/t.json"))["traceEvents"]
    ran = sorted(
        (e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
        key=lambda e: e["ts"],
    )
    each = len(ran) // times
    out = []
    for i in range(each):
        same = [ran[i + k * each] for k in range(times)]
        out.append((same[0]["name"], same[0].get("args", {}), [e["dur"] for e in same]))
    busy = sum(e["dur"] for e in ran) / times
    span = (ran[-1]["ts"] + ran[-1]["dur"] - ran[0]["ts"]) / times
    return out, busy, span


def show(title, full=True):
    out, busy, span = kernels()
    groups = collections.OrderedDict()
    for name, args, us in out:
        key = (
            name[:150],
            str(args.get("grid")),
            str(args.get("block")),
            args.get("warps per SM"),
            args.get("shared memory", ""),
            args.get("bytes"),
        )
        groups.setdefault(key, []).append(statistics.median(us))
    print(f"## {title}: kernels {busy / 1e3:.2f} ms of {span / 1e3:.2f}")
    for key, us in groups.items():
        print(
            f"{sum(us) / 1e3:8.3f} ms  {len(us):3d} x {statistics.mean(us):8.1f} us  grid {key[1]} block {key[2]} warps/SM {key[3]} bytes {key[5]}  {key[0] if full else key[0][:60]}"
        )
    return out


tune = {k: int(v) for k, v in (t.split("=") for t in a.tune.split(",") if t)}
if tune:
    _runtime.tune_lines(**tune)
out = show(
    f"{n}^3 rank {a.rank} {a.how} {a.tune} lib {os.environ.get('MRLANG_LINES_LIBRARY', '')}"
)
print("arguments of the first:", out[0][1])
torch.cuda.reset_peak_memory_stats()
took = []
for _ in range(7):
    torch.cuda.synchronize()
    start = time.perf_counter()
    y = N(x)
    torch.cuda.synchronize()
    took.append(1e3 * (time.perf_counter() - start))
print(
    f"elapsed {statistics.median(took):.2f} ms, "
    f"peak {torch.cuda.max_memory_allocated() >> 20} MiB"
)
print(f"answer {float(y.norm()):.9g} {complex(y.reshape(-1)[::997].sum()):.7g}")
if a.sweep:
    for threads in map(int, a.threads.split(",")):
        for strided, inner in (map(int, s.split("x")) for s in a.shapes.split(",")):
            _runtime.tune_lines(threads=threads, strided=strided, inner=inner)
            out, busy, span = kernels(3)
            passes = collections.OrderedDict()
            for name, args, us in out:
                kind = (name, str(args.get("grid"))) if "strided" in name else name
                passes[kind] = passes.get(kind, 0.0) + statistics.median(us) / 1e3
            took = " ".join(f"{t:6.2f}" for t in passes.values())
            print(
                f"  threads {threads} lines {strided:2d} rows {inner}: {busy / 1e3:7.2f} ms  {took}",
                flush=True,
            )
