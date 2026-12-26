"""What a process keeps while operators are made, used and dropped over and
over: host memory (resident, and of that the part no file backs), and on a
card what is taken there outside PyTorch's own pool.

    python src/tests/bench_memory.py [cpu|cuda] [only=plans]

Each line is a stage; a number that goes on growing within one is memory
nobody gives back.  What is loaded once (libraries, kernels) grows only as
long as new ones are met.
"""

import gc
import math
import os
import pathlib
import sys

import mrlang as mr
import torch
from mrlang._linop import LinearOperator

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
only = next((a[5:] for a in sys.argv if a.startswith("only=")), "")
g = torch.Generator().manual_seed(0)


def z(*shape, on=device):
    return torch.randn(shape, dtype=torch.complex64, generator=g).to(on)


def spokes(n, count):
    r = torch.linspace(-n / 2, n / 2, 2 * n)
    a = torch.rand(count, 1, generator=g) * torch.pi
    return torch.stack([r * a.cos(), r * a.sin()], -1).to(device)


def resident() -> float:
    pages = pathlib.Path("/proc/self/statm").read_text().split()[1]
    return int(pages) * os.sysconf("SC_PAGE_SIZE") / 2**20


def held() -> str:
    gc.collect()
    size = {}
    for line in pathlib.Path("/proc/self/status").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in ("VmRSS", "RssAnon"):
            size[name] = int(value.split()[0]) / 1024
    text = f"{size['VmRSS']:7.0f} ({size['RssAnon']:.0f})"
    if device == "cuda":
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        text += f" card {(total - free - torch.cuda.memory_reserved()) / 2**20:.0f}"
    return text


def shapes(i):
    """A plan of the FFT library per size: 32 are kept."""
    n = 16 + 2 * (i % 100)
    F = mr.FFT((4, n, n), axes=(1, 2))
    F.H(F(z(4, n, n)))


def nufft(i):
    A = mr.Sense(z(4, 64, 64), traj=spokes(64, 20 + i % 7))
    A.N(A.H(A(z(64, 64))))


def solves(i):
    A = mr.Sense(z(8, 96, 96), mask=torch.ones(96, 96, device=device))
    prior = mr.priors.TotalVariation((-2, -1), 0.01)
    b = A.H(A(z(96, 96)))
    mr.cg(A.N, b, lam=0.1, iters=5, precond=mr.Circulant(A))
    mr.admm(A.N, b, prior, iters=3)
    mr.fista(A.N, b, mr.priors.Wavelet((-2, -1), 0.01), iters=3)


def slabs(i):
    """Maps that stay in host memory, page-locked for a card."""
    A = mr.Sense(z(16, 128, 128, on="cpu"), mask=torch.ones(128, 128))
    with mr.memory(slab=4):
        A.N(z(128, 128))


def gradients(i):
    maps = z(4, 64, 64).requires_grad_()
    A = mr.Sense(maps, mask=torch.ones(64, 64, device=device))
    mr.cg(A.N, z(64, 64), lam=0.1, iters=5).abs().sum().backward()


FORMS, failed = [], []


def moved(thing, seen):
    """What an operator of the catalog is made of, taken to the card."""
    if isinstance(thing, torch.Tensor):
        return thing.to(device)
    if isinstance(thing, list | tuple):
        return type(thing)(moved(v, seen) for v in thing)
    if isinstance(thing, LinearOperator) and id(thing.__dict__) not in seen:
        seen.add(id(thing.__dict__))
        for name, value in thing.__dict__.items():
            thing.__dict__[name] = moved(value, seen)
    return thing


def kernels(i):
    """A kernel of the library nobody used so far, at each step."""
    if not FORMS:
        import build_kernels

        small = [  # some stand for their form at a size nobody would run
            op
            for op in build_kernels.catalog()
            if math.prod(op.ishape) + math.prod(op.oshape) < 2**24
        ]
        FORMS.extend(small)
    if i < len(FORMS):
        op, FORMS[i] = FORMS[i], None
        moved(op, set())
        try:
            op(z(*op.ishape))
        except Exception as error:
            failed.append(f"{i}: {type(error).__name__} {str(error)[:80]}")


STAGES = {
    "plans": (shapes, 400),
    "nufft": (nufft, 200),
    "solves": (solves, 60),
    "slabs": (slabs, 100),
    "gradients": (gradients, 100),
    "kernels": (kernels, 1200),
}

if __name__ == "__main__":
    print(f"MiB resident (not backed by a file), at the start: {held()}")
    for name, (step, count) in STAGES.items():
        if only not in name:
            continue
        line = []
        for i in range(count):
            step(i)
            if i % 50 == 0 and resident() > 10000:
                line.append(f"{i + 1}: {held()}, stopped here")
                break
            if i + 1 in (1, count // 4, count // 2, 3 * count // 4, count):
                line.append(f"{i + 1}: {held()}")
        print(f"{name:10s}", " | ".join(line), flush=True)
    if failed:
        print(len(failed), "forms did not run:", *failed[:5], sep="\n  ")
