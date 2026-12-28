"""What the comparisons of one pull request with main on a card share."""

import os
import pathlib
import statistics
import time

import torch
from card_memory import peak

DEVICE = os.environ.get("ON", "cuda")


def wait():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def measured(f, seconds=1.5):
    """Median time in ms, and the peaks of the tensors and of the driver in MiB."""
    f()
    most = peak(f) if DEVICE == "cuda" else (0.0, 0.0)
    f()
    times, until = [], time.perf_counter() + seconds
    while len(times) < 3 or (time.perf_counter() < until and len(times) < 40):
        wait()
        begun = time.perf_counter()
        f()
        wait()
        times.append(1e3 * (time.perf_counter() - begun))
    return f"{statistics.median(times):.2f} ms {most[0]:.0f} / {most[1]:.0f}"


def rel(a, b):
    return float((a - b).norm() / b.norm())


def kept(folder, name, now):
    """Stores the answers, or says how far they are from what was stored before."""
    folder = pathlib.Path(folder)
    folder.mkdir(exist_ok=True)
    file = folder / (name.replace(" ", "_").replace("/", "-") + ".pt")
    now = [t.cpu() for t in now]
    if not file.exists():
        torch.save(now, file)
        return "stored"
    was = torch.load(file)
    return " ".join(f"{rel(a, b):.1e}" for a, b in zip(now, was, strict=True))


def dot(A, x, y, a, b):
    gap = torch.vdot(a.flatten(), y.flatten()) - torch.vdot(x.flatten(), b.flatten())
    return float(gap.abs() / (a.norm() * y.norm()))


def plans(**ops):
    for name, op in ops.items():
        for line in op.plan(DEVICE).strip().splitlines():
            print(f"    {name}: {line.strip()[:400]}", flush=True)
