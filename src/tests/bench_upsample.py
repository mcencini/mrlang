"""The steps of a UNet one by one: how long each takes and how fast it goes over the
memory, with the channels first and last; and a grid doubled and then convolved against
one transposed convolution that gives the same.

    python src/tests/bench_upsample.py [cpu|cuda] [batch=16] [patch=32] [width=32]
        [levels=3] [repeats=20]

Milliseconds are the median of ``repeats`` calls of one pass over ``batch`` patches, in
bfloat16; MiB is what a call takes at most beyond what it is given.
"""

import statistics
import sys
import time

import torch
import torch.nn.functional as F
from mrlang import _networks

given = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
device = "cuda" if "cuda" in sys.argv else "cpu"
CARD = device == "cuda"
batch, patch, width, levels, repeats = (
    int(given.get(name, value))
    for name, value in dict(batch=16, patch=32, width=32, levels=3, repeats=20).items()
)
MIB = 2**20


def timed(run) -> tuple[float, float]:
    """Milliseconds and MiB of ``run``."""
    took, high = [], 0.0
    for k in range(repeats + 3):
        if CARD:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            held = torch.cuda.memory_allocated()
        start = time.perf_counter()
        out = run()
        if CARD:
            torch.cuda.synchronize()
            high = (torch.cuda.max_memory_allocated() - held) / MIB
        if k > 2:
            took.append(1e3 * (time.perf_counter() - start))
        del out
    return statistics.median(took), high


def gradient(run, *leaves):
    """``run`` and the gradient of its output with respect to ``leaves``."""
    leaves = [t.requires_grad_() for t in leaves]

    def both():
        out = run()
        return torch.autograd.grad(out, leaves, torch.ones_like(out))

    return both


def row(name, run, moved=None) -> None:
    ms, mib = timed(run)
    speed = "" if moved is None else f"{moved / ms / 1e6:.0f}"
    print(f"| {name} | {ms:.3f} | {mib:.0f} | {speed} |", flush=True)


def bytes_of(*arrays) -> int:
    return sum(t.numel() * t.element_size() for t in arrays)


def steps(n: int, c: int, layout, called: str) -> None:
    """The table of ``c`` channels on a grid of ``n``."""

    def some(channels, size=n):
        x = torch.randn(batch, channels, size, size, size, device=device)
        return x.to(torch.bfloat16).contiguous(memory_format=layout)

    def weight(cout, cin, size=3):
        w = torch.randn(cout, cin, *[size] * 3, device=device) / (27 * cin)
        return w.to(torch.bfloat16).contiguous(memory_format=layout)

    where = f"{n}^3, channels {called}"
    x, y, w = some(c), some(c), weight(c, c)
    both = 3 * bytes_of(x)
    row(f"{where}: convolution, {c} to {c}", lambda: F.conv3d(x, w, padding=1))
    run = gradient(lambda: F.conv3d(x, w, padding=1), x, w)
    row(f"{where}: with its gradient", run)
    x, y = x.detach(), y.detach()
    row(f"{where}: sum", lambda: x + y, both)
    row(f"{where}: joined", lambda: torch.cat([x, y], 1), 4 * bytes_of(x))
    row(f"{where}: cast", lambda: x.float(), both)

    def norm():
        return _networks.group_norm_silu(x, 8)

    row(f"{where}: norm and SiLU", norm, both)
    row(f"{where}: with its gradient", gradient(norm, x))
    coarse, w = some(2 * c, n // 2), weight(c, 2 * c)

    def larger():
        return F.interpolate(coarse, scale_factor=2, mode="nearest")

    def apart():
        return F.conv3d(larger(), w, padding=1)

    def at_once():
        return _networks.doubled_convolution(coarse, w, None, 1)

    row(f"{where}: doubled", larger, 9 * bytes_of(coarse))
    row(f"{where}: with its gradient", gradient(larger, coarse))
    row(f"{where}: doubled, convolved", apart)
    row(f"{where}: at once", at_once)
    off = (apart().float() - at_once().float()).norm() / apart().float().norm()
    row(f"{where}: doubled, convolved, gradient", gradient(apart, coarse, w))
    row(f"{where}: at once, gradient", gradient(at_once, coarse, w))
    print(f"  the two differ by {off:.1e}")


def main() -> None:
    print("| step | ms | MiB | GB/s |\n|---|---|---|---|")
    for level in range(levels):
        size = patch >> level, width << level
        steps(*size, torch.contiguous_format, "first")
        steps(*size, torch.channels_last_3d, "last")


if __name__ == "__main__":
    main()
