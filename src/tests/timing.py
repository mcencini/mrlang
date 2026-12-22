"""How the bench scripts time a call."""

import time

import torch


def ms(f, device, repeats=5):
    """Median and range after a warm-up, and the peak of PyTorch's memory."""
    cuda = device.type == "cuda"
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    f(), f(), sync()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        f(), sync()
        times.append(1e3 * (time.perf_counter() - t))
    times.sort()
    peak = (
        f", {(torch.cuda.max_memory_allocated() - base) / 2**20:.1f} MiB"
        if cuda
        else ""
    )
    return f"{times[repeats // 2]:8.2f} ms ({times[0]:.2f}-{times[-1]:.2f}){peak}"
