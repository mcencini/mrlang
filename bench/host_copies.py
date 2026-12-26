"""How fast the lines of small frames come together in host memory, by threads.

    python bench/host_copies.py [--megabytes 1.6]

Milliseconds a frame and GB/s for eight frames in a go: PyTorch's copies, and `gather`
(runtime/python/gather.h) through and past the caches.  No card needed; with one, the
memory written to is page-locked, as in ``mr.series``.
"""

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from mrlang._call import extension


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--megabytes", type=float, default=1.6)
    a = p.parse_args()
    group, n, card = 8, 240, torch.cuda.is_available()
    lines = int(a.megabytes * 1e6 / 8 / n)
    y = torch.randn(48, 6 * lines, n, dtype=torch.complex64)
    into = torch.empty(group, lines, n, dtype=torch.complex64, pin_memory=card)
    rows, bytes_ = torch.arange(0, 6 * lines, 6), 8 * n
    first = [0]

    def torchs(whole):
        for j, one in enumerate(into):
            frame = y[first[0] + j]
            if whole:
                one.copy_(frame[:lines])
            else:
                torch.index_select(frame, 0, rows, out=one)

    def ours(threads, past, which):
        at = tuple(y[first[0] + j].data_ptr() for j in range(group))
        extension().gather(at, which, lines, bytes_, into.data_ptr(), threads, past)

    ways = {"copy_": lambda: torchs(True), "index_select": lambda: torchs(False)}
    for threads in (1, 2, 4, 8, 16):
        for past in (False, True):
            name = f"gather {threads}{' past' if past else ''}"
            ways[name] = lambda t=threads, p=past: ours(t, p, rows)
    with ThreadPoolExecutor(1) as reader:  # as the reader of a series does it
        for name, way in ways.items():
            took = []
            for i in range(60):
                first[0] = i % 6 * group
                start = time.perf_counter()
                reader.submit(way).result()
                took.append(1e3 * (time.perf_counter() - start) / group)
                time.sleep(1e-3)
            ms = statistics.median(took[10:])
            rate = into[0].nelement() * 8 / ms / 1e6
            print(json.dumps({"way": name, "ms": round(ms, 4), "GB/s": round(rate, 1)}))


if __name__ == "__main__":
    main()
