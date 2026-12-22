"""Speed and first-call cost of frontend-built SENSE against PyTorch."""

import sys
import time

import torch

import mrlang as mr
from test_frontend import problem, ref_adjoint, ref_forward, sense


def best(fn, repeats, sync):
    for _ in range(3):
        fn()
    times = []
    for _ in range(repeats):
        sync()
        t = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t)
    return min(times) * 1e3


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    shapes = [(8, 256, 256), (8, 250, 250), (8, 255, 255), (32, 320, 320), (32, 321, 321), (2, 16, 16)]
    print(f"device {device}, torch threads {torch.get_num_threads()}")
    for shape in shapes:
        x, _, maps, mask = problem(shape, device)
        A = sense(maps, mask)
        t = time.perf_counter()
        A.N(x)
        sync()
        first = (time.perf_counter() - t) * 1e3
        n = 200 if device == "cuda" else 15
        ours = best(lambda: A.N(x), n, sync)
        theirs = best(lambda: ref_adjoint(ref_forward(x, maps, mask), maps, mask), n, sync)
        print(f"{shape!s:>14}  normal: mrlang {ours:8.3f} ms  PyTorch {theirs:8.3f} ms  first call {first:7.2f} ms")
    print(A.N.plan(device))


if __name__ == "__main__":
    main()
