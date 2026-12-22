"""Time the compiled SENSE normal operator against plain PyTorch on CPU."""

import time

import torch

import mrlang_sense as ms
from test_sense import problem, ref_adjoint, ref_forward


def best(fn, repeats=15):
    fn()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times) * 1e3


def main():
    threads = torch.get_num_threads()
    for shape in [(8, 256, 256), (8, 250, 250), (32, 320, 320)]:
        x, _, maps, mask = problem(shape)
        row = [f"{shape!s:>14}"]
        row.append(f"mrlang (1 thread) {best(lambda: ms.normal(x, maps, mask)):7.2f} ms")
        for n in sorted({1, threads}):
            torch.set_num_threads(n)
            t = best(lambda: ref_adjoint(ref_forward(x, maps, mask), maps, mask))
            row.append(f"PyTorch ({n} thread{'s' if n > 1 else ''}) {t:7.2f} ms")
        torch.set_num_threads(threads)
        print("  ".join(row))

    if torch.cuda.is_available():
        x, _, maps, mask = (t.cuda() for t in problem((8, 256, 256)))

        def timed(fn):
            def run():
                fn()
                torch.cuda.synchronize()
            return best(run, repeats=50)

        ours = timed(lambda: ms.normal(x, maps, mask))
        theirs = timed(lambda: ref_adjoint(ref_forward(x, maps, mask), maps, mask))
        print(f"{torch.cuda.get_device_name(0)}, (8, 256, 256): mrlang {ours:.3f} ms  PyTorch {theirs:.3f} ms")
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        ref_adjoint(ref_forward(x, maps, mask), maps, mask)
        peak = torch.cuda.max_memory_allocated() - base
        print(f"temporary device memory: mrlang {ms.cuda_counts()['cached_bytes'] / 2**20:.1f} MiB (cached block), "
              f"PyTorch peak {peak / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
