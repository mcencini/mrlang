# ruff: noqa: B023, E501, F821, UP038
"""Time the compiled SENSE normal operator against plain PyTorch on CPU."""

import time

import mrlang_sense as ms
import torch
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
    """Ahead-of-time variants side by side: sizes known at compile time
    ("static"), any even sizes read at run time ("even"), any sizes
    ("general", the runtime FFT kernel centers)."""
    threads = torch.get_num_threads()
    cases = [
        ((8, 256, 256), ("static", "even", "general")),
        ((8, 250, 250), ("even", "general")),
        ((32, 320, 320), ("even", "general")),
    ]
    for shape, variants in cases:
        x, _, maps, mask = problem(shape)
        row = [f"{shape!s:>14} CPU, 1 thread:"]
        for variant in variants:
            ms.VARIANT = variant
            row.append(f"{variant} {best(lambda: ms.normal(x, maps, mask)):6.2f} ms")
        ms.VARIANT = None
        for n in sorted({1, threads}):
            torch.set_num_threads(n)
            t = best(lambda: ref_adjoint(ref_forward(x, maps, mask), maps, mask))
            row.append(f"PyTorch({n}) {t:6.2f} ms")
        torch.set_num_threads(threads)
        print("  ".join(row))

    if not torch.cuda.is_available():
        return

    def timed(fn):
        def run():
            fn()
            torch.cuda.synchronize()

        return best(run, repeats=200)

    for shape, variants in cases:
        x, _, maps, mask = (t.cuda() for t in problem(shape))
        row = [f"{shape!s:>14} CUDA:"]
        for variant in variants:
            if variant == "general":
                continue
            ms.VARIANT = variant
            row.append(f"{variant} {timed(lambda: ms.normal(x, maps, mask)):6.3f} ms")
        ms.VARIANT = None
        row.append(
            f"PyTorch {timed(lambda: ref_adjoint(ref_forward(x, maps, mask), maps, mask)):6.3f} ms"
        )
        print("  ".join(row))


if __name__ == "__main__":
    main()
