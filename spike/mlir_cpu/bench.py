# ruff: noqa: B023, E501, F821, UP038
"""Time the fused MLIR kernel against PyTorch's two-pass ``a * (b * x)``."""

import time

import torch
from mrlang_spike import diag_chain


def best(fn, reps=7):
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return min(out)


def main():
    g = torch.Generator().manual_seed(0)
    for threads in (1, torch.get_num_threads()):
        torch.set_num_threads(threads)
        for n in (8 * 256 * 256, 8 * 160**3 // 4):
            x, a, b = (
                torch.complex(torch.randn(n, generator=g), torch.randn(n, generator=g))
                for _ in range(3)
            )
            with torch.no_grad():
                t_mlir = best(lambda: diag_chain(x, a, b))
                t_torch = best(lambda: a * (b * x))
            print(
                f"torch threads={threads} n={n:>9}: mlir fused (1 thread) {t_mlir*1e3:7.2f} ms, torch {t_torch*1e3:7.2f} ms"
            )


def slab_parallel(n_workers=4):
    """Same serial kernel, run on slabs from a thread pool.

    ctypes releases the GIL, and a slab is the same buffers with a shifted
    pointer and a smaller size.  This is the
    shape a native slab executor would take, without an OpenMP runtime in
    the generated code.
    """
    from concurrent.futures import ThreadPoolExecutor

    from mrlang_spike import library

    _LIB = library("cpu")

    g = torch.Generator().manual_seed(0)
    n = 8 * 160**3 // 4
    x, a, b = (
        torch.complex(torch.randn(n, generator=g), torch.randn(n, generator=g))
        for _ in range(3)
    )
    out = torch.empty_like(x)
    bounds = [(i * n // n_workers, (i + 1) * n // n_workers) for i in range(n_workers)]

    def slab(lo, hi):
        args = []
        for t in (x, a, b, out):
            # complex64 is 8 bytes; the memref type has an identity layout, so
            # the slab start goes into the pointer, not the offset field.
            p = t.data_ptr() + 8 * lo
            args += [p, p, 0, hi - lo, 1]
        _LIB.mrlang_diag_chain_apply(*args)

    with ThreadPoolExecutor(n_workers) as pool:
        t = best(lambda: list(pool.map(lambda lh: slab(*lh), bounds)))
    assert torch.allclose(out, a * (b * x), rtol=1e-5, atol=1e-6)
    torch.set_num_threads(n_workers)
    with torch.no_grad():
        t_torch = best(lambda: a * (b * x))
    print(
        f"n={n}: mlir fused on {n_workers} slabs {t*1e3:.2f} ms, torch {n_workers} threads {t_torch*1e3:.2f} ms"
    )


if __name__ == "__main__":
    main()
    slab_parallel()
