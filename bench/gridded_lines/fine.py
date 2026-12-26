"""The transforms of a gridded product: cuFINUFFT's with callbacks, as mrlang runs them,
against three line kernels in place.  One process, one size.

    python fine.py CODE_FOLDER fine.so 256|192
"""

import ctypes
import math
import sys

code, module, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, f"{code}/src/tests")
sys.argv = ["x", "case=radial", f"n={n}"]
import bench_nufft_stages as S  # noqa: E402
import torch  # noqa: E402
from card_memory import peak  # noqa: E402

lib = ctypes.CDLL(module)
at = lambda t: ctypes.c_void_p(t.data_ptr())  # noqa: E731
N = n * 5 // 4
new = dict(dtype=torch.complex64, device="cuda")


def say(*row):
    print("|", " | ".join(str(r) for r in row), "|", flush=True)


def cufinufft():
    A, E, x = S.encoding(tolerance=1e-3)
    x = x.to("cuda")
    tune, ms = S.nufft_library("cuda").mrlang_cuda_nufft_tune, (ctypes.c_double * 3)()
    y = E(x)
    b = E.H(y)
    for name, f in (("forward", lambda: E(x)), ("adjoint", lambda: E.H(y))):
        whole = S.timed(f, 20)
        tune(S.TIMED, 1)
        read = S.nufft_library("cuda").mrlang_cuda_nufft_stages
        best = math.inf
        for _ in range(10):
            read(ms)
            f()
            read(ms)
            best = min(best, ms[1] / S.B.coils)
        tune(S.TIMED, 0)
        torch.cuda.empty_cache()
        top = peak(f)[1]
        say(n, "cuFFT, callbacks", name, f"{best:.2f}", f"{whole:.1f}", f"{top:.0f}")
    A.release()
    del b


def ours():
    torch.manual_seed(0)
    k = torch.arange(N, dtype=torch.float64, device="cuda")
    table = torch.exp(-2j * math.pi * k / N).to(torch.complex64)
    image, maps, grid = torch.randn(n, n, n, **new), torch.randn(n, n, n, **new), None
    kernel = 1 + torch.rand(n // 2 + 1, device="cuda")
    i = torch.arange(n, device="cuda") - n // 2
    w, to = kernel[i.abs()], i % N
    by = 1 / (w[:, None, None] * w[None, :, None] * w)
    box = (to[:, None, None], to[:, None], to)
    grid = torch.zeros(N, N, N, **new)
    grid[box] = image * maps * by
    want = torch.fft.fftn(grid)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    out = torch.zeros_like(image)

    def run(forward, across, rows, threads, upto=3):
        bad = lib.fine_transform(
            n, N, int(forward), at(image if forward else out), at(maps), at(kernel),
            at(grid), ctypes.c_float(1.0), int(not forward), at(table), across, rows,
            threads, upto, stream,
        )  # fmt: skip
        assert bad == 0, bad

    off = lambda a, b: float((a - b).norm() / b.norm())  # noqa: E731
    grid.fill_(float("nan"))
    run(True, 16, 4, 256)
    say(n, "forward is off by", f"{off(grid, want):.1e}")
    grid.copy_(want)
    back = torch.fft.ifftn(want, norm="forward")[box] * maps.conj() * by
    del want
    run(False, 16, 4, 256)
    say(n, "adjoint is off by", f"{off(out, back):.1e}")
    del back
    grid.zero_()  # times do not depend on the values
    torch.cuda.empty_cache()
    for forward in (True, False):
        name = "forward" if forward else "adjoint"
        tried = {}
        for across in (16, 8):
            for rows in (4, 8, 2):
                for threads in (128, 256):
                    way = (across, rows, threads)
                    tried[way] = S.timed(lambda way=way: run(forward, *way), 10)
        for way, ms in sorted(tried.items(), key=lambda t: t[1]):
            print("  ", name, "columns, rows, threads", way, f"{ms:.2f}")
        way = min(tried, key=tried.get)
        parts = [S.timed(lambda u=u: run(forward, *way, u), 20) for u in (1, 2, 3)]
        top = peak(lambda way=way: run(forward, *way))[1]
        say(
            n,
            f"lines {way}",
            name,
            f"{parts[2]:.2f}",
            "after 1, 2 passes " + ", ".join(f"{p:.2f}" for p in parts[:2]),
            f"{top:.0f}",
        )
    torch.cuda.synchronize()
    fft = peak(lambda: torch.fft.fftn(grid, out=grid))[1]
    say(
        n,
        "cuFFT, plain, whole grid",
        "forward",
        f"{S.timed(lambda: torch.fft.fftn(grid, out=grid), 20):.2f}",
        "beside the grid",
        f"{fft:.0f}",
    )


print("| image | way | direction | ms a coil | whole product ms | MiB |")
print("| --- | --- | --- | --- | --- | --- |")
cufinufft()
torch.cuda.empty_cache()
ours()
