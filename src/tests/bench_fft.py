"""CPU FFT libraries side by side, in place on batches of images.

    PYTHONPATH=. python tests/bench_fft.py [library ...]

Every library runs through the runtime's own split over threads, so the
numbers are what compiled operators get.  ``torch.fft`` is shown for scale.
"""

# ruff: noqa: B023, E402, E501, F821, UP038
import ctypes
import sys
import time

import mrlang as mr
import torch

SHAPES = [
    ((8, 256, 256), 2),
    ((32, 320, 320), 2),
    ((1, 512, 512), 2),
    ((8, 512, 512), 2),
    ((16, 384, 240), 2),
    ((16, 218, 170), 2),
    ((8, 96, 96, 96), 3),
    ((1, 160, 160, 160), 3),
]


def main() -> None:
    names = sys.argv[1:] or ["torch", "mkl", "accelerate", "pyfftw", "built-in"]
    lib = mr._runtime.runtime("cpu")
    best = mr.fft_library()
    have = []
    for name in names:
        try:
            mr.fft_library(name)
            have.append(name)
        except RuntimeError:
            pass
    fn = lib.mrlang_cpu_fft_strided_f32
    fn.restype = None
    print(f"default: {best}; CPU level {mr.cpu_level()}")
    print(
        f"{'ms, best of repeats':22s}{'threads':>8s}"
        + "".join(f"{n[-12:]:>13s}" for n in [*have, "torch.fft"])
    )
    most = torch.get_num_threads()
    for threads in dict.fromkeys((1, most)):
        torch.set_num_threads(threads)
        for shape, dim in SHAPES:
            x = torch.randn(shape, dtype=torch.complex64)
            y = x.clone()
            ints = ctypes.c_int64 * len(shape)
            mask = ((1 << dim) - 1) << (len(shape) - dim)
            args = (
                ctypes.c_void_p(y.data_ptr()), ctypes.c_int64(len(shape)), ints(*shape), ints(*y.stride()),
                ctypes.c_int64(mask), ctypes.c_int64(1), ctypes.c_double(1.0), ctypes.c_int64(threads),
            )  # fmt: skip
            times = {n: [] for n in [*have, "torch.fft"]}
            stop = time.perf_counter() + 1.5
            while time.perf_counter() < stop or len(times["torch.fft"]) < 5:
                for name in have:
                    mr.fft_library(name)
                    y.copy_(x)
                    t = time.perf_counter()
                    fn(*args)
                    times[name].append(time.perf_counter() - t)
                t = time.perf_counter()
                torch.fft.fftn(x, dim=tuple(range(-dim, 0)))
                times["torch.fft"].append(time.perf_counter() - t)
            row = "".join(f"{min(v) * 1e3:13.2f}" for v in times.values())
            print(f"{'x'.join(map(str, shape)):22s}{threads:8d}{row}")
    mr.fft_library(best)


if __name__ == "__main__":
    main()
