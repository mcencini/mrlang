"""Check an installed mrlang wheel on this machine: which libraries load, and
that each kind of compiled code gives the right numbers.

    python tools/check_wheel.py

Run it with the installed package (not with ``src`` on the path).
"""

from __future__ import annotations

import math
import os
import platform
import subprocess
import sys

import mrlang as mr
import torch


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def check() -> None:
    g = torch.Generator().manual_seed(0)
    n = 32
    x = torch.randn(n, n, dtype=torch.complex64, generator=g)
    maps = torch.randn(4, n, n, dtype=torch.complex64, generator=g)
    C = mr.Multiply(maps, ishape=(n, n))
    F = mr.FFT(maps.shape, axes=(1, 2), centered=False)
    from mrlang import _call

    assert _call.extension() is not None, "the calls from Python run through ctypes"
    want = torch.fft.fftn(maps * x, dim=(1, 2), norm="ortho")
    error = rel((F @ C)(x), want)
    assert error < 1e-5, f"kernels and FFT: {error}"

    traj = (torch.rand(500, 2, generator=g) - 0.5) * n
    A = mr.NUFFT(traj, (n, n))
    r = torch.arange(n, dtype=torch.float64) - n // 2
    # kx goes with the last image axis, ky with the one before it.
    ey, ex = (torch.exp(-2j * math.pi / n * traj[:, i, None] * r) for i in (1, 0))
    direct = torch.einsum("ji,jk,ik->j", ey, ex, x.to(torch.complex128)) / n
    error = rel(A(x).to(torch.complex128), direct)
    assert error < 1e-2, f"non-uniform FFT: {error}"
    print(f"{mr.cpu_level()}: kernels, FFT and NUFFT ok")


def main() -> None:
    if "--one" in sys.argv:
        check()
        return
    print(platform.platform(), "torch", torch.__version__)
    # The level this processor gets, then every level below it that is built.
    from mrlang._compile import CPU_LEVELS

    best = mr.cpu_level()
    for level in CPU_LEVELS[: CPU_LEVELS.index(best) + 1]:
        env = dict(os.environ, MRLANG_CPU_LEVEL=level)
        command = [sys.executable, "-X", "faulthandler", __file__, "--one"]
        subprocess.run(command, env=env, check=True)
    torch.set_num_threads(max(2, os.cpu_count() or 2))
    check()
    assert mr.threads_attached(), "compiled code is not on PyTorch's thread pool"
    print("threads: attached to PyTorch's pool")


if __name__ == "__main__":
    main()
