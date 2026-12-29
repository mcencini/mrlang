"""Check an installed mrlang wheel on this machine: which libraries load, and
that each kind of compiled code gives the right numbers.

    python tools/check_wheel.py

Run it with the installed package (not with ``src`` on the path).
"""

from __future__ import annotations

import importlib.util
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

    # The rules that decide, and the line kernels: in 3-D the Toeplitz normal
    # runs as one of them.
    from mrlang import _rules, _runtime

    assert _rules.rules_library() is not None, "no rules module"
    assert _runtime.cpu_lines() is not None, "no CPU line kernels"
    _runtime.rewrite_library()  # raises where it is missing
    shape = (10, 12, 14)
    traj = (torch.rand(900, 3, generator=g) - 0.5) * torch.tensor(shape)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    volume = torch.randn(shape, dtype=torch.complex64, generator=g)
    from mrlang import _composed

    # As the kernel made ahead for it, then as the general passes put it together: which
    # of the two a call takes is decided by their times on this machine.
    os.environ["MRLANG_COMPOSED"] = "0"
    E = mr.Sense(maps, traj=traj, toeplitz=True)
    before = _runtime.LINE_CALLS["fused"]
    got, want = E.N(volume), E.H(E(volume))
    assert _runtime.LINE_CALLS["fused"] == before + 1, E.N.plan()
    error = rel(got, want)
    assert error < 5e-3, f"line kernels: {error}"
    del os.environ["MRLANG_COMPOSED"]
    N = mr.Sense(maps, traj=traj, toeplitz=True).N
    error = rel(N(volume), want)
    assert error < 5e-3, f"the way chosen by time: {error}"
    passes = _composed.composed(N, volume.device)
    assert not isinstance(passes, str), f"no general passes: {passes}"
    error = rel(passes._apply_native(volume), want)
    assert error < 5e-3, f"general passes: {error}"
    print(f"{mr.cpu_level()}: kernels, FFT, NUFFT and line kernels ok")


def check_cards() -> None:
    """The card's libraries: found where mrlang-cuda is installed (they load
    without a card), and otherwise asked for by name."""
    from mrlang import _runtime

    linux = sys.platform == "linux" and platform.machine() == "x86_64"
    if importlib.util.find_spec("mrlang_cuda") is None:
        try:
            _runtime.runtime("cuda")
        except RuntimeError as error:
            expected = "pip install mrlang[cuda]" if linux else "Linux x86-64 only"
            assert expected in str(error), error
        else:
            raise AssertionError("card libraries without mrlang-cuda")
        print("cuda: not installed, and said so")
        return
    _runtime.runtime("cuda")
    assert _runtime.lines() is not None and _runtime.fast_lines() is not None
    for stem in ("kernels", "models", "nufft", "pulse"):
        assert _runtime.kernel_path(f"{stem}_cuda.so").is_file(), stem
    print(f"cuda: {len(_runtime.card_libraries())} libraries in mrlang-cuda")


def main() -> None:
    if "--one" in sys.argv:
        check()
        return
    print(platform.platform(), "torch", torch.__version__)
    check_cards()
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
