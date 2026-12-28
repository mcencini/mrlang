"""Time and memory of signal equations written in PyTorch.

    python src/tests/bench_formula.py cpu|cuda [side] [case] [coils]

An equation of ``side``^3 voxels (192): its signal ``F(x)``, and the products ``J d``,
``J^H v`` and ``J^H J d`` with its derivative, by the runtime (runtime/formula.h), with
the derivative held as a matrix a voxel and by PyTorch's automatic differentiation.
Then a product ``J^H E^H E J d`` of a fit to undersampled data of ``coils`` coils (8).
Memory is the most that a call takes beyond what it is given, its result included; what
does not fit is left out.
"""

# ruff: noqa: B023, F821
import math
import sys
import threading
import time

import mrlang as mr
import torch
from mrlang import _formula

kind = sys.argv[1] if len(sys.argv) > 1 else "cpu"
side = int(sys.argv[2]) if len(sys.argv) > 2 else 192
only = sys.argv[3] if len(sys.argv) > 3 else ""
coils = int(sys.argv[4]) if len(sys.argv) > 4 else 8
cuda, MiB = kind == "cuda", 2**20

b = torch.tensor([0, 10, 20, 40, 80, 150, 300, 600, 1000.0], device=kind) * 1e-3
g = torch.Generator().manual_seed(0)
way = torch.nn.functional.normalize(torch.randn(30, 3, generator=g), dim=1)
u, v, w = way.unbind(1)
B = torch.stack([u * u, v * v, w * w, 2 * u * v, 2 * u * w, 2 * v * w], 1)
B = torch.cat([torch.zeros(1, 6), B]).to(kind)
te = torch.linspace(0.3e-3, 30e-3, 16, device=kind)


def ivim(p):
    s, f, d, fast = (p[..., i : i + 1] for i in range(4))
    return s * (f * torch.exp(-b * 20 * fast) + (1 - f) * torch.exp(-b * d))


def tensor(p):
    return p[..., :1] * torch.exp(-(p[..., 1:] @ B.T))


def sodium(p):
    a = torch.complex(p[..., 0], p[..., 1])[..., None]
    short, long = p[..., 2:3], p[..., 3:4]
    decay = 0.6 * torch.exp(-te / (short * 3e-3)) + 0.4 * torch.exp(-te / (long * 0.02))
    return a * decay * torch.exp(2j * math.pi * 30 * te * p[..., 4:5])


CASES = {"ivim": (ivim, 4), "tensor": (tensor, 7), "sodium": (sodium, 5)}


class Peak:
    """The most memory taken while it is open."""

    def __enter__(self):
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self.before = torch.cuda.memory_allocated()
            return self
        self.most = self.before = self._now()
        self.stop = threading.Event()
        self.look = threading.Thread(target=self._watch, daemon=True)
        self.look.start()
        return self

    @staticmethod
    def _now() -> int:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * 4096

    def _watch(self) -> None:
        while not self.stop.wait(2e-4):
            self.most = max(self.most, self._now())

    def __exit__(self, *_):
        if cuda:
            torch.cuda.synchronize()
            self.took = torch.cuda.max_memory_allocated() - self.before
            return
        self.stop.set()
        self.look.join()
        self.took = max(self.most, self._now()) - self.before


def timed(name: str, run, repeat: int = 3) -> None:
    try:
        with Peak() as peak:
            run()
        times = []
        for _ in range(repeat):
            t = time.perf_counter()
            run()
            if cuda:
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        print(f"  {name:32s} {min(times) * 1e3:9.1f} ms  {peak.took / MiB:8.0f} MiB")
    except (torch.OutOfMemoryError, MemoryError):
        print(f"  {name:32s} does not fit")
    if cuda:
        torch.cuda.empty_cache()


for name, (model, unknowns) in CASES.items():
    if only not in ("", name):
        continue
    shape = (side,) * 3
    x = 0.3 + torch.rand(*shape, unknowns, generator=g).to(kind)
    d = torch.randn(*shape, unknowns, generator=g).to(kind)
    M, slow = mr.SignalModel(model), mr.SignalModel(model)
    slow._readable = False
    J = M.linearize(x)
    assert isinstance(J, _formula.Derivative)
    contrasts = J.oshape[0]
    held = 8 * contrasts * d.numel()
    print(f"{name}: {side}^3, {unknowns} unknowns, {contrasts} contrasts on {kind}")
    print(f"  one series of images {8 * contrasts * side**3 / MiB:.0f} MiB")
    y = M(x)
    timed("F(x), equation", lambda: M(x))
    timed("F(x), PyTorch", lambda: slow(x))
    timed("J d, equation", lambda: J(d))
    timed("J^H v, equation", lambda: J.H(y))
    normal = _formula.Normal(J, None)
    timed("J^H J d, equation", lambda: normal(d))
    room = torch.cuda.mem_get_info()[0] if cuda else 12 << 30
    fits = 3 * held < room
    if fits:
        timed("matrices, PyTorch", lambda: slow.linearize(x), 1)
        H = J.matrices()
        timed("J d, matrices", lambda: H(d))
        timed("J^H v, matrices", lambda: H.H(y))
    g2 = torch.Generator(device=kind).manual_seed(1)
    maps = torch.randn(coils, *shape, dtype=torch.complex64, device=kind, generator=g2)
    maps /= maps.abs().square().sum(0).sqrt()
    lines = torch.rand(contrasts, side, side, 1, device=kind, generator=g2) < 0.3
    S = mr.Coils(maps, (contrasts, *shape))
    F = mr.FFT(S.oshape, axes=(2, 3, 4))
    E = mr.Sampling(lines.float(), S.oshape) @ F @ S
    del y
    if _formula.Normal.serves(J, E.N):
        N = _formula.Normal(J, E.N)
        timed(f"with {coils} coils, {N._label}", lambda: N(d), 2)
    if fits:
        N = H.H @ E.N @ H
        timed(f"with {coils} coils, matrices", lambda: N(d), 2)
        far = _formula.Normal(J, E.N)(d).sub_(N(d)).norm() / N(d).norm()
        print(f"  the two are {float(far):.1e} apart")
        del H, N
