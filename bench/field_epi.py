"""EPI with a field map: what frames, a basis, two sets of maps or coil kernels cost
beside one frame, whose encoding is exact (``_line_times.py``).

    python bench/field_epi.py [Z NY NX COILS FRAMES] [--device cuda]

Every row is ``A.N``: ms, MiB beside what is there, kernels.

"""

import argparse
import functools
import sys
import time
from pathlib import Path

import mrlang as mr
import torch
from mrlang import _apply, _lattice

sys.path.insert(0, str(Path(__file__).parents[1] / "src/tests"))
from card_memory import peak  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("size", nargs="*", type=int, default=[16, 128, 128, 8, 6])
ap.add_argument("--device", default="cpu")
args = ap.parse_args()
Z, Y, X, C, T = args.size
dev, g = torch.device(args.device), torch.Generator().manual_seed(0)
RANK, STEP = min(4, T), 3


def cplx(*s):
    return torch.randn(*s, dtype=torch.complex64, generator=g).to(dev)


def mask(*lead):
    """Every third line, a line further in every frame."""
    m = torch.zeros(max(lead[0] if lead else 1, 1), Y, 1)
    for i in range(len(m)):
        m[i, i % STEP :: STEP] = 1
    return m.reshape(*lead, *([1] if lead else []), Y, 1).to(dev)


z, y, x = (torch.linspace(-1, 1, n) for n in (Z, Y, X))
away = (z[:, None, None] - 0.2) ** 2 + (y[:, None] - 0.4) ** 2 + (x - 0.1) ** 2
field = (80 * torch.exp(-5 * away) - 20 * y[:, None]).to(dev)  # Hz
times = (torch.arange(Y) * 5e-4 / STEP)[:, None].to(dev)
B = torch.linalg.qr(torch.randn(T, T, generator=g))[0].T[:RANK].contiguous().to(dev)
maps = cplx(C, Z, Y, X)

CASES = {
    "one frame": lambda: mr.Sense(maps, mask=mask()),
    "coil kernels": lambda: mr.Sense(
        cplx(C, min(12, Z), 12, 12),
        mask=mask(),
        kernels=True,
        image_shape=(Z, Y, X),
    ),
    "two sets of maps": lambda: mr.Sense(cplx(2, C, Z, Y, X), mask=mask(), sets=True),
    "frames, other lines": lambda: mr.Sense(maps, mask=mask(T), basis=(None,)),
    "frames, a basis": lambda: mr.Sense(maps, mask=mask(T), basis=B),
}


def held(f) -> float:
    if dev.type == "cuda":
        return peak(f)[0]
    status, clear = Path("/proc/self/status"), Path("/proc/self/clear_refs")
    clear.write_text("5")
    read = lambda k: int(status.read_text().split(k)[1].split()[0]) / 1024  # noqa: E731
    before = read("VmRSS:")
    f()
    return read("VmHWM:") - before


def done():
    if dev.type == "cuda":
        torch.cuda.synchronize()


def main():
    print(f"{Z} x {Y} x {X}, {C} coils, {T} frames, rank {RANK}, on {dev}")
    print(f"{'':22}{'ms':>9}{'MiB':>8}  kernels")
    for name, make in CASES.items():
        A = mr.FieldCorrected(make(), field, times)
        v = cplx(*A.ishape)
        N = A.N
        apply = functools.partial(N, v)
        apply()
        took = []
        for _ in range(3):
            done()
            start = time.perf_counter()
            apply()
            done()
            took.append(1e3 * (time.perf_counter() - start))
        count = _apply.kernels(_lattice.stand_in(N, dev), dev)
        print(
            f"{name:22}{min(took):9.1f}{held(apply):8.0f}  {count}", flush=True
        )  # noqa: B023


if __name__ == "__main__":
    main()
