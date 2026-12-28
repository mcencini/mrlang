"""Coil maps of their own for every coefficient, inside the gridding kernels or in a
step beside them: radial volumes with a temporal basis.

    python bench/map_banks.py --size 128 --coils 8 --rank 4

Run it on this commit and on the one before: the encodings are the same, and which
steps they are planned as is printed.  Milliseconds, the least of ``--repeat``, and the
most of the card's memory in use beside image, maps and samples.
"""

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src" / "tests"))
import mrlang as mr
import torch
from card_memory import peak
from mrlang import _apply


def spokes(count: int, samples: int) -> torch.Tensor:
    """Directions of a golden-angle volume, in cycles per field of view."""
    i = torch.arange(count) + 0.5
    z, turn = 1 - 2 * i / count, i * 2.399963
    ring = (1 - z**2).sqrt()
    way = torch.stack([z, ring * turn.sin(), ring * turn.cos()], -1)
    return way[:, None] * torch.linspace(-0.5, 0.5, samples)[:, None]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cuda")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--coils", type=int, default=8)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--frames", type=int, default=100)
    p.add_argument("--spokes", type=int, default=48, help="for each frame")
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args()
    device = torch.device(args.device)
    card = device.type == "cuda"
    g = torch.Generator().manual_seed(0)

    def cplx(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g).to(device)

    shape = (args.size,) * 3
    traj = args.size * spokes(args.frames * args.spokes, 2 * args.size)
    traj = traj.reshape(args.frames, -1, 3).to(device)
    basis = torch.linalg.qr(torch.randn(args.frames, args.rank, generator=g))[0]
    bank = cplx(args.coils, args.rank, *shape)
    how = dict(basis=basis.T.contiguous().to(device), toeplitz=False)
    for storage in (None, torch.bfloat16):
        maps = mr.Coils(bank, (args.rank, *shape), storage)
        F = mr.NUFFT(traj, maps.oshape, **how)
        phase = mr.Multiply(cplx(args.rank, *shape), shape)
        for name, A in (("maps", F @ maps), ("maps and phase", F @ maps @ phase)):
            name += ", bfloat16" if storage else ""
            for way, op in (("A", A), ("A.H", A.H), ("A.H A", A.H @ A)):
                x = torch.randn(op.ishape, dtype=torch.complex64, device=device)
                op(x)
                least = float("inf")
                for _ in range(args.repeat):
                    start = time.perf_counter()
                    y = op(x)
                    if card:
                        torch.cuda.synchronize()
                    least = min(least, time.perf_counter() - start)
                    del y
                most = peak(lambda op=op, x=x: op(x))[1] if card else 0
                steps = len(_apply._plan(op, device).steps)
                line = f"{name:26}{way:6}{1e3 * least:9.1f} ms{most:8.0f} MiB"
                print(f"{line}{steps:4} steps", flush=True)


if __name__ == "__main__":
    main()
