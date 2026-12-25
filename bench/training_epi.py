"""A training step of an unrolled network on echo-planar frames, on the processor:
twelve virtual coils, multiband or a volume, in-plane acceleration, partial Fourier
(the encodings of bench/protocols.py), against the same written in plain PyTorch.

    python bench/training_epi.py                  # all, a process each
    python bench/training_epi.py --case hcp --kind field --maps learned

A step is ``iterations`` times a network and a step of gradient descent, the loss and
its gradient to the network, and to the coil maps where they are ``learned``.
PyTorch's field map runs as fifteen segments in time (1e-4 off), as such code does.
Peaks are what a step takes beside its data, after a first one.
"""

import argparse
import ctypes
import json
import math
import pathlib
import subprocess
import sys
import time

sys.path[:0] = [
    str(pathlib.Path(__file__).parents[1] / p) for p in ("bench", "src/tests", "tools")
]

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from bench_epi import CASES, lattice, rss, rss_reset, scene  # noqa: E402
from protocols import SPACING, field_map  # noqa: E402

KINDS = "plain", "field", "known", "known field"
SEGMENTS, COILS = 15, 12


class Net(torch.nn.Module):
    """Three convolutions over (phase encode, readout), real and imaginary part as
    channels."""

    def __init__(self, width: int):
        super().__init__()
        c = torch.nn.Conv2d
        self.body = torch.nn.Sequential(
            c(2, width, 3, padding=1),
            torch.nn.ReLU(),
            c(width, width, 3, padding=1),
            torch.nn.ReLU(),
            c(width, 2, 3, padding=1),
        )

    def forward(self, x):
        v = torch.view_as_real(x).movedim(-1, -3).flatten(0, -4).contiguous()
        v = (v + self.body(v)).unflatten(0, x.shape[:-2])
        return torch.view_as_complex(v.movedim(-3, -1).contiguous())


def plain(maps, mask, phase, field, times):
    """``A^H A`` as one writes it in PyTorch."""
    mask = torch.fft.ifftshift(mask, (0, 1))
    turns = [(1.0, mask)]
    if field is not None:
        at = torch.linspace(float(times[0]), float(times[-1]), SEGMENTS)
        f = torch.linspace(float(field.min()), float(field.max()), 400).double()
        E = torch.exp(2j * math.pi * f[:, None] * at)
        rows = torch.linalg.lstsq(E, torch.exp(2j * math.pi * f[:, None] * times))[0]
        turns = [
            (
                torch.exp(2j * math.pi * field * t).to(torch.complex64),
                torch.fft.ifftshift(r.to(torch.complex64)[:, None] * 1.0, 0),
            )
            for t, r in zip(at, rows, strict=True)
        ]

    def normal(x):
        x = x.real * phase if phase is not None else x
        k = 0
        for turn, row in turns:
            seen = torch.fft.fftn(maps * (turn * x)[..., None, :, :, :], dim=(-3, -2))
            k = k + (seen * row if field is not None else seen)
        k = k * mask
        out = 0
        for turn, row in turns:
            back = k * row.conj() if field is not None else k
            back = (maps.conj() * torch.fft.ifftn(back, dim=(-3, -2))).sum(-4)
            out = out + (back * turn.conj() if field is not None else back)
        return (out * phase.conj()).real + 0j if phase is not None else out

    return normal


def case(a) -> dict:
    torch.manual_seed(0)
    shape, ry, rz, partial = CASES[a.case]
    maps, _ = scene(shape, COILS)
    learned = a.maps == "learned"
    maps.requires_grad_(learned)
    mask = lattice(shape, ry, rz, partial)[:, :, None].float()
    times = SPACING[a.case] * (torch.arange(shape[1]) - shape[1] // 2) / ry
    field = field_map(shape) if "field" in a.kind else None
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, n) for n in shape[1:]], indexing="ij")
    phase = torch.polar(torch.ones(shape), 0.7 * x * y) if "known" in a.kind else None
    b = torch.randn(a.frames, *shape, dtype=torch.complex64)

    def normal():
        if a.way == "torch":
            return plain(maps, mask, phase, field, times)
        A = mr.Sense(maps, mask=mask)
        if field is not None:
            A = mr.FieldCorrected(A, field, times[:, None])
        return (A @ mr.RealImage(phase) if phase is not None else A).N

    net = Net(a.width)
    block = mr.ISTBlock(mr.priors.ImplicitPrior(net), step=0.5)
    model = mr.Unrolled(block, a.iterations)
    kept = None if learned else normal()

    def step():
        N = normal() if learned else kept
        if a.way == "torch":
            r = torch.zeros_like(b)
            for _ in range(a.iterations):
                r = net(r)
                r = r - 0.5 * (N(r) - b)
            r = net(r)
        else:
            r = model(N, b)
        loss = torch.view_as_real(r).square().mean()
        loss.backward()
        found = [p.grad.clone() for p in [*net.parameters(), *[maps] * learned]]
        maps.grad = None
        net.zero_grad()
        return loss.detach(), found

    loss, found = step()
    ctypes.CDLL(None).malloc_trim(0)
    rss_reset()
    before, spent = rss("VmRSS"), []
    while len(spent) < 2 or (sum(spent) < 2 and len(spent) < 20):
        t = time.perf_counter()
        step()
        spent.append(time.perf_counter() - t)
    row = {k: getattr(a, k) for k in KEYS}
    row |= {"ms": round(1e3 * min(spent), 1), "peak_mib": round(rss("VmHWM") - before)}
    row |= {"loss": float(loss), "gradient": float(sum(g.norm() ** 2 for g in found))}
    return row | {"threads": torch.get_num_threads()}


KEYS = "case", "kind", "maps", "way", "frames", "iterations", "width"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=[*SPACING])
    parser.add_argument("--kind", choices=KINDS)
    parser.add_argument("--maps", choices=["fixed", "learned"])
    parser.add_argument("--way", choices=["mrlang", "torch"])
    parser.add_argument("--frames", type=int)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--width", type=int, default=8)
    a = parser.parse_args()
    every = [
        ("--case", a.case, ["hcp", "caipi2mm"]),
        ("--kind", a.kind, KINDS),
        ("--maps", a.maps, ["fixed", "learned"]),
        ("--frames", a.frames, [1, 4]),
        ("--way", a.way, ["mrlang", "torch"]),
    ]
    if all(v is not None for _, v, _ in every):
        print(json.dumps(case(a)), flush=True)
        sys.exit()
    runs = [[]]
    for flag, given, values in every:
        values = values if given is None else [given]
        runs = [[*r, flag, str(v)] for r in runs for v in values]
    more = ["--iterations", str(a.iterations), "--width", str(a.width)]
    for r in runs:
        subprocess.run([sys.executable, __file__, *r, *more], check=True)
