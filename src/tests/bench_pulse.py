# ruff: noqa: B023, E402, E501, F821, UP038
"""Milliseconds and peak MiB of a sampled pulse with its gradient, forward and
backward by RF and gradient: python bench_pulse.py [cpu|cuda] [--generated]"""

import argparse
import time

import mrlang as mr
import torch
from mrlang import _pulse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("device", choices=("cpu", "cuda"), nargs="?", default="cpu")
parser.add_argument("--generated", action="store_true", help="compare FP32 routes")
parser.add_argument("--samples", type=int, default=1000)
parser.add_argument("--points", type=int, nargs="+", default=(601, 65536))
parser.add_argument("--repeats", type=int)
args = parser.parse_args()
device = args.device
SAMPLES = args.samples
g = torch.Generator().manual_seed(0)


def timed(f, repeats=20):
    best = float("inf")
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        if device == "cuda":
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t)
    return 1e3 * best


for points in args.points:
    for dtype in (
        (torch.complex64,) if args.generated else (torch.complex64, torch.complex128)
    ):
        real = dtype.to_real()
        b1 = (1e-5 * torch.randn(SAMPLES, dtype=dtype, generator=g)).to(device)
        gradient = (1e-2 * torch.randn(SAMPLES, 3, dtype=real, generator=g)).to(device)
        places = (0.1 * torch.randn(points, 3, dtype=real, generator=g)).to(device)
        b1.requires_grad_(), gradient.requires_grad_()

        for generated in (False, True) if args.generated else (False,):

            def play():
                if not generated:
                    return mr.spinors(b1, 4e-6, gradient=gradient, positions=places)
                raw = _pulse._played(
                    b1,
                    4e-6,
                    None,
                    gradient,
                    places,
                    None,
                    None,
                    None,
                    None,
                    generated=True,
                )
                return torch.complex(raw[0], raw[1]), torch.complex(raw[2], raw[3])

            def both():
                a, b = play()
                gradients = torch.autograd.grad((a * b).abs().sum(), (b1, gradient))
                return a.detach(), b.detach(), *gradients

            values = tuple(t.cpu() for t in both())
            if not generated:
                reference = values
            else:
                for name, x, y in zip(
                    ("a", "b", "RF gradient", "field gradient"),
                    values,
                    reference,
                    strict=True,
                ):
                    error = (x - y).norm()
                    print(
                        f"{name} relative error {error / y.norm().clamp_min(1e-12):.3g}"
                    )
                    if not error <= 1e-4 * y.norm() + 2e-6:
                        raise ValueError(f"{name} failed FP32 agreement")
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
            repeats = args.repeats or (20 if device == "cuda" or points < 1000 else 3)
            t = timed(play, repeats), timed(both, repeats)
            peak = (
                (torch.cuda.max_memory_allocated() - before) / 2**20
                if device == "cuda"
                else 0
            )
            route = "generated" if generated else "native"
            print(
                f"{route:9} {points:6} points {str(dtype)[6:]:10} forward {t[0]:8.2f}  with backward {t[1]:8.2f}  peak {peak:.1f} MiB",
                flush=True,
            )
