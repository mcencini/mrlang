"""Readouts at phase encodes picked one by one (``positions``): A and A.H put together
from passes against the kernels of their parts (pull request 225).

    python bench/picked_a40.py --device cuda --size 192

Each way runs in a process of its own, as plans are kept: ``parts`` with
``MRLANG_COMPOSED=0``, ``passes`` without it.  ``MRLANG_WISDOM=0`` unless set, so that the
passes run where they can, not the faster of the two.  Time of one product, the least of
``--repeat``, and the peak of memory beside input, maps and positions.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time

import torch

CASES = ("one set", "two sets, phase", "three sets, phase", "20 frames, basis of 4")


def encoding(name, n, coils, encodes, device):
    import mrlang as mr

    g = torch.Generator().manual_seed(0)

    def cplx(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g).to(device)

    def where(*lead):
        each = [torch.randperm(n * n, generator=g)[:encodes] for _ in range(lead[0])]
        at = torch.stack(each) if lead[0] > 1 else each[0]
        return torch.stack([at // n, at % n], -1).to(device)

    volume = (n, n, n)
    if name == "one set":
        return mr.Sense(cplx(coils, *volume), positions=where(1))
    if "sets" in name:
        sets = 2 if name.startswith("two") else 3
        turn = cplx(sets, encodes)
        turn = turn / turn.abs()
        maps = cplx(sets, coils, *volume)
        return mr.Sense(maps, positions=where(1), sets=True, slice_phase=turn)
    basis = torch.linalg.qr(torch.randn(20, 4, generator=g))[0].T.contiguous()
    return mr.Sense(cplx(coils, *volume), positions=where(20), basis=basis.to(device))


def one(name, args, out):
    from mrlang import _apply

    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    card = device.type == "cuda"
    A = encoding(name, args.size, args.coils, args.encodes, device)
    g = torch.Generator().manual_seed(1)
    kept = []
    for word, B in (("A", A), ("A.H", A.H)):
        x = torch.randn(B.ishape, dtype=torch.complex64, generator=g).to(device)
        y = None  # the output of the product before
        B(x)
        if card:
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        least = float("inf")
        for _ in range(args.repeat):
            y = None
            start = time.perf_counter()
            y = B(x)
            if card:
                torch.cuda.synchronize()
            least = min(least, time.perf_counter() - start)
        more = (torch.cuda.max_memory_allocated() - before) / 2**20 if card else 0
        steps = len(_apply._plan(B, device).steps)
        print(f"    {word:4} {1e3 * least:9.2f} ms {more:7.0f} MiB  {steps} steps")
        kept.append(y.cpu())
    torch.save(kept, out)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cpu")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--coils", type=int, default=8)
    p.add_argument("--encodes", type=int, default=3000)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--only", default="", help="cases with this in their name")
    p.add_argument("--out", default="", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.out:
        return one(args.only, args, args.out)
    with tempfile.TemporaryDirectory() as folder:
        for name in CASES:
            if args.only not in name:
                continue
            files = []
            for way, more in (("parts", {"MRLANG_COMPOSED": "0"}), ("passes", {})):
                env = {k: v for k, v in os.environ.items() if k != "MRLANG_COMPOSED"}
                env.setdefault("MRLANG_WISDOM", "0")
                env.update(more)
                files.append(os.path.join(folder, way + ".pt"))
                print(f"{args.size}^3, {args.encodes} encodes, {name}: {way}", flush=True)
                how = ["--only", name, "--out", files[-1], "--device", args.device]
                for word in ("size", "coils", "encodes", "repeat"):
                    how += [f"--{word}", str(getattr(args, word))]
                subprocess.run([sys.executable, __file__, *how], env=env, check=True)
            a, b = (torch.load(f) for f in files)
            off = [float((p - q).norm() / p.norm()) for p, q in zip(a, b)]
            print(f"    apart: A {off[0]:.0e}, A.H {off[1]:.0e}", flush=True)


if __name__ == "__main__":
    main()
