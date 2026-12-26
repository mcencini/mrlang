"""The gradient of a denoiser on a card, by how many patches are recorded together: its
time, the bytes the planner counts with, and those that are taken.

    python bench/recorded_patches.py [--nets drunet unet] [--patches 1 2 4 8 16]
"""

import argparse
import gc
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src" / "tests"))

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from card_memory import peak  # noqa: E402

MIB = 1 << 20


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nets", nargs="+", default=["drunet", "unet"])
    p.add_argument("--patches", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--patch", type=int, default=32)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    cuda, n = a.device == "cuda", a.patch
    print(
        "| network | patches | s | counted, MiB | arrays, MiB | pool, MiB | card, MiB |"
    )
    print("|---|---|---|---|---|---|---|")
    for kind in a.nets:
        own = kind == "drunet"  # each coefficient by itself
        net = (mr.nets.DRUNet(2) if own else mr.nets.UNet(8)).to(a.device)
        shape = (4 * n, 2 * n, 2 * n) if own else (4, 4 * n, 2 * n, 2 * n)
        x = torch.randn(1, *shape, dtype=torch.cfloat, device=a.device)
        for count in a.patches:
            how = {"scale": None, "randshift": False, "dtype": torch.bfloat16}
            how |= {"channels": 0 if own else 1, "device": a.device, "batch": count}
            D = mr.Denoiser(net, n, **how)

            def step(D=D, x=x, own=own):
                y = x.clone().requires_grad_()
                (D(y, 0.05) if own else D(y)).abs().square().sum().backward()

            took = []
            for _ in range(3):
                if cuda:
                    torch.cuda.synchronize()
                start = time.perf_counter()
                step()
                if cuda:
                    torch.cuda.synchronize()
                took.append(time.perf_counter() - start)
            ((kept, inside, more),) = D._keeps.values() if D._keeps else ((0, 0, 0),)
            cells = [(kept + inside + (count - 1) * more) / MIB]
            if cuda:
                gc.collect()
                torch.cuda.empty_cache()
                before = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
                torch.cuda.reset_peak_memory_stats()
                _, card = peak(step)
                after = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()  # fmt: skip # noqa: E501
                cells += [(b - a) / MIB for a, b in zip(before, after, strict=True)]
                cells.append(card)
            print(f"| {kind} | {count} | {min(took):.2f} | " + " | ".join(f"{c:.0f}" for c in cells) + " |", flush=True)  # fmt: skip # noqa: E501


if __name__ == "__main__":
    main()
