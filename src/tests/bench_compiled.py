"""One patch of a denoiser by plain PyTorch, with mrlang's fused steps, and compiled by
``torch.compile``: milliseconds forward, and forward with the gradient.

    python src/tests/bench_compiled.py [cpu|cuda] [patch=32]

``torch.compile`` needs a C++ compiler on the CPU.
"""

import sys
import time
import warnings

import mrlang as mr
import torch
from mrlang._networks import fused

DEVICE = "cuda" if "cuda" in sys.argv else "cpu"
PATCH = int(dict(a.split("=") for a in sys.argv[1:] if "=" in a).get("patch", 32))


def clock(run, times: int) -> float:
    """The median, after two calls that are not counted."""
    taken = []
    for _ in range(times + 2):
        start = time.perf_counter()
        run()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        taken.append(1e3 * (time.perf_counter() - start))
    return sorted(taken[2:])[times // 2]


def main() -> None:
    warnings.simplefilter("ignore")
    layout = torch.channels_last_3d
    x = torch.randn(1, 2, PATCH, PATCH, PATCH, device=DEVICE).to(memory_format=layout)
    level = torch.tensor([0.05], device=DEVICE)
    print("| network | type | plain | mrlang | torch.compile | to compile, s |")
    print("|---|---|---|---|---|---|")
    for make, given in ((mr.nets.UNet, ()), (mr.nets.DRUNet, (level,))):
        net = make(2).to(DEVICE, memory_format=layout)
        for half in (False, True):

            def cast(half=half):
                return torch.autocast(DEVICE, torch.bfloat16, enabled=half)

            def plain(run=net, given=given, cast=cast):
                with cast():
                    return run(x, *given)

            def ours(plain=plain):
                with fused():
                    return plain()

            compiled = torch.compile(net)
            start = time.perf_counter()
            with torch.no_grad():
                plain(compiled)
            compiling = time.perf_counter() - start
            row = []
            for run in (plain, ours, lambda run=plain, c=compiled: run(c)):
                with torch.no_grad():
                    ahead = clock(run, 7)
                both = clock(lambda run=run: run().float().sum().backward(), 3)
                row.append(f"{ahead:.0f} / {both:.0f}")
            kind = "bfloat16" if half else "float32"
            print(f"| {make.__name__} | {kind} | {' | '.join(row)} | {compiling:.0f} |")


if __name__ == "__main__":
    main()
