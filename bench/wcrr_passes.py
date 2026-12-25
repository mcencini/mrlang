"""WCRR on a volume: its gradient, its second derivative times an image, and the
gradients of its weights, by how many planes go through together.

    python bench/wcrr_passes.py [--device cuda] [--n 256] [--slices 256]
        [--planes 1 2 4 8 16 32]
"""

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src" / "tests"))

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from card_memory import peak  # noqa: E402
from mrlang import _wcrr  # noqa: E402
from mrlang._autograd import images_only  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--slices", type=int, default=256)
    p.add_argument("--planes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--runs", type=int, default=3)
    a = p.parse_args()
    net = mr.nets.WCRR.pretrained().to(a.device).requires_grad_(True)
    shape = 1, a.slices, a.n, a.n
    x = torch.randn(shape, dtype=torch.cfloat, device=a.device)
    prior = mr.priors.SmoothPrior(net, 1e-3, sigma=0.05)
    own = net.planes(a.n**2)
    weights = [w for w in net.parameters() if w.ndim > 1]

    def curvature(slope, point):
        with images_only():
            torch.autograd.grad(slope, point, x, retain_graph=True)

    print("| planes | gradient | curvature | weights |\n|---|---|---|---|")
    for count in a.planes:
        _wcrr._Job._step = lambda job, images=1, count=count: count
        point = x.clone().requires_grad_()
        slope = prior.gradient(point)
        cells = []
        for run in (
            lambda: prior._both(x),
            lambda slope=slope, point=point: curvature(slope, point),
            lambda slope=slope: torch.autograd.grad(
                slope, weights, x, retain_graph=True
            ),
        ):
            took = []
            for _ in range(a.runs + 1):
                if a.device == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                run()
                if a.device == "cuda":
                    torch.cuda.synchronize()
                took.append(time.perf_counter() - start)
            memory = f" / {peak(run)[0]:.0f} MiB" if a.device == "cuda" else ""
            cells.append(f"{1e3 * min(took[1:]):.0f} ms{memory}")
        mine = " (its own)" if count == own else ""
        print(f"| {count}{mine} | {' | '.join(cells)} |", flush=True)


if __name__ == "__main__":
    main()
