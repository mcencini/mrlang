"""One Gauss-Newton normal operator of a series with an encoding per image and
unknown coil maps (BART's ``moba``), as one line kernel and as separate passes.

One way per process, for the memory figures::

    python tests/bench_series.py --how fused --shape 386 384 --images 51
    python tests/bench_series.py --how apart --shape 386 384 --images 51
    python tests/bench_series.py --how fused --shape 192 192 --images 200 --device cuda

The numbers in the arrays are random; what the smooth maps and real parts cost
is the same both ways and not in it.
"""

import argparse
import math
import resource
import statistics
import time

import mrlang as mr
import torch
from mrlang import _runtime
from mrlang._joint import FrameByFrame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--how", choices=("fused", "apart"), required=True)
    parser.add_argument("--shape", type=int, nargs=2, default=(386, 384))
    parser.add_argument("--images", type=int, default=51)
    parser.add_argument("--coils", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--together", type=int, help="MiB of images in one call")
    parser.add_argument("--alone", action="store_true", help="an image a kernel")
    parser.add_argument("--toeplitz", help="how the encodings' normals run")
    args = parser.parse_args()
    device, shape, T = torch.device(args.device), tuple(args.shape), args.images
    card = device.type == "cuda"
    if args.together:
        FrameByFrame.TOGETHER = {device.type: args.together << 20}
    if args.alone:
        FrameByFrame.GROUPED = ()
    FrameByFrame.FUSED = (device.type,) if args.how == "fused" else ()

    M = mr.LookLocker(0.05 + 0.08 * torch.arange(T, device=device), shape)
    G = mr.JointCoils(M, args.coils)
    angle = 2.399963 * torch.arange(20 * T, device=device).reshape(T, 20, 1)
    r = torch.linspace(-0.49, 0.49, 384, device=device)
    k = torch.stack([r * angle.cos() * shape[1], r * angle.sin() * shape[0]], -1)
    E = mr.DynamicNUFFT(k, G.oshape, toeplitz=args.toeplitz or True)

    g = torch.Generator().manual_seed(0)
    z = torch.randn((3 + args.coils, *shape), dtype=torch.complex64, generator=g)
    x, z = torch.zeros(G.ishape, dtype=z.dtype, device=device), z.to(device)
    x[:3] = z[:3] = 1 + 0.1 * z[:3]
    G.coefficients(x)[:] = z.view(-1)[: G.coefficients(x).numel()].view(G._block)
    p, S = G.split(x)
    s, J = M._approximate(p, None)
    w = J._factors()[0].weights
    step = FrameByFrame(G, E, torch.empty(0, device=device, dtype=torch.complex64))
    from mrlang._joint import _FramedNormal

    normal = _FramedNormal(step, S, s, w, None)
    if (normal.fused is not None) != (args.how == "fused"):
        raise SystemExit("this way does not exist here")

    def run() -> torch.Tensor:
        if normal.fused is not None:
            return normal.fused(z)
        out = torch.zeros_like(z)
        for t, count, scale, N in normal.groups:
            u = torch.empty((args.coils, count, *shape), dtype=x.dtype, device=device)
            normal.pass_(t, count, 1.0, False, z, u)
            normal.pass_(t, count, scale, True, N(u.reshape(N.ishape)), out)
        return out

    out = run()
    if card:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    took = []
    peak = 0
    for _ in range(args.runs):
        start = time.perf_counter()
        out = run()
        if card:
            torch.cuda.synchronize()
            free, total = torch.cuda.mem_get_info()
            peak = max(peak, total - free)
        took.append(1e3 * (time.perf_counter() - start))
    if not card:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    print(
        f"{args.how}, in {len(normal.groups) or 1} calls: {shape}, "
        f"{T} images, {args.coils} coils, {device}: "
        f"{statistics.median(took):.1f} ms, {peak / 2**20:.0f} MiB "
        f"({'whole card' if card else 'peak of the process'}), "
        f"norm {float(out.norm()):.6g}, line kernels {_runtime.LINE_CALLS}, "
        f"{math.prod(normal.S.shape)} coil voxels"
    )

    # A solver launches the same kernels from C++: without Python's part, which
    # for a thousand images was most of the time above.
    normal = _FramedNormal(step, S, s, w, J._factors()[1])
    spent = {}
    for steps in (5, 5, 45):
        start = time.perf_counter()
        mr.cg(normal, x, lam=1.0, iters=steps)
        if card:
            torch.cuda.synchronize()
        spent[steps] = 1e3 * (time.perf_counter() - start)
    print(f"a step of cg: {(spent[45] - spent[5]) / 40:.1f} ms")


if __name__ == "__main__":
    main()
