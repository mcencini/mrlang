"""How far cuDNN's convolutions are from what the card's tensor cores give, layer by
layer of a network, for a batch of patches as `mr.Denoiser` runs them.

    python bench/convolutions.py [--net drunet|unet] [--batch 8] [--patch 32]

Every distinct convolution is timed forward, for the gradient of its input and for that
of its weights, apart.  Beside that: large matrix products in half precision, which is
what the tensor cores reach at all, and those that Winograd's shortcut for filters of
3^3 would need (64 products of C x C with a row for every 2^3 voxels, 8 products a voxel
and channel in place of 27), without its transforms.  One JSON line each; operations
are products and sums, both counted.  Without a card it counts only.
"""

import argparse
import collections
import json
import time

import mrlang as mr
import torch
from torch import nn

CARD = torch.cuda.is_available()
BF16, FP16 = torch.bfloat16, torch.float16


def layers(net, x, *more):
    """Its convolutions: how often each, as (kind, in, out, filter, stride, extent)."""
    found: collections.Counter = collections.Counter()

    def note(m, given, _):
        kind = "up" if m.transposed else "conv"
        what = kind, m.in_channels, m.out_channels, m.kernel_size[0], m.stride[0]
        found[(*what, given[0].shape[-1])] += 1

    hooks = [
        m.register_forward_hook(note)
        for m in net.modules()
        if isinstance(m, nn.Conv3d | nn.ConvTranspose3d)
    ]
    with torch.no_grad():
        net(x, *more)
    for h in hooks:
        h.remove()
    return found


def timed(run, least: float = 0.03) -> float:
    """Seconds of one ``run``, the best of five series."""
    run()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    count = max(3, round(least / max((time.perf_counter() - start) / 3, 1e-6)))
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(count):
            run()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - start) / count)
    return best


def three_ways(layer, batch: int, dtype, last: bool):
    """Seconds forward, for the input's gradient and for the weights'."""
    kind, cin, cout, size, stride, n = layer
    order = torch.channels_last_3d if last else torch.contiguous_format
    up = kind == "up"
    shape = (cin, cout) if up else (cout, cin)
    w = torch.randn(*shape, size, size, size, device="cuda", dtype=dtype)
    x = torch.randn(batch, cin, n, n, n, device="cuda", dtype=dtype)
    w, x = w.to(memory_format=order), x.to(memory_format=order)
    pad = (size - 1) // 2
    how = [stride] * 3, [pad] * 3, [1] * 3, up, [0] * 3, 1

    run = nn.functional.conv_transpose3d if up else nn.functional.conv3d

    def forward():
        return run(x, w, stride=stride, padding=pad)

    g = torch.randn_like(forward())

    def back(which):
        mask = [which == "input", which == "weights", False]
        return torch.ops.aten.convolution_backward(g, x, w, None, *how, mask)

    return timed(forward), timed(lambda: back("input")), timed(lambda: back("weights"))


def products(layer, batch: int) -> float:
    """Operations of one of the three."""
    kind, cin, cout, size, stride, n = layer
    points = n if kind == "up" else n // stride
    return 2.0 * batch * points**3 * cin * cout * size**3


def show(**row) -> None:
    print(json.dumps(row), flush=True)


def matrices(batch: int, patch: int) -> None:
    for dtype in (BF16, FP16):
        for n in (2048, 4096, 8192):
            a, b = (torch.randn(n, n, device="cuda", dtype=dtype) for _ in range(2))
            t = timed(lambda a=a, b=b: a @ b)
            show(matrix=n, dtype=str(dtype)[6:], ms=1e3 * t, tera=2 * n**3 / t / 1e12)
        for c, n in (
            (64, patch),
            (128, patch // 2),
            (256, patch // 4),
            (512, patch // 8),
        ):
            rows = batch * (n // 2) ** 3
            a = torch.randn(64, rows, c, device="cuda", dtype=dtype)
            w = torch.randn(64, c, c, device="cuda", dtype=dtype)
            for name, run in (
                ("forward", lambda a=a, w=w: torch.bmm(a, w)),
                ("weights", lambda a=a: torch.bmm(a.mT, a)),
            ):
                t = timed(run)
                flops = 2.0 * 64 * rows * c * c
                show(winograd=c, n=n, way=name, dtype=str(dtype)[6:], ms=1e3 * t, tera=flops / t / 1e12)  # fmt: skip # noqa: E501


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--net", default="drunet", choices=["drunet", "unet"])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--patch", type=int, default=32)
    a = p.parse_args()
    n = a.patch
    if a.net == "drunet":
        net, given = mr.nets.DRUNet(2), (torch.zeros(1, 2, n, n, n), torch.ones(1))
    else:
        net, given = mr.nets.UNet(8), (torch.zeros(1, 8, n, n, n),)
    found = layers(net, *given)
    total = sum(k * products(v, 1) for v, k in found.items())
    show(net=a.net, patch=n, giga=total / 1e9, layers=sum(found.values()))
    if CARD:
        matrices(a.batch, n)
    ways = [("bfloat16", True, False), ("float16", True, False)]
    ways += [("bfloat16", False, False), ("bfloat16", True, True)]
    for name, last, search in ways if CARD else [("none", True, False)]:
        torch.backends.cudnn.benchmark = search
        sums = [0.0] * 3
        for layer, count in found.items():
            flops = products(layer, a.batch)
            row = dict(layer=layer, count=count, share=round(count * flops / a.batch / total, 4))  # fmt: skip # noqa: E501
            if CARD:
                took = three_ways(layer, a.batch, getattr(torch, name), last)
                sums = [s + count * t for s, t in zip(sums, took, strict=True)]
                row |= dict(ms=[round(1e3 * t, 4) for t in took], tera=[round(flops / t / 1e12, 1) for t in took])  # fmt: skip # noqa: E501
            show(dtype=name, last=last, search=search, **row)
        if CARD:
            tera = [round(total * a.batch / s / 1e12, 1) for s in sums]
            show(dtype=name, last=last, search=search, all_ms=[1e3 * s for s in sums], tera=tera)  # fmt: skip # noqa: E501


if __name__ == "__main__":
    main()
