"""What fusing a residual block (convolution, ReLU, convolution, sum) can gain:

    python src/tests/bench_backbone.py [cuda|cpu] [n=64] [one]

``parts``: the two convolutions alone, which no fusion makes faster.  ``block``: as
PyTorch runs it.  ``fused``: convolution and ReLU, and convolution, sum and ReLU, in one
call of NVIDIA's or Intel's library.  ``one``: a single convolution on a card, alone,
with ReLU after it and with ReLU in it, as NVIDIA's library chooses its kernel and as
it times them (``torch.backends.cudnn.benchmark``).  docs/design/networks.md has the
results.
"""

import sys
import time

import torch
import torch.nn.functional as F

device = "cuda" if "cuda" in sys.argv else "cpu"
n = next((int(a[2:]) for a in sys.argv if a.startswith("n=")), 64)
ONES = [1, 1, 1]


def best(f, count: int = 7) -> float:
    times = []
    for _ in range(count):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        f()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return 1e3 * min(times[1:])


@torch.no_grad()
def main() -> None:
    print(f"{'channels':>8} {'type':>9} {'layout':>7} {'parts':>8} {'block':>8} {'fused':>8} ms")  # fmt: skip # noqa: E501
    for channels in (32, 64, 128, 256):
        for dtype in (torch.float32, torch.bfloat16):
            for layout in (torch.contiguous_format, torch.channels_last_3d):
                shape = (1, channels, n, n, n)
                x = torch.randn(shape, dtype=dtype, device=device).to(memory_format=layout)  # fmt: skip # noqa: E501
                w = 0.02 * torch.randn(channels, channels, 3, 3, 3)
                w = w.to(device, dtype).to(memory_format=layout)
                b = torch.zeros(channels, dtype=dtype, device=device)

                def conv(x, w=w, b=b):
                    return F.conv3d(x, w, b, padding=1)

                def parts(x=x, conv=conv):
                    conv(x)
                    conv(x)

                def block(x=x, conv=conv):
                    return F.relu_(conv(F.relu_(conv(x))).add_(x))

                def fused(x=x, w=w, b=b):
                    if device == "cuda":
                        h = torch.cudnn_convolution_relu(x, w, b, ONES, ONES, ONES, 1)
                        return torch.cudnn_convolution_add_relu(h, w, x, 1.0, b, ONES, ONES, ONES, 1)  # fmt: skip # noqa: E501
                    one = torch.ops.mkldnn._convolution_pointwise
                    h = one(x, w, b, ONES, ONES, ONES, 1, "relu", [], "")
                    h = one(h, w, b, ONES, ONES, ONES, 1, "none", [], "")
                    return F.relu_(h.add_(x))

                try:
                    off = (fused() - block()).abs().max() / block().abs().max()
                    third = f"{best(fused):8.2f}"
                    third += "" if off < 0.02 else f"  differs by {float(off):.1e}"
                except RuntimeError as error:
                    third = f"  no: {str(error).splitlines()[0][:60]}"
                name = "last" if layout is torch.channels_last_3d else "first"
                kind = str(dtype).removeprefix("torch.")
                print(f"{channels:8} {kind:>9} {name:>7} {best(parts):8.2f} {best(block):8.2f} {third}", flush=True)  # fmt: skip # noqa: E501


@torch.no_grad()
def one() -> None:
    names = ("alone", "then relu", "with relu")
    print(f"{'channels':>8} {'type':>9} {'timed':>6}" + "".join(f"{k:>11}" for k in names))  # fmt: skip # noqa: E501
    last = torch.channels_last_3d
    for channels in (32, 64, 128, 256, 512):
        side = n if channels < 512 else n // 2
        for dtype in (torch.float32, torch.bfloat16):
            shape = (1, channels, side, side, side)
            x = torch.randn(shape, dtype=dtype, device=device).to(memory_format=last)
            w = 0.02 * torch.randn(channels, channels, 3, 3, 3)
            w = w.to(device, dtype).to(memory_format=last)
            for timed in (False, True):
                torch.backends.cudnn.benchmark = timed
                took = (
                    best(lambda x=x, w=w: F.conv3d(x, w, padding=1)),
                    best(lambda x=x, w=w: F.relu_(F.conv3d(x, w, padding=1))),
                    best(lambda x=x, w=w: torch.cudnn_convolution_relu(x, w, None, ONES, ONES, ONES, 1)),  # fmt: skip # noqa: E501
                )
                kind = str(dtype).removeprefix("torch.")
                print(f"{channels:8} {kind:>9} {timed!s:>6}" + "".join(f"{t:11.2f}" for t in took), flush=True)  # fmt: skip # noqa: E501


one() if "one" in sys.argv else main()
