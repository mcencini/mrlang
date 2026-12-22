# ruff: noqa: B023, E402, E501, F821, UP038
"""Denoisers on a card: fused norms, precision, CUDA graphs, volumes, training.

    PYTHONPATH=. python tests/bench_denoiser.py [steps] [nets] [volume] [train] [solver]

Every line has the time (median, and the range) and the peak of PyTorch's memory
above what was held before.  With MRI2QMAP naming a checkout's ``src``, the
MRI2Qmap teacher is measured too (random weights cost the same).
"""

import contextlib
import gc
import os
import sys
import time

import mrlang as mr
import torch
import torch.nn.functional as F
from mrlang import _denoiser
from torch import nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CARD = DEVICE == "cuda"
HALF = torch.bfloat16


def sync():
    if CARD:
        torch.cuda.synchronize()


def measure(f, seconds=0.6, warm=2):
    """Median, least and most milliseconds of ``f``, and MiB it peaks at."""
    gc.collect()
    for _ in range(warm):
        f()
    sync()
    held = 0
    if CARD:
        torch.cuda.empty_cache()
        f()
        sync()
        held = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    times = []
    end = time.perf_counter() + seconds
    while len(times) < 3 or (time.perf_counter() < end and len(times) < 200):
        a = time.perf_counter()
        f()
        sync()
        times.append(1e3 * (time.perf_counter() - a))
    peak = (torch.cuda.max_memory_allocated() - held) / 2**20 if CARD else 0
    times.sort()
    return times[len(times) // 2], times[0], times[-1], peak


def show(name, f, **how):
    m, a, b, peak = measure(f, **how)
    print(f"{name:66s} {m:9.2f} ms ({a:.2f}-{b:.2f}) {peak:8.0f} MiB", flush=True)
    return m


def steps():
    """The fused norm against PyTorch's, and what convolutions cost beside it."""
    kinds = (torch.float32, torch.float16, HALF) if CARD else (torch.float32,)
    for c, n in ((64, 64), (256, 16)):
        for dtype in kinds:
            x = torch.randn(1, c, n, n, n, device=DEVICE, dtype=dtype)
            w = torch.ones(c, device=DEVICE)
            s = torch.randn(1, c, device=DEVICE)
            wide = s[..., None, None, None]
            what = f"{c} x {n}^3 {str(dtype)[6:]}"

            def plain(x):
                y = F.group_norm(x.float(), 32, w, w).to(dtype)
                return F.silu(y * (1 + wide).to(dtype) + wide.to(dtype))

            def fused(x):
                return mr.nets.group_norm_silu(x, 32, w, w, s, s)

            with torch.no_grad():
                show(f"norm, scale, shift, SiLU  PyTorch  {what}", lambda: plain(x))
                show(f"norm, scale, shift, SiLU  fused    {what}", lambda: fused(x))
            xg = x.clone().requires_grad_()
            g = torch.randn_like(x)
            for name, f in (("PyTorch", plain), ("fused  ", fused)):
                show(
                    f"  and its gradient        {name}  {what}",
                    lambda: torch.autograd.grad(f(xg), xg, g),
                )
            conv = nn.Conv3d(c, c, 3, padding=1).to(DEVICE, dtype)
            with torch.no_grad():
                show(f"convolution, 3 wide                {what}", lambda: conv(x))
                if CARD:
                    conv = conv.to(memory_format=torch.channels_last_3d)
                    y = x.to(memory_format=torch.channels_last_3d)
                    show(f"convolution, 3 wide, channels last {what}", lambda: conv(y))


class DRUNet(nn.Module):
    """The published 3-D complex DRUNet's shape (64 to 512 channels, 4 blocks)."""

    def __init__(self, widths=(64, 128, 256, 512), blocks=4):
        super().__init__()

        class Res(nn.Module):
            def __init__(self, c):
                super().__init__()
                self.a = nn.Conv3d(c, c, 3, padding=1, bias=False)
                self.b = nn.Conv3d(c, c, 3, padding=1, bias=False)

            def forward(self, x):
                return x + self.b(F.relu(self.a(x)))

        def many(c):
            return [Res(c) for _ in range(blocks)]

        pairs = list(zip(widths, widths[1:], strict=False))
        self.head = nn.Conv3d(3, widths[0], 3, padding=1, bias=False)
        self.down = nn.ModuleList(
            nn.Sequential(*many(a), nn.Conv3d(a, b, 2, stride=2, bias=False))
            for a, b in pairs
        )
        self.body = nn.Sequential(*many(widths[-1]))
        self.up = nn.ModuleList(
            nn.Sequential(nn.ConvTranspose3d(b, a, 2, stride=2, bias=False), *many(a))
            for a, b in reversed(pairs)
        )
        self.tail = nn.Conv3d(widths[0], 2, 3, padding=1, bias=False)

    def forward(self, x, sigma):
        level = sigma.reshape(-1, 1, 1, 1, 1).expand(-1, 1, *x.shape[2:])
        h = [self.head(torch.cat([x, level], 1))]
        for d in self.down:
            h.append(d(h[-1]))
        y = self.body(h[-1])
        for u in self.up:
            y = u(y + h.pop())
        return self.tail(y + h.pop())


class Teacher(nn.Module):
    """MRI2Qmap's network; the real and imaginary parts as two of its images."""

    def __init__(self):
        super().__init__()
        from mri2qmap.models import mri_patch_denoiser

        self.net = mri_patch_denoiser(64, use_fp16=False)

    def forward(self, x, sigma):
        n = x.shape[0]
        label = torch.zeros(2 * n, dtype=torch.long, device=x.device)
        y = x.reshape(2 * n, 1, *x.shape[2:])
        return (y - self.net(y, sigma.repeat_interleave(2), label)).reshape(x.shape)


def networks():
    yield "small UNet (8..64)", lambda: mr.nets.UNet(
        2, noise=True, widths=(8, 16, 32, 64), groups=4
    ), (32, 64)
    yield "student UNet (32..256)", lambda: mr.nets.UNet(2, noise=True), (16, 32, 64)
    yield "2-D UNet (32..256)", lambda: mr.nets.UNet(2, spatial=2, noise=True), (
        64,
        256,
    )
    yield "DRUNet (64..512)", DRUNet, (32, 64)
    if os.environ.get("MRI2QMAP"):
        sys.path.insert(0, os.environ["MRI2QMAP"])
        yield "MRI2Qmap teacher", Teacher, (32, 64)


def nets():
    """One pass of a network: fused or not, precision, and CUDA graphs."""
    for name, make, patches in networks():
        try:
            net = make()
        except ImportError as error:
            print(f"{name}: skipped, {error}")
            continue
        spatial = 2 if name.startswith("2-D") else 3
        for patch in patches:
            for batch in (1, 4):
                x = torch.randn(
                    batch, *(patch,) * spatial, dtype=torch.complex64, device=DEVICE
                )
                what = f"{name}, {batch} x {patch}^{spatial}"
                ways = {
                    "bfloat16, fused": {},
                    "bfloat16, fused, graph": {"graphs": True},
                }
                if batch == 1 or patch <= 32:
                    ways["bfloat16"] = {"fuse": False}
                if batch == 1:
                    ways["float16, fused"] = {"dtype": torch.float16}
                    ways["float32"] = {"fuse": False, "dtype": None}
                for way, options in ways.items():
                    options = {"dtype": HALF if CARD else None, **options}
                    D = mr.Denoiser(
                        net,
                        patch,
                        spatial=spatial,
                        batch=batch,
                        randshift=False,
                        **options,
                    )
                    try:
                        with torch.no_grad():
                            one_pass(D, x, f"{what}  {way}")
                    except torch.OutOfMemoryError:
                        print(f"{what}  {way}: does not fit", flush=True)
                    del D
                    if CARD:
                        torch.cuda.empty_cache()
        del net


def one_pass(D, x, what):
    """A pass as ``Denoiser`` does it, without the patches around it."""
    net = D._on_device(training=False)
    graph = None
    if D.graphs:
        if not CARD:
            return
        graph = net = _denoiser._Graphed(net)
    sigma = torch.full((x.shape[0],), 0.1, device=x.device)
    scaling = _denoiser._Scaling(None, x, 0).of(range(x.shape[0]), x.device)

    def run():
        return D._pass(net, x, scaling, sigma, {})

    before = 0
    if graph:
        run()
        sync()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_reserved()
        a = time.perf_counter()
        run()
        sync()
        made = 1e3 * (time.perf_counter() - a)
        held = (torch.cuda.memory_reserved() - before) / 2**20
    show(what, run)
    if graph:
        print(
            f"    recording the graph: {made:.0f} ms, it holds {held:.0f} MiB",
            flush=True,
        )


def volume():
    """A whole volume from host memory, as in one iteration of a solver."""
    n = 192 if CARD else 64
    x = torch.randn(n, n, n, dtype=torch.complex64)
    net = mr.nets.UNet(2, noise=True)
    for what, options in (
        ("planned", {}),
        ("1 patch per pass", {"batch": 1}),
        ("4 patches per pass", {"batch": 4}),
        ("planned, graphs", {"graphs": True}),
        ("patches of 32, 1 per pass", {"patch": 32, "batch": 1}),
        (
            "patches of 32, 1 per pass, graphs",
            {"patch": 32, "batch": 1, "graphs": True},
        ),
        ("patches of 32, planned", {"patch": 32}),
        ("not fused", {"fuse": False}),
    ):
        D = mr.Denoiser(net, **options)
        with torch.no_grad():
            show(
                f"{n}^3 complex from the host, student UNet, {what}",
                lambda: D(x, 0.1),
                warm=1,
                seconds=1.0,
            )
        if what.endswith("planned"):
            print(D.plan(x))


def train():
    """The gradient through a denoiser of a volume."""
    n = 128 if CARD else 32
    x = torch.randn(n, n, n, dtype=torch.complex64)
    for fuse in (True, False):
        for again in (True, False):
            net = mr.nets.UNet(2, noise=True)
            D = mr.Denoiser(net, 64 if CARD else 16, fuse=fuse, recompute=again)

            def run():
                D(x, 0.1).abs().square().sum().backward()

            what = "again for the gradient" if again else "recorded"
            try:
                show(
                    f"{n}^3, forward and backward, {'fused' if fuse else 'not fused'}, patches {what}",
                    run,
                    warm=1,
                )
            except torch.OutOfMemoryError:
                print(f"{n}^3, {fuse=}, {what}: does not fit", flush=True)
            del D, net
            if CARD:
                torch.cuda.empty_cache()


def solver():
    """Whether the solver loops would gain from CUDA graphs."""
    if not CARD:
        return
    for shape, coils in (
        ((64, 64), 8),
        ((128, 128), 8),
        ((256, 256), 8),
        ((64, 64, 64), 8),
    ):
        maps = torch.randn(coils, *shape, dtype=torch.complex64, device=DEVICE)
        A = mr.Sense(
            maps / maps.abs().square().sum(0).sqrt(),
            mask=torch.rand(shape, device=DEVICE) > 0.6,
        )
        b = torch.randn(shape, dtype=torch.complex64, device=DEVICE)
        prior = mr.priors.TotalVariation((-2, -1), 0.01)
        for name, run in (
            ("cg, 10 steps", lambda: mr.cg(A.N, b, lam=0.1, iters=10, tol=0)),
            (
                "admm, 10 steps, TV",
                lambda: mr.admm(A.N, b, prior, iters=10, cg_iters=5, cg_tol=0),
            ),
        ):
            with torch.no_grad():
                what = f"{name}, {coils} x {'x'.join(map(str, shape))}"
                show(what, run, seconds=0.3)
                want = run().clone()
                try:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        out = run()
                    show(f"  from a CUDA graph, {what}", graph.replay, seconds=0.3)
                    print(
                        f"    differs by {float((out - want).norm() / want.norm()):.1e}",
                        flush=True,
                    )
                except Exception as error:  # a finding too
                    print(
                        f"  no CUDA graph: {type(error).__name__}: {str(error)[:200]}",
                        flush=True,
                    )
                    with contextlib.suppress(Exception):
                        sync()


if __name__ == "__main__":
    print(torch.__version__, torch.cuda.get_device_name() if CARD else "CPU")
    chosen = sys.argv[1:] or ["steps", "nets", "volume", "train", "solver"]
    for part in chosen:
        print(f"--- {part}", flush=True)
        start = time.perf_counter()
        globals()[part]()
        print(f"--- {part}: {time.perf_counter() - start:.0f} s")
