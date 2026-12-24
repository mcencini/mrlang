# ruff: noqa: B023, E402, E501, F821, UP038
"""Denoisers on a card: fused norms, precision, CUDA graphs, volumes, training.

    PYTHONPATH=. python tests/bench_denoiser.py [steps] [nets] [volume] [train] [learned]
        [--budget 8G]

``--budget``: as on a card with that much memory: what mrlang plans with, and where
PyTorch stops.
Every line has the time (median, and the range), the peak of PyTorch's memory above
what was held before, and all it had taken from the card at that peak: weights, inputs
and CUDA graphs that are kept included.  With MRI2QMAP naming a checkout's ``src``, the
MRI2Qmap teacher is measured too (random weights cost the same).
"""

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
    """Median, least and most milliseconds of ``f``, the MiB it peaks at above what was
    held, and the MiB taken from the card in all."""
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
    taken = torch.cuda.max_memory_reserved() / 2**20 if CARD else 0
    times.sort()
    return times[len(times) // 2], times[0], times[-1], peak, taken


def show(name, f, **how):
    m, a, b, peak, taken = measure(f, **how)
    print(
        f"{name:66s} {m:9.2f} ms ({a:.2f}-{b:.2f}) {peak:8.0f} MiB, {taken:.0f} in all",
        flush=True,
    )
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
    yield (
        "small UNet (8..64)",
        lambda: mr.nets.UNet(2, noise=True, widths=(8, 16, 32, 64), groups=4),
        (32, 64),
    )
    yield "student UNet (32..256)", lambda: mr.nets.UNet(2, noise=True), (16, 32, 64)
    yield (
        "2-D UNet (32..256)",
        lambda: mr.nets.UNet(2, spatial=2, noise=True),
        (
            64,
            256,
        ),
    )
    yield "DRUNet (64..512)", mr.nets.DRUNet, (32, 64)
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
                ways["bfloat16, fused, channels last"] = {"channels_last": True}
                for way, options in ways.items():
                    options = {
                        "dtype": HALF if CARD else None,
                        "graphs": False,
                        **options,
                    }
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
        ("4 patches per pass", {"batch": 4}),
        ("patches of 32, planned", {"patch": 32}),
        ("patches of 32, no graphs", {"patch": 32, "graphs": False}),
        ("patches of 16, planned", {"patch": 16}),
        ("patches of 16, no graphs", {"patch": 16, "graphs": False}),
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
    slices = torch.randn(1, 256, 256, dtype=torch.complex64, device=DEVICE)
    net = mr.nets.UNet(2, spatial=2, noise=True)
    for what, options in (("planned", {}), ("no graphs", {"graphs": False})):
        D = mr.Denoiser(net, None, spatial=2, **options)
        with torch.no_grad():
            show(
                f"one 256^2 image on the card, 2-D UNet, {what}",
                lambda: D(slices, 0.1),
                warm=40,
            )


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


def learned():
    """The two networks with published MRI weights, on one volume."""
    n = 192 if CARD else 48
    x = torch.randn(n, n, n, dtype=torch.complex64) * 0.1
    net = mr.nets.WCRR.pretrained()
    before = mr.nets.WCRR.pretrained()  # the whole volume, PyTorch's convolutions
    before._compiled, before.planes = lambda x: False, lambda *_: n
    old = mr.priors.SmoothPrior(before, 0.01, 0.03, device=DEVICE)
    prior = mr.priors.SmoothPrior(net, 0.01, 0.03, device=DEVICE)
    with torch.no_grad():
        show(f"{n}^3 from the host, WCRR, energy and gradient", lambda: prior._both(x))
        what = f"{n}^3 from the host, WCRR, whole, PyTorch's convolutions"
        try:
            show(what, lambda: old._both(x))
            (e, g), (e2, g2) = prior._both(x), old._both(x)
            print(
                f"    apart: gradient {float((g - g2).norm() / g2.norm()):.1e}, "
                f"energy {float(e / e2 - 1):.1e}"
            )
        except torch.OutOfMemoryError:
            print(f"{what}: does not fit", flush=True)
        near = x.to(DEVICE)
        show(f"{n}^3 on the card, WCRR, energy and gradient", lambda: prior._both(near))

        def denoise():
            return mr.nmapg(lambda v: v.clone(), near, prior, iters=10, tol=0)

        show(f"{n}^3 on the card, WCRR, 10 iterations of nmapg", denoise, warm=1)
        if CARD:
            D = mr.Denoiser(mr.nets.DRUNet(2))
            show(f"{n}^3 from the host, DRUNet, once", lambda: D(x, 0.03), warm=1)


def wcrr():
    """A training step through WCRR: loss and gradients of its gradient."""
    from mrlang._wcrr import _Job

    n = 192 if CARD else 64
    for home in ("cpu", DEVICE) if CARD else ("cpu",):
        x = (0.1 * torch.randn(n, n, n, dtype=torch.complex64)).to(home)
        for what, learned, asked in (
            ("image", False, True),
            ("weights", True, False),
            ("image and weights", True, True),
        ):
            net = mr.nets.WCRR.pretrained().to(DEVICE).requires_grad_(learned)
            prior = mr.priors.SmoothPrior(net, 0.01, 0.03, device=DEVICE)
            y = x.clone().requires_grad_(asked)

            def whole(y):
                job = _Job(net, y[None], 0.03, False, True, 1.0, DEVICE)
                given = *net._levels(net.beta, 0.03), *net._weights()
                return 0.01 * job.whole(y[None], *given)[1][0]

            def step(f):
                f(y).abs().square().sum().backward()

            name = f"{n}^3 on {home}, WCRR, forward and back to the {what}"
            show(f"{name}, by planes", lambda: step(prior.gradient), warm=1)
            try:
                show(f"{name}, all at once", lambda: step(whole), warm=1)
            except torch.OutOfMemoryError:
                print(f"{name}, all at once: does not fit", flush=True)
            if CARD:
                torch.cuda.empty_cache()


if __name__ == "__main__":
    print(torch.__version__, torch.cuda.get_device_name() if CARD else "CPU")
    chosen = sys.argv[1:]
    if "--budget" in chosen:
        at = chosen.index("--budget")
        room = float(chosen[at + 1].rstrip("G")) * 2**30
        del chosen[at : at + 2]
        planned = mr.memory(budget=int(0.8 * room))  # until the end: kept by name
        planned.__enter__()
        if CARD:
            whole = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(room / whole, 1.0))
        print(f"as with {room / 2**30:.0f} GiB")
    chosen = chosen or ["steps", "nets", "volume", "train", "learned", "wcrr"]
    for part in chosen:
        print(f"--- {part}", flush=True)
        start = time.perf_counter()
        globals()[part]()
        print(f"--- {part}: {time.perf_counter() - start:.0f} s")
