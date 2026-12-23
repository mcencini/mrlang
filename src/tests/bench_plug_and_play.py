"""A whole plug-and-play reconstruction, encoding and denoiser together, at the size
of mri2qmap-bartorch's experiment on Deli-CS:

    python src/tests/bench_plug_and_play.py cuda case=delics models=DIR
        [sampling=grid] [maps=24] [batch=3|auto] [loop=experiment|admm|passes]
        [card=8G] [data=DIR]
    python src/tests/bench_plug_and_play.py cpu n=32 coils=2 patch=16  # a small one

The encoding is that of ``bench_tolerance.py`` (256^3, 6 virtual coils, rank 4, 500
frames of 6 spirals).  As in ``_algorithm1`` of its src/mri2qmap/recon.py: 10 steps of
conjugate gradients, then 8 rounds of one denoiser call and 3 steps, 34 steps in all;
the volumes of the outer loop stay in host memory.  The denoiser takes three weighted
images in patches of 64^3 on a grid shifted at random, the three of a patch in one pass.

``models=`` is the folder src/mri2qmap/models, whose network it is, with random weights,
which cost the same; without it a small UNet of ``mr.nets`` stands in, to try the
program.  The experiment's dictionary projection is not part of mrlang: here a fixed
matrix makes the weighted images from the coefficients and takes their change back, so
images mean nothing.

``sampling=grid`` moves every sample to the nearest place of the image's own grid, where
iGROG would put it, which the experiment did with its data: the normal operator then
takes one set of transforms in place of eight.  What gridding costs is not in it.
``maps=24`` keeps the coils as k-space kernels of that size, as the experiment does, in
place of the maps.  ``loop=admm`` is ``mr.admm`` with the same counts instead.
``loop=passes`` is the network alone: the time of a patch in passes of several sizes, and
which of PyTorch's operations take it.

Peak: of the whole card, read from the driver while each stage runs.
"""

import contextlib
import importlib
import pathlib
import sys
import threading
import time
import types

import mrlang as mr
import torch
from bench_tolerance import LEVELS, delics, device, given, prepared, problem
from mrlang import _denoiser, _stream

CARD = device == "cuda"
CONTRASTS = 3


class Stages:
    """Seconds and the highest use of the whole card, for every kind of stage."""

    def __init__(self) -> None:
        self.seconds, self.highest, self.counted, self.now = {}, {}, {}, None
        self.held = {}  # when a stage starts
        self.done = threading.Event()
        self.base = self.used()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        if CARD:
            self.thread.start()

    @staticmethod
    def used() -> float:
        if not CARD:
            return 0.0
        free, whole = torch.cuda.mem_get_info()
        return (whole - free) / 2**20 - REST

    def watch(self) -> None:
        while not self.done.wait(1e-3):
            name = self.now
            if name is not None:
                self.highest[name] = max(self.highest.get(name, 0.0), self.used())

    @contextlib.contextmanager
    def __call__(self, name: str):
        if CARD:
            torch.cuda.synchronize()
            _denoiser._count_afresh(torch.device("cuda", 0))
            self.held.setdefault(name, []).append(self.used())
        self.now, start = name, time.perf_counter()
        yield
        if CARD:
            torch.cuda.synchronize()
            peak = (torch.cuda.max_memory_allocated() - TAKEN) / 2**20
            self.counted[name] = max(self.counted.get(name, 0.0), peak)
            self.highest[name] = max(self.highest.get(name, 0.0), self.used())
        self.now = None
        self.seconds.setdefault(name, []).append(time.perf_counter() - start)

    def stop(self) -> None:
        """Before Python ends: a thread still in the driver then aborts it."""
        self.done.set()
        if self.thread.is_alive():
            self.thread.join()

    def report(self) -> None:
        print(
            "| stage | calls | s | first, s | held before | card MiB | PyTorch's MiB |"
        )
        print("|---" * 7 + "|")
        for name, each in self.seconds.items():
            card, counted = self.highest.get(name, 0), self.counted.get(name, 0)
            held = max(self.held.get(name, [0]))
            print(f"| {name} | {len(each)} | {sum(each):.2f} | {each[0]:.2f} | {held:.0f} | {card:.0f} | {counted:.0f} |")  # fmt: skip # noqa: E501
        total = sum(sum(each) for each in self.seconds.values())
        highest = max(self.highest.values(), default=0)
        print(f"| all | | {total:.2f} | | | {highest:.0f} | {max(self.counted.values(), default=0):.0f} |")  # fmt: skip # noqa: E501
        print(f"card before the first stage: {self.base:.0f} MiB")


class Residual(torch.nn.Module):
    """The network predicts the noise; it is told the level and the contrast."""

    def __init__(self, net) -> None:
        super().__init__()
        self.net = net

    def forward(self, x, sigma, y):
        return x - self.net(x, sigma, y).to(x.dtype)


def network():
    """The network, how many channels it takes, and what else it is called with."""
    patch = int(given.get("patch", 64))
    if "models" not in given:
        return mr.nets.UNet(CONTRASTS, noise=True), 1, {}
    # Its folder alone, without the package around it, which needs more.
    package = types.ModuleType("teacher")
    package.__path__ = [str(pathlib.Path(given["models"]).resolve())]
    sys.modules["teacher"] = package
    sys.modules["bartorch"] = None  # its fused norms, or mrlang's would not be measured
    make = importlib.import_module("teacher.unet").UNetModel
    net = make(  # as mri_patch_denoiser in models/__init__.py
        dims=3,
        num_classes=CONTRASTS,
        image_size=patch,
        in_channels=1,
        out_channels=1,
        model_channels=64,
        channel_mult=(1, 2, 4, 8, 8) if patch >= 64 else (1, 2),
        num_res_blocks=2,
        attention_resolutions=(4, 8),
        num_heads=4,
        use_scale_shift_norm=True,
    )
    return Residual(net), 0, {"y": torch.arange(CONTRASTS)}


def denoiser():
    net, channels, also = network()
    batch = given.get("batch", "auto")
    D = mr.Denoiser(
        net.eval().requires_grad_(False),
        int(given.get("patch", 64)),
        channels=channels,
        scale="peak",
        device=device,
        batch=batch if batch == "auto" else int(batch),
    )
    return D, lambda images, level: D(images, level, **also)


def encoding():
    """The operator and its samples."""
    x = y = None
    if "data" in given:
        maps, traj, basis, weights, y = prepared(given["data"])
    else:
        maps, traj, basis, weights, x = problem()
    traj, basis = traj.to(device).contiguous(), basis.to(device).contiguous()
    weights = None if weights is None else weights.to(device).contiguous()
    shape = (len(basis), *maps.shape[1:])
    if "maps" in given:
        C = mr.CoilKernels(mr.coil_kernels(maps, int(given["maps"])).to(device), shape)
    else:
        C = mr.Coils(maps.to(device).contiguous(), shape)
    how = {"weights": weights, "basis": basis}
    if given.get("sampling") == "grid":
        size = torch.tensor(maps.shape[1:], device=device)
        at = (traj + size // 2).round().long().clamp_(min=0)
        F = mr.FFT(C.oshape, axes=(-3, -2, -1))
        A = mr.Sampled(torch.minimum(at, size - 1), C.oshape, ndim=3, **how) @ F @ C
    else:
        A = mr.NUFFT(traj, C.oshape, **how) @ C
    return A, A(x.to(device)) if y is None else y.to(device).contiguous()


def weights_of_contrasts(rank: int):
    """What makes weighted images of coefficients, and takes them back."""
    torch.manual_seed(0)
    W = torch.linalg.qr(torch.randn(rank, CONTRASTS, dtype=torch.float64))[0].T
    return W.float()


def images_of(W, x):
    return torch.einsum("wc,czyx->wzyx", W, x.real)


def take_back(W, x, change):
    """Adds to the coefficients what the images have changed by."""
    x.real.add_(torch.einsum("wc,wzyx->czyx", W, change))
    return x


def experiment(stages, N, b, diagonal, D, W):
    """``_algorithm1``, with the matrix in place of the dictionary."""
    how = {"tol": 0.0, "device": device}
    with stages("conjugate gradients"):
        x = mr.cg(N, b, iters=10, **how)
    z, u = x.clone(), torch.zeros_like(x)
    for level in LEVELS:
        rho = 0.05 * diagonal / level**2
        with stages("outer loop"):
            torch.add(x, u, out=z)
            images = images_of(W, z)
        with stages("denoiser"):
            made = D(images, level)
        with stages("outer loop"):
            z = take_back(W, z, made.sub_(images))
            del images, made
            rhs = torch.sub(z, u).mul_(rho).add_(b)
        with stages("conjugate gradients"):
            x = mr.cg(N, rhs, lam=rho, x0=x, iters=3, **how)
        with stages("outer loop"):
            u.add_(x).sub_(z)
    return x


def with_admm(stages, N, b, diagonal, D, W):
    """The same counts through ``mr.admm``, whose stages cannot be told apart, except
    for the denoiser's share."""
    b = b.to(device)
    spent = []

    def prior(v, level):
        if CARD:
            torch.cuda.synchronize()
        start = time.perf_counter()
        images = images_of(W.to(v.device), v)
        made = D(images, level)
        out = take_back(W.to(v.device), v.clone(), made.sub_(images))
        if CARD:
            torch.cuda.synchronize()
        spent.append(time.perf_counter() - start)
        return out

    rho = [0.05 * diagonal / level**2 for level in LEVELS]
    with stages("admm"):
        x = mr.cg(N, b, iters=10, tol=0.0)
        prior = mr.priors.ImplicitPrior(prior, sigma=LEVELS)
        x = mr.admm(N, b, prior, rho=rho, iters=len(LEVELS), cg_iters=3, cg_tol=0.0, alpha=1.0, x0=x)  # fmt: skip # noqa: E501
    print(f"of which denoiser: {sum(spent):.2f} s in {len(spent)} calls")
    return x


def passes() -> None:
    """The network by itself, on patches that are on the card."""
    net, channels, also = network()
    net = net.eval().requires_grad_(False)
    patch = int(given.get("patch", 64))
    count = int(given.get("count", 24))
    x = torch.randn(count, *(CONTRASTS,) * channels, *(patch,) * 3, device=device)
    if not channels:
        also = {"y": torch.arange(count) % CONTRASTS}

    def made(batch, **how):
        D = mr.Denoiser(net, None, channels=channels, device=device, batch=batch, **how)
        D(x, 0.1, **also)
        return D

    print("| patches a pass | from a graph | channels last | ms a patch | MiB more |")
    print("|---" * 5 + "|")
    for batch in (1, 2, 3, 4, 6, 8):
        for graphs, last in ((False, False), (True, False), (False, True)):
            if CARD:
                torch.cuda.empty_cache()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            try:
                D = made(batch, graphs=graphs, channels_last=last)
            except torch.OutOfMemoryError:
                continue
            best = float("inf")
            for _ in range(3):
                start = time.perf_counter()
                float(D(x, 0.1, **also).sum())
                best = min(best, time.perf_counter() - start)
            more = (torch.cuda.max_memory_allocated() - before) / 2**20 if CARD else 0
            print(f"| {batch} | {graphs} | {last} | {1e3 * best / count:.1f} | {more:.0f} |", flush=True)  # fmt: skip # noqa: E501
            del D
    from torch.profiler import ProfilerActivity, profile

    D = made(CONTRASTS, graphs=False, channels_last=False)
    kinds = [ProfilerActivity.CPU] + [ProfilerActivity.CUDA] * CARD
    with profile(activities=kinds, record_shapes=True) as seen:
        D(x, 0.1, **also)
    by = "self_device_time_total" if CARD else "self_cpu_time_total"
    how = {"sort_by": by, "max_name_column_width": 40}
    print(seen.key_averages().table(row_limit=25, **how))
    shapes = seen.key_averages(group_by_input_shape=True)
    print(shapes.table(row_limit=30, max_shapes_column_width=90, **how))


def main() -> None:
    if given.get("loop") == "passes":
        with torch.no_grad():
            return passes()
    stages = Stages()
    try:
        run(stages)
    finally:
        stages.stop()


def run(stages) -> None:
    A, y = encoding()
    stages.base = stages.used()
    with stages("A^H y"):
        b = A.H(y).cpu()
    del y
    if CARD:
        torch.cuda.empty_cache()
    with stages("Toeplitz function"):
        N = A.N
        v = torch.randn_like(b).sgn().to(device)
        diagonal = float(torch.vdot(v.ravel(), N(v).ravel()).real / v.norm() ** 2)
        del v
    D, call = denoiser()
    W = weights_of_contrasts(b.shape[0])
    loop = with_admm if given.get("loop") == "admm" else experiment
    with torch.no_grad():
        x = loop(stages, N, b, diagonal, call, W)
    stages.report()
    print(f"norm of the image {float(x.norm()):.6g}")
    like = torch.empty(CONTRASTS, *b.shape[1:])
    print(D.plan(like))


TAKEN, REST = 0, 0.0
if __name__ == "__main__":
    if CARD:
        torch.zeros(1, device=device)
        free, whole = torch.cuda.mem_get_info()
        # What other processes hold is not ours; the context of this one is.
        if "card" in given:  # as on a smaller card: the rest of this one is taken
            TAKEN = whole - _stream._bytes(given["card"])
            fill = torch.empty(TAKEN, dtype=torch.uint8, device=device)
            REST = TAKEN / 2**20
        print(torch.__version__, torch.cuda.get_device_name(), " ".join(sys.argv[1:]))
    assert delics or not CARD or "n" in given, "case=delics, or a size"
    main()
