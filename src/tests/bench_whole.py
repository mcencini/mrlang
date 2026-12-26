"""One training step of an unrolled network at rank 4, stage by stage: how long the
encodings' solves and the denoiser take forward and backward, and what is held then.

    python src/tests/bench_whole.py [cpu|cuda] [shape=96x96x96] [enc=cartesian|radial]
        [coils=6] [rank=4] [maps=24] [iters=4] [cg=10] [patch=32] [batch=N] [memory=8G]
        [card=8G] [repeats=2] [summary=1] [schedule="lines/2, one slot"]
        [how=unrolled|deq|pnp] [anderson=0] [net=unet|drunet|wcrr] [held=1]
        [rule=each|all] [profile=1] [tol=auto|1e-3] [precond=none]
        [graphs=0|1] [trace=1] [shapes=40] [doubled=0] [last=0|1]
        [ready=0] [planes=16]

``enc=cartesian``: phase encodes drawn for every frame, solved with a temporal basis
(``shape=32x432x496`` is a 3-D EPI volume); ``radial``: ``bench_tolerance.py``'s case, a
cube.  ``maps=24`` gives the coils as k-space kernels of that size, ``maps=0`` whole
maps.  The network is ``mr.nets.UNet`` on all coefficients together, in bfloat16, or
``DRUNet`` or the published ``WCRR`` on each by itself.

``held=1`` lists the arrays at the card's peak and the lines that made them.
``rule=each``: a headroom that every plan takes of what it finds free, as it was;
``all``: of the whole, as in ``runtime/common/budget.h``.

``profile=1``: one more step at the end, and where its time goes: convolutions, norms,
copies, our kernels, and the card idle; ``shapes=40`` with it: by the sizes of the
arrays, the 40 longest.  ``doubled=0``: a grid that a network doubles is always made;
``ready=0``: weights are cast in every pass.  ``planes=16``: so many go through WCRR
together for the gradient of its weights.

``how=deq``: ``mr.FixedPoint``, ``iters`` steps forward and as many backward, whatever
they still move; ``how=pnp``: ``mr.admm`` with the network as its prior, no gradient.

Memory is above what was in use before the step, so without the operator, ``b`` and
the network; what these take is printed.  An image is all coefficients.
"""

import contextlib
import gc
import math
import sys
import time

if "shape" in (given := dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)):
    SHAPE = tuple(int(v) for v in given["shape"].split("x"))
else:
    SHAPE = (96, 96, 96)
sys.argv.append(f"n={SHAPE[-1]}")

import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from bench_iteration import CARD, MIB, Meter  # noqa: E402
from bench_tolerance import problem  # noqa: E402
from card_memory import Held, Taken  # noqa: E402
from mrlang import (  # noqa: E402
    _denoiser,
    _native,
    _networks,
    _runtime,
    _schedules,
    _stream,
    _wcrr,
)
from mrlang._stream import _bytes  # noqa: E402
from where_time_goes import Where  # noqa: E402

device = "cuda" if CARD else "cpu"
coils, rank, size, iters, cg, patch = (
    int(given.get(name, value))
    for name, value in dict(coils=6, rank=4, maps=24, iters=4, cg=10, patch=32).items()
)


def encoding():
    """The normal operator, a right side for it, and the image."""
    if given.get("enc") == "radial":
        maps, traj, basis, weights, x = problem()
        how = {"traj": traj.to(device), "basis": basis.to(device)}
        if weights is not None:
            how["weights"] = weights.to(device)
        if given.get("compress") == "1":
            how["compress"] = True
    else:
        g = torch.Generator().manual_seed(0)
        axes = [torch.linspace(-1, 1, m) for m in SHAPE]
        z, y, r = torch.meshgrid(*axes, indexing="ij")
        maps = torch.empty(coils, *SHAPE, dtype=torch.complex64)
        for c in range(coils):
            a = 2 * math.pi * c / coils
            far = z**2 / 2 + (y - math.sin(a)) ** 2 + (r - math.cos(a)) ** 2
            maps[c] = torch.polar((-far / 1.5).exp(), y * math.cos(a) + r)
        maps /= maps.abs().square().sum(0).sqrt()
        t = torch.arange(1, 49) / 32
        decays = torch.stack([(-t / s).exp() for s in torch.linspace(0.05, 1.5, 32)])
        basis = torch.linalg.svd(decays, full_matrices=False)[2][:rank].contiguous()
        x = torch.zeros(rank, *SHAPE, dtype=torch.complex64)
        for c in range(rank):
            x[c] += (z**2 + y**2 + r**2 < (0.9 - 0.2 * c) ** 2) * (1 - 0.2 * c)
        keep = torch.rand(48, *SHAPE[:2], 1, generator=g) < 0.15
        how = {"mask": keep.float().to(device), "basis": basis.to(device)}
    if size:
        most = tuple(min(size, m) for m in x.shape[1:])
        A = mr.Sense(maps.to(device), kernels=most, **how)
    else:
        A = mr.Sense(maps.to(device), **how)
    x = x.to(device)
    N = A.N
    b = N(x)
    return N, b, x


class Stages:
    """The time, the highest use and what is held at the start of every stage."""

    def __init__(self, meter) -> None:
        self.meter, self.rows, self.inside = meter, {}, False

    def around(self, run, name):
        def timed(*given, **more):
            if self.inside:
                return run(*given, **more)
            stage = name(*given)
            _, held = self.meter.cut()
            start, self.inside = time.perf_counter(), True
            try:
                return run(*given, **more)
            finally:
                if CARD:
                    torch.cuda.synchronize()
                took, self.inside = time.perf_counter() - start, False
                high, _ = self.meter.cut()
                self.rows.setdefault(stage, []).append((took, held, high))

        return timed


def asked_for(label: str) -> None:
    """The normal operator's schedule of that label (``_schedules.Schedule``), whatever
    the memory rule says, so that schedules can be timed under one budget."""
    ours = _schedules.best

    def best(found, budget, *image):
        own = ours(found, budget, *image)
        print(f"budget {budget / MIB:.0f} MiB, own choice: {own.label}")
        return next((s for s in found if s.label == label), None) or own

    _schedules.best = best


def normal(N, x, meter) -> None:
    """The time and memory of the normal operator alone."""
    _, held = meter.cut()
    for _ in range(3):  # the first applications set things up
        N(x)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(5):
        N(x)
    torch.cuda.synchronize()
    took = (time.perf_counter() - start) / 5
    high, _ = meter.cut()
    beside = f"{high - held:.0f} MiB beside {held:.0f}"
    print(f"the normal alone: {1e3 * took:.0f} ms, {beside}")


def summary(N, meter) -> None:
    """What a card holds before the step: tensors, PyTorch's pool, and the rest."""
    used, pool = torch.cuda.memory_allocated() / MIB, torch.cuda.memory_reserved() / MIB
    print(f"in use {meter.now():.0f} MiB: tensors {used:.0f}, pool {pool:.0f}")
    gc.collect()
    kept = {}
    for t in gc.get_objects():
        if type(t) is torch.Tensor and t.is_cuda:
            kept[t.untyped_storage().data_ptr()] = t
    for t in sorted(kept.values(), key=lambda t: -t.untyped_storage().nbytes())[:12]:
        size = t.untyped_storage().nbytes() / MIB
        print(f"  {size:.0f} MiB {tuple(t.shape)} {t.dtype}")
    _runtime.release_scratch()
    torch.cuda.empty_cache()
    print(f"without the kernels' scratch {meter.now():.0f} MiB")
    print(N.plan(torch.device("cuda", 0)))


def network():
    """The network to train and its prior.  WCRR sees a coefficient at a time, whole."""
    torch.manual_seed(0)
    kind = given.get("net", "unet")
    if kind == "wcrr":
        net = mr.nets.WCRR.pretrained().to(device).requires_grad_(True)
        return net, mr.priors.SmoothPrior(net, 1e-3, sigma=0.05)
    how = {"batch": int(given["batch"])} if "batch" in given else {}
    how |= {"graphs": given["graphs"] == "1"} if "graphs" in given else {}
    how |= {"channels_last": given["last"] == "1"} if "last" in given else {}
    how |= {"device": device, "dtype": torch.bfloat16, "randshift": False}
    if kind == "drunet":  # each coefficient by itself
        net, how["channels"], level = mr.nets.DRUNet(2).to(device), 0, 0.05
    else:
        net, how["channels"], level = mr.nets.UNet(2 * rank).to(device), 1, None
    D = mr.Denoiser(net, patch, scale=None, **how)
    return net, mr.priors.ImplicitPrior(D, sigma=level)


def traced() -> None:
    """Prints what the denoiser times and what it decides by that, and every call."""
    judge, run = _denoiser._Pace._judge, _denoiser._Job.run

    def judged(pace, rate):
        was, load = pace.now, pace.load()
        changed = judge(pace, rate)
        recording, best = f"{1e3 * pace.recording:.0f} ms", pace.best
        print(f"  {was}: {rate:.0f} patches/s, recording {recording}; best {best}")
        print(f"    {load}; next {pace.now}, left {pace.kinds}", flush=True)
        return changed

    def called(job, out):
        start = time.perf_counter()
        run(job, out)
        took, now = time.perf_counter() - start, job.pace and job.pace.now
        print(f"  {len(job.units)} patches in {1e3 * took:.0f} ms, {now}", flush=True)

    _denoiser._Pace._judge, _denoiser._Job.run = judged, called


def paces(prior):
    return getattr(getattr(prior, "denoiser", None), "_pace", {}).values()


@contextlib.contextmanager
def showing(held: bool):
    """Prints what the card holds at its peak, or where it was too small."""
    if not held:
        yield
        return
    record = Held()
    try:
        with record:
            yield
    finally:
        print(record, flush=True)


def main() -> None:
    rest = None
    if "card" in given:
        whole = torch.cuda.mem_get_info()[1]
        room = whole - _bytes(given["card"])
        rest = Taken(room)
    if "rule" in given:

        def allowed(free, own, settings):
            share = settings.headroom
            most = free * (1.0 - share)
            if given["rule"] == "all":
                most = min(most, max(free - share * (free + own), free / 2))
            return min(int(most), settings.budget or int(most))

        _stream._allowed = allowed
    if "schedule" in given:
        asked_for(given["schedule"])
    meter = Meter()
    if CARD:  # not in any other number here
        ours = meter.base - (0 if rest is None else rest.size / MIB)
        print(f"CUDA's own memory: {ours:.0f} MiB")
    N, b, x = encoding()
    net, prior = network()
    if "trace" in given:
        traced()
    if given.get("doubled") == "0":
        _networks._doubles = lambda *_, **__: False
    if given.get("ready") == "0":
        _networks._Ready.of = staticmethod(lambda _weight: None)
    kind = given.get("how", "unrolled")
    tol = {"deq": 1e-5}.get(kind, 0.0)
    if "tol" in given:  # "auto": what a user gets who asks for nothing
        tol = None if given["tol"] == "auto" else float(given["tol"])
    block = mr.ADMMBlock(prior, rho=0.5, alpha=1.0, cg_iters=cg, cg_tol=tol)
    if given.get("precond") == "none":
        block._auto = False
    if kind == "deq":
        mix = int(given.get("anderson", 0))
        model = mr.FixedPoint(block, iters, tol=0.0, backward_tol=1e-3, anderson=mix)
    elif kind == "pnp":

        def model(N, b):
            again = dict(rho=0.5, alpha=1.0, iters=iters, cg_iters=cg, cg_tol=0.0)
            with torch.no_grad():
                return mr.admm(N, b, prior, **again)

    else:
        model = mr.Unrolled(block, iters, memory=given.get("memory"))
    image = b.numel() * 8 / MIB
    stages = Stages(meter)
    _native._launch = stages.around(_native._launch, lambda name, *_: f"{name} {way[0]}")  # fmt: skip # noqa: E501
    if "planes" in given:
        ours, count = _wcrr._Job._step, int(given["planes"])
        _wcrr._Job._step = lambda job, images=1, waiting=None: (
            count if images == 4 else ours(job, images, waiting)
        )
    for name in ("forward", "backward"):
        run = getattr(_denoiser._Patched, name)
        run = stages.around(run, lambda *_: f"denoiser {way[0]}")
        setattr(_denoiser._Patched, name, staticmethod(run))
    # Of WCRR's proximal step: gradients, second derivatives, those of the weights.
    for name, what in (
        ("run", "gradient"),
        ("bent", "curvature"),
        ("_weights", "weights"),
    ):
        run = getattr(_wcrr._Job, name)
        run = stages.around(run, lambda *_, what=what: f"energy's {what} {way[0]}")
        setattr(_wcrr._Job, name, run)
    _, ready = meter.cut()
    if "summary" in given:
        summary(N, meter)
        normal(N, x, meter)
    way = [""]
    repeats = int(given.get("repeats", 2))

    def step() -> None:
        net.zero_grad(set_to_none=True)
        way[0] = "forward"
        loss = (model(N, b) - x).abs().square().sum()
        way[0] = "backward"
        if loss.requires_grad:
            loss.backward()

    for k in range(repeats):
        # Of the first step too: it is the one that a small card may stop.
        held = "held" in given and k in (0, repeats - 1)
        stages.rows.clear()
        _native.solves(b)
        start = time.perf_counter()
        with showing(held):
            step()
        took, solves = time.perf_counter() - start, _native.solves(b)
    stage_rows, stages.rows = stages.rows, {}
    meter.stop()
    if "profile" in given:
        stages.inside = True  # no more stops between stages
        with Where(int(given.get("shapes", 0))) as where:
            step()
        print(where, flush=True)
    del rest
    print(f"{given}: an image {image:.0f} MiB; before the step {ready:.0f} MiB; a step {took:.1f} s")  # fmt: skip # noqa: E501
    for what, some in zip(("linear", "smooth"), solves, strict=True):
        print(f"inner solves, {what}: {some}")
    print("passes of the denoiser:", *(pace.now for pace in paces(prior)))
    if any(pace.kinds for pace in paces(prior)):  # repeats=4 or so gets to the end
        print("still to be tried:", *(pace.kinds for pace in paces(prior)))
    print("| stage | times | s | held, MiB (images) | peak, MiB (images) |")
    print("|---|---|---|---|---|")
    for stage, rows in stage_rows.items():
        held, high = (max(r[k] for r in rows) - ready for k in (1, 2))
        print(f"| {stage} | {len(rows)} | {sum(r[0] for r in rows):.2f} | {held:.0f} ({held / image:.1f}) | {high:.0f} ({high / image:.1f}) |")  # fmt: skip # noqa: E501


if __name__ == "__main__":
    main()
