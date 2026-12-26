"""One iteration of ADMM or FISTA with a network as its prior: the time and the peak
memory of the network and of everything around it, and what the others hold while each
of them runs.

    python src/tests/bench_iteration.py [cpu|cuda] [n=128] [coils=6] [rank=4]
        [loop=admm|fista] [net=unet|drunet|wcrr] [patch=64] [iters=3] [lend=1] [cg=10]
        [case=delics]

3-D radial data with a temporal basis, as in ``bench_tolerance.py``, solved with the
Toeplitz normal operator.  ``lend=1`` gives the network the memory of the arrays the
solver does not need meanwhile, also where memory is not short.  One case a process.

Memory is that of the process on the CPU (its resident pages) and of the whole card on
CUDA, above what was in use before the first operator was made.
"""

import atexit
import threading
import time

import mrlang as mr
import torch
from bench_tolerance import device, given, problem
from mrlang import _native

CARD = device == "cuda"
MIB = 2**20


class Meter:
    """The highest use since the last ``cut``, and the use now, in MiB."""

    def __init__(self) -> None:
        self.highest, self.done = 0.0, threading.Event()
        self.base = 0.0
        self.base = self.now()
        if CARD:
            self.thread = threading.Thread(target=self.watch, daemon=True)
            self.thread.start()
            atexit.register(self.stop)  # after an error too, or Python's end aborts

    def _status(self, name: str) -> float:
        with open("/proc/self/status") as file:
            line = next(row for row in file if row.startswith(name))
        return int(line.split()[1]) / 1024

    def now(self) -> float:
        if CARD:
            torch.cuda.synchronize()
            free, whole = torch.cuda.mem_get_info()
            return (whole - free) / MIB - self.base
        return self._status("VmRSS") - self.base

    def watch(self) -> None:
        while not self.done.wait(1e-3):
            free, whole = torch.cuda.mem_get_info()
            self.highest = max(self.highest, (whole - free) / MIB - self.base)

    def cut(self) -> tuple[float, float]:
        """The peak since the last call, and what is in use now."""
        now = self.now()
        if CARD:
            torch.cuda.empty_cache()  # so that a pool does not pass for use
            high, now = max(self.highest, now), self.now()
            self.highest = now
            return high, now
        high = self._status("VmHWM") - self.base
        with open("/proc/self/clear_refs", "w") as file:
            file.write("5")
        return high, now

    def stop(self) -> None:
        self.done.set()
        if CARD:
            self.thread.join()


def network(rank: int):
    kind, patch = given.get("net", "unet"), int(given.get("patch", 64))
    how = {"device": device, "randshift": False}
    if kind == "wcrr":
        return mr.priors.SmoothPrior(mr.nets.WCRR.pretrained(), 1e-3, sigma=0.05)
    if kind == "drunet":  # each coefficient by itself
        net, channels = mr.nets.DRUNet(2), 0
    else:
        net, channels = mr.nets.UNet(2 * rank), 1
    net = net.eval().requires_grad_(False)
    level = 0.05 if kind == "drunet" else None
    D = mr.Denoiser(net, patch, channels=channels, scale="peak", **how)
    return mr.priors.ImplicitPrior(D, sigma=level)


class Watched(mr.priors.ImplicitPrior):
    """A prior whose calls are timed; the solver sees it as a denoiser."""

    def __init__(self, prior, meter) -> None:
        super().__init__(torch.nn.Identity())
        self.prior, self.meter, self.rows = prior, meter, []
        self.last = None

    def prox(self, v, step):
        high, held = self.meter.cut()
        start = time.perf_counter()
        around = None if self.last is None else start - self.last
        out = self.prior.prox(v, step)
        if out is not v:
            v.copy_(out)
        del out
        if CARD:
            torch.cuda.synchronize()
        self.last = time.perf_counter()
        peak, _ = self.meter.cut()
        self.rows.append((around, high, self.last - start, held, peak))
        return v


def lending(launch):
    """Every solve lends what it does not need while a prior runs."""

    def run(name, pool, *rest):
        # ADMM: the vectors of its linear solves.  FISTA: the gradient.
        pool.spare = pool.buffers[2]
        return launch(name, pool, *rest)

    return run


def main() -> None:
    loop, iters = given.get("loop", "admm"), int(given.get("iters", 3))
    if given.get("lend", "0") != "0":
        _native._launch = lending(_native._launch)
    maps, traj, basis, weights, x = problem()
    meter = Meter()
    shape = tuple(x.shape)
    image = x.numel() * 8 / MIB
    how = {"basis": basis.to(device).contiguous()}
    if weights is not None:
        how["weights"] = weights.to(device).contiguous()
    C = mr.Coils(maps.to(device).contiguous(), shape)
    A = mr.NUFFT(traj.to(device).contiguous(), C.oshape, **how) @ C
    b = A.H(A(x.to(device)))
    N = A.N
    b = b / float(torch.linalg.vector_norm(N(b)) / torch.linalg.vector_norm(b))
    top = float(b.abs().max())
    b, N = b / top, N
    del A, x
    start = time.perf_counter()
    N(b)
    once = time.perf_counter() - start
    _, before = meter.cut()
    prior = Watched(network(shape[0]), meter)
    with torch.no_grad():
        if loop == "admm":
            inner = int(given.get("cg", 10))
            mr.admm(N, b, prior, rho=0.5, iters=iters + 1, cg_iters=inner, cg_tol=0.0)
        else:
            inner = 1
            mr.fista(N, b, prior, step=1.0, iters=iters + 1)
    meter.stop()
    print(f"{loop}, {given}: images of {image:.0f} MiB, held by the operator, its data and b {before:.0f} MiB")  # fmt: skip # noqa: E501
    print("| | s | held before, MiB | peak, MiB |\n|---|---|---|---|")
    rest = min(r[0] for r in prior.rows[1:])
    high = max(r[1] for r in prior.rows[1:])
    net, held, peak = (f(r[k] for r in prior.rows[1:]) for f, k in ((min, 2), (max, 3), (max, 4)))  # fmt: skip # noqa: E501
    print(f"| encoding and solver, {inner} products of {once:.2f} s | {rest:.2f} | | {high:.0f} |")  # fmt: skip # noqa: E501
    print(f"| network | {net:.2f} | {held:.0f} | {peak:.0f} |")


if __name__ == "__main__":
    main()
