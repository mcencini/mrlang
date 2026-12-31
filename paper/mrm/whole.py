"""What compiling whole programs gives, beyond a compiled encoding.

    python paper/mrm/whole.py run RESULTS/whole --revision SHA [--device cuda]
    python paper/mrm/whole.py panels RESULTS/whole

``ablation.py`` times one normal operator.  Here whole solves are timed, linear ones
and fits of a nonlinear signal model straight from k-space, in four stages.  All take
the same number of steps of the same method from the same data:

============  =========================================================================
``pytorch``   every operation as it is written: the encoding of ``ablation.eager``, the
              prior and the solver's vectors; derivatives of a signal model by autograd
              (``torch.func.linearize`` and ``vjp``, recorded once in a Newton step)
``encoding``  the same program around mrlang's compiled ``A.N``; all else is PyTorch
``kernels``   the prior and the model's derivative are mrlang's too, each a kernel of
              its own, called one after the other from the loop in PyTorch
``whole``     one call of ``mr.cg``, ``mr.fista``, ``mr.admm`` or ``mr.irgnm``
============  =========================================================================

``kernels`` against ``whole`` is what goes away between the parts; ``encoding`` against
``whole`` is what a compiler of encodings alone would leave.  Cases in which that is
little stay in.  Errors are the distance to the result of ``pytorch``, and to the truth.
``mr.cg`` and ``mr.admm`` solve the places along a sampled readout as the problems of
their own that they are, each with its own steps of conjugate gradients.  Stopped after
equally many, their image is another one, nearer to the solution: 0.6 % for ``cg`` on a
processor, where cost and residual are lower.  With ``MRLANG_PLACES=0`` it is 6e-5.

Time and memory come from processes of their own, memory as in ``ablation.py``: beyond
the inputs, for a repeated solve with all that is kept between solves.  Simulated data;
the sizes are none of issue 412's."""

import argparse
import functools
import json
import math
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time

import torch
from ablation import CASES, SEED, _shifted, digest, eager, held, problem, processor

STAGES = ("pytorch", "encoding", "kernels", "whole")
LABELS = {
    "pytorch": "PyTorch",
    "encoding": "Encoding compiled",
    "kernels": "All kernels compiled",
    "whole": "Whole program compiled",
}
#: name: (what it is, shape, shape on a card, coils, coefficients, frames, on the grid)
SOLVES = {
    "cg": ("CG, Cartesian 3-D", (192,) * 3, (192,) * 3, 8, 1, 1, True),
    "wavelet": ("FISTA, 3-D wavelets", (192,) * 3, (192,) * 3, 8, 1, 1, True),
    "planes": ("FISTA, wavelets in planes", (192,) * 3, (192,) * 3, 8, 1, 1, True),
    "variation": ("ADMM, variation in planes", (192,) * 3, (192,) * 3, 8, 1, 1, True),
    "lowrank": ("FISTA, low rank, radial", (256,) * 2, (256,) * 2, 8, 4, 200, False),
}
#: name: (what it is, shape, shape on a card, coils, images)
FITS = {
    "echoes": ("R2* and field, multi-echo", (16, 160, 160), (64, 192, 192), 8, 8),
    "recovery": ("T1, Look-Locker, wavelets", (192, 192), (256, 256), 8, 40),
}
TITLES = {k: v[0] for k, v in (SOLVES | FITS).items()}
ITERS = {"cg": 30, "wavelet": 30, "planes": 30, "variation": 10, "lowrank": 30}
WEIGHT = {"wavelet": 2e-3, "planes": 2e-3, "variation": 2e-3, "lowrank": 2e-4}
RHO, RELAX, INNER = 0.1, 1.6, 5
NEWTON = {
    "echoes": {"iters": 6, "cg_iters": 10, "alpha": 1.0, "alpha_min": 1e-3},
    "recovery": {"iters": 6, "cg_iters": 40, "alpha": 1.0, "alpha_min": 1e-3},
}
REDU, SAFE, PRODUCTS = 3.0, 0.9, 6
SPARSE = 0.02  # of the maps of T1, times alpha

# --- the inputs, the same for all ---------------------------------------------------


def phantom(shape, many: int) -> torch.Tensor:
    """``many`` smooth-edged sets of ellipsoids, real, up to one."""
    axes = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in shape), indexing="ij")
    g, out = torch.Generator().manual_seed(SEED), []
    for _ in range(many):
        image = torch.zeros(shape)
        for k in range(9):
            at = (torch.rand(len(shape), generator=g) - 0.5) * (0.0 if k == 0 else 1.0)
            wide = 0.12 + 0.2 * torch.rand(len(shape), generator=g)
            wide = torch.full_like(wide, 0.85) if k == 0 else wide
            far = sum(
                ((a - c) / w) ** 2 for a, c, w in zip(axes, at, wide, strict=True)
            )
            value = 0.6 if k == 0 else float(torch.rand((), generator=g)) - 0.4
            image += value * torch.sigmoid((1 - far) * 20)
        out.append(image.clamp(0, 1))
    return torch.stack(out)


def inputs(name: str, device: str, small: bool = False) -> dict:
    import mrlang as mr

    title, here, there, coils, *more = (SOLVES | FITS)[name]
    shape = there if device == "cuda" else here
    if small:
        shape = (16, 32, 32)[-len(shape) :]
    g = torch.Generator().manual_seed(SEED)
    if name in SOLVES:
        rank, frames, cartesian = more
        CASES["whole"] = (title, shape, coils, rank, frames, 1, cartesian)
        p = problem("whole")
        if cartesian:  # the readout is the last axis; the centre is always there
            far = [torch.linspace(-1, 1, n).abs() for n in shape[:-1]]
            far = (far[0][:, None] ** 2 + far[1] ** 2).sqrt()[..., None]
            p["mask"] = ((p["mask"] > 0) | (far < 0.12)).float()
        x = phantom(shape, rank) * torch.tensor([1, 0.4, 0.2, 0.1])[:rank].view(
            -1, *(1,) * len(shape)
        )
        p["x"] = (x if rank > 1 else x[0]).to(torch.complex64)
        p = {k: v.to(device) if torch.is_tensor(v) else v for k, v in p.items()}
        A = encoding(p)
        y = A(p["x"])
        noise = torch.randn(y.shape, dtype=y.dtype, generator=g).to(device)
        level = 0.02 * float(y.abs().square().mean().sqrt())
        p["rhs"] = A.H(y.add_(noise, alpha=level)).clone()
        if name in ("wavelet", "planes", "lowrank"):
            p["step"] = 0.95 / mr.max_eig(A.N, p["rhs"])
        return p
    (images,) = more
    CASES["whole"] = (title, shape, coils, 1, 1, 1, True)
    p = {"maps": problem("whole")["maps"], "shape": shape}
    size = [images, *shape]
    size[1 if len(shape) == 3 else 2] = 1  # whole readouts
    p["mask"] = (torch.rand(size, generator=g) < 0.4).float()
    a, b, c = phantom(shape, 3)
    if name == "echoes":
        p["times"] = torch.linspace(0.004, 0.05, images)
        rows = [(20 + 40 * b) / 50, 16 * (c - 0.5) / 50, 0.2 + 0.8 * a]
        first = [0.6, 0.0, 0.8]
    else:
        p["times"] = (torch.arange(images) + 0.5) * 0.1
        rows = [0.6 + 1.6 * b, 0.2 + 0.5 * a, 0.3 + 0.7 * a]
        first = [1.0, 0.4, 0.6]
    p["x"] = torch.stack(rows).to(torch.complex64)
    p["start"] = torch.empty_like(p["x"])
    for k, value in enumerate(first):
        p["start"][k] = value
    p = {k: v.to(device) if torch.is_tensor(v) else v for k, v in p.items()}
    y = encoding(p)(signal(name, p)(p["x"]))
    noise = torch.randn(y.shape, dtype=y.dtype, generator=g).to(device)
    p["y"] = y.add_(noise, alpha=0.02 * float(y.abs().square().mean().sqrt()))
    return p


# --- mrlang's parts -----------------------------------------------------------------


def encoding(p):
    import mrlang as mr

    if "times" in p:
        whole = (len(p["times"]), *p["shape"])
        return mr.Sense(p["maps"], mask=p["mask"], image_shape=whole)
    how = {k: p[k] for k in ("mask", "traj") if k in p}
    if "basis" in p:
        how["basis"] = p["basis"].real.contiguous()
    return mr.Sense(p["maps"], **how)


def signal(name, p):
    import mrlang as mr

    if name == "echoes":
        scale = {"R2": 50.0, "field": 50.0}
        return mr.MultiEcho(p["times"], p["shape"], scale=scale)
    return mr.LookLocker(p["times"], p["shape"])


def prior(name, p):
    import mrlang as mr

    if name == "variation":
        return mr.priors.TotalVariation((-3, -2), WEIGHT[name])
    if name == "lowrank":
        how = {"block": 8, "randshift": False}
        return mr.priors.LocallyLowRank((-2, -1), WEIGHT[name], **how)
    how = {"levels": 3, "randshift": False, "edges": "periodic"}
    if name == "recovery":
        return mr.priors.Wavelet((-2, -1), SPARSE, joint_axes=(0,), **how)
    axes = (-3, -2) if name == "planes" else (-3, -2, -1)
    return mr.priors.Wavelet(axes, WEIGHT[name], **how)


# --- the same in PyTorch ------------------------------------------------------------

_LOW = [(1 + 3**0.5), (3 + 3**0.5), (3 - 3**0.5), (1 - 3**0.5)]
LOW = [v / (4 * 2**0.5) for v in _LOW]
HIGH = [(-1) ** k * LOW[3 - k] for k in range(4)]


def _split(x, axis):
    """One level of Daubechies' four numbers, periodic: low and high along ``axis``."""
    x = x.movedim(axis, -1)
    ahead = torch.cat([x[..., -2:], x, x[..., :1]], -1)
    each = ahead.unfold(-1, 4, 2)
    out = [each @ torch.tensor(f, device=x.device).to(x) for f in (LOW, HIGH)]
    return [v.movedim(-1, axis) for v in out]


def _join(low, high, axis):
    low, high = low.movedim(axis, -1), high.movedim(axis, -1)
    n = 2 * low.shape[-1]
    out = low.new_zeros(*low.shape[:-1], n + 4)
    for k in range(4):
        out[..., k : k + n : 2] += LOW[k] * low + HIGH[k] * high
    out[..., n : n + 2] += out[..., :2]  # what lies beyond the ends
    out[..., 2] += out[..., n + 2]
    return out[..., 2 : n + 2].movedim(-1, axis)


def wavelet_prox(v, thresh, axes, joint=None, levels=3):
    shape = [v.shape[a] for a in axes]
    out = v.clone()
    for level in range(levels):
        part = [slice(None)] * v.dim()
        for a, n in zip(axes, shape, strict=True):
            part[a] = slice(0, n >> level)
        part = tuple(part)
        for a in axes:
            out[part] = torch.cat(_split(out[part], a), a)
    size = out.abs()
    if joint is not None:
        size = torch.linalg.vector_norm(size, dim=joint, keepdim=True)
    out *= (1 - thresh / size.clamp_min(1e-30)).clamp_min(0)
    for level in reversed(range(levels)):
        part = [slice(None)] * v.dim()
        for a, n in zip(axes, shape, strict=True):
            part[a] = slice(0, n >> level)
        part = tuple(part)
        for a in reversed(axes):
            low, high = out[part].chunk(2, a)
            out[part] = _join(low, high, a)
    return out


def variation_prox(v, thresh):
    size = torch.linalg.vector_norm(v, dim=0, keepdim=True)
    return v * (1 - thresh / size.clamp_min(1e-30)).clamp_min(0)


def lowrank_prox(v, thresh, block=8):
    """Singular values by the small Gram matrix, as one writes it for few images."""
    k, ny, nx = v.shape
    m = v.view(k, ny // block, block, nx // block, block).permute(1, 3, 0, 2, 4)
    grid = m.shape
    m = m.reshape(-1, k, block * block)
    thresh *= k**0.5 + block + math.log(len(m) * k) ** 0.5
    values, U = torch.linalg.eigh(m @ m.mH)
    values = values.clamp_min(1e-30).sqrt()
    keep = (1 - thresh / values).clamp_min(0)
    m = (U * keep[:, None]) @ (U.mH @ m)
    return m.reshape(grid).permute(2, 0, 3, 1, 4).reshape(v.shape)


class Differences:
    """Periodic forward differences and their adjoint."""

    axes = (-3, -2)

    def __call__(self, x):
        return torch.stack([x.roll(-1, a) - x for a in self.axes])

    def H(self, d):
        return sum(v.roll(1, a) - v for v, a in zip(d, self.axes, strict=True))

    def N(self, x):
        return self.H(self(x))


def dot(a, b) -> float:
    return float(torch.vdot(a.flatten(), b.flatten()).real)


def cg(N, b, iters, x=None):
    r = b.clone() if x is None else b - N(x)
    x = torch.zeros_like(b) if x is None else x.clone()
    d, rr = r.clone(), dot(r, r)
    for _ in range(iters):
        Nd = N(d)
        a = rr / dot(d, Nd)
        x += a * d
        r -= a * Nd
        new = dot(r, r)
        d, rr = r + (new / rr) * d, new
    return x


def fista(N, b, prox, step, iters, x=None, shrink=1.0):
    x = torch.zeros_like(b) if x is None else x
    z, t = x, (1 + 5**0.5) / 2
    for _ in range(iters):
        new = prox(z - step * (N(z) - b), step * shrink)
        ahead = (1 + (1 + 4 * t * t) ** 0.5) / 2
        z, x, t = new + (t - 1) / ahead * (new - x), new, ahead
    return x


def admm(N, b, prox, G, iters):
    x = torch.zeros_like(b)
    z = G(x)
    u = torch.zeros_like(z)
    for _ in range(iters):
        x = cg(lambda v: N(v) + RHO * G.N(v), b + RHO * G.H(z - u), INNER, x)
        v = RELAX * G(x) + (1 - RELAX) * z + u
        z = prox(v, 1 / RHO)
        u = v - z
    return x


def largest(N, like):
    """The largest eigenvalue by Lanczos' method, products as many as mrlang's."""
    g = torch.Generator().manual_seed(0)
    v = torch.randn(like.shape, dtype=like.dtype, generator=g).to(like.device)
    v = N(v)  # into the space of the unknowns
    v, last, off = v / dot(v, v) ** 0.5, None, 0.0
    T = torch.zeros(PRODUCTS, PRODUCTS)
    for k in range(PRODUCTS - 1):
        w = N(v) if last is None else N(v) - off * last
        T[k, k] = on = dot(v, w)
        w = w - on * v
        off = dot(w, w) ** 0.5
        T[k, k + 1] = T[k + 1, k] = off
        v, last = w / off, v
    return float(torch.linalg.eigvalsh(T[: PRODUCTS - 1, : PRODUCTS - 1])[-1])


def equation(name, p):
    """The signal of the unknowns, the real ones and the parts of the complex ones."""
    t = p["times"].view(-1, *(1,) * len(p["shape"]))
    if name == "echoes":

        def of(real, parts):
            r2, field, water = 50 * real[0], 50 * real[1], torch.view_as_complex(parts)
            return water[0] * torch.exp(t * torch.complex(-r2, 2 * math.pi * field))

        return of, 2

    def of(real, parts):
        steady, start = torch.view_as_complex(parts)
        return steady - (steady + start) * torch.exp(-t * real[0])

    return of, 1


def by_autograd(name, p):
    """``x -> (images, J, J^H)`` for complex ``x`` whose first rows are real."""
    of, reals = equation(name, p)

    def apart(x):
        return x[:reals].real.contiguous(), torch.view_as_real(x[reals:]).contiguous()

    def linearize(x):
        images, ahead = torch.func.linearize(of, *apart(x))
        _, back = torch.func.vjp(of, *apart(x))

        def adjoint(v):
            real, parts = back(v)
            return torch.cat([real + 0j, torch.view_as_complex(parts.contiguous())])

        return images, lambda d: ahead(*apart(d)), adjoint

    return linearize


def newton(name, p, linearize, EH, EN, prox):
    """Iteratively regularized Gauss-Newton as in BART, mrlang's ``irgnm``."""
    how, x, y = NEWTON[name], p["start"], EH(p["y"])
    alpha, low = how["alpha"], how["alpha_min"]
    for k in range(how["iters"]):
        images, J, JH = linearize(x)
        r = y - EN(images)
        if prox is None:

            def N(d, J=J, JH=JH, alpha=alpha):
                return JH(EN(J(d))) + alpha * d

            b = JH(r) - alpha * (x - p["start"])
            x = x + cg(N, b, how["cg_iters"])
        else:

            def N(d, J=J, JH=JH, alpha=0.0):
                return JH(EN(J(d))) + alpha * d

            b = JH(r + EN(J(x)))
            step = SAFE / (alpha + largest(N, x))
            damped = functools.partial(N, alpha=alpha)
            turns = min(how["cg_iters"], 10 * 2**k)
            x = fista(damped, b, prox, step, turns, x, alpha)
        alpha = (alpha - low) / REDU + low
    return x


def solver(name, stage, p):
    """The whole solve as a function without arguments."""
    import mrlang as mr

    fit = name in FITS
    if stage == "whole":
        A = encoding(p)
        if fit:
            how = NEWTON[name] | {"redu": REDU}
            F, start = A @ signal(name, p), p["start"]
            if name == "recovery":
                how |= {"prior": prior(name, p), "step": SAFE}
                return lambda: mr.irgnm(F, p["y"], start, **how)
            return lambda: mr.irgnm(F, p["y"], start, start, **how)
        N, b, iters = A.N, p["rhs"], ITERS[name]
        if name == "cg":
            return lambda: mr.cg(N, b, iters=iters, tol=0.0)
        g = prior(name, p)
        if name == "variation":
            how = {"rho": RHO, "alpha": RELAX, "cg_iters": INNER, "cg_tol": 0.0}
            return lambda: mr.admm(N, b, g, iters=iters, precond=None, **how)
        how = {"step": p["step"], "iters": iters, "pqr": (1.0, 1.0, 4.0)}
        return lambda: mr.fista(N, b, g, **how)
    axes = tuple(range(-len(p["shape"]), 0))
    if stage == "kernels" and name not in ("cg", "echoes"):
        g = prior(name, p)

        def prox(v, step):  # which may work in place
            return g.prox(v.clone() if name == "variation" else v, step)

    else:
        weight = WEIGHT.get(name, SPARSE)
        prox = {
            "wavelet": lambda v, s: wavelet_prox(v, weight * s, axes),
            "planes": lambda v, s: wavelet_prox(v, weight * s, (-3, -2)),
            "variation": lambda v, s: variation_prox(v, weight * s),
            "lowrank": lambda v, s: lowrank_prox(v, weight * s),
            "recovery": lambda v, s: wavelet_prox(v, weight * s, axes, 0),
        }.get(name)
    if fit:
        if stage == "pytorch":
            maps, mask = p["maps"][:, None], p["mask"]

            def EH(y):
                return (maps.conj() * _shifted(mask * y, axes, True)).sum(0)

            def EN(v):
                return EH(mask * _shifted(maps * v, axes))

        else:
            E = encoding(p)
            EH, EN = E.H, E.N
        linearize = by_autograd(name, p)
        if stage == "kernels":
            M = signal(name, p)

            def linearize(x):
                J = M.linearize(x)
                return M(x), J, J.H

        return lambda: newton(name, p, linearize, EH, EN, prox)
    N = eager(p) if stage == "pytorch" else encoding(p).N
    b, iters = p["rhs"], ITERS[name]
    if name == "cg":
        return lambda: cg(N, b, iters)
    if name == "variation":
        G = g.transform(b.shape) if stage == "kernels" else Differences()
        return lambda: admm(N, b, prox, G, iters)
    return lambda: fista(N, b, prox, p["step"], iters)


# --- measuring ----------------------------------------------------------------------


def one(args) -> dict:
    torch.set_num_threads(args.threads)
    card, name = args.device == "cuda", args.case
    small = args.what == "memory"
    if args.what == "inputs":
        p = inputs(name, args.device)
        p = {k: v.cpu() if torch.is_tensor(v) else v for k, v in p.items()}
        torch.save(p, args.reference + ".inputs")
        return {}
    with torch.no_grad():
        if small:
            solver(name, args.stage, inputs(name, args.device, small=True))()
        # Made by another process: this one has kept nothing from making them.
        p = torch.load(args.reference + ".inputs", weights_only=False)
        p = {k: v.to(args.device) if torch.is_tensor(v) else v for k, v in p.items()}
        row = {"input_sha256": digest({k: v.cpu() if torch.is_tensor(v) else v for k, v in p.items() if k in ("maps", "mask", "traj", "x")})}  # fmt: skip # noqa: E501
        if args.what == "memory" and card:
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            solve = solver(name, args.stage, p)
            solve()
            row["setup_peak_bytes"] = torch.cuda.max_memory_allocated() - before
            if args.stage == "pytorch":  # sets nothing up
                return row | {"solving_bytes": row["setup_peak_bytes"]}
            torch.cuda.reset_peak_memory_stats()
            solve()
            row["solving_bytes"] = torch.cuda.max_memory_allocated() - before
            return row
        if args.what == "memory":
            clear = pathlib.Path("/proc/self/clear_refs")
            before = held("VmRSS")
            clear.write_text("5")
            solve = solver(name, args.stage, p)
            solve()
            row["setup_peak_bytes"] = held("VmHWM") - before
            if args.stage == "pytorch":
                return row | {"solving_bytes": row["setup_peak_bytes"]}
            clear.write_text("5")
            solve()
            row["solving_bytes"] = held("VmHWM") - before
            return row

        def timed(call):
            if card:
                torch.cuda.synchronize()
            start = time.perf_counter()
            out = call()
            if card:
                torch.cuda.synchronize()
            return out, 1e3 * (time.perf_counter() - start)

        solve = solver(name, args.stage, p)
        x, row["first_ms"] = timed(solve)
        times = []
        # Where a solve is long the first one, with what it sets up, is all there is.
        times += [row["first_ms"]] if row["first_ms"] > 3e4 else []
        while not times or (sum(times) < 5e3 and len(times) < 20):
            x, ms = timed(solve)
            times.append(ms)
        row["solve_ms"] = times
        inside = p["x"].abs() > 0
        row["from_truth"] = float((x - p["x"])[inside].norm() / p["x"].norm())
        x = x.cpu()
        if args.stage == "pytorch":
            torch.save(x, args.reference)
        want = torch.load(args.reference)
        row["from_pytorch"] = float((x - want).norm() / want.norm())
    return row


def _child(args, case, stage, what, reference) -> dict:
    env = dict(os.environ)
    if what == "memory":
        env |= {"MALLOC_MMAP_THRESHOLD_": "65536", "MALLOC_TRIM_THRESHOLD_": "0"}
    lock = ["flock", args.lock] if args.lock else []
    with tempfile.TemporaryDirectory() as cache:
        env["MRLANG_CACHE"] = cache
        run = [sys.executable, __file__, "one", str(args.dir), "--case", case]
        run += ["--stage", stage, "--what", what, "--reference", str(reference)]
        run += ["--threads", str(args.threads), "--device", args.device]
        done = subprocess.run([*lock, *run], env=env, capture_output=True, text=True)
    if done.returncode:
        last = (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1]
        return {"status": "failed", "reason": last[:300]}
    return json.loads(done.stdout.splitlines()[-1])


def run(args) -> None:
    args.dir.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        ref = args.dir / f"{case}.{args.device}.reference.pt"
        made = _child(args, case, "whole", "inputs", ref)
        if made:
            raise SystemExit(f"{case}: {made}")
        for stage in args.stages:
            if case == "cg" and stage == "kernels":
                continue  # there is no other kernel
            what = (SOLVES | FITS)[case]
            row = {
                "schemaVersion": 1,
                "case": case,
                "stage": stage,
                "revision": args.revision,
                "scope": "development",
                "configuration": {
                    "title": what[0],
                    "shape": what[2 if args.device == "cuda" else 1],
                    "coils": what[3],
                    "more": what[4:],
                    "iterations": ITERS.get(case) or NEWTON[case],
                    "device": args.device,
                    "threads": args.threads,
                    "torch": torch.__version__,
                    "processor": processor(args.device),
                },
                "status": "ok",
            }
            times = []
            for _ in range(args.starts):
                row |= _child(args, case, stage, "time", ref)
                if row["status"] != "ok":
                    break
                times.append(row.pop("solve_ms"))
            if row["status"] == "ok":
                row |= _child(args, case, stage, "memory", ref)
                middles = [statistics.median(t) for t in times]
                row |= {"solve_ms": times, "median_ms": statistics.median(middles)}
                row["range_ms"] = [min(middles), max(middles)]
            (args.dir / f"{case}.{stage}.json").write_text(
                json.dumps(row, indent=1) + "\n"
            )
            if row["status"] == "ok":
                mib = row["solving_bytes"] / 2**20
                print(
                    f"{case:10s}{stage:10s}{row['median_ms']:10.0f} ms{mib:8.0f} MiB  "
                    f"{row['from_pytorch']:.1e} from PyTorch, "
                    f"{row['from_truth']:.3f} from the truth",
                    flush=True,
                )
            else:
                print(case, stage, row["status"], row.get("reason"), flush=True)
        pathlib.Path(f"{ref}.inputs").unlink()


#: Where the renderer has no room for more.
SHORT = dict(zip(STAGES, ("PyTorch", "Encoding", "Kernels", "Whole"), strict=True))


def rows_of(folder) -> dict:
    out = {}
    for case in TITLES:
        for stage in STAGES:
            path = folder / f"{case}.{stage}.json"
            if path.is_file():
                out.setdefault(case, {})[stage] = json.loads(path.read_text())
    if len({r["revision"] for rows in out.values() for r in rows.values()}) != 1:
        raise SystemExit("no rows, or rows of several revisions")
    return out


def panels(args) -> None:
    """A table of all rows, and one case as the renderer's panel 2B."""
    found, out = rows_of(args.dir), {}
    for case, rows in found.items():
        first = next(iter(rows.values()))
        said = first["configuration"]
        time_, memory = [], []
        for stage, r in rows.items():
            bar = {"label": SHORT[stage], "status": r["status"]}
            bar["family"] = "reference" if stage == "pytorch" else "MRLang"
            if r["status"] != "ok":
                bar["reason"] = r["reason"]
                time_.append(bar), memory.append(bar)
                continue
            lo, hi = (v / 1e3 for v in r["range_ms"])
            time_.append(bar | {"value": r["median_ms"] / 1e3, "lo": lo, "hi": hi})
            memory.append(bar | {"value": r["solving_bytes"] / 2**20})
        size = " x ".join(map(str, said["shape"]))
        out[case] = {
            "kind": "bars",
            "provenance": {
                "dataset": f"{TITLES[case]}, simulated",
                "revision": first["revision"],
                "configuration": f"{size}; {said['coils']} coils; {said['processor']}",
                "source": "paper/mrm/whole.py, one JSON file per case and stage",
                "scope": "development",
            },
            "metrics": [
                {"label": "Whole solve", "unit": "s", "values": time_},
                {"label": "Working memory", "unit": "MiB", "values": memory},
            ],
        }
    out = {"2B": out[args.shown]}  # the others are in the table
    text = json.dumps({"schemaVersion": 1, "panels": out}, indent=1)
    (args.dir / "whole-panels.json").write_text(text + "\n")
    print("| Case | " + " | ".join(LABELS.values()) + " |\n" + "|---" * 5 + "|")
    for case, rows in found.items():
        cells = [
            (
                f"{r['median_ms'] / 1e3:.3g} s, {r['solving_bytes'] / 2**20:.0f} MiB"
                if (r := rows.get(s, {"status": ""}))["status"] == "ok"
                else r["status"]
            )
            for s in STAGES
        ]
        print(f"| {TITLES[case]} | " + " | ".join(cells) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("do", choices=("run", "panels", "one"))
    parser.add_argument("dir", type=pathlib.Path)
    parser.add_argument("--revision", default="unknown")
    parser.add_argument("--cases", nargs="+", choices=TITLES, default=list(TITLES))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--lock", help="a file to hold while a process uses the card")
    parser.add_argument("--shown", choices=TITLES, default="planes", help="in 2B")
    parser.add_argument("--case")
    parser.add_argument("--stage")
    parser.add_argument("--what")
    parser.add_argument("--reference")
    args = parser.parse_args()
    if args.do == "one":
        print(json.dumps(one(args)))
    else:
        {"run": run, "panels": panels}[args.do](args)


if __name__ == "__main__":
    main()
