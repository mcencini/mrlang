"""What the accuracy of the transforms costs, and what it buys: ``A^H y``, the
Toeplitz function and a solve, 3-D radial data with a real temporal basis.

    python src/tests/bench_tolerance.py [cpu|cuda] [n=192] [coils=8] [rank=4]
        [spokes=32] [iters=30] [budget=8G] [only=A^H|function|none] [bartorch=1]
        [batch=1] [compress=1]
    python src/tests/bench_tolerance.py cuda case=delics [data=DIR]
    python src/tests/bench_tolerance.py cpu case=delics solve=0
    python src/tests/bench_tolerance.py cuda case=delics card=8G only=none
        [turns=2.7]

``case=delics`` has the sizes of mri2qmap-bartorch's experiment on Deli-CS (its
README and prepare logs): 256^3, 6 virtual coils, rank 4, 500 frames of 6 spirals
of 1678 samples, density weights, and its 34 conjugate gradient steps with
their penalties.  ``data=DIR`` reads what its ``prepare`` wrote; without it,
the spirals are those of its synthetic.py: ``n / 8`` turns, whose samples lie
up to 15 grid cells apart at 256^3; ``turns=`` sets another number.
``solve=0`` times ``A^H y`` alone.
``card=8G`` fills a larger card until that much is free, and ``only=vectors``
puts none, one, two ... of the arrays of cg and admm in host memory by hand, then
what the caller holds too.

``compress=1`` (or ``only=kept`` for nothing else) also keeps the function only where
the samples reach (``NUFFT(compress=True)``), against the whole one.

Errors are against everything at 1e-6 with an upsampling of 2; the image's is
that of ``iters`` steps of conjugate gradients with one of the two varied and
the other as in that reference.
"""

import contextlib
import math
import pathlib
import sys
import time

import mrlang as mr
import torch
from card_memory import Taken, peak
from mrlang import _nufft, _stream

given = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
device = next((a for a in sys.argv[1:] if "=" not in a), "cpu")
n, coils, rank, spokes, iters = (
    int(given.get(name, value))
    for name, value in dict(n=192, coils=8, rank=4, spokes=32, iters=30).items()
)
delics = given.get("case") == "delics"
if delics:
    n, coils, rank, iters = 256, 6, 4, 34
solves = given.get("solve", "1") != "0"
only = given.get("only", "")
SETTINGS = [(1e-3, 1.25), (3e-4, 1.25), (1e-4, 1.25), (1e-4, 2.0), (1e-5, 2.0)]
BEST = (1e-6, 2.0)


def spirals(frames=500, shots=6, samples=1678, turns=None):
    """Centre-out spirals rotated in 3-D, ``(frames, shots, samples, 3)``: a copy
    of ``spiral_projection`` in mri2qmap-bartorch's src/mri2qmap/synthetic.py."""
    tau = torch.linspace(0, 1, samples)
    turns = float(given.get("turns", n / 8)) if turns is None else turns
    radius, angle = (n / 2 - 0.5) * tau, 2 * math.pi * turns * tau
    i = torch.arange(frames * shots, dtype=torch.float64).reshape(shots, frames).T
    nz = torch.remainder(i * 0.4656, 1.0) * 2 - 1
    phi = 2 * math.pi * torch.remainder(i * 0.6823, 1.0)
    spin = 2 * math.pi * torch.remainder(i * (0.4656 + 0.6823), 1.0)
    nr = torch.sqrt(1 - nz**2)
    normal = torch.stack((nr * phi.cos(), nr * phi.sin(), nz), -1).float()
    helper = torch.where(
        normal[..., 2:].abs() < 0.9,
        torch.tensor([0.0, 0, 1]),
        torch.tensor([1.0, 0, 0]),
    )
    e1 = torch.linalg.cross(normal, helper)
    e1 = e1 / e1.norm(dim=-1, keepdim=True)
    e2 = torch.linalg.cross(normal, e1)
    c, s = spin.cos().float()[..., None], spin.sin().float()[..., None]
    u, v = c * e1 + s * e2, -s * e1 + c * e2
    x, y = (radius * angle.cos())[:, None], (radius * angle.sin())[:, None]
    return (x * u[..., None, :] + y * v[..., None, :]).clamp(-n / 2, n / 2 - 1e-3)


def prepared(folder):
    """Maps, trajectory, basis, weights and samples of a prepared Deli-CS case."""
    folder = pathlib.Path(folder)
    read = {}
    for file in sorted(folder.glob("*.pt")):
        read[file.stem] = torch.load(file, map_location="cpu", weights_only=True)
    acquired = next(v for v in read.values() if isinstance(v, dict) and "traj" in v)
    maps = next(
        v for v in read.values() if isinstance(v, torch.Tensor) and v.dim() == 4
    )
    basis = next(v for v in read.values() if isinstance(v, dict) and "mrf" in v)
    basis = basis["basis"].mT  # (rank, frames)
    traj, w = acquired["traj"].flatten(1, 2), acquired["dcf"].flatten(1, 2).sqrt()
    y = acquired["kspace"].flatten(2, 3) * w
    return maps, traj, basis, w, y


def problem(frames=200):
    """Maps, trajectory, basis, weights and the images of a smooth object."""
    frames = 500 if delics else frames
    t = torch.arange(1, frames + 1) / frames * 1.5
    signals = torch.stack([(-t / s).exp() for s in torch.linspace(0.05, 1.5, 32)])
    basis = torch.linalg.svd(signals, full_matrices=False)[2][:rank].contiguous()
    i = torch.arange(frames * spokes) + 0.5
    z, a = 1 - 2 * i / len(i), i * math.pi * (1 + math.sqrt(5))
    r = (torch.arange(2 * n) - n) / 2
    d = torch.stack([(1 - z**2).sqrt() * a.cos(), (1 - z**2).sqrt() * a.sin(), z], -1)
    traj = (d[:, None] * r[:, None]).reshape(frames, spokes * 2 * n, 3)
    weights = None
    if delics:
        traj = spirals().flatten(1, 2)
        # The density of centre-out readouts, as r^2; its square root weights.
        weights = (traj.norm(dim=-1) / (n / 2)).clamp(1 / n, 1.0)
    g = torch.stack(torch.meshgrid(*[torch.linspace(-1, 1, n)] * 3, indexing="ij"))
    maps = torch.empty(coils, n, n, n, dtype=torch.complex64)
    for c in range(coils):
        a = 2 * math.pi * c / coils
        at = torch.tensor([0.6 * (-1) ** c, math.sin(a), math.cos(a)])
        far = ((g - at[:, None, None, None]) ** 2).sum(0)
        maps[c] = torch.polar((-far / 1.5).exp(), g[0] * math.cos(a) + g[1])
    maps /= maps.abs().square().sum(0).sqrt()
    x = torch.zeros(rank, n, n, n, dtype=torch.complex64)
    for c, (at, size) in enumerate([(0.0, 0.8), (0.2, 0.5), (-0.3, 0.3), (0.1, 0.15)]):
        inside = ((g - at) ** 2).sum(0) < size**2
        x[c % rank] += inside * (1.0 - 0.2 * c)
    return maps, traj, basis, weights, x


def held():
    """MiB of PyTorch's on the card."""
    return torch.cuda.memory_allocated() / 2**20


taken = None


def fresh(f):
    """What the card holds before ``f`` and what it adds, in MiB, where ``f``
    makes the operator too: plans and fine grids that an operator keeps after a
    first use are left out by a peak taken around a later one."""
    if device != "cuda":
        return ""
    if "bartorch" in given:
        import bartorch

        bartorch.empty_cuda_memcache()
    return f"{held():.0f} + {peak(f)[1]:.0f}"


def seconds(f, repeats=3):
    """Best time of ``f``, what it returns, and its peak on the card."""
    best = math.inf
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = f()
        if device == "cuda":
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    note = ""
    if device == "cuda":
        note = f"{held():.0f} + {peak(f)[1]:.0f}"
    return best, out, note


def off(x, y):
    return float((x - y).norm() / y.norm())


#: The noise levels its reconstruction anneals the penalty by (prepare and recon
#: logs of its results/r8_final): rho = 0.05 mean(diag A^H A) / level^2.
LEVELS = (0.196, 0.114, 0.067, 0.045, 0.030, 0.026, 0.023, 0.020)


def experiment(N, b, diagonal):
    """The solves of mri2qmap-bartorch's reconstruction (``reconstruct`` in its
    recon.py): 10 steps without a penalty, then 8 rounds of 3 steps that pull
    towards the denoised image.  The denoiser and the dictionary are left out:
    the image itself stands for theirs, which lets every error through."""
    how = {"tol": 0.0, "device": device}
    x = mr.cg(N, b, iters=10, **how)
    for level in LEVELS:
        rho = 0.05 * diagonal / level**2
        x = mr.cg(N, b + rho * x, lam=rho, x0=x, iters=3, **how)
    return x


def placed(solve, name, b, counts):
    """A solve with none, one, two ... of its arrays in host memory, then as
    planned with what the caller holds there too."""
    print(f"| {name}, on the host | s | peak MiB | difference |")
    print("|---" * 4 + "|", flush=True)
    choose, first = _stream.apart, None
    for count in (*range(counts), None):
        _stream.apart = choose if count is None else lambda *_, k=count: k
        if count is None:
            b = b.cpu()
            torch.cuda.empty_cache()
        took, x, taken = seconds(lambda: solve(b), 2)  # noqa: B023
        first = x.cpu() if first is None else first
        what = "as planned, b too" if count is None else f"{count} arrays"
        print(f"| {what} | {took:.2f} | {taken} | {off(x.cpu(), first):.1e} |")
        del x


def theirs(maps, traj, basis, weights):
    """bartorch's encoding at its defaults, computing on ``device``."""
    from bartorch import linop

    shots = 6 if delics else 1
    frames = traj.shape[0]
    if weights is not None:
        weights = weights.reshape(frames, shots, -1)
    return linop.NoncartesianSense(
        maps,
        (rank, n, n, n),
        traj=traj.reshape(frames, shots, -1, 3),
        weights=weights,
        basis=basis,
        device=device,
    )


def main():
    x = y = None
    if "data" in given:
        maps, traj, basis, weights, y = prepared(given["data"])
    else:
        maps, traj, basis, weights, x = problem()
    maps, traj, basis = (a.to(device).contiguous() for a in (maps, traj, basis))
    if weights is not None:
        weights = weights.to(device).contiguous()
    samples = traj.shape[0] * traj.shape[1]
    print(f"{device}, {n}^3, {coils} coils, rank {rank}, {samples / 1e6:.1f} M samples")

    def encoding(how, **more):
        how = dict(tolerance=how[0], upsampling=how[1], **more)
        if "batch" in given:
            how["max_batch"] = int(given["batch"])
        return mr.Sense(maps, traj=traj, basis=basis, weights=weights, **how)

    def normal(how, **more):
        """The normal operator with its function made, by a first use."""
        _nufft.PSF_TOLERANCE, _nufft.PSF_UPSAMPLING = how
        _nufft._FUNCTIONS.clear()  # or an equal one alive would be shared
        N = encoding(BEST, **more).N
        N(zero)
        return N

    zero = torch.zeros(rank, n, n, n, dtype=torch.complex64, device=device)
    y = encoding(BEST)(x.to(device)) if y is None else y.to(device).contiguous()
    del x

    def solve(N, b):
        if delics:
            return experiment(N, b, diagonal)
        return mr.cg(N, b, lam=lam, iters=iters, tol=0.0)

    b = encoding(BEST).H(y)
    if not solves:
        print("| tolerance, upsampling | s | peak MiB | error |")
        print("|---" * 4 + "|", flush=True)
        for how in (*SETTINGS, BEST):
            A = encoding(how)
            took, this, taken = seconds(lambda: A.H(y))  # noqa: B023
            text = f"{how[0]:g}, {how[1]:g} | {took:.3f} | {taken} | {off(this, b):.1e}"
            print(f"| {text} |", flush=True)
        return
    N = normal(BEST)
    v = b / b.norm()
    for _ in range(10):
        v = N(v)
        lam = float(v.norm())
        v /= lam
    lam *= 0.0 if delics else 1e-2  # none in the experiment's first steps
    v = torch.randn_like(b).sgn()  # Hutchinson's estimate, as its mean_diagonal
    diagonal = float(torch.vdot(v.ravel(), N(v).ravel()).real / v.norm() ** 2)
    del v
    once, _, taken = seconds(lambda: N(b), 5)
    print(f"normal operator {1e3 * once:.1f} ms, peak {taken} MiB (kept + added)")
    took, exact, taken = seconds(lambda: solve(N, b), 1)
    steps = (
        "34 steps of cg, as in the experiment," if delics else f"{iters} steps of cg"
    )
    print(f"{steps} {took:.2f} s, peak {taken} MiB")
    if only == "vectors":
        del exact
        placed(lambda b: solve(N, b), "cg", b, 3)
        keep = mr.priors.ImplicitPrior(lambda v: v.mul_(0.9))
        how = {"cg_iters": 3, "cg_tol": 0.0, "device": device}
        how["rho"] = [0.05 * diagonal / level**2 for level in LEVELS]

        def split(b):
            with torch.no_grad():
                return mr.admm(N, b, keep, iters=len(LEVELS), **how)

        placed(split, "admm, 8 iterations of 3 steps", b, 5)
        return
    print("| varies | tolerance, upsampling | s | peak MiB | its error | image's |")
    print("|---" * 6 + "|", flush=True)
    for how in (*SETTINGS, BEST):
        if only in "A^H y":
            A = encoding(how)
            took, this, taken = seconds(lambda: A.H(y))  # noqa: B023
            errors = f"{off(this, b):.1e} | {off(solve(N, this), exact):.1e}"
            del A
            taken = fresh(lambda: encoding(how).H(y))  # noqa: B023
            print(
                f"| A^H y | {how[0]:g}, {how[1]:g} | {took:.3f} | {taken} | {errors} |"
            )
            del this
    if only in "A^H y bartorch" and "bartorch" in given:
        A = theirs(maps, traj, basis, weights)
        ours = y.reshape(A.oshape)
        took, this, taken = seconds(lambda: A.adjoint(ours))
        errors = f"{off(this, b):.1e} | {off(solve(N, this), exact):.1e}"
        del A
        taken = fresh(lambda: theirs(maps, traj, basis, weights).adjoint(ours))
        print(f"| A^H y | bartorch, defaults | {took:.3f} | {taken} | {errors} |")
        del this, ours
    reference = N(b)
    N = None
    for how in (*SETTINGS, BEST):
        if only in "function":
            took, M, taken = seconds(lambda: normal(how))  # noqa: B023
            errors = f"{off(M(b), reference):.1e} | {off(solve(M, b), exact):.1e}"
            text = f"{how[0]:g}, {how[1]:g} | {took:.3f} | {taken} | {errors}"
            print(f"| function + one use | {text} |", flush=True)
            del M
    if "compress" in given or only == "kept":
        for how, more in ((SETTINGS[0], {}), (SETTINGS[0], {"compress": True})):
            M = normal(how, **more)
            print(*(line for line in M.plan(device).splitlines() if "function" in line))
            once, this, taken = seconds(lambda: M(b), 5)  # noqa: B023
            took, image, high = seconds(lambda: solve(M, b), 1)  # noqa: B023
            text = f"{1e3 * once:.1f} ms, {taken}; the solve {took:.2f} s, {high}"
            errors = f"{off(this, reference):.1e} | {off(image, exact):.1e}"
            name = "kept where the samples reach" if more else "whole"
            print(
                f"| {name} | {how[0]:g}, {how[1]:g} | {text} | {errors} |", flush=True
            )
            del M, this, image


if __name__ == "__main__":
    budget = given.get("budget")
    if "card" in given:  # as on a smaller card: the rest of this one is taken
        left = torch.cuda.mem_get_info()[0] - _stream._bytes(given["card"])
        taken = Taken(left)
    with mr.memory(budget=budget) if budget else contextlib.nullcontext():
        main()
