# ruff: noqa: E402
"""The Deli-CS size solve (see src/tests/bench_tolerance.py) by the Toeplitz NUFFT
and on samples that iGROG moved to the grid, by mrlang and by bartorch.

    python bench/gridded_normal.py [cuda|cpu] [form=toeplitz|gridded]
        [who=mrlang|bartorch] [mq=DIR] [maps=24] [card=8G]
        [normal=lines] [n=256] [keep=DIR] [slots=1|2] [share=0.5] [plan=1]
        [steps=1] [grid=mrlang|bartorch] [solve=0]

The gridding is ``tools.igrog`` for mrlang, with the calibrations, groups and
weights of mri2qmap-bartorch's ``gridded_encoding`` (src/mri2qmap/encoding.py,
over bartorch's ``igrog``), which bartorch uses, from its sources in ``mq``.
``grid=bartorch`` hands mrlang what that makes for bartorch's
``CartesianSense``: positions, weights and samples.  One form and one library
per process, so that no memory is shared.  ``maps=24`` keeps
the coils as k-space kernels of that size, bartorch's default there; the whole
maps lie on the card without it.  ``keep`` stores
each solve's image and prints how far it is from those already there.  Peaks are
all the process takes of the card.  ``steps`` prints that of each step of
mrlang's preparation, and what lies there after it.

The spirals make fewer turns than those of synthetic.py, because iGROG needs
neighbouring samples within 3.75 grid cells.  A bartorch without ``cg_normal`` is
solved by mrlang's cg around bartorch's normal operator.
"""

import pathlib
import sys
import time
import types

given = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
device = next((a for a in sys.argv[1:] if "=" not in a), "cuda")
turns = 2.7 / 256 * int(given.get("n", 256))
sys.argv = ["x", device, "case=delics", f"turns={turns}"]
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src" / "tests"))
sys.path.insert(0, str(pathlib.Path(given.get("mq", ".")) / "src"))
import bench_tolerance as B
import mrlang as mr
import torch
from card_memory import host_peak, peak
from mrlang import _nufft, _schedules, _stream

ours = given.get("grid", "mrlang") == "mrlang"
form, who = given.get("form", "gridded"), given.get("who", "mrlang")
edge = int(given["maps"]) if "maps" in given else None
normal = given.get("normal", True)  # "lines", "pairs": the kernels of mrlang's
B.n = int(given.get("n", 256))
if "slots" in given:  # how much of a function in host memory is on the card
    _nufft.SLOTS = int(given["slots"])
if "share" in given:  # of the budget, what a schedule may hold for one coil
    _schedules.SHARE = float(given["share"])
cuda = device == "cuda"
if cuda:
    torch.zeros(1, device=device)
    ballast = torch.empty(0, dtype=torch.uint8)
    if "card" in given:
        left = torch.cuda.mem_get_info()[0] - _stream._bytes(given["card"])
        ballast = torch.empty(left, dtype=torch.uint8, device=device)
    empty = torch.cuda.mem_get_info()[0]


def timed(f, repeats=1):
    best = float("inf")
    for _ in range(repeats):
        out = None
        start = time.perf_counter()
        out = f()
        if cuda:
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best, out


def highest(f):
    """MiB of the card in use at the highest point of ``f``, or those of host
    memory that it adds."""
    if not cuda:
        return host_peak(f)
    torch.cuda.empty_cache()
    held = (empty - torch.cuda.mem_get_info()[0]) / 2**20
    return held + peak(f)[1]


def gridded(data, maps, basis):
    """bartorch's gridded encoding and samples, and what it was built from."""
    from bartorch import linop, tools
    from bartorch.tools import _igrog

    if not hasattr(tools, "igrog"):
        tools.igrog = _igrog.igrog
    from mri2qmap.encoding import gridded_encoding

    table, make = {}, linop.CartesianSense
    linop.CartesianSense = lambda *a, **k: table.update(k) or make(*a, **k)
    try:
        dictionary = types.SimpleNamespace(rank=basis.shape[0], modes=basis)
        A, y = gridded_encoding(data, maps, dictionary, device=device, coil_kernel=edge)
    finally:
        linop.CartesianSense = make
    return A, y, table


def moved(data, weights):
    """The same by mrlang: places, weights and weighted samples on the card."""
    from mrlang import tools

    frames, parts = len(data.traj), []
    edges = torch.linspace(0, frames, 5).round().long().tolist()
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        some = data.kspace[:, a:b], data.traj[a:b], 24, data.dcf[a:b]
        parts.append(tools.calibration(*some, device=device))
    group = torch.bucketize(torch.arange(frames), torch.tensor(edges[1:-1]), right=True)
    how = dict(group=group, device=device)
    g = tools.igrog(data.kspace, data.traj, data.shape, parts, **how)
    w = g.weights().mul_(weights.reshape(g.places.shape)).to(device)
    return g.places.to(device), w, g.samples.to(device).mul_(w)


def said():
    """Who holds the card, for when it is full."""
    from mrlang import _runtime

    lib = _runtime.runtime("cuda")
    held = {
        "taken": empty - torch.cuda.mem_get_info()[0],
        "PyTorch, in use": torch.cuda.memory_allocated() - ballast.numel(),
        "PyTorch, idle": torch.cuda.memory_reserved() - torch.cuda.memory_allocated(),
        "transforms' work area": lib.mrlang_cuda_fft_held_bytes(),
        "kernels' temporaries": lib.mrlang_cuda_cached_bytes(),
    }
    text = ", ".join(f"{k} {v / 2**20:.0f} MiB" for k, v in held.items())
    # PyTorch hands back whole segments only: one with a tensor in it stays.
    for seg in torch.cuda.memory_snapshot():
        idle = seg["total_size"] - seg["allocated_size"]
        if idle >= 2**24:
            text += f"\n  segment of {seg['total_size'] / 2**20:.0f} MiB, "
            text += f"{seg['allocated_size'] / 2**20:.0f} in use:"
            for block in seg["blocks"]:
                text += f" {block['size'] / 2**20:.0f} {block['state']},"
    return text


def main():
    maps, traj, basis, weights, x = B.problem()
    n, frames = B.n, traj.shape[0]
    exact = mr.Sense(
        maps.to(device), traj=traj.to(device), basis=basis.to(device),
        tolerance=1e-6, upsampling=2.0,
    )  # fmt: skip
    kspace = exact(x.to(device)).cpu()
    del exact
    if cuda:
        torch.cuda.empty_cache()
    data = types.SimpleNamespace(
        kspace=kspace.reshape(B.coils, frames, 6, -1),
        traj=traj.reshape(frames, 6, -1, 3).contiguous(),
        dcf=weights.reshape(frames, 6, -1).square(),
        shape=(n, n, n),
        coils=B.coils,
    )
    shape = (B.coils, basis.shape[0], n, n, n)
    how = {"basis": basis.to(device)}
    if who == "mrlang" and edge:
        kernels = mr.coil_kernels(maps, edge).to(device)
        C = mr.CoilKernels(kernels, shape[1:])
    elif who == "mrlang":
        C = mr.Coils(maps.to(device), shape[1:])

    def stepped():
        """What each step of preparing the gridded form takes, by itself."""
        kept = {}

        def step(name, f):
            top = highest(lambda: kept.update({name: f()}))
            now = (empty - torch.cuda.mem_get_info()[0]) / 2**20
            print(f"  {name}: peak {top:.0f} MiB, then {now:.0f}; {said()}")
            return kept[name]

        if ours:
            found = step("gridding", lambda: list(moved(data, weights)))
            places, w, y = found
            kept.clear()
            found.clear()
            S = step(
                "tables",
                lambda: mr.Sampled(places, shape, ndim=3, weights=w, flat=True, **how),
            )
            del places, w
            return rest(step, S, y)
        found = step("gridding", lambda: list(gridded(data, maps, basis)))
        y, table = found[1], found[2]
        kept.clear()
        found.clear()
        S = step(
            "tables",
            lambda: mr.Sampled(
                table["positions"].to(device),
                shape,
                ndim=3,
                weights=table["weights"].real.to(device),
                **how,
            ),
        )
        table.clear()
        y = step("samples", lambda: y.to(device))
        rest(step, S, y)

    def rest(step, S, y):
        A = S @ mr.FFT(shape, axes=(2, 3, 4)) @ C
        b = step("adjoint", lambda: A.H(y))
        N = step("function", lambda: A.N)
        step("normal", lambda: N(b))
        print(A.H.plan(device))

    def prepare():
        """The normal operator, used once, and ``A^H y``."""
        if form == "gridded" and who == "mrlang" and ours:
            places, w, y = moved(data, weights)
            S = mr.Sampled(places, shape, ndim=3, weights=w, flat=True, **how)
            A = S @ mr.FFT(shape, axes=(2, 3, 4)) @ C
        elif form == "gridded":
            A, y, table = gridded(data, maps, basis)
            if who == "mrlang":
                del A
                S = mr.Sampled(
                    table["positions"].to(device),
                    shape,
                    ndim=3,
                    weights=table["weights"].real.to(device),
                    **how,
                )
                A = S @ mr.FFT(shape, axes=(2, 3, 4)) @ C
                y = y.to(device)
        elif who == "mrlang":
            w = weights.to(device)
            k = traj.to(device).contiguous()
            A = mr.NUFFT(k, shape, weights=w, toeplitz=normal, **how) @ C
            y = kspace.to(device) * w
        else:
            from mri2qmap.encoding import encoding

            dictionary = types.SimpleNamespace(rank=basis.shape[0], modes=basis)
            A = encoding(data, maps, dictionary, device=device, coil_kernel=edge)
            y = data.kspace * data.dcf.sqrt()
        if who == "mrlang":
            b = A.H(y)
            N = A.N
            try:
                N(b)
            except RuntimeError:
                if cuda:
                    print(f"  {said()}\n{N.plan(device)}", flush=True)
                raise
        else:
            b = A.adjoint(y).to(device)
            N = A.gram()
            N(b)
        return A, N, b

    def solve():
        if who == "mrlang":
            return B.experiment(N, b, diagonal)
        from bartorch import optim

        if not hasattr(optim, "cg_normal"):
            return B.experiment(mr.TorchOp(N, b.shape, b.shape, N), b, diagonal)
        z = None
        for level in (None, *B.LEVELS):  # B.experiment by the solver of its recon.py
            rho = 0.0 if level is None else 0.05 * diagonal / level**2
            rhs = b if z is None else b + rho * z
            steps = 10 if level is None else 3
            z = optim.cg_normal(rhs, A, rho, x0=z, maxiter=steps, device=device)
        return z

    if "steps" in given:
        return stepped()
    took, (A, N, b) = timed(prepare)
    v = torch.randn_like(b).sgn()
    diagonal = float(torch.vdot(v.ravel(), N(v).ravel()).real / v.norm() ** 2)
    del v
    once, _ = timed(lambda: N(b), 5)
    if who == "mrlang" and "plan" in given:
        print(N.plan(device))
    if given.get("solve") == "0":
        A = N = b = None
        first = highest(prepare)
        print(
            f"| {who} | prepare {took:.2f} s, {first:.0f} MiB | {1e3 * once:.1f} ms |"
        )
        return
    solved, z = timed(solve)
    z = z.cpu()
    top = highest(solve)
    A = N = b = None
    first = highest(prepare)
    print(
        f"| {form} | {who} {given.get('normal', '')} | "
        f"card {given.get('card', 'whole')} | "
        f"maps {edge or 'whole'} | prepare {took:.2f} s, "
        f"{first:.0f} MiB | normal {1e3 * once:.1f} ms | 34 steps {solved:.2f} s, "
        f"{top:.0f} MiB | error {B.off(z, x):.2e} |",
        flush=True,
    )
    if "keep" in given:
        folder = pathlib.Path(given["keep"])
        for file in sorted(folder.glob("*.pt")):
            other = torch.load(file, weights_only=True)
            print(f"  from {file.stem}: {B.off(z, other):.2e}")
        torch.save(z, folder / f"{form}-{who}.pt")


main()
