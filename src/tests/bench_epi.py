"""Large EPI, GRAPPA and simultaneous multislice: a case and a way a process.

    python src/tests/bench_epi.py                      # every case and way
    python src/tests/bench_epi.py --case col32 --way sense

The matrices, accelerations, kernels (9 x 9 in plane) and twelve virtual coils
are those of pulserver's EPI reconstruction and of pulserver-experiments
(epi/cheap3d/cheap3d.py, epi/cheap2d/cheap2d.py and its pattern of lines).
Every line has the time of one frame and the peak memory: on a CPU what the
process grew by, on a card what PyTorch held at most.
"""

import argparse
import json
import math
import pathlib
import statistics
import subprocess
import sys
import time

import torch
from card_memory import Taken

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))
from patterns import lattice  # noqa: E402

# matrix (z or bands, phase encodes, readout), Ry, Rz, acquired fraction
CASES = {
    "col32": ((32, 432, 496), 4, 2, 0.75),
    "lam3d": ((40, 270, 310), 3, 2, 0.75),
    "caipi2mm": ((90, 128, 128), 2, 3, 1.0),
    "hcp": ((5, 136, 156), 2, 5, 7 / 8),
    "mb1mm": ((4, 240, 240), 3, 4, 7 / 8),
}
#: Slices excited together, and not a volume: slice GRAPPA, then GRAPPA in plane.
MULTIBAND = ("hcp", "mb1mm")
WAYS = (
    "sense",
    "unfold",
    "bartorch-sense",
    "bartorch-unfold",
    "bartorch-grappa",
    "grappa",
    "grappa-kernels",
)


def scene(shape, coils):
    """Smooth coil maps of unit root sum of squares, and an object."""
    z, y, x = torch.meshgrid(
        *(torch.linspace(-1, 1, n + 1)[:n] for n in shape), indexing="ij"
    )
    maps = torch.empty(coils, *shape, dtype=torch.complex64)
    for c in range(coils):
        a = 2 * math.pi * c / coils
        h = 0.8 * (-1) ** c
        d = (x - 1.2 * math.cos(a)) ** 2 + (y - 1.2 * math.sin(a)) ** 2 + (z - h) ** 2
        phase = 1.5 * (math.cos(a) * y - math.sin(a) * x) + h * z
        maps[c] = torch.polar(torch.exp(-0.9 * d), phase)
    maps /= maps.abs().square().sum(0).sqrt()
    inside = (x / 0.8) ** 2 + (y / 0.7) ** 2 < 1
    image = inside * (1 + 0.4 * torch.cos(9 * x) * torch.sin(7 * y + 3 * z))
    return maps, image.to(torch.complex64)


BALLAST = [None, 0]  # memory of the card taken away, and how much


def leave_free(gib):
    """Takes all of the card but ``gib`` GiB."""
    free, _ = torch.cuda.mem_get_info()
    BALLAST[1] = max(0, round(free / 2**20 - 1024 * gib))
    BALLAST[0] = Taken(BALLAST[1] * 2**20)


def rss_reset():
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


def rss(key):
    with open("/proc/self/status") as f:
        return next(int(r.split()[1]) for r in f if r.startswith(key)) / 1024


def on_ramps(A, device="cpu"):
    """``A`` with its samples where a gradient that ramps up and down takes them, twice
    as many as the grid has."""
    import mrlang as mr

    n = A.oshape[-1]
    grid = (torch.arange(n) - n // 2) / n
    taken = 0.5 * torch.sin(torch.linspace(-1.4, 1.4, 2 * n))
    given = grid.to(device), taken.to(device), n, A.oshape
    return mr.RampResampling(*given, regularization=0) @ A


def timed(f, device, repeats):
    card = device.type == "cuda"
    if card:
        base = torch.cuda.memory_allocated() / 2**20
        torch.cuda.reset_peak_memory_stats()
    else:
        rss_reset()
        base = rss("VmRSS")
    f()
    if card:
        torch.cuda.synchronize()
    times = []
    while len(times) < repeats and sum(times) < 20:
        t = time.perf_counter()
        f()
        if card:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    peak = torch.cuda.max_memory_allocated() / 2**20 if card else rss("VmHWM")
    # PyTorch keeps what it took, and FFT plans stay: all this process and its
    # neighbours hold on the card, without the ballast.
    whole = {}
    if card:
        free, total = torch.cuda.mem_get_info()
        whole["card_MiB"] = round((total - free) / 2**20) - BALLAST[1]
    return {
        **whole,
        "ms": round(1e3 * statistics.median(times), 2),
        "added_MiB": round(peak - base),
        "held_MiB": round(base),
        "runs": len(times),
    }


def grappa_kernel_size(cell):
    """Along z one entry where it is sampled in full, else past one period."""
    nz = cell.shape[0]
    return (1 if nz == 1 else nz + 1 + nz % 2, 9, 9)


def way(name, case, coils, device, repeats):
    shape, ry, rz, pf = CASES[case]
    maps, image = scene(shape, coils)
    m = lattice(shape, ry, rz, pf)
    mask = m[:, :, None].expand(shape)
    maps, image = maps.to(device), image.to(device)
    t0 = time.perf_counter()
    if name == "sense":
        import mrlang as mr

        A = mr.Sense(maps, mask=mask[:, :, :1].to(device).float())
        out = timed(lambda: A.N(image), device, repeats)
        out["plan"] = str(A.N.plan(device.type))
        return out
    if name in ("unfold", "bartorch-unfold"):  # one solve, exact on the pattern
        if case in MULTIBAND:
            return {"skipped": "sets of maps"}
        if name == "unfold":
            import mrlang as mr

            y = mr.Sense(maps, mask=mask[:, :, :1].to(device).float())(image)
            U = mr.SenseUnfolding(maps, mask[:, :, :1], 1e-3)
        else:
            import bartorch as bt

            pattern = mask.to(device).float()
            y = bt.linop.CartesianSense(maps, shape, pattern=pattern)(image)
            U = bt.apps.SenseUnfolding(maps, pattern, 1e-3)
        del maps
        made = time.perf_counter() - t0
        out = timed(lambda: U(y), device, repeats)
        out["error"] = round(float((U(y) - image).norm() / image.norm()), 4)
        return {**out, "made_s": round(made, 1)}
    import bartorch as bt

    if case in MULTIBAND and name == "grappa-kernels":
        return {"skipped": "sets of maps are not kept as kernels"}
    if name == "bartorch-sense":
        A = bt.linop.CartesianSense(maps, shape, pattern=mask.to(device).float())
        return timed(lambda: A.normal(image), device, repeats)
    axes = (1, 2, 3)
    full = bt.fft(maps * image, axes, unitary=True)
    if case in MULTIBAND:
        return multiband(name, full, maps, image, m, device, repeats, t0)
    from bartorch.tools._grappa import grappa, grappa_kernel, lattice_cell

    cell = lattice_cell(mask)
    acs = tuple(
        slice(n // 2 - min(n, 32) // 2, n // 2 + min(n, 32) // 2) for n in shape
    )
    acs = (acs[0] if shape[0] > 32 else slice(None), *acs[1:])
    y = full * mask.to(device)
    if name == "bartorch-grappa":
        size = grappa_kernel_size(cell)
        kernels = grappa_kernel(full[(slice(None), *acs)], cell, size)
        made = time.perf_counter() - t0

        def frame():
            filled = grappa(y, kernels, cell)
            coil_images = bt.fft(filled, axes, inverse=True, unitary=True)
            return (maps.conj() * coil_images).sum(0)

        out = timed(frame, device, repeats)
        out["error"] = round(float((frame() - image).norm() / image.norm()), 4)
        return {**out, "made_s": round(made, 1)}
    import mrlang as mr

    acs, kept = full[(slice(None), *acs)].clone(), name == "grappa-kernels"
    del full
    G = mr.Grappa(acs, mask, grappa_kernel_size(cell))
    C = mr.CoilKernels(mr.coil_kernels(maps, 24), shape) if kept else None
    C = C or mr.Coils(maps, shape)
    A = C.H @ mr.FFT(maps.shape, axes=axes).H @ G
    return ours(A, y, image, t0, device, repeats)


def ours(A, y, image, t0, device, repeats):
    """Timed, with nothing left of the maps the operator was made from."""
    made = time.perf_counter() - t0
    out = timed(lambda: A(y), device, repeats)
    out["error"] = round(float((A(y) - image).norm() / image.norm()), 4)
    return {**out, "made_s": round(made, 1), "plan": A.plan(device.type)[:300]}


def multiband(name, full, maps, image, m, device, repeats, t0):
    """Split-slice GRAPPA, GRAPPA in plane for every band, coils combined: a
    step at a time in k-space (bartorch), and as one weight per voxel, band and
    acquired coil behind the transforms."""
    import bartorch as bt
    from bartorch.tools._grappa import grappa, grappa_kernel, lattice_cell

    count, ny, nx = maps.shape[1:]
    single = bt.fft(full, (1,), inverse=True, unitary=True).transpose(0, 1)
    s = maps.transpose(0, 1).contiguous()  # (bands, coils, y, x)
    lines = m.any(0).nonzero().flatten()
    part = m[:, lines].int().argmax(0)
    encoding = bt.fft(torch.eye(count, dtype=maps.dtype), (0,), unitary=True)
    encoding = encoding[part].T.to(device)
    read = single[:, :, lines.to(device)].contiguous()
    collapsed = (read * encoding[:, None, :, None]).sum(0)
    cell = lattice_cell(m.any(0)[:, None].expand(ny, nx))
    acs = single[:, :, ny // 2 - 16 : ny // 2 + 16, nx // 2 - 16 : nx // 2 + 16]
    if name == "bartorch-grappa":
        G = bt.linop.SliceGrappa(read, encoding, (9, 9))
        kernels = [grappa_kernel(acs[b], cell, (9, 9)) for b in range(count)]
    made = time.perf_counter() - t0

    def frame():
        apart = G(collapsed) / encoding[:, None, :, None]
        out = []
        for b in range(count):
            plane = torch.zeros(maps.shape[0], ny, nx, dtype=maps.dtype, device=device)
            plane[:, lines.to(device)] = apart[b]
            filled = grappa(plane, kernels[b], cell)
            images = bt.fft(filled, (1, 2), inverse=True, unitary=True)
            out.append((s[b].conj() * images).sum(0))
        return torch.stack(out)

    if name == "bartorch-grappa":
        out = timed(frame, device, repeats)
        out["error"] = round(float((frame() - image).norm() / image.norm()), 4)
        return {**out, "made_s": round(made, 1)}
    import mrlang as mr

    # The phase of a band runs linearly over the lines, here to all of them.
    ry = int(lines[1] - lines[0])
    step = torch.angle(encoding[:, 1] / encoding[:, 0]) / ry
    along = torch.arange(ny, device=device) - lines[0].item()
    phase = torch.polar(torch.ones((), device=device), step[:, None] * along)
    phase = phase * encoding[:, :1]
    on = m.any(0)[:, None].expand(ny, nx)
    S = mr.SliceGrappa(single, phase, on, (9, 9))
    G = mr.Grappa(acs, on, (9, 9))
    C = mr.Coils(maps, image.shape)
    A = C.H @ mr.FFT(G.oshape, axes=(2, 3)).H @ G @ S
    y = torch.zeros(maps.shape[0], ny, nx, dtype=maps.dtype, device=device)
    y[:, lines.to(device)] = collapsed
    return ours(A, y, image, t0, device, repeats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--way", choices=WAYS)
    parser.add_argument("--coils", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--free", type=float, help="GiB of the card left free")
    parser.add_argument("--tile", type=int, help="lines side by side in a block")
    parser.add_argument(
        "--bare", action="store_true", help="without transforms: wrong, for timing"
    )
    args = parser.parse_args()
    if args.case and args.way:
        if args.tile or args.bare:
            from mrlang._runtime import tune_lines

            tune_lines(strided=args.tile or 0, bare=int(args.bare))
        if args.free:
            leave_free(args.free)
        got = way(
            args.way, args.case, args.coils, torch.device(args.device), args.repeats
        )
        print(
            json.dumps({"case": args.case, "way": args.way, "coils": args.coils, **got})
        )
        return
    for case in [args.case] if args.case else CASES:
        for name in [args.way] if args.way else WAYS:
            command = [sys.executable, __file__, "--case", case, "--way", name]
            command += ["--coils", str(args.coils), "--device", args.device]
            command += ["--free", str(args.free)] if args.free else []
            done = subprocess.run(command, capture_output=True, text=True)
            said = done.stdout.strip().split("\n")[-1]
            print(said if done.returncode == 0 else done.stderr[-400:], flush=True)


if __name__ == "__main__":
    main()
