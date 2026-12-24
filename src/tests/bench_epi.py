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
import statistics
import subprocess
import sys
import time

import torch

# matrix (z or bands, phase encodes, readout), Ry, Rz, acquired fraction
CASES = {
    "col32": ((32, 432, 496), 4, 2, 0.75),
    "lam3d": ((40, 270, 310), 3, 2, 0.75),
    "caipi2mm": ((90, 128, 128), 2, 3, 1.0),
    "hcp": ((5, 136, 156), 2, 5, 7 / 8),
}
WAYS = ("sense", "bartorch-sense", "bartorch-grappa", "grappa-image")


def lattice(shape, ry, rz, pf):
    """Every ``ry``-th line, at one partition in ``rz`` that moves on by a
    step a line (two for five bands, as in the multiband pattern)."""
    nz, ny, _ = shape
    step = 2 if rz == 5 else 1
    first = ny - round(pf * ny)
    m = torch.zeros(nz, ny, dtype=torch.bool)
    for y in range(ny):
        if y >= first and (y - ny // 2) % ry == 0:
            start = nz // 2 + step * ((y - ny // 2) // ry)
            m[(torch.arange(nz) - start) % rz == 0, y] = True
    return m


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


def rss_reset():
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")


def rss(key):
    with open("/proc/self/status") as f:
        return next(int(r.split()[1]) for r in f if r.startswith(key)) / 1024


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
    return {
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
        out["plan"] = str(A.N.plan())[:200]
        return out
    import bartorch as bt

    if name == "bartorch-sense":
        A = bt.linop.CartesianSense(maps, shape, pattern=mask.to(device).float())
        return timed(lambda: A.normal(image), device, repeats)
    axes = (1, 2, 3)
    full = bt.fft(maps * image, axes, unitary=True)
    if case == "hcp":
        return multiband(name, full, maps, m, device, repeats, t0)
    from bartorch.tools._grappa import grappa, grappa_kernel, lattice_cell

    cell = lattice_cell(mask)
    acs = tuple(
        slice(n // 2 - min(n, 32) // 2, n // 2 + min(n, 32) // 2) for n in shape
    )
    acs = (acs[0] if shape[0] > 32 else slice(None), *acs[1:])
    kernels = grappa_kernel(full[(slice(None), *acs)], cell, grappa_kernel_size(cell))
    y = full * mask.to(device)
    del full
    made = time.perf_counter() - t0
    if name == "bartorch-grappa":

        def frame():
            filled = grappa(y, kernels, cell)
            coil_images = bt.fft(filled, axes, inverse=True, unitary=True)
            return (maps.conj() * coil_images).sum(0)

        return {**timed(frame, device, repeats), "made_s": round(made, 1)}
    if name == "grappa-image":
        import mrlang as mr

        weights = image_weights(kernels, maps)
        A = mr.FFT(maps.shape, axes=axes, centred=True) @ mr.Coils(
            weights.conj(), shape
        )
        made = time.perf_counter() - t0
        out = timed(lambda: A.H(y), device, repeats)
        got = A.H(y)
        filled = grappa(y, kernels, cell)
        ref = (maps.conj() * bt.fft(filled, axes, inverse=True, unitary=True)).sum(0)
        out["differs"] = float((got - ref).norm() / ref.norm())
        return {**out, "made_s": round(made, 1)}
    raise ValueError(name)


def multiband(name, full, maps, m, device, repeats, t0):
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
    G = bt.linop.SliceGrappa(read, encoding, (9, 9))
    collapsed = (read * encoding[:, None, :, None]).sum(0)
    cell = lattice_cell(m.any(0)[:, None].expand(ny, nx))
    acs = single[:, :, ny // 2 - 16 : ny // 2 + 16, nx // 2 - 16 : nx // 2 + 16]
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
        return {**timed(frame, device, repeats), "made_s": round(made, 1)}
    import mrlang as mr

    # The phase of a band runs linearly over the lines: a step a line.
    ry = int(lines[1] - lines[0])
    step = torch.angle(encoding[:, 1] / encoding[:, 0]) / ry
    along = torch.arange(ny, device=device) - lines[0].item()
    phase = torch.polar(torch.ones(()), step[:, None] * along) * encoding[:, :1]
    weights = torch.stack(
        [
            image_weights(
                kernels[b],
                s[b],
                (G.kernels[b], step[b], ry),
            )
            for b in range(count)
        ]
    )
    # The adjoint of the encoding conjugates both, so both go in that way.
    gain = 1 / encoding.abs()[0, 0] ** 2
    A = mr.Sense(
        (weights * gain).conj(), slice_phase=phase[:, :, None].expand(-1, ny, nx)
    )
    y = torch.zeros(maps.shape[0], ny, nx, dtype=maps.dtype, device=device)
    y[:, lines.to(device)] = collapsed
    made = time.perf_counter() - t0
    out = timed(lambda: A.H(y), device, repeats)
    ref = frame()
    out["differs"] = float((A.H(y) - ref).norm() / ref.norm())
    return {**out, "made_s": round(made, 1)}


def image_weights(kernels, maps, before=None):
    """One weight per voxel and acquired coil: the kernels of all the classes
    as one convolution, seen in the image, times the maps of the combination.
    ``before``: the slice kernels that act first, their phase a line and the
    lines between theirs."""
    coils, shape = maps.shape[0], maps.shape[1:]
    d = len(shape)
    reach = [max(int(o[:, a].abs().max()) for _, o, _ in kernels) for a in range(d)]
    W = torch.zeros(coils, coils, *(2 * r + 1 for r in reach)).to(maps)
    for _, offsets, w in kernels:
        at = (offsets + torch.tensor(reach)).T
        W[(slice(None), slice(None), *at)] = w.reshape(coils, coils, -1)
    W[(range(coils), range(coils), *reach)] = 1
    seen = in_image(W, shape, maps)
    if before is not None:
        K, step, ry = before
        K = K.reshape(coils, coils, 9, 9)
        rows = torch.arange(-4, 5, device=maps.device) * ry
        U = torch.zeros(coils, coils, 8 * ry + 1, 9).to(maps)
        U[:, :, rows + 4 * ry] = K * torch.polar(torch.ones(()), step * rows)[:, None]
        first = torch.stack(list(in_image(U, shape, maps)), 1)
        second = torch.stack(list(seen), 1)
        combined = (maps.conj()[:, None] * second).sum(0)
        return (combined[:, None] * first).sum(0)
    out = torch.zeros_like(maps)
    for c, w in enumerate(seen):
        out[c] = (maps.conj() * w).sum(0)
    return out


def in_image(W, shape, like):
    """The kernels to coil j from coil c as weights ``(j, *shape)``, c by c."""
    turns = []
    for n, size in zip(shape, W.shape[2:], strict=True):
        r = size // 2
        places = (torch.arange(n) - n // 2)[:, None] * torch.arange(-r, r + 1) / n
        turns.append(torch.polar(torch.ones(()), -2 * math.pi * places).to(like))
    for c in range(W.shape[1]):
        w = W[:, c]
        for axis, turn in enumerate(turns):
            w = torch.movedim(torch.tensordot(w, turn, ([1 + axis], [1])), -1, 1 + axis)
        yield w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--way", choices=WAYS)
    parser.add_argument("--coils", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.case and args.way:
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
            done = subprocess.run(command, capture_output=True, text=True)
            said = done.stdout.strip().split("\n")[-1]
            print(said if done.returncode == 0 else done.stderr[-400:], flush=True)


if __name__ == "__main__":
    main()
