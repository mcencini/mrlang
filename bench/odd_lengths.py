"""Normal operators at lengths no line kernel transforms, such as 82 = 2 x 41, 74, 262
and odd ones, next to the nearest that one does: every way there is, a process each.

    python bench/odd_lengths.py --lock ~/a40.lock --out odd.jsonl [--only 82]

``plain`` is the library's transform between passes of its own, ``callbacks`` has these
passes inside the library's kernels, ``lines`` asks for a line kernel (which hands over
to the plain one), and ``filled`` is the same circulant on a longer grid along the axes
in question alone: at least 2 n - 1, so that nothing wraps, as Bluestein's transform
turns a length into a convolution, but once for the pair of transforms.  ``columns``
leaves out the transforms along whole readouts, which cancel, whatever the size.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

#: kind: points (every sample on its own), lines (whole readouts), slices, cine, basis.
CASES = [
    ("points", (160, 160, 160), 8, 1),
    ("points", (164, 160, 160), 8, 1),
    ("points", (160, 160, 164), 8, 1),
    ("points", (164, 164, 164), 8, 1),
    ("points", (135, 135, 135), 8, 1),
    ("points", (134, 134, 134), 8, 1),
    ("lines", (160, 160, 160), 8, 1),
    ("lines", (160, 164, 160), 8, 1),
    ("lines", (164, 164, 160), 8, 1),
    ("lines", (160, 160, 164), 8, 1),
    ("lines", (64, 64, 80), 8, 1),
    ("lines", (64, 64, 82), 8, 1),
    ("slices", (40, 256, 256), 8, 1),
    ("slices", (40, 262, 256), 8, 1),
    ("slices", (40, 262, 262), 8, 1),
    ("slices", (40, 255, 255), 8, 1),
    ("slices", (4, 192, 80), 8, 1),
    ("slices", (4, 192, 82), 8, 1),
    ("cine", (30, 160, 160), 8, 1),
    ("cine", (30, 164, 160), 8, 1),
    ("basis", (80, 80, 80), 8, 4),
    ("basis", (80, 82, 82), 8, 4),
    ("basis", (82, 80, 80), 8, 4),
    ("basis", (80, 80, 82), 8, 4),
    ("basis", (64, 64, 64), 4, 16),
    ("basis", (64, 64, 64), 4, 17),
]
WAYS = {
    "plain": {"MRLANG_LINES": "0"},
    "callbacks": {"MRLANG_LINES": "callbacks"},
    "lines": {"MRLANG_LINES": "1"},
    "filled": {"MRLANG_LINES": "1"},
    "columns": {"MRLANG_LINES": "1"},
    "default": {},
}


def longer(n: int) -> int:
    """The grid of an axis of ``n``: its own, or a longer one that is transformed."""
    from mrlang import _runtime

    if _runtime.transforms(n):
        return n
    return _runtime.line_length(2 * n - 1)


def filled(maps, w, spatial, axis):
    """``S^H F^H w F S`` as a product of zero-filled images.  ``w`` is centred, and its
    last axes are ``spatial``; ``axis``: where coefficients meet, or None."""
    import torch
    from mrlang._linop import FFT, Coils, Diagonal, Mix, Pad, _Compose

    d, long = len(spatial), [longer(n) for n in spatial]
    axes = tuple(range(-d, 0))
    w = w.expand(*w.shape[:-d], *spatial)
    h = torch.fft.ifftn(torch.fft.ifftshift(w, axes), dim=axes)
    for a, n, m in zip(axes, spatial, long, strict=True):
        if m == n:
            continue
        there = torch.arange(m, device=h.device)
        apart = torch.where(there < n, there, there - m)
        seen = (apart > -n).to(h.real.dtype)  # nothing asks for the others
        h = h.index_select(a, apart % n) * seen.view(-1, *(1,) * (-a - 1))
    W = torch.fft.fftn(h, dim=axes).real.contiguous()
    coils = maps.shape[0]
    small = maps.shape if axis is None else (coils, axis, *spatial)
    big = (*small[:-d], *long)
    S = Coils(maps, small[1:])
    if big != tuple(small):
        P = Pad(small, big, corner=True)
    F = FFT(big, axes=tuple(range(len(big) - d, len(big))), centred=False)
    M = Diagonal(W, big) if axis is None else Mix(W, big, axis=1, packed=True)
    first = [S, P, F] if big != tuple(small) else [S, F]
    return _Compose([*(f.H for f in first), M, *reversed(first)])


def timed(kind, spatial, coils, rank, way, device="cuda"):
    import torch

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
    import mrlang as mr
    from mrlang import _cost, _runtime

    if way == "columns":
        _cost.columned = lambda coils, image: True
    g = torch.Generator().manual_seed(1)
    torch.zeros(1, device=device)

    def mine() -> float:
        """MiB of this process by the driver's list, whoever counts them."""
        if device == "cpu":
            return 0
        ask = ["nvidia-smi", "--query-compute-apps=pid,used_memory"]
        said = subprocess.run(
            [*ask, "--format=csv,noheader,nounits"], capture_output=True, text=True
        ).stdout
        found = [v.split(",") for v in said.strip().split("\n") if "," in v]
        return sum(float(m) for p, m in found if int(p) == os.getpid())

    def cplx(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g).to(device)

    image = (rank, *spatial) if kind == "basis" else spatial
    maps = cplx(coils, *spatial)
    d = 2 if kind in ("slices", "cine") else 3
    if kind == "cine":
        maps = maps[:, 0]
    shape = [*spatial[:-1], spatial[-1] if kind == "points" else 1]
    if kind == "slices":  # one pattern for all of them
        shape[0] = 1
    frames = 20
    if kind == "basis":
        shape = [frames, *shape]
    mask = (torch.rand(*shape, generator=g) < 0.3).float().to(device)
    how = {}
    if kind == "basis":
        Q = torch.linalg.qr(torch.randn(frames, rank, generator=g))[0]
        how["basis"] = Q.T.contiguous().to(device)
    if kind == "cine":
        how["basis"] = (None,)
    if way == "filled":
        if kind == "basis":
            B, i = how["basis"], torch.tril_indices(rank, rank)
            w = torch.einsum("tf,tf,f...->t...", B[i[0]], B[i[1]], mask)
            N = filled(maps, w, spatial, rank)
        elif kind == "points" or kind == "lines":
            N = filled(maps, mask, spatial, None)
        else:
            each = maps if kind == "slices" else maps[:, None].expand(-1, *spatial)
            N = filled(each, mask, spatial[1:], None)
    else:
        N = mr.Sense(maps, mask=mask, **how).N
    x = cplx(*image)
    del mask
    y = N(x)
    if device == "cuda":
        torch.cuda.empty_cache()
        _runtime.release_scratch(device)
        before = mine()

    def once() -> float:
        t = time.perf_counter()
        N(x)
        if device == "cuda":
            torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - t)

    once()
    was, took, t = dict(_runtime.LINE_CALLS), [], time.perf_counter()
    while len(took) < 7 or (time.perf_counter() - t < 1 and len(took) < 200):
        took.append(once())
    calls = {k: _runtime.LINE_CALLS[k] - was[k] for k in was}
    out = {"case": kind, "shape": spatial, "coils": coils, "rank": rank, "way": way}
    out["ms"], out["least_ms"] = round(sorted(took)[len(took) // 2], 3), min(took)
    if device == "cuda":
        out["held_MiB"], out["applying_MiB"] = round(before), round(mine() - before)
    out["fused"], out["plain"] = (v // len(took) for v in calls.values())
    # Compared with sums in double precision.
    X, C = x.to(torch.complex128), maps.to(torch.complex128)
    axes = tuple(range(-d, 0))
    g.manual_seed(1)
    cplx(coils, *spatial)
    mask = (torch.rand(*shape, generator=g) < 0.3).double().to(device)
    want = 0
    for c in C:
        k = torch.fft.fftn(torch.fft.ifftshift(c * X, axes), dim=axes)
        k = torch.fft.fftshift(k, axes)
        if kind == "basis":
            B = how["basis"].double().to(torch.complex128)
            k = sum(
                torch.tensordot(b, m * torch.tensordot(b, k, 1), 0)
                for b, m in zip(B.T, mask, strict=True)
            )
        else:
            k = k * mask
        k = torch.fft.ifftn(torch.fft.ifftshift(k, axes), dim=axes)
        want = want + c.conj() * torch.fft.fftshift(k, axes)
    out["off"] = float(f"{float((y - want).norm() / want.norm()):.1e}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lock", help="a file that whoever uses the card holds")
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--only", help="cases with this in their shape or kind")
    parser.add_argument("--ways", default=",".join(WAYS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--child")
    args = parser.parse_args()
    if args.child:
        print(json.dumps(timed(*json.loads(args.child), device=args.device)))
        return
    for case in CASES:
        if args.only and args.only not in str(case):
            continue
        for way in args.ways.split(","):
            if way == "columns" and case[0] not in ("lines", "basis"):
                continue
            command = [sys.executable, __file__, "--device", args.device]
            command += ["--child", json.dumps([*case, way])]
            if args.lock:
                command = ["flock", args.lock, "timeout", "200", *command]
            env = {**os.environ, "MRLANG_WISDOM": "0", **WAYS[way]}
            done = subprocess.run(command, env=env, capture_output=True, text=True)
            line = done.stdout.strip().split("\n")[-1]
            if done.returncode:
                line = json.dumps([*case, way, done.stderr.strip()[-300:]])
            print(line, flush=True)
            if args.out:
                with args.out.open("a") as f:
                    f.write(line + "\n")


if __name__ == "__main__":
    main()
