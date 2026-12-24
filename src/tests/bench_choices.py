"""Random encodings, each run in every way there is: what the choice between
them (``src/mrlang/_choices.py``) is fitted to and checked against.

    python tests/bench_choices.py --seed 1 --count 12 --out timings.jsonl

As Halide trains its cost model on random programs (Adams et al. 2019,
src/autoschedulers/adams2019), so that nothing is tuned to a handful of favourite
cases. Every way runs in a process of its own, so that the peak memory is its own,
and one line is written for each: the encoding, its sizes, the way, the median time
and the peak. ``--schedules`` draws samples off the grid only and runs every
schedule of their normal operator, with whatever kernels a user gets: the frequency
sets, the doubled grid, bartorch's pairs and octet, the generated kernels whole and
in 2, 4 or 8 units. ``--slabs`` runs Cartesian ones with 1, 2, 4, ... coils in a
call. ``--protocols`` runs matrices as they are scanned (3D-EPI, fMRI,
multiband) and draws only coils and the encoding. ``--split held`` marks lines
that are never fitted, only predicted.
"""

import argparse
import json
import math
import os
import pathlib
import random
import statistics
import subprocess
import sys
import time

CASES = (
    "cartesian",
    "subspace",
    "cine",
    "wave",
    "shuffling",
    "stack",
    "radial",
    "radial-subspace",
)
WAYS = {
    "cuda": {
        "plain": {"MRLANG_LINES": "0"},
        "lines": {"MRLANG_LINES": "1", "MRLANG_LINES_FAST": "0"},
        "lines-dx": {"MRLANG_LINES": "1", "MRLANG_LINES_FAST": "1"},
        "callbacks": {"MRLANG_LINES": "callbacks"},
        "plain-each": {"MRLANG_LINES": "0"},
        **{k: {} for k in ("sets", "grid", "pairs", "octet", "units", "default")},
    },
    "cpu": {
        "plain": {"MRLANG_LINES_CPU": "0"},
        "lines": {},
        "plain-each": {"MRLANG_LINES_CPU": "0"},
        **{k: {} for k in ("sets", "grid", "pairs", "octet", "units", "default")},
    },
}


#: Matrices of the pulserver zoo's 3D-EPI, fMRI and structural scans, and slices
#: of a multiband one (frames: slices side by side).
PROTOCOLS = (
    (32, 432, 496),
    (40, 270, 310),
    (90, 128, 128),
    (320, 240, 240),
    (156, 136),
)


def protocol(rng: random.Random, i: int) -> dict:
    """The i-th of these matrices, over and over, with an encoding at random."""
    shape = list(PROTOCOLS[i % len(PROTOCOLS)])
    if len(shape) == 2:
        case = rng.choice(("cartesian", "subspace", "cine"))
    else:
        case = rng.choice(("cartesian", "subspace", "wave"))
    out = {"case": case, "shape": shape, "coils": rng.choice((12, 20, 32))}
    if case == "subspace":
        out["rank"] = rng.choice((3, 4))
    if case == "cine":
        out["frames"] = 5 * rng.choice((1, 4, 10))
    return out


def drawn_off_the_grid(rng: random.Random, device: str) -> dict:
    """Samples off the grid: images and volumes alike, cubes among them (the
    pair kernels take nothing else)."""
    largest = 256**3 if device == "cuda" else 96**3
    rank = rng.choice((1, 1, 2, 4, 4, 6))
    kind = rng.choice(("flat", "cube", "box"))
    while True:
        if kind == "flat":
            shape = [rng.choice((128, 192, 256, 320, 384, 512)) for _ in range(2)]
        elif kind == "cube":
            shape = [rng.choice((64, 96, 128, 192, 256))] * 3
        else:
            shape = [rng.choice((64, 96, 128, 160, 192, 224, 256)) for _ in range(3)]
        coils = rng.choice((1, 2, 4, 8, 16, 32))
        volume = math.prod(shape)
        if volume <= largest and volume * rank * coils <= 12 * largest:
            break
    out = {"case": "radial" if rank == 1 else "radial-subspace"}
    out |= {"shape": shape, "coils": coils}
    return out if rank == 1 else out | {"rank": rank}


def schedules(spec: dict) -> list[dict]:
    d = len(spec["shape"])
    names = ("sets", "grid", *(("pairs", "octet") if d == 3 else ()), "default")
    units = [{"variant": "units", "splits": s} for s in range(d + 1)]
    return [*({"variant": n} for n in names), *units]


def drawn_for_slabs(rng: random.Random, device: str) -> dict:
    """A Cartesian encoding with coils to take together or a few at a time."""
    volumes = rng.random() < 0.5
    while True:
        few, d = (64, 96, 128, 160, 192), 3
        if not volumes:
            few, d = (128, 192, 256, 320, 384, 512), 2
        shape = [rng.choice(few) for _ in range(d)]
        coils = rng.choice((4, 8, 16, 32) if volumes else (8, 16, 32, 64))
        rank = rng.choice((1, 4))
        if math.prod(shape) * coils * rank <= 256**3 * (4 if device == "cuda" else 1):
            break
    out = {"case": "subspace" if rank > 1 else "cartesian", "shape": shape}
    return out | {"coils": coils} | ({"rank": rank} if rank > 1 else {})


def slabs(spec: dict) -> list[dict]:
    """1, 2, 4, ... coils in a call, and what the planner takes."""
    sizes = [2**k for k in range(spec["coils"].bit_length()) if 2**k <= spec["coils"]]
    return [*({"variant": "plain", "slab": k} for k in sizes), {"variant": "default"}]


def drawn(rng: random.Random, device: str, cases=CASES) -> dict:
    """An encoding at random, not larger than the card or a patience allows."""
    card = device == "cuda"
    case = rng.choice(cases)
    lengths = [64, 96, 128, 144, 160, 192, 224, 256, 320, 384]
    flat = case == "cine" or (case.startswith("radial") and rng.random() < 0.3)
    largest = 256**3 if card else 128**3
    if case.startswith("radial"):
        largest //= 2
    rank = (
        rng.choice((2, 3, 4, 5, 6)) if "subspace" in case or case == "shuffling" else 1
    )
    while True:
        shape = [rng.choice(lengths) for _ in range(2 if flat else 3)]
        coils = rng.choice((1, 2, 4, 6, 8, 12, 16))
        frames = rng.choice((5, 10, 20, 50)) if case == "cine" else 20
        volume = math.prod(shape)
        many = volume * rank * coils * (frames if case == "cine" else 1)
        if volume <= largest and many <= (24 if card else 12) * largest:
            break
    out = {"case": case, "shape": shape, "coils": coils}
    if rank > 1:
        out["rank"] = rank
    if case == "cine":
        out["frames"] = frames
    return out


def ways(spec: dict, device: str) -> list[dict]:
    """The ways a drawn encoding can be run."""
    case, found = spec["case"], []
    if case.startswith("radial"):
        found = [{"variant": "lines"}]
        if len(spec["shape"]) == 3:
            found += [{"variant": "lines", "splits": s} for s in (1, 2)]
    else:
        found = [{"variant": "plain"}, {"variant": "lines"}]
        if device == "cuda":
            found += [{"variant": "callbacks"}]
    if case == "cine":
        found.append({"variant": "plain-each"})
    return found


def timed(spec: dict, device: str) -> dict:
    """In this process: make the encoding and time its normal operator."""
    import mrlang as mr
    import torch
    from mrlang import _encodings, _runtime

    case, n, coils = spec["case"], tuple(spec["shape"]), spec["coils"]
    rank, frames = spec.get("rank", 1), spec.get("frames", 20)
    g = torch.Generator().manual_seed(2)
    if case == "cine":
        _encodings._ITEMS_TOGETHER = spec["variant"] != "plain-each"

    def rnd(*shape):
        return torch.randn(*shape, dtype=torch.complex64, generator=g).to(device)

    def held() -> float:
        if device == "cuda":
            free, total = torch.cuda.mem_get_info()
            return (total - free) / 2**20
        status = pathlib.Path("/proc/self/status")
        found = status.read_text().split("VmHWM:") if status.exists() else [""]
        return float(found[1].split()[0]) / 2**10 if len(found) > 1 else 0.0

    def pattern(*shape):
        return (torch.rand(*shape, generator=g) < 0.3).float()

    maps, shape = rnd(coils, *n), n
    basis = torch.randn(rank, frames, generator=g).to(device)
    if case == "cartesian":
        E = mr.Sense(maps, mask=pattern(*n).to(device))
    elif case == "subspace":
        where = (*n[:2], 1) if len(n) == 3 else n
        mask = pattern(frames, *where).expand(frames, *n).contiguous()
        E, shape = mr.Sense(maps, mask=mask.to(device), basis=basis), (rank, *n)
        del mask
    elif case == "cine":
        E = mr.Sense(maps, mask=pattern(frames, *n).to(device), basis=(None,))
        shape = (frames, *n)
    elif case in ("wave", "shuffling"):
        long = 3 * n[2]
        psf = mr.wave_psf(long, n[:2], 4.0, 18000.0, 8, 5.0, 0.1).to(device)
        some = () if case == "wave" else (frames,)
        mask = pattern(*some, *n[:2], 1).expand(*some, *n[:2], long).contiguous()
        more = {} if case == "wave" else {"basis": basis}
        E = mr.Wave(maps, long, psf, mask=mask.to(device), **more)
        shape = n if case == "wave" else (rank, *n)
        del mask
    else:
        # Spokes at random angles, all along the axes (x first in the points);
        # a stack of stars is on the grid along one of them.
        d, spokes, readout = len(n), 4 * max(n), max(n)
        r = torch.linspace(-0.5, 0.5 - 1 / readout, readout)
        way = torch.randn(spokes, 2 if case == "stack" else d, generator=g)
        way = way / way.norm(dim=-1, keepdim=True)
        k = r[None, :, None] * way[:, None]
        k = k * torch.tensor(n[::-1][-way.shape[-1] :], dtype=torch.float32)
        if case == "stack":
            z = (torch.arange(n[2]) - n[2] // 2).float()
            z = z[:, None, None, None].expand(n[2], spokes // 8, readout, 1)
            plane = k[: spokes // 8][None].expand(n[2], -1, -1, -1)
            k = torch.cat([z, plane], -1).reshape(-1, readout, 3)
        more = {}
        if case != "stack":
            how = spec["variant"]
            named = how in ("sets", "grid", "pairs", "octet")
            more["toeplitz"] = how if named else how == "default" or "lines"
        if case == "radial-subspace":
            k = k[: spokes // frames * frames].reshape(frames, -1, readout, d)
            more["basis"], shape = basis, (rank, *n)
        E = mr.Sense(maps, traj=k.to(device), **more)
    for f in E._factors():
        if spec.get("splits") and isinstance(f, mr.NUFFT):
            f._splits = spec["splits"]  # units, one at a time on the card
    if spec.get("budget_MiB"):
        budget = mr.memory(budget=spec["budget_MiB"] << 20)
        budget.__enter__()
    if spec.get("slab"):
        by_hand = mr.memory(slab=spec["slab"])
        by_hand.__enter__()
    N, x = E.N, rnd(*shape)
    del E
    was = dict(_runtime.LINE_CALLS)

    def once() -> float:
        t0 = time.perf_counter()
        N(x)
        if device == "cuda":
            torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - t0)

    first = max(once(), once())
    if device == "cuda":
        torch.cuda.empty_cache()  # what only the making needed
        once()
    elif os.path.exists("/proc/self/clear_refs"):
        pathlib.Path("/proc/self/clear_refs").write_text("5")
    times, start = [], time.perf_counter()
    while len(times) < 5 or time.perf_counter() - start < 1.0:
        times.append(once())
        if len(times) >= 5 and time.perf_counter() - start > 3.0:
            break
    calls = {k: _runtime.LINE_CALLS[k] - was[k] for k in was}
    peak = held()
    middle = [getattr(f, "weights", None) for f in N._factors()]
    long = [w.shape[-len(n) :] for w in middle if w is not None]
    long = [v for v in long if len(v) == len(n)] if case != "cine" else []
    out = {
        **spec,
        "ms": round(statistics.median(times), 3),
        "first_ms": round(first, 2),
        "peak_MiB": round(peak),
        "calls": calls,
    }
    if spec["variant"] == "default":
        out["took"] = next(
            (v.strip() for v in N.plan().split("\n") if "normal:" in v), "sets"
        )
    if long:
        out["long"] = list(max(long, key=math.prod))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--name", default=None, help="what to call the machine")
    parser.add_argument("--split", default="fit", choices=("fit", "held"))
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--schedules", action="store_true")
    parser.add_argument("--slabs", action="store_true")
    parser.add_argument("--protocols", action="store_true")
    parser.add_argument("--budget", type=int, default=0, help="MiB, for --schedules")
    parser.add_argument("--child", default=None)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(timed(json.loads(args.child), args.device)))
        return
    rng = random.Random(args.seed)
    for i in range(args.count):
        if args.slabs:
            spec = drawn_for_slabs(rng, args.device)
        elif args.protocols:
            spec = protocol(rng, i)
        elif args.schedules:
            spec = drawn_off_the_grid(rng, args.device)
        else:
            spec = drawn(rng, args.device, args.cases.split(","))
        if args.budget:
            spec["budget_MiB"] = args.budget
        some = ways(spec, args.device)
        if args.slabs or args.schedules:
            some = slabs(spec) if args.slabs else schedules(spec)
        for way in some:
            one = {**spec, **way}
            env = {**os.environ, **WAYS[args.device][way["variant"]]}
            command = [sys.executable, __file__, "--device", args.device]
            command += ["--child", json.dumps(one)]
            try:
                done = subprocess.run(
                    command, env=env, capture_output=True, text=True, timeout=300
                )
                tail = done.stdout.strip().split("\n")[-1]
                got = json.loads(tail) if done.returncode == 0 else {
                    **one,
                    "failed": done.stderr.strip().split("\n")[-1][:300],
                }  # fmt: skip
            except subprocess.TimeoutExpired:
                got = {**one, "failed": "more than 300 s"}
            got["device"] = args.name or args.device
            got["draw"], got["split"] = f"{args.seed}.{i}", args.split
            line = json.dumps(got)
            print(line, flush=True)
            if args.out:
                with args.out.open("a") as f:
                    f.write(line + "\n")


if __name__ == "__main__":
    main()
