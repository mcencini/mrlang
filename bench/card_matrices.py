"""Matrices along one axis on a card: the compiled loops (LowerMatrix.cpp), as they
were before it, and PyTorch's library.

    python bench/card_matrices.py --build FOLDER     # where the compiler is
    python bench/card_matrices.py --kernels FOLDER   # on the card, a process a line

``--build`` writes a library of just these forms for every way in ``WAYS``;
``--kernels`` runs each beside the package's other libraries.  A line a case: ms (median
of 25), what a call holds beside its result, the error against the library, and how far
the adjoint is from <A x, y> = <x, A^H y>.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
import mrlang as mr  # noqa: E402
import torch  # noqa: E402
from mrlang._ramp import REAL_FROM  # noqa: E402

#: The pass's options; ``None`` leaves it out, and "library" times PyTorch's alone.
WAYS = {
    "before": None,
    "library": None,
    "4x2": "sums=4 coils=2 along=1 tiles=0",
    "4x4": "sums=4 coils=4",
    "8x2": "sums=8 coils=2",
    "2x2": "sums=2 coils=2",
    "along2": "along=2 tiles=0",
    "along4": "along=4 tiles=0",
    "tiles": "",
    "tiles-all": "tiles=1",
    "tiles4": "deep=0",
    "tiles8": "deep=1",
    "pairs2": "many=1000000000",
}
#: Name: lines or coils, sums, terms, places.
CASES = {
    "ramp-156": ("ramp", 708, 156, 312, 0),
    "ramp-310": ("ramp", 6528, 310, 620, 0),
    "ramp-400": ("ramp", 7000, 400, 800, 0),
    "ramp-496": ("ramp", 7776, 496, 992, 0),
    "mirror-156": ("mirror", 708, 156, 312, 0),
    "mirror-310": ("mirror", 6528, 310, 620, 0),
    "mirror-400": ("mirror", 7000, 400, 800, 0),
    "mirror-496": ("mirror", 7776, 496, 992, 0),
    # Small ones, and few lines: coils x acquired lines of a slice, or a coil's.
    "ramp-64": ("ramp", 512, 64, 128, 0),
    "ramp-96": ("ramp", 512, 96, 192, 0),
    "ramp-128": ("ramp", 768, 128, 256, 0),
    "mirror-64": ("mirror", 512, 64, 128, 0),
    "mirror-96": ("mirror", 512, 96, 192, 0),
    "mirror-128": ("mirror", 768, 128, 256, 0),
    "few-128": ("ramp", 12, 128, 256, 0),
    "few-310": ("ramp", 12, 310, 620, 0),
    # The one matrix of ramps inside a solve.
    "gram-96": ("gram", 512, 96, 96, 0),
    "gram-128": ("gram", 768, 128, 128, 0),
    "gram-240": ("gram", 840, 240, 240, 0),
    "gram-496": ("gram", 15552, 496, 496, 0),
    "field-136": ("field", 12, 59, 136, (5, 156)),
    "field-270": ("field", 12, 68, 270, (40, 16)),
    "field-432": ("field", 12, 81, 432, (32, 8)),
    "basis-in": ("basis", 1, 4, 500, (256, 256)),
    "basis-out": ("basis", 1, 500, 4, (256, 256)),
    "compress": ("basis", 1, 8, 32, (96, 96, 96)),
    "voxel": ("voxel", 8, 4, 4, (256, 256)),
}


def noise(*shape, device="cpu", dtype=torch.complex64):
    made = torch.Generator(device).manual_seed(len(shape))
    return torch.randn(shape, dtype=dtype, device=device, generator=made)


def case(name, device, small=False):
    """The operator, its data, and the same by PyTorch."""
    kind, lines, sums, terms, places = CASES[name]
    if small:
        lines, sums, terms = min(lines, 3), min(sums, 5), min(terms, 7)
        places = tuple(min(n, 4) for n in places) if places else 0
    if kind in (
        "ramp",
        "mirror",
        "gram",
    ):  # samples on ramps, and symmetric about the middle
        W = noise(sums, terms, device=device, dtype=torch.float32)
        x = noise(lines, terms, device=device)
        two = (noise(sums, device=device), noise(terms, device=device))
        if kind == "mirror":  # onto an even grid, whose first place is alone
            W[1:] = (W[1:] + W[1:].flip(0, 1)) / 2
        if kind == "gram":
            W[1:, 1:] = (W[1:, 1:] + W[1:, 1:].flip(0, 1)) / 2
        how = {"ramp": 0, "mirror": 3, "gram": 7}[kind]
        M = mr.Mix(W, x.shape, axis=1, mirrored=how)
        A = mr.Diagonal(two[0], M.oshape) @ M @ mr.Diagonal(two[1], M.ishape)

        if W.numel() < REAL_FROM["cuda"]:
            whole = (two[0][:, None] * W * two[1]).T.contiguous()
            return A, x, lambda x: x @ whole

        def library(x):  # as RampResampling does
            v = torch.view_as_real(x * two[1]).transpose(1, 2).reshape(-1, terms)
            v = (v @ W.T).view(lines, 2, -1).transpose(1, 2).contiguous()
            return torch.view_as_complex(v).mul_(two[0])

        return A, x, library
    if kind == "field":
        maps, W = noise(lines, terms, *places), noise(sums, terms, *places)
        maps, W = maps.to(device), W.to(device)
        x = noise(terms, *places, device=device)
        A = mr.Mix(W, maps.shape, axis=1) @ mr.Coils(maps, x.shape)
        first = maps.flatten(2).permute(2, 0, 1).contiguous()  # as _line_times.py
        G = W.flatten(2).permute(2, 1, 0).contiguous()

        def library(x):  # its order: places, coils, lines
            seen = first * x.flatten(1).T[:, None]
            return torch.bmm(seen, G)

        return A, x, library
    if kind == "basis":
        W, x = noise(sums, terms, device=device), noise(terms, *places, device=device)
        return (
            mr.Mix(W, x.shape, axis=0),
            x,
            lambda x: (W @ x.flatten(1)).view(sums, *places),
        )
    W = noise(sums, terms, *places, device=device)
    x = noise(lines, terms, *places, device=device)
    return (
        mr.Mix(W, x.shape, axis=1),
        x,
        lambda x: torch.einsum("kj...,cj...->ck...", W, x),
    )


def build(out):
    import build_kernels
    from mrlang import _compile

    ops = [A for n in CASES for A in [case(n, "cpu", True)[0]]]
    ops = [B for A in ops for B in (A, A.H)]
    first = list(_compile._CUDA[0])
    at = next(i for i, p in enumerate(first) if p.startswith("--mri-lower-matrix"))
    for name, how in WAYS.items():
        some = [f"--mri-lower-matrix=card=true {how}"] if how is not None else []
        _compile._CUDA[0][:] = first[:at] + some + first[at + 1 :]
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        forms = build_kernels.both_parities(ops)
        build_kernels.build("kernels", "cuda", forms, folder, _compile.host_target())
    _compile._CUDA[0][:] = first


def run(name, way, device, small):
    from mrlang import _runtime

    A, x, library = case(name, device, small)
    want, given = library(x), A(x)
    if name.startswith("field"):
        want = want.permute(1, 2, 0).reshape(given.shape)
    row = {
        "case": name,
        "way": way,
        "error": f"{float((given - want).norm() / want.norm()):.1e}",
    }
    y = noise(*given.shape, device=device)
    there, back = torch.vdot(y.flatten(), given.flatten()), A.H(y)
    back = torch.vdot(back.flatten(), x.flatten())
    row["adjoint"] = f"{float((there - back).abs() / given.norm() / y.norm()):.1e}"
    del given, want
    if device != "cpu":
        row["whole"] = _runtime.has_kernel(A, x.device)[0]
    calls = {"ms": lambda: A(x), "ms_adjoint": lambda: A.H(y)}
    if way == "library":
        calls = {}
    if way in ("before", "library"):
        calls["ms_library"] = lambda: library(x)
    for key, call in calls.items():
        row[key], row[key.replace("ms", "mib")] = timed(call, device)
    print(json.dumps(row), flush=True)


def timed(call, device, repeats=25):
    """Median ms, and MiB held beside the result."""
    import time

    if device == "cpu":
        ts = []
        for _ in range(3):
            t = time.perf_counter()
            call()
            ts.append(time.perf_counter() - t)
        return round(1e3 * sorted(ts)[1], 3), 0
    for _ in range(3):
        call()
    ts = []
    for _ in range(repeats):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        call()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    y = call()
    held = torch.cuda.max_memory_allocated() - before - y.numel() * y.element_size()
    return round(sorted(ts)[repeats // 2], 4), round(held / 2**20, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build", type=pathlib.Path)
    parser.add_argument("--kernels", type=pathlib.Path)
    parser.add_argument("--lock", help="a file each process waits for, with flock")
    parser.add_argument("--one", nargs=2, metavar=("CASE", "WAY"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--cases", help="some alone, with commas")
    parser.add_argument("--ways", help="some alone, with commas")
    args = parser.parse_args()
    for some, every in ((args.cases, CASES), (args.ways, WAYS)):
        for name in set(every) - set((some or ",".join(every)).split(",")):
            del every[name]
    if args.build:
        return build(args.build)
    if args.one:
        return run(*args.one, args.device, args.small)
    theirs = ROOT / "src" / "mrlang" / "_kernels"
    for way in WAYS:
        with tempfile.TemporaryDirectory() as folder:
            for lib in theirs.iterdir():
                if lib.name != "kernels_cuda.so":
                    os.symlink(lib, pathlib.Path(folder) / lib.name)
            made = args.kernels.resolve() / way / "kernels_cuda.so"
            os.symlink(made, pathlib.Path(folder) / made.name)
            env = {**os.environ, "MRLANG_KERNELS": folder}
            for name in CASES:
                more = ["--device", args.device] + ["--small"] * args.small
                wait = ["flock", args.lock, "timeout", "300"] if args.lock else []
                here = [*wait, sys.executable, __file__, "--one", name, way, *more]
                if subprocess.run(here, env=env).returncode:
                    print(
                        json.dumps({"case": name, "way": way, "failed": 1}), flush=True
                    )


if __name__ == "__main__":
    main()
