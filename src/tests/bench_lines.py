# ruff: noqa: B023, E402, E501, F821, UP038
"""The 3-D Toeplitz normal on a card, every way mrlang has of running it.

    python tests/bench_lines.py            # about two minutes on an RTX 4060
    python tests/bench_lines.py --quick    # 64^3 and 96^3 only
    python tests/bench_lines.py --sweep    # also block shapes of the line kernels

For each size: correctness first (every variant against gridding there and
back, and against one another), then the time of one application (median
of several, the card synchronised) and the peak memory.

    sets    frequency sets, cuFFT called between generated passes
    pairs   bartorch's pair kernels (cuFFTDx inside)
    octet   bartorch's octet kernels (cuFFTDx inside), the default
    lines   the compiler's line kernels, mrlang's own transform inside
    bare    the line kernels without their transforms: what their loads and
            stores alone cost (answers are wrong; timing only)
    dx      the compiler's line kernels with cuFFTDx as the transform, from
            the comparison builds in bench/lines_dx (128^3 and 192^3 only;
            each runs in a process of its own)

The octet and line kernels run the same five passes at the same zero-filled
length, so `lines - bare` against `octet - bare` is our transform against
cuFFTDx under one schedule.  Results also go to bench_lines.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

import mrlang as mr
import torch
from mrlang import _runtime

parser = argparse.ArgumentParser()
parser.add_argument("--quick", action="store_true")
parser.add_argument("--sweep", action="store_true")
parser.add_argument(
    "--passes", action="store_true", help="time the kernel pass by pass"
)
parser.add_argument(
    "--large", action="store_true", help="256^3 only (2 coils unless --coils)"
)
parser.add_argument("--only", type=int, nargs=3, help="one size")
parser.add_argument("--rank", type=int, default=0, help="a real subspace basis")
parser.add_argument(
    "--budget",
    default=os.environ.get("MRLANG_BUDGET", ""),
    help="memory the planner may use, e.g. 8G: a small card on a large one",
)
parser.add_argument(
    "--variants",
    default="",
    help="only these (commas); one a process gives a high-water mark that is its own",
)
parser.add_argument(
    "--tune", default="", help="as _runtime.tune_lines: threads=256,bare=1"
)
parser.add_argument("--coils", type=int, default=None)
parser.add_argument("--repeats", type=int, default=15)
parser.add_argument("--cpu", action="store_true", help="a dry run of this script")
parser.add_argument("--child", type=int, nargs=3, help=argparse.SUPPRESS)
args = parser.parse_args()
if args.budget:
    # Kept for the whole run: every plan is made as on a card of this size.
    _budget = mr.memory(budget=args.budget)
    _budget.__enter__()
if args.tune:
    asked = (way.split("=") for way in args.tune.split(","))
    _runtime.tune_lines(**{name: int(value) for name, value in asked})
if args.coils is None:
    args.coils = 2 if args.large else 4

if args.cpu:
    device = torch.device("cpu")
    print("dry run on the CPU: only the sets exist here")
elif args.child and torch.cuda.is_available():
    device = torch.device("cuda")
elif not torch.cuda.is_available():
    raise SystemExit("needs an NVIDIA card")
else:
    device = torch.device("cuda")
    print(torch.cuda.get_device_name(0), "| torch", torch.__version__)


def settle():
    if device.type == "cuda":
        torch.cuda.synchronize()


sizes = [(64, 64, 64), (96, 96, 96)]
if args.child:
    sizes = [tuple(args.child)]
elif args.cpu:
    sizes = [(24, 24, 24)]
elif args.large:
    sizes = [(256, 256, 256)]
elif args.only:
    sizes = [tuple(args.only)]
elif not args.quick:
    sizes += [(128, 128, 128), (128, 160, 192), (160, 160, 160), (192, 192, 192)]
report = []


def timed(apply, x):
    for _ in range(3):
        apply(x)
    settle()
    times = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        apply(x)
        settle()
        times.append(1e3 * (time.perf_counter() - start))
    return statistics.median(times), min(times), max(times)


class HighWater:
    """The most the whole card held while this ran, above what it held
    before: read from the driver every few milliseconds, so it counts
    what PyTorch does not track and not what PyTorch only keeps cached
    from an earlier variant (run one variant a process for that)."""

    def __enter__(self):
        import threading

        self.on = device.type == "cuda"
        self.most = self.base = self.read()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def read(self) -> float:
        if not self.on:
            return 0.0
        free, total = torch.cuda.mem_get_info()
        return (total - free) / 2**20

    def watch(self) -> None:
        while not self.stop.wait(0.003):
            self.most = max(self.most, self.read())

    def __exit__(self, *exc) -> None:
        self.stop.set()
        self.thread.join()
        self.most = max(self.most, self.read())

    @property
    def MiB(self) -> float:
        return self.most - self.base


def card_used():
    """MiB in use on the whole card, whoever allocated it (PyTorch, the
    line kernels' volumes, cuFFT's plans, the pair kernels' function)."""
    if device.type != "cuda":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


def peak(apply, x):
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    apply(x)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - before
    held = _runtime.counters("cuda").get("line_bytes", 0)
    return (extra + held) / 2**20


if device.type == "cuda" and not args.child:
    # What a unit's crossing costs: page-locked host memory to the card.
    block = torch.empty(256 << 20, dtype=torch.uint8, pin_memory=True)
    there = torch.empty(256 << 20, dtype=torch.uint8, device=device)
    took = []
    for _ in range(5):
        settle()
        start = time.perf_counter()
        there.copy_(block, non_blocking=True)
        settle()
        took.append(time.perf_counter() - start)
    print(f"host to card, page-locked: {256 / 1024 / min(took):.1f} GiB/s")
    report.append({"host_to_card_GiB_s": 256 / 1024 / min(took)})
    del block, there
    torch.cuda.empty_cache()

for shape in sizes:
    g = torch.Generator().manual_seed(7)
    samples = 40 * shape[0] * shape[1]
    scale = torch.tensor(shape, dtype=torch.float32)
    traj = ((torch.rand(samples, 3, generator=g) - 0.5) * scale).to(device)
    maps = torch.randn(args.coils, *shape, dtype=torch.complex64, generator=g)
    maps = (maps / maps.norm(dim=0)).to(device)
    x = torch.randn(shape, dtype=torch.complex64, generator=g).to(device)
    more = {}
    if args.rank:
        frames = 16
        traj = traj.reshape(frames, samples // frames, 3)
        more["basis"] = torch.randn(args.rank, frames, generator=g).to(device)
        x = torch.randn(args.rank, *shape, dtype=torch.complex64, generator=g)
        x = x.to(device)
        print(f"  real basis of rank {args.rank}, {frames} frames")
    if not args.child:
        print(f"\n{shape}, {args.coils} coils, {samples} samples")
    answers, rows = {}, {}
    # A name ending in "~" is the same kernels with the function kept in
    # host memory and a unit at a time on the card (a set, or a pair of
    # sets): the small footprint.  The target is its time over the
    # resident one's = 1.
    # "lines/N": the generated kernels with the function in N units (the
    # leading axes split by parity), a unit at a time on the card.
    variants = ("sets", "sets~", "pairs", "pairs~", "octet", "lines")
    variants += ("lines/2", "lines/4", "lines/8")
    if args.variants:
        variants = tuple(args.variants.split(","))
    for how in ("sets", "lines") if args.child else variants:
        try:
            name, _, units = how.rstrip("~").partition("/")
            E = mr.Sense(maps, traj=traj, toeplitz=name, **more)
            nufft = next(f for f in E._factors() if isinstance(f, mr.NUFFT))
            nufft._splits = {"": 0, "2": 1, "4": 2, "8": 3}[units]
            nufft._stream_sets = how == "sets~"
            nufft._stream_pairs = how == "pairs~"
            if device.type == "cuda":
                torch.cuda.empty_cache()
            # Two marks: making the operator (the function from the
            # samples, cuFINUFFT's plans), and applying it once that is
            # over and PyTorch's cache has been handed back.
            began = time.perf_counter()
            with HighWater() as made:
                N = E.N
                _runtime.LINE_CALLS.update(fused=0, plain=0)
                answers[how] = N(x)
                settle()
            took = time.perf_counter() - began
            if device.type == "cuda":
                torch.cuda.empty_cache()
            with HighWater() as water:
                for _ in range(3):
                    N(x)
                settle()
            first = N.plan().splitlines()[0]
            if name == "lines" and _runtime.LINE_CALLS["fused"] == 0:
                raise RuntimeError("the line kernel handed over to the plain one")
            rows[how] = dict(zip(("ms", "min", "max"), timed(N, x), strict=False))
            rows[how]["MiB"] = peak(N, x)
            rows[how]["card_MiB"] = card_used()
            rows[how]["high_water_MiB"] = water.MiB
            rows[how]["made_MiB"] = made.MiB
            rows[how]["made_s"] = took
            rows[how]["resident_MiB"] = water.base
            rows[how]["plan"] = first
            if how == "lines":
                lines_op = N
        except Exception as error:  # a variant this build or size does not have
            print(f"  {how:6s} not run: {str(error).splitlines()[0][:100]}")
    # Correctness: gridding there and back is the reference (its own error
    # is the NUFFT tolerance, 1e-3), then the variants against one another.
    E = mr.Sense(maps, traj=traj, **{k: v for k, v in more.items() if k == "basis"})
    want = E.H(E(x))
    for how, got in answers.items():
        rows.setdefault(how, {})["against_gridding"] = float(
            (got - want).norm() / want.norm()
        )
        if "sets" in answers:
            rows[how]["against_sets"] = float(
                (got - answers["sets"]).norm() / answers["sets"].norm()
            )
    if args.child:
        print("CHILD " + json.dumps(rows.get("lines", {})))
        continue
    # The same kernels with cuFFTDx inside, where a comparison build exists
    # for this size's zero-filled length.
    length = {64: 128, 128: 256, 192: 384, 256: 512}.get(
        shape[0] if len(set(shape)) == 1 else 0
    )

    built = pathlib.Path(__file__).resolve().parents[2] / "bench" / "lines_dx"
    library = built / f"lines_dx{length}_cuda.so"
    if length and library.is_file() and device.type == "cuda":
        del answers
        torch.cuda.empty_cache()
        answers = {}
        child = subprocess.run(
            [sys.executable, __file__, "--child", *map(str, shape)]
            + ["--coils", str(args.coils), "--repeats", str(args.repeats)]
            + ["--rank", str(args.rank)],
            env={**os.environ, "MRLANG_LINES_LIBRARY": str(library)},
            capture_output=True,
            text=True,
        )
        found = [
            line for line in child.stdout.splitlines() if line.startswith("CHILD ")
        ]
        if found and json.loads(found[-1][6:]).get("ms"):
            rows["dx"] = json.loads(found[-1][6:])
        else:
            print("  dx     not run:", (child.stdout + child.stderr).strip()[-200:])
    if "lines" in rows and "ms" in rows["lines"]:
        _runtime.tune_lines(bare=1)
        rows["bare"] = dict(zip(("ms", "min", "max"), timed(lines_op, x), strict=False))
        _runtime.tune_lines(bare=0)
        if args.passes:
            # The kernel stopped after each pass in turn: what each adds,
            # with its transform and without (answers are wrong; timing).
            rows["passes"] = {}
            for bare in (0, 1):
                _runtime.tune_lines(bare=bare)
                took = []
                for upto in (1, 2, 3, 4, 5):
                    _runtime.tune_lines(upto=upto)
                    took.append(timed(lines_op, x)[0])
                _runtime.tune_lines(upto=0)
                rows["passes"]["bare" if bare else "whole"] = took
                steps = [took[0]] + [
                    b - a for a, b in zip(took, took[1:], strict=False)
                ]
                print(
                    f"  passes {'bare ' if bare else 'whole'} z in, y in, x, y back, z back:",
                    " ".join(f"{t:7.2f}" for t in steps),
                    "ms",
                )
            _runtime.tune_lines(bare=0)
        if args.sweep:
            best = {}
            for threads in (64, 96, 128, 192, 256):
                for strided in (4, 8, 16):
                    for inner in (1, 2, 4, 8, 16):
                        _runtime.tune_lines(
                            threads=threads, strided=strided, inner=inner
                        )
                        best[(threads, strided, inner)] = timed(lines_op, x)[0]
            _runtime.tune_lines(threads=0, strided=0, inner=0)
            order = sorted(best, key=best.get)
            rows["sweep"] = {str(k): best[k] for k in order}
            print("  line kernels by (threads, lines along outer axes, lines along x):")
            for k in order[:5] + order[-2:]:
                print(f"    {k}: {best[k]:.2f} ms")
    for small, large in (
        ("sets~", "sets"),
        ("pairs~", "pairs"),
        ("lines/2", "lines"),
        ("lines/4", "lines"),
        ("lines/8", "lines"),
    ):
        if small in rows and large in rows and "ms" in rows[small]:
            ratio = rows[small]["ms"] / rows[large]["ms"]
            print(
                f"  {small} over {large}: time x{ratio:.2f}, card "
                f"{rows[small]['card_MiB']:.0f} against "
                f"{rows[large]['card_MiB']:.0f} MiB (target x1.00)"
            )
    for how, row in rows.items():
        if how == "sweep":
            continue
        ms = (
            f"{row['ms']:8.2f} ms ({row['min']:.2f} to {row['max']:.2f})"
            if "ms" in row
            else " " * 12
        )
        mem = f"{row['MiB']:8.1f} MiB" if "MiB" in row else ""
        if device.type == "cuda" and "high_water_MiB" in row:
            mem += (
                f" (card: {row['resident_MiB']:.0f} MiB held before an application,"
                f" +{row['high_water_MiB']:.0f} during; +{row['made_MiB']:.0f} while made,"
                f" in {row['made_s']:.1f} s)"
            )
        elif "card_MiB" in row:
            where = "card" if device.type == "cuda" else "process peak"
            mem += f" ({where} {row['card_MiB']:.0f} MiB)"
        err = (
            f"  vs gridding {row['against_gridding']:.1e}, vs sets {row.get('against_sets', float('nan')):.1e}"
            if "against_gridding" in row
            else ""
        )
        print(f"  {how:6s}{ms}{mem}{err}")
    report.append({"shape": shape, "coils": args.coils, "rows": rows})
    del answers, maps, traj, x, want
    if device.type == "cuda":
        torch.cuda.empty_cache()

if not args.child:
    with open("bench_lines.json", "w") as out:
        json.dump(report, out, indent=1)
    print("\nwritten: bench_lines.json")
