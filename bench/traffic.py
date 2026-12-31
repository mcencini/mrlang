"""What a product reads and writes in a card's memory, counted without a card.

    PYTHONPATH=src python bench/traffic.py [name ...] [--passes] [--units DIR] [--check]
        [--write]

Needs the compiler (build/compiler/mrlang-opt) and clang.  Two halves, as a slow
product can come from either:

- *the plan*: the operator at its full size goes through mrlang's planner, which is
  told that it has an A40.  That gives the calls a product makes and the coils of each.
- *the kernel*: the generated source of such a call runs on this processor, a block's
  threads as threads (src/tests/card_on_host), on a small image, with every load and
  store counted by the array it goes to.  Bytes a voxel do not depend on the size, as
  what does (images that share a launch) is scaled with it.

What would fit the last cache at the full size, six times as fast as the memory, is a
column of its own: the transform's table, a mask of one plane, planes that a few blocks
hand to each other.  Where the product runs inside cuFFT, whose
kernels cannot be read, the passes are the planner's count (runtime/common/counts.h).

Where slices stay in the cache (planes.h), an image or map that is read again for the
next coil or on the way back is counted as slow each time, though it may still be there.

Not seen here: loads through the stack and arithmetic that ptxas added or deleted
(tools/machine_code.py reads those, from what ``--units DIR`` keeps), cache lines of
which only a part is used, time.

``--check`` fails where a product moves more than bench/traffic.jsonl has on record, or
where all coils in one call would move less than the plan does; ``--write`` records.
"""

import argparse
import contextlib
import ctypes
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass

import torch
from torch.overrides import TorchFunctionMode

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "tests"), str(ROOT / "tools")]
import card_on_host  # noqa: E402
import cost_cases  # noqa: E402
import limits  # noqa: E402
from mrlang import _apply, _choices, _counts, _runtime, _stream  # noqa: E402
from mrlang._linop import resolved  # noqa: E402

RECORD = pathlib.Path(__file__).with_suffix(".jsonl")
OPT = ROOT / "build" / "compiler" / "mrlang-opt"
PROCESSORS = limits.PROCESSORS
#: More than this over the record, or over all coils in one call, is a fault.
MORE = 1.02


@contextlib.contextmanager
def an_a40(free=40 << 30):
    """The planner as on an A40 with so much free memory.  Nothing may run."""
    device = torch.device("cuda", 0)
    inside = _runtime._lines_entries(
        ctypes.CDLL(str(_runtime.kernel_path("callbacks_cuda.so")))
    )
    said = {
        (_choices, "name"): lambda _: "NVIDIA A40|12040",
        (_stream, "free_memory"): lambda _: free,
        (_stream, "available"): lambda _: free,
        (_stream, "_own"): lambda _: 0,
        (_runtime, "release_scratch"): lambda *_: 0,
        (_runtime, "callback_lines"): lambda: inside,
        # Tables here are zeros spread over their shape, in place of real places.
        (_choices, "_apart"): lambda *_: True,
    }
    before = {(m, k): getattr(m, k) for m, k in said}
    wisdom = os.environ.get("MRLANG_WISDOM")
    os.environ["MRLANG_WISDOM"] = "0"
    for (m, k), f in said.items():
        setattr(m, k, f)
    try:
        with _Said():
            yield device
    finally:
        for (m, k), f in before.items():
            setattr(m, k, f)
        os.environ.pop("MRLANG_WISDOM")
        if wisdom is not None:
            os.environ["MRLANG_WISDOM"] = wisdom


class OnCard(torch.Tensor):
    """An array of this processor's that says it is on the card, as do its slices."""

    device = property(lambda _: torch.device("cuda", 0))


class _Said(TorchFunctionMode):
    """What asks for an array on the card gets one of this processor's that says so."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        def card(x):
            return isinstance(x, torch.device) and x.type == "cuda"

        kwargs = kwargs or {}
        moves = func is torch.Tensor.to
        kept = tuple(x for x in args if not (moves and card(x)))
        told = {k: x for k, x in kwargs.items() if not card(x)}
        moved = len(kept) + len(told) < len(args) + len(kwargs)
        if moved and moves and len(kept) == 1 and not told:
            return kept[0].as_subclass(OnCard)
        out = func(*kept, **told)
        return out.as_subclass(OnCard) if moved and torch.is_tensor(out) else out


def on_card(op):
    """``op`` with its arrays said to be on the card, one that is shared still one."""
    seen: dict = {}
    for f in op._factors():
        held = vars(_counts._inner(f)[0])
        for k, t in list(held.items()):
            if torch.is_tensor(t) and not isinstance(t, OnCard):
                held[k] = seen.setdefault(id(t), t.as_subclass(OnCard))
    return op


@dataclass
class Plan:
    way: str  # lines, callbacks, plain, or steps, several kernels in a row
    coils: int  # that a call gets
    calls: int


def plan_of(op) -> Plan:
    """The calls of kernels a product makes on an A40, and what one of them runs."""
    op = on_card(op)
    with an_a40() as device:
        split = _stream.find_split(op)
        c = None if split is None else _stream.choose(split, device, lock=False)
        if c is None:
            coils, calls = 1, 1
        elif c.whole:
            coils, calls = split.count, 1
        else:
            coils, calls = c.slab, c.slabs
            take = _Slice(coils)
            op = _stream._product([build(coils, take) for build in split.builders])
        steps = _apply._plan(op, device).steps
    fn = steps[0].fn
    if len(steps) > 1:
        return Plan("steps", coils, calls)
    inside, fused = getattr(fn, "inside", False), getattr(fn, "fused", False)
    return Plan("callbacks" if inside else "lines" if fused else "plain", coils, calls)


class _Slice:
    """The first so many entries of the weights, one slice for a map and its adjoint."""

    def __init__(self, many):
        self.many, self.taken = many, {}

    def __call__(self, w):
        return self.taken.setdefault(id(w), w[: self.many])

    rows = __call__

    def whole(self, w):
        return w


def kernel_counts(op, larger: float, keep=None, planes=False) -> list[dict]:
    """Bytes a voxel of the image that the generated line kernel of ``op`` reads and
    writes, launch by launch: ``{array: (read, written)}``.  ``larger``: how many times
    more points a transform has at the size that is meant.  ``keep``: a file for the
    kernel's source.  ``planes``: slices stay in the cache, as they would at that size
    (runtime/cuda/lines/plane.cuh)."""
    text, weights = _apply.form(op, device=torch.device("cuda"), dtype=torch.complex64)
    with tempfile.TemporaryDirectory() as work:
        work = pathlib.Path(work)
        (work / "k.mlir").write_text(text.replace("@mrlang_kernel(", "@k("))
        unit = work / "k.cu"
        passes = f"builtin.module(func.func(mri-emit-lines{{output={unit}}}))"
        run = [OPT, work / "k.mlir", f"--pass-pipeline={passes}", "-o", os.devnull]
        subprocess.run(run, check=True)
        if not unit.exists():
            raise ValueError("no line kernel is written for this product")
        if keep:
            shutil.copy(unit, keep)
        together = (
            f"MRLANG_LINES_TOGETHER=((size_t){max(1, round((1 << 22) / larger))})"
        )
        lib = card_on_host.lines(work, unit, define=[together], counted=True)
        lib.count_of.restype = ctypes.c_uint64
        lib.card_is(2 if planes else PROCESSORS)  # so few that a small image fills them
        g = torch.Generator().manual_seed(1)
        x = torch.randn(op.ishape, dtype=torch.complex64, generator=g)
        y = torch.empty(op.oshape, dtype=torch.complex64)
        names, args, seen = [], [], set()
        wide = max(max(f.oshape) for f in op._factors())  # a table has no more

        def stays(size):
            return size <= 8 * wide or size * larger <= limits.A40.holds

        def counts(name, t):
            size = ctypes.c_size_t(t.untyped_storage().nbytes())
            lib.count_array(ctypes.c_void_p(t.untyped_storage().data_ptr()), size)
            names.append("cached" if stays(size.value) else name)

        counts("image", x)
        counts("answer", y)
        for w in map(resolved, weights):
            if not torch.is_tensor(w):
                args.append(ctypes.c_int64(w))
                continue
            args += _apply._memref(w)
            if w.data_ptr() not in seen:
                seen.add(w.data_ptr())
                counts("maps" if w.shape == _maps(op) else "weights", w)
        # The small slice's maps fit shared memory where those of the large one may not.
        os.environ.pop("MRLANG_PLANES_KEPT", None)
        if planes:
            kept = _maps_kept(round(x.shape[-1] * larger**0.5))
            os.environ["MRLANG_PLANES_KEPT"] = str(kept)
        code = lib.k(*_apply._memref(x), *args, *_apply._memref(y))
        if code:
            raise ValueError(f"the line kernel does not take this product ({code})")
        if bool(lib.card_ran_together()) != planes:
            raise RuntimeError("the small product does not run as the large one")
        off = (op(x) - y).norm() / y.norm()
        if off > 1e-5:
            raise ArithmeticError(f"the kernel's answer is {off:.1e} off")
        many, n = lib.count_arrays(), x.numel()
        launches = lib.card_ran((ctypes.c_int * 3)())
        if not launches:
            raise RuntimeError("no launch was counted")
        for a in range(len(names), many):  # what the kernel allocated
            names.append("cached" if stays(lib.count_bytes(a)) else "work")
        out = []
        for launch in range(launches + 1):
            row: dict = {}
            for a, name in enumerate(names):
                now = [lib.count_of(launch, a, w) / n for w in (0, 1)]
                old = row.get(name, (0.0, 0.0))
                row[name] = old[0] + now[0], old[1] + now[1]
            out.append({k: v for k, v in row.items() if any(v)})
        return out


def _maps_kept(n: int, wide: int = 8) -> int:
    """How many eighths of a coil's maps two blocks with ``wide`` columns of a slice
    n x n have room for in a processor's shared memory (planes.h: a table, a tile, the
    sum, the maps)."""
    table, tile = n + (n - 1) // 16, n * (wide + 2) - (n + n // 16)
    left = (100 << 10) - 2 * 8 * (table + tile + n * wide)
    return max(0, min(8, left // (2 * n * wide)))


def _maps(op):
    first = _counts._inner(op._factors()[-1])[0]
    held = _counts._weights(first)
    return None if held is None else held.shape


def moved(launches: list[dict], calls: int = 1) -> tuple[float, float]:
    """Bytes a voxel through the card's memory, and those that stay in its cache.  What
    is cleared before the first launch is cleared once: later calls add to it."""
    cleared, *rest = launches
    slow = sum(sum(v) for row in rest for k, v in row.items() if k != "cached")
    cached = sum(sum(row.get("cached", (0, 0))) for row in rest)
    once = sum(sum(v) for k, v in cleared.items() if k != "cached")
    return calls * slow + once, calls * cached


@dataclass
class Product:
    name: str
    made: object  # (shape, coils) to the normal operator
    shape: tuple
    coils: int
    small: tuple
    flat: bool = False  # transforms in the last two axes alone


def products() -> list[Product]:
    cube, lines, epi = (8, 8, 8), (64, 16, 16), (32, 432, 496)

    def record(case, **more):
        return lambda n, c: limits.record(case, n, c, **more)

    def radial(rank=1):
        return lambda n, c: limits.toeplitz(n, c, rank)

    regular = record("regular", every=(4, 2), pf=0.75, variant="short")
    basis = lambda n, c: limits.shuffled_lines(n, c, 4)  # noqa: E731
    slices, grid = limits.lines_of_a_volume, record("igrog", rank=4)
    n256, n192 = (256,) * 3, (192,) * 3
    return [
        Product("normal-points-256x256x256-c8", record("cartesian"), n256, 8, cube),
        Product("normal-radial-256x256x256-c4", radial(), n256, 4, cube),
        Product("normal-radial-192x192x192-c4", radial(), n192, 4, cube),
        Product("normal-radial-192x192x192-c4-r4", radial(4), n192, 4, cube),
        Product("normal-igrog-256x256x256-c6-r4", grid, n256, 6, cube),
        Product("normal-epi-32x432x496-c12", regular, epi, 12, (8, 48, 64)),
        Product("normal-lines-256x256x256-c8", slices, n256, 8, lines, True),
        Product("normal-lines-192x192x192-c8", slices, n192, 8, lines, True),
        Product("normal-lines-192x192x192-c8-r4", basis, n192, 8, (16, 16, 64), True),
        Product("normal-stack-256x256-c6-r4", radial(4), (256, 256), 6, (32, 32)),
    ]  # fmt: skip


def looked_at(p: Product, passes=False, units=None) -> dict:
    op = p.made(p.shape, p.coils)
    voxels = math.prod(op.ishape)
    plan = plan_of(op)
    least = limits.least(op)[0] / voxels
    # One pass over both axes, where the planner has slices stay in the cache.
    planes = p.flat and len(_counts.lines(op, PROCESSORS)) == 1
    row = {"case": p.name, "way": plan.way, "calls": plan.calls, "coils": plan.coils}

    def kernel(coils, calls=1):
        with cost_cases.there():
            small = p.made(p.small, coils)
        flat = p.flat * (len(p.shape) - 2)
        larger = math.prod(p.shape[flat:]) / math.prod(p.small[flat:])
        keep = units and units / f"{p.name}.cu"
        launches = kernel_counts(small, larger, keep, planes)
        if passes:
            print(f"{p.name}, one call with {coils} coils")
            alike: dict = {}  # launches that do the same, in the order they come
            for launch in launches:
                each = (f"{k} {r:.1f} + {w:.1f}" for k, (r, w) in launch.items())
                line = ", ".join(each) or "nothing"
                alike[line] = alike.get(line, 0) + 1
            for line, times in alike.items():
                print(f"  {times:3d} x {line}")
        return moved(launches, calls)

    try:
        slow, cached = kernel(plan.coils, plan.calls)
        whole = kernel(p.coils)[0] if plan.calls > 1 else slow
    except ValueError as said:
        slow = cached = whole = None
        row["note"] = str(said)
    if plan.way == "steps":
        raise RuntimeError(f"{p.name} runs as several kernels")
    if plan.way != "lines":
        row["lines_bytes_per_voxel"] = slow and round(slow, 1)
        slow, cached = limits.today(op, plan.way) / voxels, None
        whole = None
    row["bytes_per_voxel"] = round(slow, 1)
    row["cached_bytes_per_voxel"] = cached and round(cached, 1)
    row["in_one_call"] = whole and round(whole, 1)
    row["least_bytes_per_voxel"] = round(least, 1)
    fast = (cached or 0) / limits.CACHE
    row["ms_at_full_speed"] = round(1e3 * voxels * (slow / limits.A40.memory + fast), 1)
    return row


def faults(row: dict, known: dict) -> list[str]:
    found, now = [], row["bytes_per_voxel"]
    whole = row["in_one_call"]
    if whole and now > MORE * whole:
        found.append(f"{row['calls']} calls move {now}, one would move {whole}")
    before = known.get(row["case"], {}).get("bytes_per_voxel")
    if before and now > MORE * before:
        found.append(f"{now} bytes a voxel, {before} on record")
    return found


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    p.add_argument("name", nargs="*", help="only cases whose name has one of these")
    p.add_argument("--passes", action="store_true", help="launch by launch")
    p.add_argument("--units", type=pathlib.Path, metavar="DIR", help="keep the sources")
    p.add_argument("--check", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.units:
        a.units.mkdir(parents=True, exist_ok=True)
    known = {}
    if RECORD.exists():
        rows = map(json.loads, RECORD.read_text().splitlines())
        known = {r["case"]: r for r in rows}
    bad = 0
    for product in products():
        if a.name and not any(n in product.name for n in a.name):
            continue
        row = looked_at(product, a.passes, a.units)
        said = faults(row, known)
        bad += len(said)
        print(json.dumps(row), *(f"\n  FAULT: {s}" for s in said), flush=True)
        if a.write:
            known[row["case"]] = row
    if a.write:
        RECORD.write_text("".join(json.dumps(r) + "\n" for r in known.values()))
    return 1 if a.check and bad else 0


if __name__ == "__main__":
    sys.exit(main())
