"""Which of the ways an operator can run is taken: predicted, measured,
remembered.

Three approaches, each where it is good:

1. *Formula.*  The passes counted from the operator's factors (``_counts.py``)
   times what the machine does in a second (``Machine``).  It costs nothing
   and holds for encodings and sizes nobody tried.  Its form is the roofline
   model's (Williams et al. 2009), a time for the bytes and one for the
   arithmetic, summed as in Halide's cost model
   (src/autoschedulers/adams2019/cost_model_generator.cpp).
2. *Fit.*  How far below its raw speed a machine stays in each kind of pass
   (``REACHED``) is fitted to all timings on record, random encodings among
   them (``tools/fit_cost.py``), and checked on others that were set aside.
3. *Measurement.*  A machine's raw speeds are timed once, in about a second
   (``measured``).  And where the formula has two ways closer than it is
   accurate, both run a few times on the operator itself, as FFTW's planner
   does (``kernel/planner.c``, ``evaluate_plan``; the least of several times, as
   in ``kernel/timer.c``), and the winner is remembered (``_wisdom.py``).

Only kernels that are installed are compared; nothing is compiled.  Memory
comes before time: what does not fit the budget is not a candidate.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import math
import os
import time
from dataclasses import asdict, dataclass, fields, replace

import torch

from . import _counts, _stream, _wisdom

#: How often an operator runs for its time to be known (``_best``).
TRIALS = 5
#: Two ways are timed where the formula has them within this factor: about
#: twice what it is off by on encodings it was not fitted to.
CLOSE = 1.6
#: And whatever the formula says where a trial of all of them takes less than
#: this many seconds: small operators, where it is least accurate.
CHEAP = 0.1
#: Not where that would take longer than this many seconds (FFTW stops at two,
#: ``FFTW_TIME_LIMIT``).
PATIENCE = 2.0
#: Counts with every change that makes kernels of the same form faster or
#: slower: what was timed before it is not looked at again.
KERNELS = 1


@dataclass(frozen=True)
class Machine:
    """What a machine does in a second, or holds."""

    memory: float  # bytes read or written, too many for the cache
    cache: float  # the same, within the last cache
    holds: float  # bytes of that cache
    library: float  # points x log2(length), library transform along the last axis
    apart: float  # the same along other axes alone
    lines: float  # the same inside a line kernel
    launch: float  # seconds a call costs
    workers: float = 0.0  # threads that take an image each; 0 on a card
    products: float = 0.0  # products between transforms; 0: as the cache gives them
    fast: float = 0.0  # as ``lines``, with cuFFTDx inside; 0: no better
    crossing: float = 6e9  # bytes from page-locked host memory, PCIe 3.0 x8

    def __post_init__(self):
        if not self.fast:
            object.__setattr__(self, "fast", self.lines)
        if not self.products:
            object.__setattr__(self, "products", self.cache / 24)


#: Raw speeds by name, for a start without measuring (``measured`` on each).
MACHINES: dict[str, Machine] = {
    "NVIDIA A40": Machine(
        memory=5.53e11,
        cache=6.1e11,
        holds=6 * 2**20,
        library=3.0e11,
        apart=2.22e11,
        lines=1.37e11,
        launch=6.3e-06,
        crossing=2.449e10,
    ),
    "Intel(R) Xeon(R) Processor @ 2.30GHz": Machine(
        memory=2.74e10,
        cache=1.09e11,
        holds=8.39e06,
        library=2.16e10,
        apart=7.12e09,
        lines=1.21e10,
        launch=1.38e-06,
        workers=4,
    ),
}

#: What the passes of real operators reach of a machine's raw speeds, fitted
#: by ``tools/fit_cost.py`` to ``bench/timings.jsonl``.
REACHED: dict[str, dict[str, float]] = {
    "cuda": {
        "memory": 0.877,
        "cache": 18.3,
        "library": 6.57,
        "apart": 0.157,
        "lines": 3.09,
        "launch": 0.68,
        "products": 132.0,
        "fast": 41.6,
        "crossing": 1.02,
    },
    "cpu": {
        "memory": 1.04,
        "cache": 8.77,
        "library": 5.16,
        "apart": 0.265,
        "lines": 3.6,
        "launch": 0.184,
        "products": 0.377,
    },
}


def seconds(passes: list[_counts.Pass], m: Machine) -> float:
    """The time the passes take."""
    total = 0.0
    for p in passes:
        # The part of the data that is still in the cache when it is needed
        # again: all of it up to the cache's size, none from twice that on.
        # Several threads take an image each, a card takes all at once.
        flight = min(p.flight, p.each * m.workers) if m.workers else p.flight
        kept = min(1.0, max(0.0, 2.0 - flight / m.holds))
        if not m.workers and p.work and not p.library:
            # A line kernel's launch on a card finds nothing there: its lines
            # lie across those the one before has written.  With this the
            # formula's picks lose 2 % on average on the A40, 6 % without, when
            # it took 2-D images coil by coil through line kernels.
            kept = 0.0
        total += p.moved * ((1.0 - kept) / m.memory + kept / m.cache)
        rate = m.lines if not p.library else m.apart if p.apart else m.library
        total += p.work / rate + p.points / m.products + p.calls * m.launch
    return total


# --- the machine ------------------------------------------------------------


def _driver() -> int:
    """The version of CUDA the card's driver speaks, such as 12080."""
    version = ctypes.c_int(0)
    file = "nvcuda.dll" if os.name == "nt" else "libcuda.so.1"
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL(file).cuDriverGetVersion(ctypes.byref(version))
    return version.value


@functools.cache
def _name(kind: str, index: int) -> str:
    if kind == "cuda":
        return f"{torch.cuda.get_device_properties(index).name}|{_driver()}"
    from ._runtime import cpu_level

    model = ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            model = next((x for x in f if x.startswith("model name")), "")
    except OSError:
        import platform

        model = ":" + (platform.processor() or platform.machine())
    model = model.partition(":")[2].strip()
    return f"{model}|{cpu_level()}|{torch.get_num_threads()} threads"


def name(device: torch.device) -> str:
    """The machine as wisdom knows it: the card and its driver, or the
    processor, its instruction level and the threads in use."""
    index = 0
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
    return _name(device.type, index)


def _best(run, device: torch.device, least: float = 2e-3, times: int = 3) -> float:
    """Seconds of ``run``, the least of a few (FFTW: ``measure_execution_time``)."""

    def once(count: int) -> float:
        t0 = time.perf_counter()
        for _ in range(count):
            run()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter() - t0

    once(1)
    count = max(1, min(1000, int(least / max(once(1), 1e-7)) + 1))
    return min(once(count) for _ in range(times)) / count


def _cache_bytes(device: torch.device) -> float:
    if device.type == "cuda":
        # Not something PyTorch tells.  6 MiB on an A40 (and an RTX 3090),
        # 8 on an RTX 4060, 40 to 96 on newer large cards.
        return 6.0 * 2**20
    held, seen = 0.0, set()
    root = "/sys/devices/system/cpu"
    try:
        for cpu in os.sched_getaffinity(0):
            folder = f"{root}/cpu{cpu}/cache/index2"
            with open(f"{folder}/shared_cpu_list") as f:
                sharing = f.read().strip()
            if sharing in seen:
                continue
            seen.add(sharing)
            with open(f"{folder}/size") as f:
                held += float(f.read().strip().rstrip("K")) * 1024
    except (OSError, ValueError, AttributeError):
        held = 0.0
    return held or torch.get_num_threads() * 1.0 * 2**20


def _probe_operator(n: int, device: torch.device):
    """A zero-filled convolution with two coils: the generated line kernel
    every library has."""
    from ._linop import FFT, Coils, Diagonal, Pad, _Compose

    lead, big = (2, n, n, n), (2, 2 * n, 2 * n, 2 * n)
    maps = torch.ones(lead, dtype=torch.complex64, device=device)
    C = Coils(maps, lead[1:])
    Z = Pad(lead, big, corner=True)
    F = FFT(big, axes=(1, 2, 3), centred=False)
    D = Diagonal(torch.ones(big[1:], device=device), big)
    return _Compose([C.H, Z.H, F.H, D, F, Z, C])


def measured(device: torch.device) -> Machine:
    """The raw speeds of a machine, timed in about half a second."""
    card = device.type == "cuda"
    holds = _cache_bytes(device)

    def moving(size: float) -> float:
        n = max(int(size) // 24, 1024)
        a, b = (torch.ones(n, dtype=torch.complex64, device=device) for _ in range(2))
        out = torch.empty_like(a)
        return 24 * n / _best(lambda: torch.add(a, b, out=out), device)

    small = torch.ones(8, device=device)
    launch = _best(lambda: small.add_(1.0), device, least=5e-4)
    memory, cache = moving((256 if card else 96) * 2**20), moving(holds / 2)
    n = 64  # 2 MiB: what the arithmetic takes, without the way to the memory
    workers = 0.0 if card else float(torch.get_num_threads())
    x = torch.ones((n, n, n), dtype=torch.complex64, device=device)

    def transform(axes) -> float:
        took = _best(lambda: torch.fft.fftn(x, dim=axes), device)
        return len(axes) * x.numel() * math.log2(n) / took

    library, apart = transform((0, 1, 2)), transform((0, 1))
    m = Machine(memory, cache, holds, library, apart, library, launch, workers)
    if card:
        waiting = torch.ones(1 << 24).pin_memory()
        there = torch.empty_like(waiting, device=device)
        took = _best(lambda: there.copy_(waiting), device)
        m = replace(m, crossing=4 * waiting.numel() / took)
    try:
        from ._apply import _run

        # On a card large enough that starting its kernels is little of it.
        op = _probe_operator(96 if card else n // 2, device)
        v = torch.ones(op.ishape, dtype=torch.complex64, device=device)
        took = _best(lambda: _run(op, v), device)
        lines = sum(p.work for p in _counts.lines(op)) / took
        m = replace(m, lines=lines, fast=lines)
    except Exception:  # no such library here: nothing to choose either
        pass
    return m


def raw(device: torch.device) -> Machine:
    """The machine's raw speeds: from wisdom, from those we ship, or timed."""
    called = name(device)
    known = _wisdom.get("machines", called)
    if known is not None:
        names = [f.name for f in fields(Machine)]
        if all(isinstance(known.get(n), int | float) for n in names):
            return Machine(**{n: float(known[n]) for n in names})
    shipped = MACHINES.get(called.partition("|")[0])
    if shipped is not None and device.type == "cuda":
        return shipped
    if not _wisdom.on():
        return shipped or next(
            m for n, m in MACHINES.items() if ("NVIDIA" in n) == (device.type == "cuda")
        )
    m = measured(device)
    _wisdom.put("machines", called, asdict(m))
    return m


@functools.lru_cache(maxsize=32)
def _reached(m: Machine, kind: str) -> Machine:
    part = REACHED[kind]
    values = asdict(m)
    for n, k in part.items():
        values[n] = values[n] / k if n == "launch" else values[n] * k
    return Machine(**values)


def machine(device: torch.device) -> Machine:
    """What passes of real operators do in a second on ``device``."""
    return _reached(raw(device), device.type)


# --- the choice -------------------------------------------------------------


def _several() -> bool:
    """Whether this is one of several processes at work on one problem.  Each
    would time while the others do, and could find another winner: they take
    what is known, or the formula's word (FFTW keeps wisdom in step across
    processes for the same reason: ``wisdom_ok_hook``)."""
    group = torch.distributed
    ready = group.is_available() and group.is_initialized()
    return ready and group.get_world_size() > 1


def near(costs: dict) -> list:
    """The ways worth a trial, the one predicted fastest first; that one alone
    where the others are too far behind or a trial would take too long."""
    order = sorted(costs, key=costs.get)
    if TRIALS * sum(costs.values()) < CHEAP:
        return order
    close = [n for n in order if costs[n] < CLOSE * costs[order[0]]]
    return close if TRIALS * sum(costs[n] for n in close) < PATIENCE else order[:1]


def pick(
    what: str, case: tuple, costs: dict, runs, device: torch.device, stay: float = 0.0
) -> str:
    """One of the names in ``costs`` (predicted seconds).

    ``case``: everything else the choice depends on.  ``runs()`` gives, for each
    name, a function that applies the operator that way; it is only called
    where the times are close.  ``stay``: the one predicted fastest is kept
    unless another takes less than its time by this part."""
    from ._compile import PIPELINE_VERSION

    first = min(costs, key=costs.get)
    if len(costs) == 1:
        return first
    machine_name = name(device)
    version = f"{PIPELINE_VERSION}.{KERNELS}"
    key = _wisdom.key(machine_name, version, what, case, sorted(costs))
    known = _wisdom.get("winners", key)
    if known is not None and known.get("pick") in costs:
        return known["pick"]
    close = near(costs)
    if len(close) == 1 or not _wisdom.on() or runs is None or _several():
        return first
    ways = runs()
    if ways is None:
        return first
    took = {n: 1e3 * _best(ways[n], device, least=1e-3) for n in close}
    best = min(took, key=took.get)
    if first not in took or took[best] < (1.0 - stay) * took[first]:
        first = best
    entry = {
        "what": what,
        "machine": machine_name,
        "pick": first,
        "ms": {n: round(v, 4) for n, v in took.items()},
        "predicted_ms": {n: round(1e3 * v, 4) for n, v in costs.items()},
    }
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        entry["card_MiB"] = round((total - free) / 2**20)
    _wisdom.put("winners", key, entry)
    return first


def _apart(places: torch.Tensor, kept: int) -> bool:
    """Whether a table of places gives every sampled point an entry of its own,
    in order, as ``keep_places`` makes it: then the entries can be gathered."""
    at, flat = 0, places.reshape(-1)
    for part in flat.split(1 << 22):
        part = part[part >= 0]
        want = torch.arange(at, at + len(part), dtype=part.dtype, device=part.device)
        if not torch.equal(part, want):
            return False
        at += len(part)
    return at == kept


def _level(t: torch.Tensor) -> bool:
    """Whether a table or a function is the same all along its last axis."""
    return all(bool((part == part[..., :1]).all()) for part in t.split(16))


#: How planes of whole readouts lie in the library's plan (callbacks.cuh): 1,
#: one behind the other, so that the callbacks jump about in the image, or 2,
#: point beside point as in the image.  And whether to run by planes where the
#: whole transform would do as well.  Off: on the A40 the transforms along the
#: readout cost less than either.  Subspace normal, 192^3, 8 coils: 64 ms with
#: them, 214 with 1, 356 with 2; Cartesian, 256^3, 8 coils: 33, 128, 304.
PLANES = int(os.environ.get("MRLANG_PLANES", "1"))
ALWAYS_PLANES = "MRLANG_PLANES" in os.environ


def inside(op) -> int | None:
    """How an operator runs inside the library's transform
    (runtime/cuda/lines/callbacks.cuh): 0, all of it, or ``PLANES`` where the
    function between its transforms is the same along the last axis, as for
    phase encodes with whole readouts: the two transforms along it cancel then
    (bartorch's ``varying``, src/csrc/ops/grid.c).  None where neither goes: the
    spectra are gathered, and two samples share an entry of the matrix."""
    if "inside" not in op._kept:
        op._kept["inside"] = _inside(op)
    return op._kept["inside"]


def _inside(op) -> int | None:
    factors = [_counts._inner(f)[0] for f in op._factors()]
    at = [i for i, f in enumerate(factors) if type(f).__name__ == "FFT"]
    if len(at) != 2:
        return None
    level, whole = len(factors[at[0]].axes) > 1, True
    for f in factors[at[0] + 1 : at[1]]:
        weights = getattr(f, "places", None)
        table = weights is not None
        if not table:
            weights = _counts._weights(f)
        if weights is None:
            continue
        axis = len(f.oshape) - 1
        pairs = getattr(f, "pairs", False)
        level = level and (
            axis in getattr(f, "_constant", ()) or (not pairs and _level(weights))
        )
        if table:
            kept = f.weights.shape[1]
            whole = whole and _apart(weights, kept)
            level = level and _apart(weights[..., 0], kept)
    if whole and not (level and ALWAYS_PLANES):
        return 0
    return PLANES if level else None


def kernel_of(op, text: str, runs, device: torch.device, ways=("plain", "lines")):
    """Which of an operator's kernels runs: ``"plain"``, ``"lines"``, or
    ``"callbacks"``, the library's transform with the rest inside it."""
    from ._compile import symbol

    m = machine(device)
    # The plain kernel holds every coil's volumes at once.  Where that is more
    # than there is it is no candidate, and where it is much, no trial.
    if len(ways) > 1 and "plain" in ways:
        held = 8 * max(math.prod(f.oshape) for f in op._factors())
        room = _stream.available(device)
        if held > room:
            ways = [w for w in ways if w != "plain"]
        elif held > room // 4:
            runs = None
    costs = {way: seconds(getattr(_counts, way)(op), m) for way in ways}
    case = symbol(text, True), tuple((f.ishape, f.oshape) for f in op._factors())
    return pick(repr(op), case, costs, runs, device)


def _spread(shape, dtype, device) -> torch.Tensor:
    """One number spread over a shape: enough to count with, and no memory."""
    return torch.ones((), dtype=dtype, device=device).expand(tuple(shape))


def _filled(shape, dtype, device) -> torch.Tensor:
    return torch.ones(tuple(shape), dtype=dtype, device=device)


def _items(coils: int, items: int, rank: int, spatial, traj: bool, device, real):
    """The normal operator of ``items`` images or sets of coefficients next to
    each other, each with a function of its own: only its shapes are true."""
    from ._linop import FFT, Coils, Diagonal, Mix, Pad, Sampling, _Compose

    lead = (coils, *((rank,) if rank > 1 else ()), items)
    small = (*lead, *spatial)
    big = (*lead, *(2 * n for n in spatial)) if traj else small
    maps = (coils, *(1 for _ in lead[1:]), *spatial)
    first = [Coils(real(maps, torch.complex64, device), small[1:])]
    if traj:
        first.append(Pad(small, big, corner=True))
    axes = tuple(range(len(lead), len(big)))
    first.append(FFT(big, axes=axes, centred=not traj))
    if rank > 1:
        table = (rank * (rank + 1) // 2, *big[2:])
        M = Mix(real(table, torch.float32, device), big, axis=1, packed=True)
        middle = [M]
    elif traj:
        middle = [Diagonal(real(big[1:], torch.float32, device), big)]
    else:
        S = Sampling(real(big[1:], torch.float32, device), big)
        middle = [S.H, S]
    return _Compose([*(f.H for f in first), *middle, *reversed(first)])


def together(coils, items, rank, spatial, traj, device: torch.device) -> bool:
    """Whether images side by side (frames, contrasts) go through one kernel, or
    each through its own: many calls against data that leave the cache.

    Volumes go one at a time, whose memory is the larger concern."""
    if len(spatial) > 2 or items < 2:
        return False
    from ._apply import _run
    from ._runtime import has_kernel

    m = machine(device)
    costs, ops = {}, {}
    for name, n in (("together", items), ("each", 1)):
        op = _items(coils, n, rank, spatial, traj, device, _spread)
        plain, line = has_kernel(op, device)
        ways = [_counts.plain(op)] if plain else []
        ways += [_counts.lines(op)] if line else []
        if ways:
            costs[name] = items // n * min(seconds(w, m) for w in ways)
            ops[name] = items // n, n
    if "together" not in costs:
        return False
    if "each" not in costs:
        return True

    def runs():
        def applied(times, n):
            op = _items(coils, n, rank, spatial, traj, device, _filled)
            x = torch.ones(op.ishape, dtype=torch.complex64, device=device)

            def run():
                for _ in range(times):
                    _run(op, x)

            return run

        return {name: applied(*of) for name, of in ops.items()}

    case = coils, items, rank, tuple(spatial), traj
    return pick("items side by side", case, costs, runs, device) == "together"


# --- the blocks of a line kernel --------------------------------------------

#: The kinds of pass (runtime/cuda/lines/lines.cuh, ``PASS_STRIDED`` ...): along
#: an outer axis, along the innermost, and that with a matrix in the middle.
_STRIDED, _INNER, _MIXED = range(3)
#: The threads a block may have and the lines side by side in it.
_THREADS = (64, 128, 192, 256, 320, 384, 512)
_LINES = {_STRIDED: (4, 8, 16), _INNER: (1, 2, 4, 8, 16), _MIXED: (0,)}
#: What a block may hold in shared memory on every card (MRLANG_LINES_SHARED).
_SHARED = 48 * 1024
#: Blocks are left as they are unless others are faster by this part.
_STAY = 0.03


def blocks(lib, device: torch.device) -> None:
    """Choose the threads and the lines of a block for the launches a library
    of line kernels has met for the first time on this card.

    The best depends on the card -- its registers, its shared memory, how many
    blocks it has at work at once -- on the length of the lines and on how many
    there are for each processor, and hardly on what else the pass does: so it
    is found once for every such launch, on zeros in the kernel's own scratch
    memory, in some hundredths of a second, and remembered as the other choices
    are.  FFTW times its codelets for a length in the same way.  The arithmetic
    is the same whatever the blocks, and so are the results."""
    wanted = (ctypes.c_int * 4)()
    while lib.mrlang_lines_wants(wanted):
        launch = tuple(wanted)
        threads, lines = _blocks(lib, launch, device)
        lib.mrlang_lines_blocks(*launch, threads, lines)


def _blocks(lib, launch: tuple, device: torch.device) -> tuple[int, int]:
    """Threads and lines, zeros for the rule: the lines first, by the rule's
    threads, then the threads."""
    kind, length, *_ = launch
    fits = [n for n in _LINES[kind] if 8 * length * (n + 2) <= _SHARED]
    taken = 0, 0

    def tried(ways):
        def one(threads, lines):
            # What a trial finds missing (the scratch, a launch) ends it.
            def run():
                if lib.mrlang_lines_try(*launch):
                    raise RuntimeError("no trial")

            def set_and_run():
                if lib.mrlang_lines_blocks(*launch, threads, lines):
                    raise RuntimeError("no such blocks")
                run()

            return set_and_run

        lib.mrlang_lines_stream(torch.cuda.current_stream().cuda_stream)
        return {name: one(*way) for name, way in ways.items()}

    for stage in ("lines", "threads"):
        if stage == "lines":
            ways = [(0, n) for n in fits if n]
        else:
            ways = [(n, taken[1]) for n in _THREADS]
        ways = {"{}x{}".format(*way): way for way in [taken, *ways]}
        if len(ways) < 2:
            continue
        # Equal but for the rule's: all are tried.
        first = "{}x{}".format(*taken)
        costs = {name: 1e-4 if name == first else 1.01e-4 for name in ways}
        case = (*launch, *taken)
        what = f"{stage} of a block"
        try:
            chosen = pick(what, case, costs, lambda w=ways: tried(w), device, _STAY)
        except RuntimeError:
            break
        taken = ways[chosen]
    return taken
