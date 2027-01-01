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

A processor has a formula and numbers of its own (``_host.py``): its threads share
caches and work in ways a card does not know.

Only kernels that are installed are compared; nothing is compiled.  Memory
comes before time: what does not fit the budget is not a candidate.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import math
import os
import time
import uuid
from dataclasses import asdict, dataclass, fields, replace

import torch

from . import _counts, _host, _runtime, _stream, _wisdom
from ._call import extension

#: How often an operator runs for its time to be known (``_best``).
TRIALS = 5
#: How many ways are timed so well; of more the first look tells which.
MANY = 4
#: Milliseconds of a call below which its first look is the least of a few: read once, a
#: plane of 0.15 ms was 0.45 in one start of two on an A40.
BRIEF = 2.0
#: Seconds after which a trial ends with the ways timed so far, two at least: the
#: formula that lets them in (``machines::PATIENCE``) may be wrong about the time.
PATIENCE = 2.0
#: So many bytes are not worth a thought (``machines::SMALL``).
SMALL = 32 << 20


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
    products: float = 0.0  # products between transforms; 0: as the cache gives them
    fast: float = 0.0  # as ``lines``, with cuFFTDx inside; 0: no better
    folds: float = 0.0  # products of a fold's kernel; 0: as the lines give them
    crossing: float = 6e9  # bytes from page-locked host memory, PCIe 3.0 x8
    processors: float = 0.0  # that run blocks; 0: not known


@functools.cache
def _known() -> dict[str, dict]:
    """The machines the planner knows by name, ``MACHINES`` (raw speeds, for a start
    without measuring; ``measured`` on each), and what the passes of real operators
    reach of those speeds, ``REACHED``.  In runtime/common/machines.h, where
    ``tools/fit_cost.py`` writes them.  On a processor it is the time that is
    multiplied (``_host.seconds``), and for products and numbers turned over their
    price."""
    cards, card, host = extension().machines()
    names = [f.name for f in fields(Machine)]
    return {
        "MACHINES": {name: Machine(*speeds) for name, speeds in cards},
        "REACHED": {
            "cuda": dict(zip(names, card, strict=True)),
            "cpu": dict(zip(_host.REACHED, host, strict=True)),
        },
    }


def __getattr__(name: str):
    # Not before they are asked for: the library is built with mrlang's own tools.
    if name in ("MACHINES", "REACHED"):
        return _known()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def seconds(passes: list[_counts.Pass], m: Machine, generated: bool = False) -> float:
    """The time the passes take on a card (runtime/common/card.h); ``generated``: as
    one application of a generated kernel."""
    return extension().card_seconds(tuple(passes), _numbers(m), generated)


@dataclass(frozen=True)
class _Device(Machine):
    # Queried capacities must not scale with rates or enter calibration profiles.
    limits: tuple[int, ...] = ()


def _numbers(m: Machine) -> tuple[float, ...]:
    """A card as the planner takes it."""
    profile = tuple(getattr(m, f.name) for f in fields(Machine))
    return profile + m.limits if isinstance(m, _Device) else profile


# --- the machine ------------------------------------------------------------


@functools.cache
def _name(kind: str, index: int) -> str:
    from ._runtime import cpu_level

    said: dict[str, str] = {}
    with contextlib.suppress(OSError), open("/proc/cpuinfo", encoding="utf-8") as f:
        for x in f:
            what, _, value = x.partition(":")
            said.setdefault(what.strip(), value.strip())
    import platform

    # Arm has no name there, but the numbers of its maker and of the core.
    arm = (said.get(f"CPU {what}", "") for what in ("implementer", "part"))
    model = said.get("model name") or " ".join(x for x in arm if x)
    return f"{model or platform.processor() or platform.machine()}|{cpu_level()}"


def name(device: torch.device) -> str:
    """The machine as wisdom knows it: the card and its driver, or the
    processor, its instruction level and the threads in use."""
    index = 0
    if device.type == "cuda":
        from . import _cuda_target

        index = _cuda_target.index(device)
        facts = _cuda_target.facts(index)
        return f"{facts['name']}|{facts['architecture']}|{_cuda_target.identity(index)}"
    called = _name(device.type, index)
    if device.type == "cpu":
        from ._cpu_target import signature

        return f"{called}|{signature()}|{torch.get_num_threads()} threads"
    return called


def _best(
    run,
    device: torch.device,
    least: float = 2e-3,
    times: int = 3,
    alone: bool = False,
    behind: bool = False,
) -> float:
    """Seconds of ``run``, the least of a few (FFTW: ``measure_execution_time``).
    ``alone``: the mean of calls in a queue, as in a solver, and of calls that are each
    waited for.  On a card the first hide what the host does before a launch, up to a
    quarter of a call of 0.2 ms, and a product is used both ways.  ``behind``: on a
    card, its own time for calls that wait behind one more of their kind."""
    card = device.type == "cuda"

    def once(count: int, each: bool = False) -> float:
        t0 = time.perf_counter()
        for i in range(count):
            run()
            if card and (each or i == count - 1):
                torch.cuda.synchronize(device)
        return time.perf_counter() - t0

    def queued(count: int) -> float:
        # On an empty card the clock would also see what the host does before the first
        # launch: 0.3 ms for the kernels of a motion shot at 192^3 on an A40, over the
        # three calls or so that are timed in a row.
        stream = torch.cuda.current_stream(device)
        t0, t1 = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        run()
        t0.record(stream)
        for _ in range(count):
            run()
        t1.record(stream)
        t1.synchronize()
        return 1e-3 * t0.elapsed_time(t1)

    once(1)
    count = max(1, min(1000, int(least / max(once(1), 1e-7)) + 1))
    if behind and card:
        return min(queued(count) for _ in range(times)) / count
    best = min(once(count) for _ in range(times))
    if alone and card and count > 1:
        best = (best + min(once(count, each=True) for _ in range(times))) / 2
    return best / count


def _probe_operator(n: int, device: torch.device):
    """A zero-filled convolution with two coils: the generated line kernel
    every library has."""
    from ._linop import FFT, Coils, Diagonal, Pad, _Compose

    lead, big = (2, n, n, n), (2, 2 * n, 2 * n, 2 * n)
    maps = torch.ones(lead, dtype=torch.complex64, device=device)
    C = Coils(maps, lead[1:])
    Z = Pad(lead, big, corner=True)
    F = FFT(big, axes=(1, 2, 3), centred=False)
    D = Diagonal(torch.ones(big[1:], dtype=torch.float32, device=device), big)
    return _Compose([C.H, Z.H, F.H, D, F, Z, C])


_TRANSFER = 256 << 20
_LINE_SIDE = 96


def measured(device: torch.device) -> Machine:
    """The raw speeds of a card, timed in about half a second."""
    from . import _cuda_target

    limits = _cuda_target.facts(_cuda_target.index(device))["limits"]
    # One byte gives zero cache credit for every complex64 entry.
    holds = float(limits["l2_bytes"] or 1)

    def moving(size: float) -> float:
        n = max(int(size) // 24, 1024)
        a, b = (torch.ones(n, dtype=torch.complex64, device=device) for _ in range(2))
        out = torch.empty_like(a)
        return 24 * n / _best(lambda: torch.add(a, b, out=out), device)

    small = torch.ones(8, dtype=torch.float32, device=device)
    launch = _best(lambda: small.add_(1.0), device, least=5e-4)
    memory = moving(_TRANSFER)
    cache = moving(holds / 2) if holds > 1 else memory
    n = 64  # 2 MiB: what the arithmetic takes, without the way to the memory
    x = torch.ones((n, n, n), dtype=torch.complex64, device=device)

    def transform(axes) -> float:
        took = _best(lambda: torch.fft.fftn(x, dim=axes), device)
        return len(axes) * x.numel() * math.log2(n) / took

    library, apart = transform((0, 1, 2)), transform((0, 1))
    m = Machine(memory, cache, holds, library, apart, library, launch)
    m = replace(m, processors=float(limits["processors"] or 0))
    waiting = torch.ones(1 << 24, dtype=torch.float32, device="cpu", pin_memory=True)
    there = torch.empty_like(waiting, device=device)
    took = _best(lambda: there.copy_(waiting), device)
    m = replace(m, crossing=waiting.nbytes / took)
    waiting = there = x = None
    try:
        from ._apply import _run

        # On a card large enough that starting its kernels is little of it.
        op = _probe_operator(_LINE_SIDE, device)
        v = torch.ones(op.ishape, dtype=torch.complex64, device=device)
        took = _best(lambda: _run(op, v), device)
        lines = sum(p.work for p in _counts.lines(op)) / took
        m = replace(m, lines=lines, fast=lines)
    except (MemoryError, torch.cuda.OutOfMemoryError):
        raise
    except Exception:  # no such library here: nothing to choose either
        pass
    finally:
        v = op = small = None
        _give_back(device)
    return m


def calibrate(device: torch.device) -> Machine:
    """Measure and remember local rates, including on cards with shipped estimates."""
    from . import _cuda_target

    if not _wisdom.on():
        raise ValueError("CUDA calibration requires wisdom")
    limits = _cuda_target.facts(_cuda_target.index(device))["limits"]
    # Fixed workload: two maps, input and output, real diagonal and
    # two padded complex coil arrays. Additional library scratch is
    # unknown. Never shrink a probe and publish it as the full one.
    cells = _LINE_SIDE**3
    lines = cells * 4 * 8 + (8 * cells) * (4 + 2 * 2 * 8)
    room = _stream.spare(device)
    if (trial := _WITHIN.get()) is not None:
        room = min(room, trial)
    need = max(_TRANSFER, (limits["l2_bytes"] or 0) // 2, lines) + 32
    if room < need:
        raise _stream.WorkspaceError(
            f"CUDA calibration needs {need} bytes before library scratch, "
            f"{room} available"
        )
    m = measured(device)
    _wisdom.put("machines", name(device), asdict(m))
    return m


def raw(device: torch.device) -> Machine:
    """A card's raw speeds: from wisdom, from those we ship, or timed."""
    called = name(device)
    from . import _cuda_target

    limits = _cuda_target.facts(_cuda_target.index(device))["limits"]
    known = _wisdom.get("machines", called)
    shipped = _known()["MACHINES"].get(called.partition("|")[0])
    profile = None
    if isinstance(known, dict):
        names = [f.name for f in fields(Machine)]
        # Corrupt calibration must not become a zero divisor or a NaN cost.
        optional = {"products", "fast", "folds", "processors"}
        with contextlib.suppress(OverflowError):
            if all(
                type(known.get(n)) in (int, float)
                and math.isfinite(known[n])
                and (known[n] >= 0 if n in optional else known[n] > 0)
                for n in names
            ):
                profile = Machine(**{n: float(known[n]) for n in names})
    if profile is None and shipped is None and _wisdom.on():
        try:
            return calibrate(device)
        except (MemoryError, torch.cuda.OutOfMemoryError):
            # Leave calibration absent so a later plan with room can retry.
            pass
    # A shipped estimate never supplies missing hardware capacities.
    m = profile or shipped or next(iter(_known()["MACHINES"].values()))
    return replace(
        m,
        holds=float(limits["l2_bytes"] or 1),
        processors=float(limits["processors"] or 0),
    )


def processor() -> _host.Processor:
    """This processor with the threads in use: from wisdom, or timed; with
    wisdom off the one we ship."""
    from ._runtime import fft_library

    threads, library = torch.get_num_threads(), fft_library()
    called = f"{name(torch.device('cpu'))}|{library}"
    known = _wisdom.get("machines", called)
    if known is not None:
        with contextlib.suppress(TypeError, ValueError):
            return _host.kept(known)
    if not _wisdom.on():
        return _host.shipped(threads, library)
    m = _host.measured(threads, library)
    _wisdom.put("machines", called, m._asdict())
    return m


def predicted(op, way: str, device: torch.device, queued: bool = False) -> float:
    """The seconds an operator takes by one of its kernels (``kernel_of``).
    ``queued``: on a card that is still busy with the one before, which hides what its
    launches cost."""
    if device.type != "cpu":
        m = machine(device)
        m = _numbers(replace(m, launch=0.0) if queued else m)
        return _counts.counted(op).on_card(_counts.way(op, way), m)
    return _host.predicted(op, way, processor(), _known()["REACHED"]["cpu"])


def gridded(*of) -> bool:
    """Whether a normal operator of samples off the grid takes less time on this
    processor without a convolution.  ``of``: coils, rank, the image's shape and the
    one it is zero-filled to, samples of a coil, tolerance, upsampling."""
    reached = _host._numbers(_known()["REACHED"]["cpu"])
    return extension().gridded_on_host(processor(), reached, *of)


@functools.lru_cache(maxsize=32)
def _reached(m: Machine, kind: str) -> Machine:
    part = _known()["REACHED"][kind]
    reached = tuple(part.get(f.name, 1.0) for f in fields(Machine))
    return Machine(*extension().scaled(_numbers(m), reached))


def machine(device: torch.device) -> Machine:
    """What passes of real operators do in a second on ``device``."""
    rates = _reached(raw(device), device.type)
    if device.type != "cuda" or not torch.cuda.is_initialized():
        return rates
    from . import _cuda_target

    limits = _cuda_target.facts(_cuda_target.index(device))["limits"]
    names = (
        "shared_per_sm",
        "shared_optin",
        "blocks_per_sm",
        "reserved_per_block",
        "shared_per_block",
    )
    return _Device(*_numbers(rates), limits=tuple(limits[key] or 0 for key in names))


# --- the choice -------------------------------------------------------------


def _several() -> bool:
    """Whether this is one of several processes at work on one problem.  Each
    would time while the others do, and could find another winner: they take
    what is known, or the formula's word (FFTW keeps wisdom in step across
    processes for the same reason: ``wisdom_ok_hook``)."""
    group = torch.distributed
    ready = group.is_available() and group.is_initialized()
    return ready and group.get_world_size() > 1


def tries() -> bool:
    """Whether ways are timed at all."""
    return _wisdom.on() and not _several()


def near(costs: dict) -> list:
    """The ways worth a trial, the one predicted fastest first; that one alone
    where the others are too far behind or a trial would take too long."""
    names = list(costs)
    return [names[i] for i in extension().near(tuple(costs.values()), TRIALS)]


def plan_of(name: str) -> str:
    """The passes in the name of a way, without the form of the operator in front and
    without how they are launched behind."""
    return name.rpartition(" / ")[0].split(": ", 1)[-1]


def leading(costs: dict, held: dict | None = None) -> list:
    """What a card times of ``costs``: the first of them, the way by the rules, the
    fastest by the formula, and the fastest that goes through the volume in another
    manner (planes, launches, images), where the formula is off by other things.  Where
    two of the three are one way, the next by the formula is timed too.  And the fastest
    of each of two more plans, whose passes none of these has: the formula orders ways
    through one plan well, and different plans less so.  With one more a slab of motion
    shots never tried the plan that was fastest, the third by the formula.  On an A40
    these hold one within a twentieth of the best in 314 of 315 products (issue 412,
    replayed from recorded times).  Where there is one plan and all agree there is
    nothing to time.

    And of the plan that is fastest by the formula the way that works in the least of
    ``held``, bytes: how many images go through a pass at a time says less than the
    formula has it, and one at a time was the fastest of three (a shot of 3 coils,
    152^3: 1.26 ms, two at a time 1.36)."""
    order = sorted(costs, key=costs.get)
    manner = {n: n.rpartition(" / ")[2].split()[0] for n in order}
    other = [n for n in order if manner[n] != manner[order[0]]]
    lead = {next(iter(costs)), order[0], *other[:1]}
    if len(lead) == 2:
        lead.update([n for n in order if n not in lead][:1])
    plans, more = {plan_of(n) for n in lead}, {}
    for n in order:
        if plan_of(n) not in plans:
            more.setdefault(plan_of(n), n)
    lead.update(list(more.values())[:2])
    if held is not None:
        same = [n for n in order if plan_of(n) == plan_of(order[0])]
        lead.add(min(same, key=held.get))
    return [n for n in costs if n in lead]


#: What the operator that is planned now is applied to.
_LENT: contextvars.ContextVar[torch.Tensor | None] = contextvars.ContextVar(
    "_LENT", default=None
)


#: The bytes that a trial may take beside what the caller gave, where that is limited.
_WITHIN: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "_WITHIN", default=None
)


@contextlib.contextmanager
def within(bytes_: int | None):
    """No trial in here takes more arrays than this (``example``); the formula decides
    where one would.  One limit inside another: the smaller holds."""
    limits = [n for n in (bytes_, _WITHIN.get()) if n is not None]
    token = _WITHIN.set(min(limits, default=None))
    try:
        yield
    finally:
        _WITHIN.reset(token)


def example(
    shape, dtype: torch.dtype, device: torch.device, beside: int = 0
) -> torch.Tensor | None:
    """An input to try ways on: the caller's own where it fits, so that a trial holds no
    more than the call itself.  The images of all coils a second time would be most of
    what it takes.  ``beside``: the bytes known to be held with it, the output's and
    those a way works in.  None: with those a card has no room for one, or it is more
    than ``within`` allows.  What a kernel works in by itself is not known, and is not
    counted."""
    x = _LENT.get()
    lent = x is not None and x.shape == torch.Size(shape)
    lent = lent and x.dtype == dtype and x.device == device
    made = not lent or not x.is_contiguous()  # a view with gaps is copied
    new = beside + made * math.prod(shape) * dtype.itemsize
    if (most := _WITHIN.get()) is not None and new > most:
        return None
    if made and device.type == "cuda" and new > _stream.available(device):
        return None
    if lent:
        return x.detach().contiguous()
    return torch.ones(tuple(shape), dtype=dtype, device=device)


def _give_back(device: torch.device) -> int:
    """What a trial leaves behind, kept by the kernels tried for a next call that
    those not chosen never get.  The bytes that the kernels kept."""
    from . import _runtime

    freed = _runtime.release_scratch(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return freed


def _case(what: str, case: tuple, among, device: torch.device) -> tuple[str, str]:
    """The machine, and the name that the choice ``what`` in ``case`` has there."""
    machine_name = name(device)
    version = _runtime.identity(torch.device(device).type)
    if device.type == "cuda" and _wisdom.on():
        from . import _cuda_target

        version = (
            version,
            _cuda_target.calibration(_wisdom.get("machines", machine_name)),
            _cuda_target.arithmetic(),
        )
    if device.type == "cpu" and _wisdom.on():
        # A new calibration of the same host changes the fitted costs.
        # Avoid starting a measurement solely to look up an old choice.
        from . import _cpu_target

        key = f"{machine_name}|{_cpu_target.fft()}"
        known = _wisdom.get("machines", key)
        version = version, _cpu_target.calibration(known)
    return machine_name, _wisdom.key(machine_name, version, what, case, among)


def _origin(key: str, entry: dict) -> dict:
    """The case identifies a cache slot. A new measurement replaces its trial."""
    return {
        "wisdom_key": key,
        "trial_id": entry.get("trial_id"),
        "libraries": entry.get("libraries"),
    }


def remembered(
    what: str, case: tuple, among, device: torch.device
) -> tuple[str, dict] | None:
    """What ``pick`` found before, for ways that ``case`` alone tells: ``among`` stands
    for their names, which take time to list."""
    key = _case(what, (*case, "lean"), among, device)[1]
    known = _wisdom.get("winners", key)
    if known is None or known.get("pick") is None:
        return None
    return known["pick"], _origin(key, known)


#: The seconds that the trials within a trial have taken so far.
_INNER: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "_INNER", default=None
)


def _in_turns(
    ways: dict,
    close: list,
    device: torch.device,
    spent,
    behind: bool = False,
    preliminary: dict | None = None,
) -> tuple:
    """Milliseconds of each way in ``close`` that ran, and those that ran in turns, for
    as long as ``spent()`` leaves patience.  ``behind``: as for ``_best``."""
    queue = {"behind": True} if behind else {}
    took = {}
    if len(close) > MANY:  # one short look at each, and only those near the best again
        for n in close:
            took[n] = 1e3 * _best(ways[n], device, least=0.0, times=1, **queue)
            if took[n] < BRIEF:  # or one late call loses the fastest for good
                again = 1e3 * _best(ways[n], device, least=0.0, **queue)
                took[n] = min(took[n], again)
            _give_back(device)
            if len(took) > 1 and spent() > PATIENCE / 2:
                break
        # Preserve the screen before the timed turns overwrite its values.
        if preliminary is not None:
            preliminary.update(took)
        close = near({n: 1e-3 * took[n] for n in sorted(took, key=took.get)[:MANY]})
    # In turns, so that a machine that is busy for a while is so for all of them; what
    # takes less than a millisecond several times a turn, or its noise decides.
    timed: list = []
    for turn in range(3 if len(close) > 1 else 1):
        for n in close[: len(timed)] if turn else close:
            how = queue or {"alone": True}
            again = 1e3 * _best(ways[n], device, least=5e-3, times=1, **how)
            took[n] = min(again, took[n]) if turn else again
            _give_back(device)
            if not turn:
                timed.append(n)
            if len(timed) > 1 and spent() > PATIENCE:
                break
        else:
            continue
        break
    return took, timed


def pick(
    what: str,
    case: tuple,
    costs: dict,
    runs,
    device: torch.device,
    stay: float = 0.0,
    held: dict | None = None,
    among=None,
    told: dict | None = None,
    behind: bool = False,
) -> str:
    """One of the names in ``costs`` (predicted seconds).

    ``case``: everything else the choice depends on.  ``runs()`` gives, for each
    name, a function that applies the operator that way, and leaves out what
    cannot run after all; it is only called where the times are close.
    ``stay``: the one predicted fastest is kept unless another takes less than
    its time by this part.  ``held``: the bytes each works in, where a leaner one
    is worth some time (``machines::taken``).
    ``among``: as for ``remembered``.  ``told`` gets what decided, and the times.
    ``behind``: it always runs behind other work on a card, whose queue hides what the
    host does before a launch."""
    told = {} if told is None else told

    def fastest(times: dict) -> str:
        if held is None:
            return min(times, key=times.get)
        names, bytes_ = list(times), tuple(int(held[n]) for n in times)
        return names[extension().taken(tuple(times.values()), bytes_)]

    first = fastest(costs)
    if held is not None:
        case = *case, "lean"
    told.pop("origin", None)
    told.pop("trial_ms", None)
    told.pop("shortlist", None)
    told.pop("preliminary_ms", None)
    told.pop("finalists", None)
    told["decision"] = "only" if len(costs) == 1 else "formula"
    if len(costs) == 1:
        return first
    machine_name, key = _case(
        what, case, sorted(costs) if among is None else among, device
    )
    known = _wisdom.get("winners", key)
    if known is not None and known.get("pick") in costs:
        told.update(decision="wisdom", origin=_origin(key, known))
        return known["pick"]
    close = near(costs)
    if len(close) == 1 or not tries() or runs is None:
        return first
    ways = runs()
    if ways is None:
        return first
    close = [n for n in close if n in ways]
    close = close or near({n: costs[n] for n in ways})
    preliminary = {} if what == "passes" and held is not None else None
    before, begun = _INNER.set(inner := [0.0]), time.perf_counter()

    def spent() -> float:  # what a way tries for itself, once, is not its own time
        return time.perf_counter() - begun - inner[0]

    try:
        took, timed = _in_turns(ways, close, device, spent, behind, preliminary)
    finally:
        _INNER.reset(before)
        if (outer := _INNER.get()) is not None:
            outer[0] += time.perf_counter() - begun
    best = fastest({n: took[n] for n in timed})
    told.update(decision="trial", trial_ms=took, shortlist=close)
    if held is not None and best != min(timed, key=took.get):
        told["decision"] = "memory"
    if held is not None:
        first = best
    elif first not in took or took[best] < (1.0 - stay) * took[first]:
        first = best
    entry = {
        "what": what,
        "trial_id": uuid.uuid4().hex,
        "libraries": _runtime.identity(torch.device(device).type),
        "machine": machine_name,
        "pick": first,
        "ms": {n: round(v, 4) for n, v in took.items()},
        "predicted_ms": {n: round(1e3 * v, 4) for n, v in costs.items()},
    }
    if preliminary is not None:
        told.update(preliminary_ms=preliminary, finalists=timed)
        entry.update(
            shortlist=list(close),
            preliminary_ms={n: round(v, 4) for n, v in preliminary.items()},
            finalists=list(timed),
        )
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        entry["card_MiB"] = round((total - free) / 2**20)
    told["origin"] = _origin(key, entry)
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


def mixed(op) -> int:
    """How many coefficients a matrix of the operator mixes, 1 without one."""
    factors = (_counts._inner(f)[0] for f in op._factors())
    return max(
        (f.ishape[f.axis] for f in factors if type(f).__name__ == "Mix"), default=1
    )


def _inside(op) -> int | None:
    factors = [_counts._inner(f)[0] for f in op._factors()]
    at = [i for i, f in enumerate(factors) if type(f).__name__ == "FFT"]
    if len(at) != 2:
        return None
    level, whole = len(factors[at[0]].axes) > 1, True
    for f in factors[at[0] + 1 : at[1]]:
        weights = getattr(f, "places", None)
        table = weights is not None
        if getattr(f, "runs", False):
            return None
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
    # Mode 0 is a full transform, not a plane transform with a different
    # layout. Shared packed entries along a readout only work in plane mode.
    if whole and not (level and ALWAYS_PLANES and PLANES):
        return 0
    return PLANES if level and PLANES else None


def calls(op, room: int | None = None) -> list[tuple[int, object]]:
    """The coils the plain kernel takes at a time on a processor, or on a card with
    ``room`` bytes, where it runs in slabs of them (``_stream.choose``): how many slabs,
    and one of them; none where not even one coil fits.  A line kernel, and one inside
    the library's transform, is given every coil and walks them itself."""
    split = _stream.find_split(op)
    if split is None or split.sliced or split.pre or split.post or not split.summed:
        return [(1, op)] if room is None else []
    if room is None:
        some = _host.coils_at_once(8 * split.per_entry, split.count)
    else:  # two arrays, and as much for the library: `Cut::plan` in slabs.h
        some = min(room // (3 * 8 * split.per_entry), split.count)
    if some < 1:
        return []

    def part(coils: int):
        taken: dict[int, torch.Tensor] = {}

        def take(w):  # one slice for a map and its adjoint: one operand
            return taken.setdefault(id(w), w[:coils])

        take.rows, take.whole = take, lambda w: w
        return _stream._product([build(coils, take) for build in split.builders])

    if some == split.count:
        return [(1, op)]
    return [(n, part(coils)) for n, coils in _host.groups(split.count, some)]


def _folds(op) -> bool:
    """Whether places fall on each other in ``op``: the short transforms of a
    regular pattern (``_lattice.py``)."""
    plain = (getattr(f, "op", f) for f in op._factors())
    return any(type(f).__name__ == "Fold" for f in plain)


def _in_one_pass(op) -> bool:
    """Whether the card's kernel for regular patterns (fold.cuh) takes ``op``, the
    normal operator of one."""
    from . import _lattice  # it asks the planner, which imports this module

    factors = op._factors()
    kinds = [type(getattr(f, "op", f)).__name__ for f in factors]
    there = [isinstance(f, _lattice._Adjoint) for f in factors]
    folded = [a for a, kind in zip(there, kinds, strict=True) if kind == "Fold"]
    normal = kinds[0] == kinds[-1] == "Coils" and True in folded and False in folded
    return normal and _lattice._in_one_pass(factors)


def _volumes(op) -> bool:
    """Whether an operator transforms whole volumes of every coil."""
    factors = [getattr(f, "op", f) for f in op._factors()]
    return any(len(getattr(f, "axes", ())) > 2 for f in factors)


def taken(op) -> bool:
    """Whether a card's line kernels transform every length of ``op`` themselves; they
    hand it to the plain kernel otherwise, which then holds every coil's volume."""
    from ._runtime import transforms

    factors = [getattr(f, "op", f) for f in op._factors()]
    long = {f.oshape[a] for f in factors for a in getattr(f, "axes", ())}
    return all(n == 1 or transforms(n) for n in long)


def kernel_of(
    op, text: str, runs, device: torch.device, ways=("plain", "lines"), added=False
):
    """Which of an operator's kernels runs: ``"plain"``, ``"lines"``, or
    ``"callbacks"``, the library's transform with the rest inside it.  ``added``:
    ``runs`` adds what it makes to an array, a choice of its own."""
    from ._compile import symbol

    parts, lean = [(1, op)], None
    if "lines" in ways and _folds(op) and (device.type == "cpu" or _in_one_pass(op)):
        # No bank of coil images, and up to twice as fast on a processor; only the
        # smallest case timed, 4 x 240 x 240, was slower, 2.1 ms to 1.8
        # (docs/design/regular-undersampling.md).  On an A40 1.5 to 5 times as fast
        # and 20 to 60 MiB less, or 0.53 ms to 0.48 (5 x 136 x 156), where the
        # formula had the plain kernels ahead: it does not see that their folds read
        # the maps by indices.
        return "lines"
    if device.type != "cpu" and "lines" in ways and not taken(op):
        ways = [w for w in ways if w != "lines"]
        if len(ways) == 1:
            return ways[0]
    if device.type == "cpu":
        threads = torch.get_num_threads()
        if "lines" in ways and _host.lines(op, threads) == _host.plain(op, threads):
            return "plain"  # the line kernel would hand the images to it
        parts = calls(op)
    # The plain kernel holds every coil's volumes at once.  Where that is more
    # than there is it is no candidate, and where it is much, no trial.
    if len(ways) > 1 and "plain" in ways:
        held = 8 * max(math.prod(f.oshape) for f in parts[0][1]._factors())
        room = _stream.available(device)
        if held > room:
            # On a card it is one a few coils at a time, as the planner runs it.
            fits = calls(op, room) if device.type == "cuda" else []
            parts = fits or parts
            ways = [w for w in ways if w != "plain" or fits]
            runs = None
        elif held > room // 4:
            runs = None
        if device.type == "cpu" and "lines" in ways and _volumes(op):
            # All threads work on one coil there, not each on its own.
            coils = max(op._factors(), key=lambda f: math.prod(f.oshape)).oshape
            lean = {"plain": held, "lines": 8 * math.prod(coils[1:])}
    costs = {way: predicted(op, way, device) for way in ways if way != "plain"}
    if "plain" in ways:
        costs["plain"] = sum(n * predicted(part, "plain", device) for n, part in parts)
    case = symbol(text, True), tuple((f.ishape, f.oshape) for f in op._factors())
    if added:
        case = *case, "added"
    if lean is not None:
        lean = {way: lean[way] for way in costs}
    return pick(repr(op), case, costs, runs, device, held=lean)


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

    costs, ops = {}, {}
    for name, n in (("together", items), ("each", 1)):
        calls = [(1, coils)]
        if device.type == "cpu" and not traj:
            some = _host.coils_at_once(8 * n * rank * math.prod(spatial), coils)
            calls = _host.groups(coils, some)
        took = {}
        for times, some in calls:
            op = _items(some, n, rank, spatial, traj, device, _spread)
            for way, there in zip(
                ("plain", "lines"), has_kernel(op, device), strict=True
            ):
                if there:
                    took.setdefault(way, []).append(times * predicted(op, way, device))
        whole = [sum(t) for t in took.values() if len(t) == len(calls)]
        if whole:
            costs[name] = items // n * min(whole)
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

#: Whether blocks are looked for.  Off until a card has shown that they are never
#: slower than the rule's (bench/found_blocks.py).
FIND_BLOCKS = os.environ.get("MRLANG_FIND_BLOCKS", "0") == "1"


def hear(lib, device: torch.device, said: int, launch: int, what, us) -> None:
    """Something that a library of line kernels has to say of the blocks of a launch
    (``mrlang_lines_news``, runtime/cuda/lines/support.cu; asked for behind every
    product, runtime/common/lines.h).

    The best threads and lines of a block depend on the card -- its registers, its
    shared memory, how many blocks it has at work at once -- and on the launch.  The
    results are the same to the last bit whatever the blocks.  So the library tries
    some while the kernel does its work, and times those launches on the card: some
    dozens of them, and nothing is run besides.
    What it finds is remembered here as the other choices are, and given to it when
    it meets the launch in another process."""
    kind, length, count, lines, *found = what
    machine_name, key = _case("blocks", (launch,), (), device)
    if said == 2:
        pick, rule = ("{}x{}".format(*w) for w in (found[:2], found[2:]))
        pick = pick if found[0] else rule
        axis = ("an outer axis", "the inner axis", "the inner axis, coupled")[kind]
        entry = {
            "what": f"blocks, {length} along {axis}, {lines} lines",
            "machine": machine_name,
            "pick": pick,
            "blocks": found[:2],
            "ms": {rule: round(1e-3 * us[0], 4), pick: round(1e-3 * us[1], 4)},
        }
        _wisdom.put("winners", key, entry)
        return
    known = _wisdom.get("winners", key) if FIND_BLOCKS else None
    given = known.get("blocks") if known else None
    if not (isinstance(given, list) and len(given) == 2):
        # Processes of a group would each take their own time.
        if FIND_BLOCKS and _wisdom.on() and not _several():
            lib.mrlang_lines_watch(launch)
            return
        given = 0, 0
    if lib.mrlang_lines_blocks(launch, *given):
        lib.mrlang_lines_blocks(launch, 0, 0)
