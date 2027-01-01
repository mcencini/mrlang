"""Applying an operator to PyTorch tensors: plan, kernels, gradients.

A plan is a list of steps, each one precompiled kernel.  When the whole
operator's form is in the shipped catalog the plan is a single fused kernel;
otherwise it is one kernel per elementary factor, and ``LinearOperator.plan`` says so.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import math
import os
import types
import weakref

import torch

from . import _call, _choices, _composed, _items, _lattice, _origin, _stream
from ._autograd import apply_live, constant, live, outside_transforms, transposed
from ._call import extension
from ._drawn import Drawn, by_entries
from ._linop import (
    Diagonal,
    LinearOperator,
    Mix,
    Sampling,
    Spread,
    _Adjoint,
    _simplest,
    as_given,
    bare,
    form,
    resolved,
    same,
)
from ._linop import _Compose as _compose
from ._runtime import cpu_level, jit_enabled, kernel, odd_kernel


class MissingKernel(RuntimeError):
    """No precompiled kernel covers an operator on this device."""


@dataclasses.dataclass
class Step:
    op: LinearOperator  # a bare handle where it is the planned operator itself
    fn: object
    weights: list
    packed: tuple | None = None
    made: list | None = None  # the arrays whose addresses are in ``packed``

    @property
    def fleeting(self) -> bool:
        """Whether a weight is written out for each run (``_linop.Spread``)."""
        return any(isinstance(w, Spread) and w.fleeting for w in self.weights)

    def words(self, device: torch.device, held: list) -> tuple[list[int], int]:
        """The arguments of the kernel, and where the output's begin: as they
        are in every call but for the addresses of the input and the output,
        which are zero here.  ``held`` gets the arrays that nothing else keeps:
        they are to live until the kernel has run."""
        if self.packed is None:
            words = _call.blank(self.op.ishape)
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            made = list(map(resolved, self.weights))
            for w in made:
                if not isinstance(w, torch.Tensor):
                    words.append(int(w))
                elif w.device != device:
                    raise ValueError(
                        f"the input is on {device} but a weight of the operator is on {w.device}"  # noqa: E501
                    )
                else:
                    words += _call.memref(w)
            packed = words + _call.blank(self.op.oshape), len(words)
            if self.fleeting:
                held += made
                return packed
            # Some of them are kept by the operator's parts, which may let go of them
            # (``_composed._leave``): what has an address has the array too.
            self.packed, self.made = packed, made
        return self.packed


@dataclasses.dataclass
class Plan:
    steps: list[Step]
    fused: bool
    note: str = ""
    launch: object = None  # its kernels, once they have run

    @property
    def made(self) -> list:
        """The arrays that ``launch`` has the addresses of: kept wherever it is."""
        return [step.made for step in self.steps]

    @property
    def held(self) -> list:
        """The arrays that this keeps."""
        return [self.made, [step.weights for step in self.steps]]


def _onto(launch, x: torch.Tensor, sum_: torch.Tensor | None) -> None:
    """Runs ``launch`` for a trial, and adds what it makes to ``sum_`` where one is
    given: in its last store if it can, or behind it."""
    y = launch.run(x, sum_, False, sum_ is not None)
    if sum_ is not None and y is not sum_:
        sum_.add_(y)


def _step(op: LinearOperator, device: torch.device, dtype: torch.dtype) -> Step | None:
    text, weights = form(
        op, device=device, dtype=dtype, defer_phases=device.type == "cuda"
    )
    others = {}  # the arguments of a way that does not take ``weights``

    def better(ways: dict) -> str:
        if getattr(op, "_in_lines", False) and "lines" in ways:
            return "lines"

        def runs():
            out = math.prod(op.oshape) * dtype.itemsize
            x = _choices.example(op.ishape, dtype, device, (1 + added) * out)
            if x is None:
                return None
            sum_ = torch.zeros(op.oshape, dtype=dtype, device=device) if added else None

            def applied(fn, op=op, weights=weights):
                held: list = []
                plan = Plan([Step(op, fn, weights)], True)
                launch = _launch(plan, device, dtype, held)
                return lambda held=held: _onto(launch, x, sum_)

            found = {
                name: applied(fn, weights=others.get(name, weights))
                for name, fn in ways.items()
            }
            calls = _choices.calls(op) if device.type == "cpu" else []
            if "plain" in ways and sum(n for n, _ in calls) > 1:
                # As it would run: in slabs of the coils, one after the other.
                parts = []
                for n, part in calls:
                    given = form(part, device=device, dtype=dtype)[1]
                    parts.append((n, applied(ways["plain"], part, given)))

                def in_slabs():
                    for n, run in parts:
                        for _ in range(n):
                            run()

                found["plain"] = in_slabs
            return found

        # Maps still to be made (``CoilKernels``) are none for a trial.
        later = any(hasattr(w, "make") and not isinstance(w, Spread) for w in weights)
        tried = None if later else runs
        return _choices.kernel_of(op, text, tried, device, tuple(ways), added)

    # One coil of several, whose image is added to those before it: some kernels do so
    # as they store it, the others need a launch more, a quarter of their own time.
    added = device.type == "cuda" and "_added" in op.__dict__
    double = dtype == torch.complex128
    fn = kernel(
        text,
        op._even(),
        device.type,
        double=double,
        better=better,
        inside=lambda: _choices.inside(op),
    )
    if fn is not None and device.type == "cuda" and not double:
        odd = odd_kernel(op, device)
        if odd is not None:
            others["callbacks"] = odd[1]
            ways = {"plain": fn, "callbacks": odd[0]}
            way = os.environ.get("MRLANG_LINES", "")
            way = {"0": "plain"}.get(way, way)
            way = way if way in ways else better(ways)
            return Step(op, ways[way], others.get(way, weights))
    return Step(op, fn, weights) if fn is not None else None


def _native(op: LinearOperator) -> bool:
    return getattr(op, "_native", False)


def _is_part(step: Step) -> bool:
    """Whether a step is a product planned as if it were alone (``_parts``)."""
    return step.fn is None and not _native(step.op)


def _view(op: LinearOperator) -> bool:
    """Whether ``op`` only renames the axes of what is in memory."""
    return getattr(op, "_view", False)


def _in_double(op: LinearOperator) -> bool:
    """Whether a factor keeps its weights in double precision."""
    from ._linop import _Adjoint

    w = getattr(op.op if isinstance(op, _Adjoint) else op, "weights", None)
    kinds = torch.complex128, torch.float64
    return isinstance(w, torch.Tensor) and w.dtype in kinds


def _check_precision(op: LinearOperator, dtype: torch.dtype) -> None:
    if (
        dtype != torch.complex64
        and _native(op)
        and not getattr(op, "_any_precision", False)
    ):
        raise NotImplementedError(
            "the non-uniform FFT and PyTorch operators run in single precision only"
        )


def _model_apart(factors: list, device: torch.device) -> list | None:
    """The parts a signal model's Jacobian, a normal operator and the Jacobian's
    adjoint may run as on a card, in order of application; None where the images
    between do not fit (``cost::model_apart``)."""
    from ._linop import _real_parts, _through

    if device.type != "cuda":
        return None
    a = int(len(factors) > 6 and _real_parts(factors[0], factors[-1]))
    if len(factors) < 2 * a + 5 or not _through(factors[a], factors[-1 - a]):
        return None
    J = factors[-1 - a]
    if not extension().model_apart(math.prod(J.oshape), _stream.available(device)):
        return None
    runs = factors[-1 - a :], factors[a + 1 : -1 - a], factors[: a + 1]
    return [r[0] if len(r) == 1 else _compose(r) for r in runs]


def _by_score(op: LinearOperator, plan: Plan | None, device: torch.device) -> float:
    """The seconds ``op`` takes on a card as passes, if it runs as that by its ``plan``,
    or by its kernel."""
    if plan is not None and len(plan.steps) == 1:
        if isinstance(passes := plan.steps[0].op, _composed.Composed):
            if (known := passes.seconds(_choices.machine(device))) is not None:
                return known
    return min(_choices.predicted(op, way, device) for way in ("plain", "lines"))


def _apart_pays(
    op: LinearOperator, whole: Step, parts: list, device: torch.device
) -> bool:
    """Whether the ``parts`` of ``_model_apart`` are faster than one kernel, ``whole``:
    timed once, from what the score of kernels and passes says."""
    from ._linop import _through, as_given

    J = next(f for f in parts[0]._factors() if _through(f.H, f))
    images, table = math.prod(J.oshape), as_given(J)
    # Before and after the encoding the model is read, and the images between with it.
    moved = 2 * (table.numel() * table.element_size() + 8 * images)
    card = _choices.machine(device)
    costs = {
        "whole": _by_score(op, None, device),
        "apart": _by_score(parts[1], _plan(parts[1], device), device)
        + moved / card.memory,
    }

    def runs():
        x = _choices.example(op.ishape, torch.complex64, device, 24 * images)
        if x is None:
            return None
        held: list = []
        launch = _launch(Plan([whole], True), device, torch.complex64, held)

        def in_parts():
            y = x
            for part in parts:
                y = _run(part, y)

        return {"whole": lambda held=held: _onto(launch, x, None), "apart": in_parts}

    case = _composed.case_of(op)
    name = _choices.pick("signal model", case, costs, runs, device)
    _choices._give_back(device)
    return name == "apart"


def _product(run: list[LinearOperator]) -> LinearOperator:
    """Factors in order of application as one operator."""
    return run[0] if len(run) == 1 else _compose(list(reversed(run)))


def _between(order: list, cuts) -> list[list]:
    places = [0, *cuts, len(order)]
    return [order[i:j] for i, j in zip(places, places[1:], strict=False)]


def _there(
    op: LinearOperator, device: torch.device, dtype: torch.dtype, allow_jit=True
) -> bool:
    text, _ = form(op, device=device, dtype=dtype, defer_phases=True)
    double = dtype == torch.complex128
    return (
        kernel(text, op._even(), device.type, double=double, allow_jit=allow_jit)
        is not None
    )


def _runs(order: list, device, dtype) -> tuple[tuple[int, int], ...]:
    """The runs of consecutive factors, but for all of them, that have a kernel."""
    count = len(order)
    return tuple(
        (i, j)
        for i in range(count)
        for j in range(i + 1, count + 1)
        if j - i < count and _there(_product(order[i:j]), device, dtype)
    )


def _sets_apart(factors: list, device: torch.device) -> list | None:
    """The same of several sets of maps around a normal operator with a basis
    (``cost::sets_apart``)."""
    from ._linop import _from_sets

    if device.type != "cuda" or len(factors) < 5:
        return None
    if not _from_sets(factors[0], factors[-1]):
        return None
    points = math.prod(factors[-1].oshape)
    if not extension().sets_apart(points, _stream.available(device)):
        return None
    return [factors[-1], _compose(factors[1:-1]), factors[0]]


def _in_order(op: LinearOperator) -> tuple[list, list, list[int], int]:
    """The factors in order of application, a number behind them apart, what lies
    between them, and the larger of the ends."""
    order = [bare(f) if f is op else f for f in reversed(op._factors())]
    after = [order.pop()] if type(order[-1]).__name__ == "_Scale" else []
    between = [math.prod(f.oshape) for f in order[:-1]]
    return order, after, between, max(math.prod(op.ishape), math.prod(op.oshape))


def at_waists(op: LinearOperator, device: torch.device, dtype) -> list | None:
    """The parts of ``op`` where it is cut at its waists: where passes through all of it
    would hold more than lies between the parts, whatever kernels there are; and beside
    a matrix over images at an end, which would tie all that lies behind it together."""
    key = "waists", device, dtype
    if key in op._kept:
        return op._kept[key]
    op._kept[key] = None
    if op.__dict__.get("_whole") or op.__dict__.get("_in_lines"):
        return None
    order, after, between, ends = _in_order(op)
    cuts, staged = extension().waists(tuple(between), ends), False
    if not cuts and between:
        mixes = tuple(int(isinstance(getattr(f, "op", f), Mix)) for f in order)
        cuts, staged = extension().stages(tuple(between), mixes), True
    if not cuts or any(_native(f) for f in order):
        return None
    # On a CPU ask what the package supplies. Compiling a missing whole
    # product here would veto a cut before comparing its working memory.
    # An unserved part (or whole if the cut fails) can still use the JIT.
    there = _there(_product(order), device, dtype, allow_jit=device.type != "cpu")
    if there and not staged:  # slices excited together, told apart
        return None

    def passes(part: LinearOperator):
        found = None
        if dtype == torch.complex64 and os.environ.get("MRLANG_COMPOSED") != "0":
            found = _composed.composed(part, device)
        return found if isinstance(found, _composed.Composed) else None

    whole = passes(op)
    if whole is not None and whole.work <= max(between[c - 1] for c in cuts):
        return None
    parts = [_product(run) for run in _between(order, cuts)]
    if staged:
        if whole is None:
            return None
        held, before = 0, 0
        for part, behind in zip(
            parts, [*(between[c - 1] for c in cuts), 0], strict=True
        ):
            work = getattr(passes(part), "work", 0)
            held, before = max(held, before + behind + work), behind
        if held >= whole.work:
            return None
        op._kept["staged", device] = there  # its kernel is left to do it
        if there:
            return None
    if all(passes(part) or _there(part, device, dtype) for part in parts):
        op._kept[key] = parts + after
    return op._kept[key]


def _parts(
    op: LinearOperator, device: torch.device, dtype: torch.dtype
) -> list[LinearOperator] | None:
    """The products ``op`` runs as, in order of application, where no kernel
    takes it whole and it is narrow somewhere: two encodings one after the other,
    or one between two rotations.  Every part then has the kernels, short
    transforms and slabs it has alone, and no more than an image lies between
    two of them.  Where that is cut: runtime/common/pieces.h."""
    kept = op._kept.setdefault("parts", {})
    if (device, dtype) in kept:
        return kept[device, dtype]
    kept[device, dtype] = None
    if (parts := at_waists(op, device, dtype)) is not None:
        kept[device, dtype] = parts
        return parts
    order, after, between, ends = _in_order(op)
    if (
        op.__dict__.get("_whole")
        or any(_native(f) for f in order)
        or not between
        or not min(between) <= ends < max(between)
    ):
        return None

    if _there(_product(order), device, dtype):
        return None
    runs = _runs(order, device, dtype)
    cuts = extension().cuts(tuple(between), runs)
    if not cuts or max(between[c - 1] for c in cuts) > ends:
        return None
    found = [_product(run) for run in _between(order, cuts)] + after
    kept[device, dtype] = found
    return found


def _plan(
    op: LinearOperator, device: torch.device, dtype: torch.dtype = torch.complex64
) -> Plan:
    op = _lattice.stand_in(op, device, dtype)
    cache = op._kept.setdefault("plans", {}).setdefault(dtype, {})
    if device in cache:
        return cache[device]
    # The plan is kept by ``op``, so its steps must not hold it.
    factors = [bare(f) if f is op else f for f in op._factors()]
    kind = device.type
    double = dtype == torch.complex128
    if (passes := _composed.chosen(op, device, dtype)) is not None:
        cache[device] = Plan(
            [Step(passes, None, [])],
            fused=True,
        )
        return cache[device]
    if parts := _parts(op, device, dtype):
        cache[device] = Plan(
            [Step(part, None, []) for part in parts],
            fused=False,
            note="no kernel takes this composition as a whole, so its parts run one "
            "after the other, cut where the least lies between them",
        )
        return cache[device]
    if any(_native(f) for f in factors):
        # Library transforms (the NUFFT) are steps of their own; the compiled
        # factors between them are planned, and fused, as usual.
        steps: list[Step] = []
        run: list[LinearOperator] = []  # in order of application

        def flush() -> None:
            if run:
                sub = run[0] if len(run) == 1 else _compose(list(reversed(run)))
                if len(run) > 1 and op.__dict__.get("_whole"):
                    sub.__dict__["_whole"] = True  # nor is part of a slab split
                    sub.__dict__["_in_lines"] = getattr(op, "_in_lines", False)
                steps.extend(_plan(sub, device, dtype).steps)
                run.clear()

        order = list(reversed(factors))  # in order of application
        # A coil-map product next to the NUFFT joins it where the library can
        # apply the maps inside its own passes (cuFINUFFT), or where a coil image
        # at a time can lie between the two (FINUFFT).
        if dtype == torch.complex64 and device.type in ("cuda", "cpu"):
            from ._gridded import joined
            from ._nufft import _SenseNUFFT

            order = _SenseNUFFT.joined(joined(order, device), device)
        from ._algebra import moved

        order = moved(order, device)
        for f in order:
            if _native(f):
                flush()
                steps.append(Step(f, None, []))
            else:
                run.append(f)
        flush()
        cache[device] = Plan(steps, fused=False)
    if device not in cache:
        whole = _step(bare(op), device, dtype)
        parts = None if whole is None or double else _model_apart(factors, device)
        if parts is not None and not _apart_pays(op, whole, parts, device):
            parts = None
        what = "the signal model"
        if parts is None and whole is not None and not double:
            parts, what = _sets_apart(factors, device), "the sets of maps"
        if parts is not None:
            steps = [s for part in parts for s in _plan(part, device, dtype).steps]
            cache[device] = Plan(
                steps,
                fused=False,
                note=f"{what} before and after the encoding, not inside its kernel: "
                "the images between them fit",
            )
        elif whole is not None:
            cache[device] = Plan([whole], fused=True)
        else:
            # Kernels of runs of factors, with the least in memory between them.
            order, steps, missing = list(reversed(factors)), [], None
            fewer: dict[int, LinearOperator] = {}
            runs = _runs(order, device, dtype)
            for i, f in enumerate(order):
                if (i, i + 1) not in runs:
                    other = _fewer_axes(f) or _composed.alone(f, device, dtype)
                    if other is not None:
                        fewer[i] = other
            cuts = extension().cuts(
                tuple(math.prod(f.oshape) for f in order[:-1]),
                (*runs, *((i, i + 1) for i in fewer)),
            )
            if not cuts and (len(order) > 1 or not fewer):  # no way
                alone = {i for i, j in runs if j == i + 1} | fewer.keys()
                missing = next(f for i, f in enumerate(order) if i not in alone)
            else:
                at = 0
                for run in _between(order, cuts):
                    if len(run) == 1 and at in fewer:
                        steps += _plan(fewer[at], device, dtype).steps
                    else:
                        steps.append(_step(_product(run), device, dtype))
                    at += len(run)
            if missing is not None:
                if double:
                    raise MissingKernel(
                        f"no double-precision {kind} kernel for {missing!r}. mrlang computes in single precision "  # noqa: E501
                        "by default and ships no double kernels: build them with `tools/build_kernels.py "  # noqa: E501
                        "--double`, set MRLANG_JIT=1, or pass complex64 data."
                    )
                if _in_double(missing):
                    raise MissingKernel(
                        f"{missing!r} has arrays in double precision, and the image is in single. "  # noqa: E501
                        "Make the operator of single ones, such as maps.to(torch.complex64); an "  # noqa: E501
                        "image in complex128 asks for a computation in double."
                    )
                raise MissingKernel(
                    f"no precompiled {kind} kernel for {missing!r}. Add its form to tools/build_kernels.py, "  # noqa: E501
                    "or set MRLANG_JIT=1 to compile it on this machine (needs LLVM 18)."
                )
            pieces = sum(len(s.op._factors()) > 1 for s in steps)
            cache[device] = Plan(
                steps,
                fused=False,
                note="this composition is not in the kernel catalog as a whole, so it runs as "  # noqa: E501
                + (
                    "the largest fused pieces the catalog holds"
                    if pieces
                    else "its factors one after the other, without fusion"
                ),
            )
    return cache[device]


def _fewer_axes(op: LinearOperator) -> LinearOperator | None:
    """A diagonal over more axes than there are kernels for (coils, phases,
    contrasts and a volume), with those in front of the volume as one; a matrix along
    an axis that no kernel has it on (``_flat``); maps that serve several images each
    without a kernel; None for anything else.  Nothing is moved.
    """
    adjoint = isinstance(op, _Adjoint)
    f = op.op if adjoint else op
    rank = len(f.ishape)
    if getattr(f, "_each", False) and hasattr(f, "alone"):
        return f.alone().H if adjoint else f.alone()
    if type(f) is Mix and not f.packed:
        flat = _flat(f)
        return None if flat is None else flat.H if adjoint else flat
    if type(f) not in (Diagonal, Sampling) or f.pairs or rank < 6:
        return None
    w = as_given(f)
    own = max(w.dim() - 3, 0)  # its axes in front of the volume; coils have none
    lead, spatial = f.ishape[: rank - 3], f.ishape[rank - 3 :]
    split = len(lead) - own
    some = [math.prod(part) for part in (lead[:split], lead[split:]) if part]
    if own > 1:
        w = w.flatten(0, own - 1)
    from ._shape import Reshape

    lay = Reshape((*some, *spatial), f.ishape)
    D = type(f)(w, lay.oshape)
    # As it stands: the rules would take the weights through the rearrangement.
    return _simplest([lay.H, D.H if adjoint else D, lay], simple=True)


def _flat(f: Mix) -> LinearOperator | None:
    """A matrix with the axes in front of it as one and those behind it as another, of
    length 1 where there are none; one for every place along the last axes with these
    apart: the places are the same in memory."""
    from ._shape import Reshape

    w = constant(as_given(f))  # for a kernel: derivatives go by what was recorded
    own = w.dim() - 2
    shape, axis = f.ishape, f.axis
    ahead, behind = shape[:axis], shape[axis + 1 :]
    cut = len(behind) - own
    places = (math.prod(behind[:cut]), math.prod(behind[cut:]))[: 2 if own else 1]
    lay = Reshape((math.prod(ahead), shape[axis], *places), shape)
    if lay.oshape == shape:
        return None  # as it was
    M = Mix(w.flatten(2) if own else w, lay.oshape, axis=1)
    return _simplest([Reshape(f.oshape, M.oshape), M, lay], simple=True)


def _terms(op: LinearOperator) -> list:
    """The parts of a sum or of a stack, which are planned one by one."""
    return getattr(op, "terms", [])


def kernels(op: LinearOperator, device: torch.device) -> int:
    """How many kernels ``op`` runs as."""
    return _kernel_count(_plan(op, device), device)


def _kernel_count(plan: Plan, device: torch.device) -> int:
    return sum(
        (
            sum(_kernel_count(_plan(t, device), device) for _, t in _terms(s.op))
            if _terms(s.op)
            else not getattr(s.op, "_any_precision", False)
        )  # a number, an identity
        for s in plan.steps
    )


def _nested(op: LinearOperator, device: torch.device) -> list[str]:
    """What each term of a sum or stack runs: a line for a single kernel,
    its own plan otherwise."""
    lines = []
    for _, term in _terms(op):
        text = describe(term, device).split("\n")
        text = [
            line
            for line in text
            if "memory: runs whole" not in line
            and "  normal: " not in line
            and "  items: " not in line
        ]
        if getattr(term, "_any_precision", False) and not _terms(term):
            text = [f"{term!r}  [{term._label}]"]
        elif len(text) == 2 and _plan(term, device).fused:
            text = [f"{term!r}  [1 fused kernel]"]
        lines += ["     - " + text[0]] + ["       " + line for line in text[1:]]
    return lines


def _reasons(op: LinearOperator, found: list[str]) -> list[str]:
    """Why an operator has the form it has, from the factors that say so
    (a normal operator's frequency sets), each reason once."""
    why = getattr(op, "_why", None) or getattr(op, "state", {}).get("why")
    if why and why not in found:
        found.append(why)
    for _, term in _terms(op):
        _reasons(term, found)
    factors = op._factors()
    if len(factors) > 1:
        for f in factors:
            _reasons(f, found)
    return found


def _costs(op: LinearOperator, found: list[dict]) -> list[dict]:
    """The estimates kept with the normal operators inside ``op``."""
    costs = getattr(op, "_costs", None)
    if costs is not None and costs not in found:
        found.append(costs)
    for _, term in _terms(op):
        _costs(term, found)
    factors = op._factors()
    if len(factors) > 1:
        for f in factors:
            _costs(f, found)
    return found


def describe(op: LinearOperator, device: torch.device) -> str:
    kind = device.type
    written, op = op, _lattice.stand_in(op, device)
    plan = _plan(op, device)
    where = f"{kind} [{cpu_level()}]" if kind == "cpu" else kind
    count = 1 if plan.fused else _kernel_count(plan, device)
    head = f"{written!r} on {where}: " + (
        "1 fused kernel" if count == 1 else f"{count} kernels in sequence"
    )
    lines = [head]
    if getattr(op, "_short_why", None):
        lines.append(f"  short transforms: {op._short_why}")
    for i, s in enumerate(plan.steps):
        if _native(s.op):
            label = getattr(s.op, "_label", None)
            label = label or ("cuFINUFFT" if kind == "cuda" else "FINUFFT")
        else:
            label = (
                ""
                if s.op._even() or getattr(s.fn, "inside", False)
                else "odd FFT size: centered with phase weights, still fused"
            )
        if _terms(s.op) and same(s.op, op):
            lines.append(f"  {i + 1}. {label}")
        else:
            lines.append(f"  {i + 1}. {s.op!r}" + (f"  [{label}]" if label else ""))
        lines += _nested(s.op, device)
    if plan.note:
        lines.append(f"  note: {plan.note}")
    for why in _reasons(op, []):
        lines.append(f"  {'items' if ' items' in why else 'normal'}: {why}")
    for costs in _costs(op, []):
        from . import _schedules

        lines.append("  predicted for all coils, and held on the card for one:")
        lines += ["    " + r for r in _schedules.table(costs["found"], costs["chosen"])]
    from . import _stream

    if any(map(_is_part, plan.steps)):
        parts = [_lattice.stand_in(s.op, device) for s in plan.steps if _is_part(s)]
        for line in dict.fromkeys(s for p in parts for s in _stream.explain(p, device)):
            lines.append(line)
    else:
        lines += _stream.explain(op, device)
    if jit_enabled():
        lines.append(
            "  note: MRLANG_JIT is on; missing forms are compiled on this machine"
        )
    return "\n".join(lines)


def _memref(t: torch.Tensor) -> list:
    """The C arguments of an MLIR memref: two pointers, offset, sizes, strides."""
    ptr = ctypes.c_void_p(t.data_ptr())
    return [ptr, ptr, ctypes.c_int64(0)] + [
        ctypes.c_int64(n) for n in (*t.shape, *t.stride())
    ]


def _run(
    op: LinearOperator,
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    spend: bool = False,
    add: bool = False,
) -> torch.Tensor:
    """``op(x)`` without recording it for autograd.  ``out``, a contiguous
    tensor, is where the result is written when a compiled kernel makes it;
    the caller checks whether it is what came back.  ``spend``: nobody needs
    ``x`` again, and it may be written over.  ``add``: the result is added to
    ``out`` where the last kernel can do that; otherwise it comes back as an
    array of its own and ``out`` is as it was."""
    kind = x.device.type
    if (again := op._kept.get("again")) is not None:
        y = _repeated(*again[:3], x, out, spend, add)
        if y is not None:
            return y
    asked, given = op, x
    # PyTorch conjugates lazily: kernels read what is in memory.
    x = x.resolve_conj().resolve_neg()
    # Single precision unless the data is double: double is an opt-in.
    dtype = (
        torch.complex128
        if x.dtype in (torch.complex128, torch.float64)
        else torch.complex64
    )
    if (
        x.device.type == "cuda"
        and max(math.prod(op.ishape), math.prod(op.oshape)) >= 2**32
    ):
        # Kernels on a card take the element index apart in 32 bits
        # (mri-narrow-index-divisions).
        raise NotImplementedError(
            "arrays of 2^32 elements or more are not supported on a card"
        )
    op = _lattice.stand_in(op, x.device, dtype)
    if dtype == torch.complex64 and (few := _items.apart(op, x.device)) is not None:
        return _one_by_one(few, x, out, add, op.oshape)
    token = _choices._LENT.set(x)
    try:
        passes = _composed.chosen(op, x.device, dtype)
    finally:
        _choices._LENT.reset(token)
    split = None if passes is None else _composed.allowed(op, passes, x.device)
    if passes is not None and (split is None or split.whole(x.device)):
        to = out if out is not None and out.dtype == dtype else None
        to = to if to is not None and to.device == x.device else None
        if (launch := passes.launch_of(x.device)) is not None:
            asked._kept["again"] = launch, split, x.device, passes
            return launch.run(
                x.to(dtype).contiguous(), to, False, add and to is not None
            )
        return passes._apply_native(x.to(dtype), to, add and to is not None)
    if _parts(op, x.device, dtype) is None:  # else each in slabs of its own
        onto, into = (out, None) if add else (None, out)
        streamed = _stream.run(op, x, _run, into, onto)
        if streamed is not None:
            return streamed
    x = x.to(dtype).contiguous()
    token = _choices._LENT.set(x)
    try:
        plan = _plan(op, x.device, dtype)
    finally:
        _choices._LENT.reset(token)
    spend = spend or x.data_ptr() != given.data_ptr()
    if any(s.fn is None for s in plan.steps):
        for step in plan.steps:
            _check_precision(step.op, dtype)
        from ._algebra import _owns_result, _Scale

        given = x.data_ptr()
        ours = spend  # whether x may be written to
        last = next((s for s in reversed(plan.steps) if not _view(s.op)), None)
        for step in plan.steps:
            if _view(step.op):
                x = x.reshape(step.op.oshape)
                continue
            to = out.view(step.op.oshape) if out is not None and step is last else None
            if not _native(step.op):
                x = _run(step.op, x, to, spend=ours, add=add and to is not None)
            elif isinstance(step.op, _Scale) and ours:
                x = x.mul_(step.op.value)
            elif to is not None and not add and getattr(step.op, "_into", False):
                x = step.op._apply_native(x, to)
            else:
                x = step.op._apply_native(x).resolve_conj().resolve_neg()
            ours = _owns_result(step.op) and (spend or x.data_ptr() != given)
        if _view(plan.steps[-1].op) and not ours:
            x = x.clone()
        if out is not None and x.data_ptr() == out.data_ptr():
            return out
        return x
    if out is not None and (out.dtype != dtype or out.device != x.device):
        out = None
    launch, held = plan.launch, []
    if launch is None:
        launch = _launch(plan, x.device, dtype, held)
        if not held:
            plan.launch = launch
    if plan.launch is not None and dtype == torch.complex64:
        split = _split_of(op, x.device)
        asked._kept["again"] = plan.launch, split, x.device, plan.made
    # Kernels run on PyTorch's own stream, on the current card.
    with torch.cuda.device(x.device) if kind == "cuda" else contextlib.nullcontext():
        return launch.run(x, out, spend, add and out is not None)


def _one_by_one(found, x: torch.Tensor, out: torch.Tensor | None, add: bool, shape):
    """``_run`` for a series whose images go one after the other (``_items.apart``)."""
    x = x.to(torch.complex64).contiguous()
    if out is None or (out.dtype, out.device) != (x.dtype, x.device):
        out, add = torch.empty(shape, dtype=x.dtype, device=x.device), False
    images = out.view(shape)
    for one, source, target in zip(
        found.ones, x.unbind(found.axis), images, strict=True
    ):
        y = _run(one, source.contiguous(), target, add=add)
        if y.data_ptr() != target.data_ptr():
            target.add_(y) if add else target.copy_(y)
    return out


def again(op: LinearOperator, x: torch.Tensor):
    """The kernels that ran ``op(x)`` whole before, and what they have the addresses of;
    None where it was never run so, or now goes in slabs."""
    kept = op._kept.get("again")
    return None if kept is None or not _repeats(*kept[:3], x) else (kept[0], kept[-1])


def _repeated(launch, split, device, x, out, spend, add) -> torch.Tensor | None:
    """What ``_run`` does for an operator whose kernels ran whole before, a term of a
    sum or an image of a series: without looking for them again, which took a frame of
    50 longer than its kernels.  None: the long way."""
    if not _repeats(launch, split, device, x):
        return None
    return _launched(launch, device, x, out, spend, add)


def _repeats(launch, split, device, x) -> bool:
    return not (
        x.dtype != torch.complex64
        or x.device != device
        or not x.is_contiguous()
        or x.is_conj()
        or x.is_neg()
        or (split is not None and not _stream.whole(split, device))
    )


def _launched(launch, device, x, out, spend, add) -> torch.Tensor:
    if out is not None and (out.dtype != x.dtype or out.device != device):
        out = None
    if device.type != "cuda" or _call.current_card() == device.index:
        return launch.run(x, out, spend, add and out is not None)
    with torch.cuda.device(device):
        return launch.run(x, out, spend, add and out is not None)


def _adding_plan(op: LinearOperator, x: torch.Tensor) -> Plan | None:
    """The plan of ``op`` if its last step is a library's that adds to what is
    there by itself (a NUFFT with coil maps)."""
    if x.dtype != torch.complex64:
        return None
    op = _lattice.stand_in(op, x.device, torch.complex64)
    plan = _plan(op, x.device, torch.complex64)
    last = plan.steps[-1].op
    if len(plan.steps) == 1 and isinstance(last, _composed.Composed):
        return None  # ``_run`` adds with them, and keeps how they are called
    return plan if getattr(last, "_adds", False) else None


def last_adds(op: LinearOperator, x: torch.Tensor) -> bool:
    """Whether ``add_last(op, x, acc)`` can be asked for."""
    return _adding_plan(op, x) is not None


def add_last(op: LinearOperator, x: torch.Tensor, acc: torch.Tensor) -> None:
    """``acc += op(x)`` without an array for ``op(x)``.  Only the last step is
    told to add: those before it write arrays of their own, which nobody has
    cleared."""
    plan = _adding_plan(op, x)
    x = x.resolve_conj().resolve_neg()
    for step in plan.steps[:-1]:
        x = x.reshape(step.op.oshape) if _view(step.op) else _run(step.op, x)
    plan.steps[-1].op._apply_native(x, acc, add=True)


def _starts(step: Step):
    """The kernel of a step as ``_call.launch`` takes it, passes on a processor too."""
    if step.fn is None and (called := getattr(step.op, "called", None)) is not None:
        return types.SimpleNamespace(line=called[0], plain=None)
    return step.fn


def _launch(
    plan: Plan, device: torch.device, dtype: torch.dtype, held: list, shapes=None
):
    """The kernels of a plan with their arguments: the weights of a step do not
    change.  ``held``: what must live as long as this (``Step.words``).  ``shapes``:
    what goes in and comes out, where that is seen by other axes than the kernels'."""
    into, out = shapes or (plan.steps[0].op.ishape, plan.steps[-1].op.oshape)
    onto = [s.op.oshape for s in plan.steps[:-1]] + [out]
    steps = [
        (_starts(s), *(s.op.called[1:] if s.fn is None else s.words(device, held)), o)
        for s, o in zip(plan.steps, onto, strict=True)
    ]
    if device.type == "cuda":
        owners = [*held, *(w for step in plan.steps for w in step.made or ())]
        return _call.launch(steps, into, dtype, device, owners=owners)
    bindings = [
        s.op._passes
        for s in plan.steps
        if s.fn is None and isinstance(s.op, _composed.Composed)
    ]
    return _call.launch(steps, into, dtype, device, bindings=bindings)


class _Apply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, op):
        ctx.op = op
        y = _attempt(op, x)
        return _run(op, x) if y is None else y

    @staticmethod
    def backward(ctx, grad):
        # For y = A x and a real loss, the gradient with respect to x in
        # PyTorch's convention is A^H applied to the gradient with respect to y.
        if transposed():
            return _Nothing.apply(grad, ctx.op.H), None
        return _Apply.apply(grad, ctx.op.H), None

    @staticmethod
    def jvp(ctx, tangent, _):
        # A linear operator is its own derivative.
        return None if tangent is None else _Apply.apply(tangent, ctx.op)


class _Nothing(_Apply):
    """``op`` of zeros, recorded for its transpose alone: neither run nor kept, where
    the samples of all coils would take as much as the data."""

    @staticmethod
    def forward(ctx, x, op):
        ctx.op = op
        double = x.dtype in (torch.complex128, torch.float64)
        kind = torch.complex128 if double else torch.complex64
        return x.new_zeros((), dtype=kind).expand(op.oshape)


class _Followed(torch.autograd.Function):
    """``_Apply`` for ``torch.func``'s transforms (``grad``, ``vmap``, ``jvp``), which
    ask for the form with a context of its own.  Outside them that form makes a
    recorded call take 30 us in place of 11, so there it is not used."""

    @staticmethod
    def forward(x, op):
        with outside_transforms():
            return _run(op, x)

    @staticmethod
    def setup_context(ctx, given, _out):
        ctx.op = given[1]

    @staticmethod
    def backward(ctx, grad):
        return _Followed.apply(grad, ctx.op.H), None

    @staticmethod
    def jvp(ctx, tangent, _):
        return None if tangent is None else _Followed.apply(tangent, ctx.op)

    @staticmethod
    def vmap(info, axes, x, op):
        # An item at a time: an operator has one shape.
        return torch.stack([_Followed.apply(v, op) for v in x.unbind(axes[0])]), 0


def _attempt(op: LinearOperator, x: torch.Tensor) -> torch.Tensor | None:
    """``op(x)`` by the short way, for an operator that has run before and has
    no weights to differentiate: whether it still runs whole is asked here,
    and all there is to ask about ``x`` in the extension.  None: the long way."""
    if type(x) is Drawn:
        return by_entries(op, x)
    ready = op._kept.get("ready")
    if ready is None:
        return None
    launch, splits, counts, at_once, _ = ready
    if at_once is not None:  # all of the below in the extension
        return at_once(x)
    for counter, then in counts:
        if counter._version != then:  # something was written into the weights
            return None
    for split in splits:
        if not _stream.whole(split, x.device):
            return None
    return launch.attempt(x)


def _split_of(part: LinearOperator, device: torch.device):
    """What says before each run whether ``part`` still runs whole."""
    if (passes := part._kept.get(("composed", device))) is not None:
        return _composed.allowed(part, passes, device)
    split = None if part.__dict__.get("_whole") else _stream.find_split(part)
    limit = _composed._limit(part, device)
    return split if limit is None else _stream.Kernels(split, limit)


def _asked(
    launch, splits: tuple, op: LinearOperator, device: torch.device, made
) -> tuple:
    """What ``_attempt`` keeps: the kernels, what is asked before each run, the one
    function that does it all, where there is the extension, and ``made``, which keeps
    the arrays that the kernels have the addresses of."""
    counts, whole = _origin.counters(op), None
    if splits:
        # Not held by the extension, whose objects Python's collector cannot see into.
        held = [weakref.ref(split) for split in splits]

        def whole():
            return _stream.stands([split() for split in held], device)

    given = _stream._SETTINGS, _stream._SOLVE
    return launch, splits, counts, _call.ready(launch, counts, whole, *given), made


def _keep_ready(op: LinearOperator, device: torch.device) -> None:
    """After a run by the long way: what the short one needs, where there is one."""
    ran = _lattice.stand_in(op, device)
    if (passes := ran._kept.get(("composed", device))) is not None:
        if (launch := passes.launch_of(device)) is not None:
            split = _composed.allowed(ran, passes, device)
            splits = () if split is None else (split,)
            op._kept["ready"] = _asked(launch, splits, op, device, passes)
        return
    plan = ran._kept.get("plans", {}).get(torch.complex64, {}).get(device)
    if plan is None:
        return
    # Views at the ends are shapes to the launch, not steps.
    inside = [s for s in plan.steps if not _view(s.op)]
    parts = [_lattice.stand_in(s.op, device) for s in inside if _is_part(s)]
    made = plan.made
    if parts and len(parts) == len(inside):
        plans = [_plan(part, device) for part in parts]
        steps = [s for p in plans for s in p.steps]
        if all(_starts(s) is not None for s in steps):
            held: list = []
            shapes = ran.ishape, ran.oshape
            whole = Plan(steps, False)
            launch = _launch(whole, device, torch.complex64, held, shapes)
            plan.launch = None if held else launch  # weights for one call alone
            made = whole.made
    if plan.launch is not None:
        found = [_split_of(part, device) for part in parts or [ran]]
        splits = tuple(split for split in found if split is not None)
        op._kept["ready"] = _asked(plan.launch, splits, op, device, made)
        if len(parts) == 1:  # inside solvers too
            op._kept.setdefault("again", (plan.launch, found[0], device, made))


def _leading(op: LinearOperator, x: torch.Tensor) -> tuple[int, ...] | None:
    """The axes of ``x`` in front of the operator's own, or None when ``x``
    does not end in the operator's input shape."""
    own = len(op.ishape)
    if x.ndim <= own or tuple(x.shape[x.ndim - own :]) != tuple(op.ishape):
        return None
    return tuple(x.shape[: x.ndim - own])


class _Each(torch.autograd.Function):
    """An operator over every entry of the leading axes of its input, as
    PyTorch's own layers broadcast over a batch.  The entries run one after
    the other through the kernels of one entry, each written straight into
    its place in the answer: the working memory is that of one entry, and
    what the planner chose for one entry (slabs, streams) holds for all."""

    @staticmethod
    def forward(ctx, x, op):
        ctx.op = op
        lead = _leading(op, x)
        x = x.resolve_conj().resolve_neg()
        dtype = (
            torch.complex128
            if x.dtype in (torch.complex128, torch.float64)
            else torch.complex64
        )
        flat = x.reshape(-1, *op.ishape)
        y = torch.empty((flat.shape[0], *op.oshape), dtype=dtype, device=x.device)
        for i in range(flat.shape[0]):
            into = y[i]
            got = _attempt(op, flat[i])
            if got is None:
                got = _run(op, flat[i], out=into)
            if got is not into:
                into.copy_(got)
        if "ready" not in op._kept:
            _keep_ready(op, x.device)
        return y.reshape(*lead, *op.oshape)

    @staticmethod
    def backward(ctx, grad):
        return _Each.apply(grad, ctx.op.H), None

    @staticmethod
    def jvp(ctx, tangent, _):
        return None if tangent is None else _Each.apply(tangent, ctx.op)


def _record_weights():
    # no_grad leaves forward AD enabled. A dual trajectory can contribute
    # a tangent even when the image itself has none.
    return torch.is_grad_enabled() or torch.autograd.forward_ad._current_level >= 0


def _each(op: LinearOperator, x: torch.Tensor) -> torch.Tensor:
    if live(op) and _record_weights():
        # Weights that are being differentiated: every entry is recorded.
        lead = _leading(op, x)
        flat = x.reshape(-1, *op.ishape)
        y = torch.stack([apply_live(op, flat[i]) for i in range(flat.shape[0])])
        return y.reshape(*lead, *op.oshape)
    return _Each.apply(x, op)


def apply(op: LinearOperator, x: torch.Tensor) -> torch.Tensor:
    followed = torch._C._are_functorch_transforms_active()
    y = None if followed else _attempt(op, x)
    if y is not None:
        return y
    op._renew()
    if tuple(x.shape) != tuple(op.ishape):
        if _leading(op, x) is None:
            raise ValueError(f"{op!r} applied to a tensor of shape {tuple(x.shape)}")
        return _each(op, x)
    ready = "ready" in op._kept
    alive = not ready and "still" not in op._kept and live(op)
    if alive and _record_weights():
        return apply_live(op, x)
    if followed:
        return _Followed.apply(x, op)
    y = _Apply.apply(x, op)
    if not ready and not alive:
        op._kept["still"] = True  # no derivative reaches its parts: asked once
        _keep_ready(op, x.device)
    return y
