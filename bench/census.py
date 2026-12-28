"""Where random encodings are cut between coil images, and why.

    PYTHONPATH=src python bench/census.py FROM TO [--card] [--list] [--json FILE]

Every encoding is drawn as in src/tests/test_random_encodings.py, without the ways of
running it that the tests force; its normal operator, itself and its adjoint are
planned, nothing is run.  A *cut* is a place between two kernels where at least as much
is written out as the larger of the input and output holds: the images of all coils, or
their transforms.  A cut at the image is none.

The causes:

- *chosen*: a kernel takes the product, and the cost model ran it in parts, or kept the
  segments of a field map as chains where they have a form as one operator, or the
  passes put together for it took longer than the kernels of its parts;
- *segments*: the segments of a field map as chains, for want of a form as one;
- *blocks*: terms or blocks one after the other (``_Block``), each planned by itself;
- *data*: weights on the samples in a step of their own, a pass more over the data;
- *images*: outside the coil maps, at the weighted images of a field map's segments: as
  many images as segments are held there, but none of a coil; or at the input or output
  itself, moved or weighed in a step of its own (each slice of a set by its own shift);
- *turns*: a coil after the other goes through it: the images of all are never there;
- *one*: there is one coil only;
- *native*: one side is a transform that is no compiled kernel (the NUFFT);
- *missing*: no kernel takes the product across the cut.

``--card`` plans as on an A40, for which the card's libraries have to be there.
``MRLANG_KERNELS`` names a folder of libraries built from these sources: with older
ones the count says nothing.  Exit code 1 if anything is missing or refused.
"""

import argparse
import atexit
import collections
import contextlib
import functools
import json
import math
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "tests"), str(ROOT / "bench")]

import card_on_host  # noqa: E402
import test_random_encodings as encodings  # noqa: E402
import torch  # noqa: E402
import traffic  # noqa: E402
from mrlang import (  # noqa: E402
    _apply,
    _composed,
    _encodings,
    _lattice,
    _sampled,
    _stream,
)

CHOSEN = "the signal model", "the sets of maps"


def name(f) -> str:
    """A factor as the count tells them apart."""
    inner = getattr(f, "op", None)
    if type(f).__name__ == "_Adjoint":
        return name(inner) + ".H"
    turned = type(f).__name__ in ("_SenseNUFFT", "_ServedAlone") and f.adjoint
    return type(f).__name__ + (".H" if turned else "")


def said(op) -> str:
    return " ".join(name(f) for f in op._factors())


def _pointwise(op) -> bool:
    """Whether ``op`` only multiplies the samples, one by one."""
    held = {"Diagonal", "Diagonal.H", "_Scale", "_Scale.H"}
    return {name(f) for f in op._factors()} <= held


def _only_moves(op) -> bool:
    """Whether ``op`` only moves or weighs what it is given, whole or in blocks."""
    if name(op) in {"_Block", "_Block.H"}:
        block = op.op if name(op).endswith(".H") else op
        return all(_only_moves(t) for _, t in block.terms)
    held = {"Roll", "Roll.H", "Permute", "Reshape", "_Block", "_Block.H"}
    held |= {"Diagonal", "Diagonal.H", "_Scale", "_Scale.H"}
    factors = op._factors()
    return {name(f) for f in factors} <= held and all(
        _only_moves(f) for f in factors if name(f).startswith("_Block")
    )


def _all_move(steps, last, ahead: bool) -> bool:
    """Whether the steps up to ``last`` from the input (``ahead``) or output do that."""
    order = steps if ahead else steps[::-1]
    near = order[: next(i for i, s in enumerate(order) if s is last) + 1]
    return all(_only_moves(s.op) for s in near)


def _between_maps(ops) -> list[bool]:
    """Behind which of the steps ``ops`` the coils stand apart: all of them where there
    are no maps, as the data may hold coils of its own."""
    kinds = "Coils", "CoilKernels", "Served", "_ServedAlone", "_SenseNUFFT"
    maps = {k: 1 for k in kinds} | {f"{k}.H": -1 for k in kinds}
    each = [sum(maps.get(name(f), 0) for f in op._factors()) for op in ops]
    if not any(name(f) in maps for op in ops for f in op._factors()):
        return [True] * len(ops)
    before = max(0, -sum(each))
    return [before + sum(each[: k + 1]) > 0 for k in range(len(ops))]


def _in_turns(op, count: int) -> bool:
    """Whether the coils go one after the other through the cut behind the first
    ``count`` factors, so that their images are never there at once.  The planner does
    so by itself where the images leave the cache: A with samples picked one by one,
    8 coils of 160^3, 4 threads: 176 ms whole, 156 a coil at a time."""
    split = _stream.find_split(op)
    if split is None or split.count < 2:
        return False
    begin = len(split.pre)
    return begin < count < begin + len(split.core)


def cuts(op, device) -> list[dict]:
    """The cuts of ``op`` and of the parts it is planned as."""
    plan, found = _apply._plan(op, device), []
    steps = [s for s in plan.steps if not _apply._view(s.op)]
    for s in steps:
        for _, term in _apply._terms(s.op) or ():
            found += cuts(term, device)
        if _apply._is_part(s) and s.op is not op:
            found += cuts(s.op, device)
    least, most = sorted((math.prod(op.ishape), math.prod(op.oshape)))
    apart = _between_maps([s.op for s in steps])
    slower = ("slower", device) in _lattice.stand_in(op, device)._kept
    behind, done = {}, 0  # how many factors lie behind a step
    for s in plan.steps:
        inner = s.op.op if name(s.op) == "Composed" else s.op
        behind[id(s)] = done = done + len(inner._factors())
    whole = done == len(op._factors())
    for a, b, coils in zip(steps, steps[1:], apart, strict=False):
        held = math.prod(a.op.oshape)
        if held < most or held <= least:
            continue
        if plan.note.startswith(CHOSEN) or slower:
            why = "chosen"
        elif not coils:
            why = "images"
        elif whole and _in_turns(op, behind[id(a)]):
            why = "turns"
        elif (held == math.prod(op.ishape) and _all_move(steps, a, True)) or (
            held == math.prod(op.oshape) and _all_move(steps, b, False)
        ):
            why = "images"
        elif {"_Block", "_Block.H", "_MovedBlock"} & {name(a.op), name(b.op)}:
            why = "blocks"
        elif most == held and (_pointwise(a.op) or _pointwise(b.op)):
            why = "data"
        elif _apply._native(a.op) or _apply._native(b.op):
            why = "native"
        else:
            why = "missing"
        found.append({"why": why, "after": said(a.op), "before": said(b.op)})
    return found


class _Said(torch.overrides.TorchFunctionMode):
    """What would be made on the card, or sent there, only says that it is there."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        def gone(a):
            return isinstance(a, str | torch.device) and str(a).startswith("cuda")

        kwargs = kwargs or {}
        if func is torch.device:
            return func(*args, **kwargs)
        left = tuple(a for a in args if not gone(a))
        more = {k: v for k, v in kwargs.items() if not gone(v)}
        there = len(left) < len(args) or len(more) < len(kwargs)
        if there and func is torch.Tensor.to and len(left) == 1 and not more:
            return left[0].as_subclass(traffic.OnCard)
        out = func(*left, **more)
        return out.as_subclass(traffic.OnCard) if there else out


@contextlib.contextmanager
def an_a40():
    """``traffic.an_a40``, with whatever is made there.  Passes are planned by the unit
    that a card has, compiled for this machine; maps kept as k-space kernels are made in
    this machine's memory, where the passes would not look for them."""
    launch, _sampled._launch = _sampled._launch, lambda *_, **__: None
    library, _composed._library = _composed._library, lambda _device: _passes()
    there, _composed._there = _composed._there, lambda w, _: isinstance(w, torch.Tensor)
    try:
        with traffic.an_a40() as device, _Said():
            yield device
    finally:
        _sampled._launch, _composed._library = launch, library
        _composed._there = there


@functools.cache
def _passes():
    unit = card_on_host.RUNTIME / "cuda" / "lines" / "any.cu"
    return _composed._entries(card_on_host.lines(_built(), unit))


@functools.cache
def _built() -> pathlib.Path:
    folder = tempfile.TemporaryDirectory()
    atexit.register(folder.cleanup)
    return pathlib.Path(folder.name)


@contextlib.contextmanager
def segments():
    """What became of the segments of every field map meanwhile: "one", "chosen" (chains
    by the cost model) or "segments" (chains, there is no form as one)."""
    together, said = _encodings._segments_together, []

    def asked(encoding, b, c, form):
        out = together(encoding, b, c, form)
        if out is not None:
            said.append("one")
        elif b.shape[0] > 1:
            can = form == "auto" and together(encoding, b, c, "basis") is not None
            said.append("chosen" if can else "segments")
        return out

    _encodings._segments_together = asked
    try:
        yield said
    finally:
        _encodings._segments_together = together


def of_one(seed: int, card: bool, long: bool = False) -> dict:
    at, arrays = (encodings.drawn_long if long else encodings.draw)(seed)
    # What a user leaves to mrlang: the tests force these to reach every way.
    at |= {k: v for k, v in {"form": "auto", "toeplitz": True}.items() if k in at}
    with segments() as kept:
        A = encodings.made(at, arrays)
    out = {}
    with an_a40() if card else contextlib.nullcontext() as there:
        device = there or torch.device("cpu")
        for way, op in (("N", A.N), ("A", A), ("A.H", A.H)):
            op = traffic.on_card(op) if card else op
            try:
                out[way] = cuts(_lattice.stand_in(op, device), device)
            except _apply.MissingKernel as error:
                out[way] = [{"why": "refused", "after": str(error)[:160], "before": ""}]
            lone = arrays["maps"].shape[1 if at["sets"] else 0] == 1
            for c in out[way]:
                if lone and c["why"] in ("turns", "native", "missing", "blocks"):
                    c["why"] = "one"
                if c["why"] == "blocks" and kept and kept[-1] != "one":
                    c["why"] = kept[-1]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("start", type=int)
    p.add_argument("stop", type=int)
    p.add_argument("--card", action="store_true")
    p.add_argument("--long", action="store_true", help="many frames and coefficients")
    p.add_argument("--list", action="store_true", help="every kind with its seeds")
    p.add_argument("--json", type=pathlib.Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    rows, planned, errors = {}, 0, []
    for seed in range(args.start, args.stop):
        try:
            rows[seed] = of_one(seed, args.card, args.long)
            planned += 1
        except NotImplementedError:
            pass  # a mix that no scan makes
        except Exception as error:  # noqa: BLE001
            errors.append((seed, repr(error)[:160]))
    many = collections.Counter()
    kinds = collections.defaultdict(list)
    for seed, row in rows.items():
        for way, found in row.items():
            for why in {c["why"] for c in found}:
                many[why, way] += 1
            for c in found:
                kinds[c["why"], c["after"], c["before"]].append((seed, way))
    print(f"{planned} encodings planned, {len(errors)} not made")
    print(f"{'':10}{'N':>6}{'A':>6}{'A.H':>6}")
    for why in (
        "chosen",
        "segments",
        "blocks",
        "data",
        "images",
        "turns",
        "one",
        "native",
        "missing",
        "refused",
    ):
        print(f"{why:10}" + "".join(f"{many[why, w]:6}" for w in ("N", "A", "A.H")))
    if args.list:
        for (why, a, b), at in sorted(kinds.items(), key=lambda k: -len(k[1])):
            print(f"{len(at):4} {why:8} {a} | {b}  {at[:3]}")
    for seed, error in errors[:20]:
        print(seed, error)
    if args.json:
        args.json.write_text(json.dumps({"rows": rows, "errors": errors}))
    bad = any(why in ("missing", "refused") for why, _ in many)
    sys.exit(bad or bool(errors))


if __name__ == "__main__":
    main()
