"""The A40 runner of protocol v2 (issue 412): one clean process a direction and start.

    runner.py OUT.jsonl --manifest M.json --frozen RUN.json          the drawn cases, once
    runner.py OUT.jsonl --manifest dev.json --starts 1 --only c11-0  to try it

M.json and the cases come from ``bench/schedule_v2.py``, the scorer is
``bench/schedule_v2_score.py``, and a line of OUT is what that one reads, with more beside it.
The blocks, their order and the order of the rounds are the manifest's.  Each row is a process
of its own with an empty wisdom file.  Started again, it goes on behind the rows that OUT has.
What is said of the run lies beside it, in OUT.run.json.

What a row does, in this order:
1. Two encodings of the same tensors, a and b: the maps, masks and samples of both lie in
   the same place of the card, whose addresses alone moved a pass by 7 %.  The ordinary call of a, before anything else.
2. Its warm peaks, those of by hand on b: three readings each, of which the middle counts.
3. The references: the independent one of the case, or by hand on the same encoding (on a
   with what it holds put aside, as an operator keeps its last launch and would take it).
   For volumes off the grid also the mean of 16 calls by hand in double precision, to which
   the distance of every image stands beside its error (``errors_to_mean``).
4. All that the compiler had to choose from, and what it tried.
5. Every way by its name on b, for its image and three peaks.
6. Two warm-up rounds, then nine, of ordinary call (C), by hand (H), the kernels of the parts
   (K) and every way; each round's image is checked behind the clock.  ``elapsed_s`` ends.
7. The launches of each by a profiler.
8. ``public``: C, H, and K and every way once more, each now as an ordinary call too, of an
   operator of its own that ``_composed.force`` made go that way, in rounds of their own.
   A way by its name asks nothing of the array, the memory and the weights; a call does.
   Beside them which plan each kept to the end, and the launches that it ran.  ``in_place``
   are the peaks of N of a shot as ``ShotSense`` runs it, the image written over.
9. ``retirement``: a third encoding chooses anew with the kernels by hand out of the choice
   (R), in rounds of its own with by hand.
"""

import argparse
import copy
import ctypes
import fcntl
import faulthandler
import gc
import hashlib
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import types
import weakref
from contextlib import contextmanager, suppress
from pathlib import Path

WATCHDOG, COUNTS, MAKING = 300, 180, 300  # s: collection, protocol, before the first call
ROUNDS, WARM = 9, 2
OFF_THE_GRID, HANDS = (53, 54, 55), 16  # the volumes whose images are held against a mean too
HERE = Path(__file__).resolve()


def clean(text) -> str:
    """Without the folders of this machine."""
    return re.sub(r"(/[\w.+@~-]+){2,}", "<path>", str(text))[:400]


def finite(v):
    """JSON has no other numbers."""
    if isinstance(v, dict):
        return {str(k): finite(w) for k, w in v.items()}
    if isinstance(v, (list, tuple)):
        return [finite(w) for w in v]
    return None if isinstance(v, float) and not math.isfinite(v) else v


def sha(file) -> str:
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def commit() -> str:
    """The build's, from the file COMMIT beside src, else what git says."""
    if Path("COMMIT").exists():
        return re.findall(r"\b[0-9a-f]{8,40}\b", Path("COMMIT").read_text())[-1]
    ask = ["git", "rev-parse", "HEAD"]
    return subprocess.run(ask, capture_output=True, text=True).stdout.strip()


# -- a whole ShotSense: the ways are those of its shots ----------------------------------


class _ShotWay:
    """All shots of a ``ShotSense`` by one way."""

    def __init__(self, shots, name: str, each: list) -> None:
        self.shots, self.way, self.each = shots, name, each

    def _apply_native(self, x):
        self.shots.go(self.each)
        return self.shots.op(x)


class Shots:
    """The ways of the shots inside a public call.  Each shot goes by the lines that it has,
    or, for the normal operator of a volume, by whole transforms with their pattern."""

    asked: list = []  # the products that the shots were chosen for, by any encoding

    def __init__(self, op, lines) -> None:
        from mrlang import _rigid

        self.op, self.lines, self.device = op, lines, lines.maps.device
        read, spread, both = _rigid.READ, _rigid.SPREAD, _rigid.NORMAL
        self.way = both if lines.normal else spread if lines.adjoint else read
        self.some = [s for s, t in enumerate(lines.shots) if t["row"].numel()]
        self.pattern = self.way == both and lines._by_compiler(self.some[0]) is not None
        # What each shot goes by now.  With a pattern it is what its operator keeps, put
        # aside when another way has its turn, so that none plans anew in its rounds.
        self.hand = [types.SimpleNamespace(kept={}) for _ in self.some]
        self.on = None

    @staticmethod
    def of(op):
        """``None`` where the call has no shots."""
        from mrlang import _rigid

        if not hasattr(Shots, "plain"):
            Shots.plain = plain = _rigid._ShotLines._on_trial

            def on_trial(self, s, way):
                Shots.asked.append(plain(self, s, way))
                return Shots.asked[-1]

            _rigid._ShotLines._on_trial = on_trial
        for f in (op, *op._factors()):
            for g in (f, getattr(f, "op", None)):
                if isinstance(g, _rigid._ShotLines):
                    return Shots(op, g)
        if "Shot" in repr(op):
            raise ValueError("shots that are not found")
        return None

    def product(self, s: int):
        from mrlang import _lattice

        if self.pattern:
            return _lattice.stand_in(self.lines._by_compiler(s), self.device)
        return self.lines._by_passes(s, self.way)

    def launches_of(self, s: int, witness) -> list[int] | None:
        """How many launches the passes that shot ``s`` goes by now count; None for a
        kernel."""
        if self.pattern:
            return witness.launches(self.lines._by_compiler(s))
        made = self.lines.shots[s].get("taken", {}).get((self.way, self.device))
        if made is None or " / turned " in witness.passes(made):
            return None
        return [made.launches, sum(k.calls for k in made.counted())]

    def go(self, each) -> None:
        """From now on every shot goes this way; None: by the kernels by hand."""
        each = each or self.hand
        if each is self.on:
            return
        for k, s in enumerate(self.some):
            if self.pattern:
                kept = self.lines._by_compiler(s)._kept
                if self.on is not None:
                    self.on[k].kept = dict(kept)
                kept.clear()
                kept.update(each[k].kept)
            else:
                way = None if each is self.hand else each[k]
                self.lines.shots[s].setdefault("taken", {})[self.way, self.device] = way
        self.on = each

    def plans(self, witness, each="taken") -> list[str]:
        """The plan of every shot, before a call: ``each`` of a ``_ShotWay``, None for the
        kernels by hand, or what the shots were decided to take."""
        out = ["no lines"] * len(self.lines.shots)
        for k, s in enumerate(self.some):
            if self.pattern:
                N = self.lines._by_compiler(s)
                if each is None:
                    out[s] = witness.by_hand(N)
                elif isinstance(each, str):
                    out[s] = witness.plan(N)
                else:
                    kept = each[k].kept
                    inner = kept.get(("short", self.device))
                    kept = kept if inner is None else inner._kept
                    out[s] = witness.passes(kept["composed", self.device])
                continue
            made = each and each[k]
            if isinstance(each, str):
                made = self.lines.shots[s].get("taken", {}).get((self.way, self.device))
            if made is None:
                out[s] = witness.kernel(self.lines._products(s)[self.way])
            else:
                out[s] = witness.passes(made)
        return out

    def told(self) -> dict:
        """What the ordinary call decided."""
        from mrlang import _composed

        if self.pattern:
            return _composed.told(self.lines._by_compiler(self.some[0]), self.device)
        if not self.asked:
            return dict(selected=None, decision=None, trial_ms={}, candidates=[])
        taken = [self.lines.shots[s].get("taken", {}) for s in self.some]
        taken = [t.get((self.way, self.device)) is not None for t in taken]
        each = [_composed.told(op, self.device) for op in self.asked]
        kinds = {str(k[2:]): v for k, v in self.lines._ways.items()}
        return each[0] | dict(by_passes=taken, kinds=kinds, asked_again=each[1:])

    def ways(self):
        """Those of the first shot, each for all shots, in the shape of
        ``schedule_times.Ways``.  One that a later shot refuses is refused."""
        from mrlang import _composed

        out = types.SimpleNamespace(made={}, candidates=[], why=[], selected=None)
        first = self.product(self.some[0])
        if self.pattern:
            self.go(None)
            listed = _composed._every_way(first, self.device, True)
        else:
            listed = _composed.ways(first, self.device)
        if not listed:
            out.why.append(clean(_composed.composed(first, self.device)))
        for name, made in listed.items():
            each, why = [], made if isinstance(made, str) else None
            for s in self.some if why is None else ():
                found = self._by_name(s, name)
                if isinstance(found, str):
                    why = f"shot {s}: {found}"
                    break
                if not self.pattern and not self._apart(s, found):
                    # ``_ShotLines._ran`` answers no, and the kernel by hand would run.
                    why = f"shot {s}: these passes take no lines that lie apart"
                    break
                each.append(found)
            if why is not None:
                out.candidates.append(dict(name=name, state="refused", reason=clean(why)))
                continue
            out.selected = out.selected or name
            out.made[name] = _ShotWay(self, name, each)
            told = dict(passes=made.passes, launches=made.launches)
            told |= dict(work_bytes=8 * made.work, moved_bytes=made.moved)
            out.candidates.append(dict(name=name, state="eligible", reason="", **told))
        return out

    def _apart(self, s: int, made) -> bool:
        """Whether these passes can go from or to where the lines of shot ``s`` lie, which
        are rows of every coil's: what the library answers, before anything runs."""
        lines, t = self.lines, self.lines.shots[s]
        if self.way == 2 or lines.maps.shape[0] == 1 or t["row"].numel() == lines.count:
            return True
        if self.device.type != "cuda":
            return False
        return bool(made._lib.mrlang_lines_any_apart(made._passes.at, (ctypes.c_int64 * 2)()))

    def _by_name(self, s: int, name: str):
        from mrlang import _composed

        if not self.pattern:
            return _composed.composed(self.product(s), self.device, name)
        op = self.lines._by_compiler(s)
        left = dict(op._kept)
        try:
            _composed.force(op, self.device, name)
            return types.SimpleNamespace(kept=dict(op._kept))
        except ValueError as e:
            return str(e)
        finally:
            op._kept.clear()
            op._kept.update(left)


# -- which kernels a call really ran --------------------------------------------------------


class Witness:
    """What every call ran, read after it and outside its time.

    mrlang answers a call that it has seen before in C++ (``_kept["ready"]``): then none of
    the functions below runs, and the launch that is kept there is the one that ran.  Every
    other way goes through Python functions, each of which writes down here what it did.
    What a trial runs on the way to a choice is left out.  So a call whose kept decision says
    one thing and whose kernels were others gets a name that no plan has."""

    def __init__(self, dev) -> None:
        from mrlang import _apply, _choices, _composed, _rigid, _runtime, _stream

        self.dev, self.said = dev, None
        self.each: list = []  # what each slab runs, of the plan that was read last
        self.native = 0  # in passes that are run by name
        self.quiet = self.inside = 0  # in a trial; in the long way of a call
        self.choice = None  # of slabs, by the product that is run now
        # Whose launch it is, by weak references: what a trial made has to go with it.
        self.of_launch, self.calls = {}, _runtime.LINE_CALLS
        self.apart = self.apart_by = None  # what each shot of a call launches
        self.bare = os.environ.get("MRLANG_RUNNER_BARE") == "1"
        if self.bare:  # nothing is watched, to see what watching costs
            return
        shots = _rigid._ShotLines

        def after(owner, name, tell, static=False):
            plain = getattr(owner, name)

            def seen(*a, **k):
                y = plain(*a, **k)
                if self.said is not None and not self.quiet:
                    tell(y, *a)
                return y

            setattr(owner, name, staticmethod(seen) if static else seen)

        def trial(owner, name):
            plain = getattr(owner, name)

            def seen(*a, **k):
                self.quiet += 1
                try:
                    return plain(*a, **k)
                finally:
                    self.quiet -= 1

            setattr(owner, name, seen)

        launch_of = _composed.Composed.launch_of

        def with_name(self_, device):
            launch = launch_of(self_, device)
            if launch is not None:
                self.of_launch[id(launch)] = weakref.ref(self_)
                counts = not self.quiet and not self.native
                if self.inside and self.said is not None and counts:
                    self.said.append(("passes", self_))  # asked for to be run
            return launch

        _composed.Composed.launch_of = with_name
        composed = _composed.composed

        def named(op, device, way=None):
            found = composed(op, device, way)
            if way is not None and not isinstance(found, str):
                found.way = way
            return found

        _composed.composed = named
        ways = _composed.ways

        def all_named(*a, **k):
            found = ways(*a, **k)
            for way, made in found.items():
                if not isinstance(made, str):
                    made.way = way
            return found

        _composed.ways = all_named
        trial(_choices, "pick")
        trial(_composed, "_own_of")
        as_called = shots._as_called

        def in_a_choice(*a, **k):
            """What a choice gets to run a shot with, first to see whether it has a kernel:
            it runs in the choice, never in the call."""
            self.quiet += 1
            try:
                go = as_called(*a, **k)
            finally:
                self.quiet -= 1

            def seen(*a, **k):
                self.quiet += 1
                try:
                    return go(*a, **k)
                finally:
                    self.quiet -= 1

            return go and seen

        shots._as_called = in_a_choice
        run = _apply._run

        def ran(op, *a, **k):
            self.inside += 1
            try:
                y = run(op, *a, **k)
            finally:
                self.inside -= 1
            if self.said is not None and not self.quiet:
                self.said.append(("ran", op))
            return y

        _apply._run = ran
        after(_apply, "_launched", lambda y, launch, *a: self.said.append(("launch", launch)))
        apply_native = _composed.Composed._apply_native

        def by_name(self_, *a, **k):
            self.native += 1
            try:
                y = apply_native(self_, *a, **k)
            finally:
                self.native -= 1
            if self.said is not None and not self.quiet:
                self.said.append(("passes", self_))
            return y

        _composed.Composed._apply_native = by_name
        slabs, choose = _stream.run, _stream.choose

        def in_slabs(op, *a, **k):
            outer, self.choice = self.choice, None
            try:
                y = slabs(op, *a, **k)
                if y is not None and self.said is not None and not self.quiet:
                    self.said.append(("slabs", op, self.choice))
                return y
            finally:
                self.choice = outer

        def chosen(split, *a, **k):
            made = choose(split, *a, **k)
            if self.choice is None:  # the first is that of the product itself
                self.choice = made
            return made

        _stream.run, _stream.choose = in_slabs, chosen
        after(_rigid, "_written", lambda y, op, *a: y and self.said.append(("kernel", op)))
        after(shots, "_plainly", lambda y, *a: self.said.append(("step by step",)))
        through = shots._through

        def shot(lines, s, *a, **k):
            if self.apart is not None:  # the launches of this shot alone
                self.apart[s] = self.apart_by(lambda _: through(lines, s, *a, **k), None)
                return None
            if self.said is not None:
                self.said.append(("shot", s))
            try:
                return through(lines, s, *a, **k)
            finally:
                if self.said is not None:  # what follows moves the volume, not its lines
                    self.said.append(("shot", None))

        shots._through = shot

    def begin(self) -> None:
        self.said, self.handed = [], self.calls["plain"]

    # -- names ---------------------------------------------------------------------------

    def passes(self, made) -> str:
        """A name for passes: that of their way, and a hash of all that the library says of
        them, each launch's reads, writes, transforms, blocks and bytes.  Without the form
        of the product, so two forms have one name only where the launches are the same."""
        from mrlang import _composed

        if "named" not in made.__dict__:  # kept by the passes, and gone with them
            way = made.__dict__.get("way")
            if way is None:  # the first of the list is what comes without a name
                way = next(iter(_composed.ways(made.op, self.dev, False)), "?")
            rows = made.counted() if self.dev.type == "cuda" else None
            told = made.parts, made.passes, made.work, made.launches, made.moved, rows
            text = hashlib.sha256(repr(told).encode()).hexdigest()[:16]
            made.__dict__["named"] = f"passes {way} #{text}"
        return made.__dict__["named"]

    def kernel(self, op) -> str:
        """That of the line kernel which the compiler wrote for a product."""
        from mrlang._compile import symbol
        from mrlang._linop import form

        return f"kernel {symbol(form(op, device=self.dev.type)[0], True)}"

    def step(self, step) -> str:
        fn = step.fn
        if fn is None:
            return f"{getattr(step.op, '_label', None) or 'library'} {step.op!r}"
        line = getattr(fn, "line", None)
        name = getattr(fn, "form", None) or getattr(line or fn, "__name__", None)
        return f"kernel {name or type(fn).__name__}"

    def plan(self, op, parts: list | None = None, ran: list | None = None) -> str:
        """What a product is decided to go by: by passes, or by its kernels in turn, where
        a factor may have a choice of its own, whole or in slabs of the coils.  ``parts``
        gets the passes among them.  ``ran``: what a call wrote down, which has made all
        plans that it needs, and then only slabs that it did run count."""
        import torch
        from mrlang import _apply, _composed, _lattice, _stream

        inner = _lattice.stand_in(op, self.dev)
        if ran is not None:
            in_slabs = next((e for e in ran if e[0] == "slabs" and e[1] is inner), None)
            if in_slabs is not None:
                return self.slabs(inner, in_slabs[2], parts, ran)
        made = inner._kept.get(("composed", self.dev))
        if made is not None:
            if parts is not None:
                parts.append(made)
            return self.passes(made)
        # A product in one kernel around the gridding stands for itself once more.
        holds = _lattice.stand_in(inner, self.dev)
        plan = holds._kept.get("plans", {}).get(torch.complex64, {}).get(self.dev)
        if ran is None and not inner.__dict__.get("_whole"):
            plain = _composed.chosen(inner, self.dev, torch.complex64) is None
            if plain and _apply._parts(inner, self.dev, torch.complex64) is None:
                split = _stream.find_split(inner)
                if split is not None:
                    choice = _stream.choose(split, self.dev, lock=False)
                    if not choice.whole:
                        return self.slabs(inner, choice, parts, None)
        if plan is None:
            if ran is not None:
                return "no plan is kept"
            plan = _apply._plan(inner, self.dev)
        out = []
        for step in plan.steps:
            if _apply._view(step.op):
                continue
            part = _apply._is_part(step)
            if isinstance(step.op, _composed.Composed):
                if parts is not None:
                    parts.append(step.op)
                out.append(self.passes(step.op))
                continue
            out.append(self.plan(step.op, parts, ran) if part else self.step(step))
        return " + ".join(out) or "nothing"

    def slabs(self, op, c, parts, ran) -> str:
        """The plan of a product that goes in slabs of the choice ``c``: how many, of how
        many coils, and what each runs, in turn.  After a call the operators of its slabs
        are read, and each launch that is kept for the next one has to be theirs."""
        from mrlang import _stream

        split = _stream.find_split(op)
        buffers = 2 if c.streams == 2 else 1
        host = tuple(id(w) for w in c.host)
        stage = split.cache.get(("stage", c.slab, c.device, host, buffers, c.input_on_host))
        names = []
        for k in range(c.slabs):
            one = split.cache.get((c.slab, k, c.device, host, buffers))
            if one is None:
                if ran is not None or host:
                    return "slabs that are not kept"
                a = k * c.slab
                one = self._slab(split, a, min(c.slab, split.count - a), c.slabs)
            names.append(self.plan(one, parts, ran))
            launch = stage and stage[2]["launches"][k]
            if ran is not None and launch is not None and launch is not self._launch(one):
                names[-1] = f"a launch of nobody, decided: {names[-1]}"
        self.each = list(names)
        for part in (split.pre, split.post):
            if part:
                names.append("beside them " + " @ ".join(f._name() for f in part))
        each = " / ".join(dict.fromkeys(names))
        return f"in {c.slabs} slabs of {c.slab}, {c.streams} at a time: {each}"

    @staticmethod
    def _slab(split, first: int, count: int, slabs: int):
        """One slab's product as ``_stream.run`` makes it, on weights that are there."""
        from mrlang import _stream

        taken: dict = {}

        def take(w):
            return taken.setdefault(id(w), w[first : first + count])

        take.whole = lambda w: w
        take.rows = lambda w: w[first : first + count]
        made = _stream._product([build(count, take) for build in split.builders])
        if split.summed and slabs > 1:
            made.__dict__["_added"] = True
        return made

    def by_hand(self, op) -> str:
        """The plan of a copy of ``op`` that may not go by passes, before any call of it."""
        c, before = alike(op), os.environ.get("MRLANG_COMPOSED")
        os.environ["MRLANG_COMPOSED"] = "0"
        try:
            return self.plan(c)
        finally:
            os.environ.pop("MRLANG_COMPOSED")
            if before is not None:
                os.environ["MRLANG_COMPOSED"] = before

    # -- after a call --------------------------------------------------------------------

    def _launch(self, op):
        """The launch that is kept for ``op`` and decided for it, if they are one."""
        import torch
        from mrlang import _lattice

        inner = _lattice.stand_in(op, self.dev)
        made = inner._kept.get(("composed", self.dev))
        if made is not None:
            return made._kept.get("launch")
        holds = _lattice.stand_in(inner, self.dev)
        plan = holds._kept.get("plans", {}).get(torch.complex64, {}).get(self.dev)
        return plan and plan.launch

    def _owner(self, launch):
        """The passes whose launch this is, None for kernels or where they are gone."""
        made = self.of_launch.get(id(launch), lambda: None)()
        return made if made is not None and made._kept.get("launch") is launch else None

    def _of(self, op, said: list) -> str:
        """The name of what ran for ``op``, or what is wrong with it: passes that nobody
        decided, that are missing, that ran twice or in another order."""
        parts: list = []
        name = self.plan(op, parts, ran=said)
        if not said:  # answered in C++
            launch = (op._kept.get("ready") or [None])[0]
            if launch is None:
                return f"no launch is known, decided: {name}"
            said = [("launch", launch)]
        ran, kernels = [], 0
        for e in said:
            if e[0] == "passes":
                ran.append(e[1])
            elif e[0] == "launch":
                if (made := self._owner(e[1])) is not None:
                    ran.append(made)
                    continue
                own = [op, *(k[1] for k in said if k[0] == "ran")]
                if not any(self._launch(o) is e[1] for o in own):
                    return f"a launch of nobody, decided: {name}"
                kernels += 1
        if not ran and not kernels and not any(e[0] == "ran" for e in said):
            return f"nothing ran, decided: {name}"
        # In slabs those whose launch is kept are started in C++, and only the others are
        # seen here: then what is seen has to be in the order of what was decided.
        if any(e[0] == "slabs" for e in said):
            left = iter(parts)
            right = all(any(p is made for p in left) for made in ran)
        else:
            right = [id(p) for p in parts] == [id(made) for made in ran]
        if not right:
            found = [self.passes(made) for made in ran]
            return f"ran {found or 'no passes'}, decided: {name}"
        return name

    def launches(self, op) -> list[int] | None:
        """How many launches the plan of ``op`` is after a call, by what the passes say of
        themselves: those of the passes, and with every turn of the volume before and
        behind them; None where kernels or a library run between them, and for planes that
        are turned through the card's cache: in how many slabs the library decides when it
        runs, and nothing tells that number before."""
        parts: list = []
        name = self.plan(op, parts, ran=None)
        n = len(self.each) if name.startswith("in ") else name.count(" + ") + 1
        if not parts or len(parts) != n or " / turned " in name:
            return None
        rows = [p.counted() if self.dev.type == "cuda" else None for p in parts]
        calls = [sum(k.calls for k in some) for some in rows if some is not None]
        return [sum(p.launches for p in parts), *([sum(calls)] if calls else [])]

    def admissible(self, op) -> list[list[str]]:
        """Before any call: all that each slab of ``op`` could decide for, by every way
        that there is through it and by its kernels; of one that goes whole its plan."""
        from mrlang import _composed, _lattice, _stream

        name = self.plan(op)
        if not name.startswith("in "):
            return [[name]]
        split = _stream.find_split(_lattice.stand_in(op, self.dev))
        c, out, known = _stream.choose(split, self.dev, lock=False), [], {}
        for k in range(c.slabs):
            count = min(c.slab, split.count - k * c.slab)
            if count not in known:
                one = self._slab(split, k * c.slab, count, c.slabs)
                forms = _composed._forms(_lattice.stand_in(one, self.dev), self.dev)
                some = [_composed.ways(f, self.dev, False) for f in forms.values()]
                # Named as a call names them, whose first way comes without a name.
                known[count] = [self.passes(w) for ways in some for w in ways.values()]
                known[count].append(self.by_hand(one))
            out.append(known[count])
        return out

    def end(self, op, trial: bool = False) -> list[str]:
        """What the call since ``begin`` ran, for each shot of a ``ShotSense`` (``op`` its
        ``Shots``), else in one entry."""
        said, self.said = self.said, None
        if self.bare:
            return ["not watched"] * (len(op.lines.shots) if isinstance(op, Shots) else 1)
        more = "" if trial or self.calls["plain"] == self.handed else ", handed over"
        if not isinstance(op, Shots):
            if isinstance(op, types.FunctionType):  # one shot, by the kernel itself
                ran = [e for e in said if e[0] == "kernel"]
                return [(self.kernel(ran[-1][1]) if ran else "no kernel") + more]
            return [self._of(op, said) + more]
        out, now = ["no lines"] * len(op.lines.shots), None
        each: dict = {}
        for e in said:
            if e[0] == "shot":
                now = e[1]
                if now in each:
                    return ["a shot ran twice"] * len(out)
                if now is not None:
                    each[now] = []
            elif now is not None:
                each[now].append(e)
        for s, some in each.items():
            if op.pattern:
                N = op.lines._by_compiler(s)
                out[s] = self._of(N, [e for e in some if e[0] != "kernel"])
                if not some:
                    out[s] = "nothing ran"
                continue
            some = [e for e in some if e[0] in ("passes", "kernel", "step by step")]
            if len(some) != 1:
                out[s] = f"{len(some)} things ran" if some else "nothing ran"
            elif some[-1][0] == "passes":
                out[s] = self.passes(some[-1][1])
            else:
                kernel = some[-1][0] == "kernel"
                out[s] = self.kernel(some[-1][1]) if kernel else some[-1][0]
        return [name + more for name in out]


def stamp(f: Path) -> list[int]:
    """Size and time of a file, to tell that it is the one whose hash was taken."""
    s = f.stat()
    return [s.st_size, s.st_mtime_ns]


def place(f: Path) -> dict:
    """The file itself, whatever its name: where the system keeps it."""
    s = f.stat()
    dev = f"{os.major(s.st_dev):02x}:{os.minor(s.st_dev):02x}"
    return dict(device=dev, inode=s.st_ino, bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def mapped_libraries() -> dict:
    """The libraries of mrlang that this process has open, by what the system says of
    the pages: device and inode of what is mapped, beside the file of that name now."""
    maps, out = Path("/proc/self/maps"), {}
    if not maps.exists():
        return out
    for line in maps.read_text().splitlines():
        w = line.split(maxsplit=5)
        if len(w) < 6 or "_kernels/" not in w[5]:
            continue
        f = Path(w[5].removesuffix(" (deleted)"))
        here = place(f) if f.exists() else {}
        same = w[5] == str(f) and here.get("inode") == int(w[4])
        found = here | dict(device=w[3], inode=int(w[4]), is_the_file=same)
        if out.setdefault(f.name, found) != found:  # two files of one name
            out[f.name] = out[f.name] | dict(is_the_file=False, also=found)
    return dict(sorted(out.items()))


def loaded_libraries(mapped: dict) -> dict:
    return {n: [v["bytes"], v["mtime_ns"]] if "bytes" in v else None for n, v in mapped.items()}


def signature(ran: list[dict]) -> list[tuple]:
    """What the profiler saw of a call, in order: kernel, blocks and threads."""
    return [(k["kernel"], k["blocks"], k["threads"]) for k in ran]


def ours_alone(ran: list[tuple]) -> int:
    """The launches that a plan counts: not PyTorch's copies, sums and products."""
    theirs = "at::native", "gemm"
    return sum(not any(t in k[0] for t in theirs) for k in ran)


def contradiction(ran, said, plan, again) -> str | None:
    """What the profiler saw of a route against its plan; None where they agree.
    ``said``: the launches that the passes of the plan count, None where they do not.
    ``again``: plan and signature of a second copy, made and planned by itself."""
    if said and ours_alone(ran) not in said:
        return f"{ours_alone(ran)} launches ran, the plan says {said}"
    if again["plan"] != plan:
        return f"a second copy went by {again['plan']}, not {plan}"
    if again["signature"] != ran:
        return "a second copy of the same plan launched other kernels"
    return None if ran else "no launch was seen"


def between_shots(ran: list, each: dict) -> list | None:
    """What a call launched beside its shots, whose launches ``each`` were seen one shot
    at a time; None where they are not in the call, whole and in order."""
    at, rest = 0, []
    for some in each.values():
        n = len(some)
        while ran[at : at + n] != some:
            if at + n >= len(ran):
                return None
            rest.append(ran[at])
            at += 1
        at += n
    return rest + ran[at:]


def _told_of_choice(op, dev) -> str | None:
    """The way that the choice of ``op`` took, if there was one."""
    from mrlang import _lattice

    return _lattice.stand_in(op, dev)._kept.get(("choice", dev), {}).get("selected")


def alike(op):
    """A copy of ``op`` on the same arrays that keeps no plan, one shot's lines too.
    A plain copy forgets which two factors were made as each other's adjoint, and then a
    normal operator off the grid goes by two kernels where the call has one."""
    from mrlang import _linop

    derived = _linop._DERIVED
    _linop._DERIVED = tuple(k for k in derived if k != "_pair")
    try:
        c = copy.copy(op)
    finally:
        _linop._DERIVED = derived
    own: dict = {}
    for f in {id(f.__dict__): f for f in c._factors()}.values():
        if "_pair" in f.__dict__:  # of the copies, not of them and theirs
            f.__dict__["_pair"] = own.setdefault(id(f.__dict__["_pair"]), object())
    for k in ("_given", "_in_lines", "_whole", "_spends"):
        if k in op.__dict__:
            c.__dict__[k] = op.__dict__[k]
    return c


# -- one row ---------------------------------------------------------------------------


def cases_module():
    """``bench/schedule_v2.py``, which here draws and hashes a tensor once a process."""
    from bench import schedule_v2

    drawn, plain = {}, schedule_v2.Data.randn

    def randn(self, key, shape, dtype=None):
        kind = self.row["id"], key, tuple(shape), dtype
        if kind not in drawn:
            drawn[kind] = plain(self, key, shape, dtype), self.hashes[key]
        value, self.hashes[key] = drawn[kind]
        return value

    schedule_v2.Data.randn = randn
    return schedule_v2


def as_shots_are(case: dict) -> dict:
    """N of one shot, whose case says that its kernels write over their input, says what
    ``ShotSense`` of this build says of them (``_ShotLines._in_place``, from #665 on)."""
    from mrlang import _rigid

    op, asks = case["op"], _rigid._ShotLines._in_place  # a build without it fails here
    if op.__dict__.get("_spends"):
        maps = op._factors()[-1].weights  # (coils, z, y, x)
        op._spends = asks(types.SimpleNamespace(maps=maps), _rigid.NORMAL)
        if type(op._spends) is not bool:
            raise TypeError("the build does not say whether a shot is written in place")
    return case


def digest(t) -> str:
    """Of the numbers alone, as they lie in a tensor without gaps."""
    t = t.detach().resolve_conj().resolve_neg().cpu().contiguous()
    return hashlib.sha256(memoryview(t.numpy()).cast("B")).hexdigest()


def against_of(against: dict, routes: dict) -> dict:
    return {n: against[n] for n in routes}


class Once:
    """Moves the tensors of a case to the device once, however often the case is made."""

    def __init__(self, dev) -> None:
        self.dev, self.there, self.at, self.apart = dev, [], 0, 0

    def __call__(self, t):
        import torch

        self.at += 1
        if self.at <= len(self.there):
            plain, moved = self.there[self.at - 1]
            alike = plain.shape == t.shape and plain.dtype == t.dtype
            if plain is t or (alike and torch.equal(plain, t)):
                return moved
            self.apart += 1
            return t.to(self.dev)
        self.there.append((t, t.to(self.dev)))
        return self.there[-1][1]


PAGE = 2 << 20


class MeanOfHands:
    """The mean of ``HANDS`` calls by hand in double precision, on the host.  Off the grid
    two equal calls differ, as threads add to one place in any order, so one call is a
    reference with an error of its own.  It is made once for a case, before the first row,
    in a process of its own (``Row.hands``), of calls that serve for nothing else, none left
    out or repeated.  Every row of the case and its watched call read that one file, behind
    their first and warm calls and the peaks of these, and hold each image against it at
    once, where no clock of a call runs.  The distances stand beside the errors to one call,
    which they replace nowhere.  ``spent`` is what reading and comparing cost."""

    def __init__(self, file) -> None:
        import torch

        a = time.perf_counter()
        self.mean = torch.load(file)
        self.sha256 = digest(self.mean)  # of what was read
        self.norm = float(self.mean.norm())
        self.host, self.off = None, torch.empty_like(self.mean)
        self.spent = dict(read_s=time.perf_counter() - a, copied_s=0.0, compared_s=0.0)

    def seconds(self) -> float:
        return sum(self.spent.values())

    @staticmethod
    def asked(row: dict) -> bool:
        return row["suite"] == "core" and int(row["id"].split("-")[1]) in OFF_THE_GRID

    @staticmethod
    def make(by_hand, x, file) -> dict:
        """Writes the mean, and tells of what it was made."""
        import torch

        a, images = time.perf_counter(), [by_hand(x).cpu() for _ in range(HANDS)]
        mean = sum((v.cdouble() for v in images[1:]), images[0].cdouble()) / HANDS
        torch.save(mean, file)
        kept = MeanOfHands(file)
        told = dict(calls=HANDS, precision="complex128", norm=kept.norm, isolated=True)
        told |= dict(each=[kept.distance(v) for v in images], shape=list(mean.shape))
        told |= dict(sha256=digest(mean), images=[digest(v) for v in images])
        return told | dict(s=time.perf_counter() - a)

    def distance(self, got) -> float:
        """Relative, in the 2-norm.  One image at a time lies on the host, in one place."""
        torch, a = sys.modules["torch"], time.perf_counter()
        got = got.detach().reshape(self.mean.shape)
        if self.host is None:
            self.host = torch.empty_like(got, device="cpu")
        self.host.copy_(got)
        b = time.perf_counter()
        torch.sub(self.host, self.mean, out=self.off)
        apart = float(self.off.norm())
        self.spent["copied_s"] += b - a
        self.spent["compared_s"] += time.perf_counter() - b
        return apart / self.norm if self.norm else (0.0 if apart == 0 else math.inf)


def lying(op, least: int = 1 << 12) -> list[dict]:
    """Where the tensors that an operator is made of lie, the large ones."""
    import torch

    found, seen = {}, {}

    def look(v, name, deep=0) -> None:
        if id(v) in seen or deep > 8:
            return
        seen[id(v)] = v  # held, as another object may get the number of one that is gone
        if isinstance(v, torch.Tensor):
            if v.numel() >= least:
                told = dict(name=name, shape=list(v.shape), at=v.data_ptr())
                told |= dict(storage=v.untyped_storage().data_ptr())
                found.setdefault(v.data_ptr(), told | dict(stride=list(v.stride())))
        elif isinstance(v, (list, tuple)):
            for w in v:
                look(w, name, deep + 1)
        elif isinstance(v, dict):
            for k, w in v.items():
                look(w, f"{name}.{k}" if isinstance(k, str) else name, deep + 1)
        elif type(v).__module__.startswith("mrlang") and hasattr(v, "__dict__"):
            look(dict(v.__dict__), type(v).__name__, deep + 1)

    look(op, "")
    return list(found.values())


class Row:
    """One direction in this process."""

    def __init__(self, given: dict, device: str) -> None:
        import torch
        from mrlang import _runtime, _wisdom

        from bench import schedule_times

        self.given, self.st = given, schedule_times
        self.card = device == "cuda"
        self.dev = torch.device("cuda", 0) if self.card else torch.device("cpu")
        self.sync = torch.cuda.synchronize if self.card else lambda: None
        self.torch, self.runtime, self.wisdom = torch, _runtime, _wisdom
        self.routes, self.runs, self.wants, self.refused = {}, {}, {}, {}
        self.calls, self.resident = {}, {}  # what each route calls, what it keeps
        self.mean = None  # see ``MeanOfHands``
        self.witness = Witness(self.dev)
        self.row = dict(given["about"], status="ok", step="made", phases={})

    def step(self, name: str) -> None:
        self.row["step"] = name
        self.row["phases"][name] = time.time()

    def distance(self, got, want) -> tuple:
        """Relative, in the 2-norm; the largest error of a number, and where."""
        off = got.reshape(want.shape) - want
        size, apart = float(want.norm()), float(off.norm())
        relative = apart / size if size else (0.0 if apart == 0 else math.inf)
        at = int(off.abs().argmax())
        most, place = float(off.view(-1)[at].abs()), []
        for n in reversed(want.shape):
            at, k = divmod(at, n)
            place.insert(0, k)
        return relative, most, place

    def note(self, name: str, got) -> float:
        """The error of a route's image beside those it had."""
        off, most, place = self.distance(got, self.wants[name])
        r = self.routes[name]
        r["errors"].append(off)
        if not most <= r["max_abs"]:
            r["max_abs"], r["worst"] = most, place
        if self.mean is not None:
            r.setdefault("errors_to_mean", []).append(self.mean.distance(got))
        return off

    def _library_work(self) -> int:
        """Gives back the work space of PyTorch's own transforms and matrix products,
        which make maps from kernels, and says how large it was.  There is one for the
        process, taken by whoever comes first, so it is not what a route holds: each is
        charged what its own warm call takes of it (``_works_with``)."""
        torch, sizes = self.torch, []
        for name, clear in (
            ("fft_plans_bytes", torch.backends.cuda.cufft_plan_cache[self.dev.index].clear),
            ("blas_work_bytes", torch._C._cuda_clearCublasWorkspaces),
        ):
            had = torch.cuda.memory_allocated()
            clear()
            sizes.append(had - torch.cuda.memory_allocated())
            setattr(self, name, max(sizes[-1], getattr(self, name, 0)))
        return sum(sizes)

    def _works_with(self, run, x) -> int:
        """The bytes of that work space that one warm call of a route takes."""
        if not self.card:
            return 0
        self.held()
        y = run(x)
        del y
        self.sync()
        return self._library_work()

    @staticmethod
    def settle() -> None:
        """Every reading of memory collects garbage first, a tenth of a second for the
        objects of PyTorch alone, some eight times a route.  What lives now is looked at
        once more and then left out; what is made later is still collected each time."""
        gc.collect()
        gc.freeze()

    def held(self) -> tuple[int, int]:
        """The bytes that stay with nothing running: PyTorch's, and all others of this
        process, which are the kernels' code, tables and plans."""
        if not self.card:
            return 0, 0
        gc.collect()
        self.sync()
        self.runtime._give_back()
        cuda = self.torch.cuda
        self._library_work()
        free, total = cuda.mem_get_info()
        return cuda.memory_allocated(), total - free - cuda.memory_reserved()

    def keeps(self, name: str, before: tuple, y=None) -> None:
        """What a route holds from its first call on, beside its image ``y``."""
        mine = 0 if y is None or not self.card else y.untyped_storage().nbytes()
        torch_, beside = (b - a for a, b in zip(before, self.held(), strict=True))
        told = dict(torch=max(0, torch_ - -(-mine // 512) * 512), beside=max(0, beside))
        self.resident.setdefault(name, told)

    def route(self, name: str, run, x, plans: list | None = None):
        """Three readings of its peak, and its image.  ``plans`` gets what each ran."""
        seen, at = [], []

        def noted(v):
            self.witness.begin()  # the run before the one that is read is of no matter
            return run(v)

        for _ in range(3):
            y, a = None, time.time()
            y, most = self.st._peak(noted if plans is not None else run, x, self.card)
            at.append([a, time.time()])
            seen.append(0 if most is None else most)
            if plans is not None:
                plans.append(self.witness.end(self.calls[name]))
        self.routes[name] = dict(ms=[], peak_bytes=seen, errors=[], max_abs=0.0, worst=[])
        self.routes[name] |= dict(ms_at=[], peak_at=at, out_at=[])  # when, to hold against others
        self.runs[name] = run
        return y

    def rounds(self, names, x, order: list, plans: dict | None = None) -> None:
        """The runs of these in the order given, two rounds of it before the clock runs.
        ``plans``: of each name a list for the two and one for the rest, of what ran."""
        for k, turn in enumerate(order[-WARM:] + order):
            if sorted(turn) != sorted(names):
                raise ValueError("a round has other names")
            for name in turn:
                run = self.runs[name]
                if plans is not None:
                    self.witness.begin()
                self.sync()
                at, a = time.time(), time.perf_counter_ns()
                y = run(x)
                self.sync()
                ms = (time.perf_counter_ns() - a) / 1e6
                if plans is not None:
                    ran = self.witness.end(self.calls[name])
                    plans[name]["warm" if k < WARM else "rounds"].append(ran)
                if k >= WARM:
                    self.routes[name]["ms"].append(ms)
                    self.routes[name]["ms_at"].append(at)
                    self.routes[name]["out_at"].append(y.data_ptr())
                    self.note(name, y)
                del y

    def first(self, run, x, watched: bool = False):
        """One call that nothing went before: output, ms, bytes at the highest as PyTorch
        tells them with what the libraries hold beside it after the call, and what stays.
        ``watched``: the driver is asked each ms too, which the trial inside may feel, so
        the call whose choice counts goes without."""
        torch = self.torch
        gc.collect()
        self.sync()
        if not self.card:
            a = time.perf_counter()
            y = run(x)
            return y, dict(ms=1e3 * (time.perf_counter() - a), driver_peak_bytes=0)
        self.runtime._give_back()
        cuda = torch.cuda
        free, before = cuda.mem_get_info()[0], cuda.memory_allocated()
        held = cuda.memory_reserved()
        cuda.reset_peak_memory_stats()
        most, beside, end = [0], [0], threading.Event()

        def look():
            while not end.is_set():
                used = free - cuda.mem_get_info(0)[0]
                most[0] = max(most[0], used)
                beside[0] = max(beside[0], used - (cuda.memory_reserved() - held))
                time.sleep(1e-3)

        t = threading.Thread(target=look)
        if watched:
            t.start()
        try:
            a = time.perf_counter()
            y = run(x)
            self.sync()
            ms = 1e3 * (time.perf_counter() - a)
        finally:
            end.set()
            if watched:
                t.join()
        peak = cuda.max_memory_allocated() - before
        beside[0] = max(beside[0], free - cuda.mem_get_info()[0] - cuda.memory_reserved() + held)
        most[0] = max(most[0], peak + max(0, beside[0]) if not watched else 0)
        self.runtime._give_back()
        stays = free - cuda.mem_get_info()[0] - (cuda.memory_reserved() - held)
        told = dict(ms=ms, torch_peak_bytes=peak, beside_torch_bytes=beside[0])
        return y, told | dict(driver_peak_bytes=max(most[0], peak), stays_bytes=stays)

    def run(self) -> dict:
        row = self.row
        try:
            self._run()
        except Exception as e:
            why, at = clean(f"{type(e).__name__}: {e}"), row["step"]
            refused = type(e).__name__ in ("MissingKernel", "NotImplementedError")
            # Only what the ordinary call does is its miss: the rest is lost evidence.
            its = at in ("first call", "warm call")
            row["status"] = ("refused" if refused else "crashed") if its else "lost"
            row |= dict(reason=why, stopped_at=at)
        row["routes"] = self.routes
        row["phases"]["end"] = time.time()
        return row

    def _run(self) -> None:
        from mrlang import _composed, _lattice

        torch, row, st, dev = self.torch, self.row, self.st, self.dev
        manifest, cases = self.given["manifest"], cases_module()

        once = Once(dev)

        def make():
            once.at = 0
            threads = torch.get_num_threads()
            torch.set_num_threads(1)  # as the hashes were made
            try:
                return as_shots_are(cases.make(manifest, row["id"], once))
            finally:
                torch.set_num_threads(threads)

        self.step("made")
        row["instrumented"] = not self.witness.bare
        row["wisdom_was_empty"] = self.no_wisdom()
        a = make()
        op, x = a["op"], a["x"]
        ours = Shots.of(op)
        self.calls["C"] = op if ours is None else ours
        row["hashes"], row["realized"] = a["hashes"], a.get("realized")
        self.sync()

        # The ordinary call, first of all.
        self.step("first call")
        Path(self.given["begun"]).touch()
        faulthandler.dump_traceback_later(WATCHDOG, exit=True)
        if self.card:
            free, total = torch.cuda.mem_get_info()
            row["baseline_bytes"], row["card_bytes"] = total - free, total
        else:
            row["baseline_bytes"] = 0
        began, before = time.perf_counter(), self.held()
        self.held_at_first = before
        self.witness.begin()
        early, row["first"] = self.first(op, x)
        plan = self.witness.end(self.calls["C"], trial=True)
        row["first"] |= dict(plan=plan, polled=False)
        row["first_s"] = row["first"]["ms"] / 1e3
        row["cold_peak_bytes"] = row["first"]["driver_peak_bytes"]
        self.keeps("C", before, early)
        # What was decided, from what the choice keeps, not from what ran.
        decided = [self.witness.plan(op)] if ours is None else ours.plans(self.witness)
        expected = row["expected_plans"] = dict(C=decided)
        self.step("warm call")
        got = self.route("C", op, x)

        # Only now, so that the first call has the card as a user's.
        b = make()
        b["x"] = None
        theirs = Shots.of(b["op"])
        self.b = b
        if a["hashes"] != b["hashes"]:
            raise ValueError("two encodings of other tensors")
        row["tensors_apart"] = once.apart
        row["by_hand_is"] = b["by_hand_is"]

        self.step("by hand")

        def by_hand(v):
            if theirs is not None:
                theirs.go(None)
            return b["by_hand"](v)

        def inside(case):
            """Behind the function that switches the passes off is an operator or, for one
            shot's lines, the function that starts their kernel."""
            run = case["by_hand"]
            cells = zip(run.__code__.co_freevars, run.__closure__, strict=True)
            return dict(cells)["hand"].cell_contents

        # Foreseen on an encoding of its own that is dropped again: what a plan writes
        # out would lie there before the call by hand, or be taken for what it needs.
        c = make()
        foreseen, hand = Shots.of(c["op"]), inside(c)
        if foreseen is not None:
            expected["H"] = foreseen.plans(self.witness, None)
        elif isinstance(hand, types.FunctionType):
            expected["H"] = [self.witness.kernel(c["op"])]
        else:
            expected["H"] = [self.witness.by_hand(hand)]
        del c, foreseen, hand
        self.calls["H"] = hand = inside(b) if theirs is None else theirs
        before = self.held()
        image = by_hand(x)
        self.keeps("H", before, image)
        del image
        image = self.route("H", by_hand, x)
        self.step("reference")
        told_first = ours.told() if ours is not None else None  # before a runs by hand
        if MeanOfHands.asked(row):  # made before the first row, for all of this case
            self.mean = MeanOfHands(self.given["mean"])
            row["mean_by_hand"] = self.given["mean_by_hand"]
            row["mean_sha256"], row["mean_spent"] = self.mean.sha256, self.mean.spent
            if row["mean_by_hand"]["hashes"] != row["hashes"]:
                raise ValueError("a mean by hand of other tensors")
        if a["reference"] is not None:
            self.wants["C"] = want = a["reference"](x)
        else:
            want = image
            kept = op._kept
            left = dict(kept)
            kept.clear()
            self.wants["C"] = a["by_hand"](x).clone()
            kept.clear()
            kept.update(left)
            row["copy_error"] = self.distance(self.wants["C"], want)[0]
        self.wants["H"] = self.wants["K"] = want
        row["by_hand_warm_error"] = self.distance(image, want)[0]
        row["by_hand_twice_apart"] = self.distance(by_hand(x), image)[0]
        first, most, place = self.distance(early, self.wants["C"])
        row |= dict(first_error=first, first_max_abs=most, first_worst=place)
        row["warm_error"], row["warm_max_abs"], _ = self.distance(got, self.wants["C"])
        if self.mean is not None:
            row["first_error_to_mean"] = self.mean.distance(early)
            row["warm_error_to_mean"] = self.mean.distance(got)
            row["reference_errors_to_mean"] = {
                n: self.mean.distance(self.wants[n]) for n in "CH"
            }
        del early, got, image

        self.step("told")
        t = time.perf_counter()
        told, asked = told_first, {}
        if told is None:
            told = _composed.told(op, dev)
            asked = _lattice.stand_in(op, dev)._kept.get(("choice", dev), {})
        row["told_s"], row["told"] = time.perf_counter() - t, told
        row |= {k: told[k] for k in ("selected", "decision", "trial_ms")}
        row["shortlist"] = list(asked.get("candidates", {}))
        row["memory_limit_of_the_choice"] = asked.get("most")

        self.settle()
        self.step("kernels of the parts")
        # No part of the time that counts: the list of what was decided, which is there to
        # be read and enters no score, and the routes by their names.
        named = row["told_s"] - time.perf_counter()
        self._parts(b, theirs, told, x)
        named += time.perf_counter()

        self.step("every way")
        by = b["product"]
        if theirs is not None:
            ways = theirs.ways()
        else:
            short = _lattice.stand_in(by, dev)
            forms = {"given": by} if short is by else {"short": short, "given": by}
            ways = st.Ways(forms, dev)
            if short is not by and "short: " not in _composed._forms(short, dev):
                row["listed_twice"] = self._once(ways)
        for way in ways.candidates:
            way.pop("counts", None)
            if way["state"] != "eligible":
                self.refused[way["name"]] = clean(way["reason"])
                continue
            name = way["name"]
            self.wants[name] = want
            made = ways.made[name]
            by_way = isinstance(made, _ShotWay)
            expected[name] = (
                theirs.plans(self.witness, made.each) if by_way else [self.witness.passes(made)]
            )
            self.calls[name] = theirs
            named -= time.perf_counter()
            try:
                y = self.route(name, ways.made[name]._apply_native, x)
                way["warm_error"] = self.distance(y, want)[0]
                del y
            except Exception as e:  # the others are worth a run
                self.routes.pop(name, None)
                self.runs.pop(name, None)
                self.refused[name] = clean(f"{type(e).__name__}: {e}")
            named += time.perf_counter()
        row["ways"], row["refused"] = ways.candidates, self.refused
        row["generated"] = [n for n in self.runs if n not in ("C", "H", "K")]
        row["listed"], row["x_at"] = list(self.runs), x.data_ptr()
        row["rules"] = ways.selected if ways.selected in self.runs else None
        if row["rules"] is None:
            why = self.refused.get(ways.selected) or " / ".join(ways.why)
            row["rules_absent_reason"] = clean(why or "no way is listed")
            row["rules_structurally_absent"] = not ways.made

        self.step("rounds")
        named -= time.perf_counter()
        rng, names = random.Random(self.given["order_seed"]), sorted(self.runs)
        row["order"] = [rng.sample(names, len(names)) for _ in range(ROUNDS)]
        spent = self.mean.seconds() if self.mean is not None else 0.0
        self.rounds(names, x, row["order"])
        if self.mean is not None:  # what the mean costs stays in the scored time
            named -= self.mean.seconds() - spent
        row["elapsed_s"] = time.perf_counter() - began
        faulthandler.cancel_dump_traceback_later()

        self.step("launches")
        if self.card:
            row["ran"] = {n: st._ran(run, x) for n, run in self.runs.items()}
        named += time.perf_counter()
        if self.given["public"]:
            self.step("public")
            faulthandler.dump_traceback_later(WATCHDOG, exit=True)
            try:
                self._where(once, x, row)
                told = self._public(b["op"], theirs, x)
                # Rounds that nobody watched are for the cost of watching, never scored.
                row["public_unwatched" if self.witness.bare else "public"] = told
            except Exception as e:
                row["public_absent_reason"] = clean(f"{type(e).__name__}: {e}")
            faulthandler.cancel_dump_traceback_later()
        if "_spends" in op.__dict__ and row["way"] == "N":
            self.step("in place")
            row["spends"] = b["op"]._spends
            row["in_place"] = self._in_place(op, b["op"], x, ways.made)
        row["inputs_unchanged"] = all(torch.equal(u, v.cpu()) for u, v in once.there)
        self._judged_by_itself()
        row["lie_at"] = dict(C=lying(op), ways=lying(b["op"]))
        row["libraries_mapped"] = mapped_libraries()
        row["libraries_loaded"] = loaded_libraries(row["libraries_mapped"])
        # All that a public call and its evidence needed, without the routes by their names.
        row["named_s"] = named
        row["scored_elapsed_s"] = time.perf_counter() - began - named
        if self.given["retirement"]:
            self.step("retirement")
            faulthandler.dump_traceback_later(WATCHDOG, exit=True)
            try:
                row["retirement"] = self._retirement(make, x)
            except Exception as e:
                row["retirement_absent_reason"] = clean(f"{type(e).__name__}: {e}")
            faulthandler.cancel_dump_traceback_later()
        self.step("written")

    def _judged_by_itself(self) -> None:
        """Evidence that contradicts itself is none: then the public rounds are kept under
        another name, with the reasons, and the row cannot be scored."""
        row, wrong = self.row, []
        if not row["inputs_unchanged"]:
            wrong.append("an operand of the case was changed")
        public = row.get("public")
        if public is None or not self.card:
            if wrong and public is not None:
                row["public_rejected"] = row.pop("public")
                row["public_absent_reason"] = "; ".join(wrong)
            return
        # All bytes count from one place, the baseline before the first call: what a route
        # holds and takes, and once for all what the process loaded, code, tables shared by
        # the kernels and PyTorch's work space.
        loaded = max(0, self.held()[1] - self.held_at_first[1])
        work = self.fft_plans_bytes + self.blas_work_bytes
        limit = row["card_bytes"] - row["baseline_bytes"]
        row["shared_tables_and_code_bytes"] = loaded
        row["fft_plans_bytes"] = self.fft_plans_bytes
        row["blas_work_bytes"] = self.blas_work_bytes
        row["device_limit_bytes"] = limit
        # A peak holds what the route took of the driver and of that work space, and so do
        # the two numbers for the process: taken off the peak, every byte counts once.
        kept, account = public["kept"], {}
        both = [(n, "", r) for n, r in public["routes"].items()]
        both += [(n, ", in place", r) for n, r in row.get("in_place", {}).items() if n in kept]
        for n, how, r in both:
            own = kept[n]["beside"] + kept[n]["library_work"]
            account[n + how] = max(r["peak_bytes"]) - own + loaded + work
        cold = dict(first=row["first"]["driver_peak_bytes"])
        highest = max(account, key=account.get)
        row["highest"] = dict(route=highest, bytes=account[highest], cold=cold)
        row["account"] = account
        # Clean numbers over the limit are a miss, not missing evidence: they stay.
        row["over_the_hard_limit"] = max(account[highest], *cold.values()) > limit
        wrong += [f"{n}: {why}" for n, why in public["contradictions"].items()]
        if wrong:
            row["public_rejected"] = row.pop("public")
            row["public_absent_reason"] = clean("; ".join(wrong))

    def no_wisdom(self) -> bool:
        """Whether nothing is known from before: no file, and none that this process made.
        Asked before the case is made, as an operator may choose while it is made."""
        return not self.wisdom.path().exists() and not self.wisdom._known()["winners"]

    def hands(self) -> dict:
        """The mean by hand of a case, in a process that does nothing else."""
        torch, once = self.torch, Once(self.dev)
        out, threads = dict(wisdom_was_empty=self.no_wisdom()), torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            a = cases_module().make(self.given["manifest"], self.given["about"]["id"], once)
            a = as_shots_are(a)
        finally:
            torch.set_num_threads(threads)
        faulthandler.dump_traceback_later(WATCHDOG, exit=True)
        out |= dict(MeanOfHands.make(a["by_hand"], a["x"], self.given["mean"]))
        faulthandler.cancel_dump_traceback_later()
        return out | dict(hashes=a["hashes"], by_hand_is=a["by_hand_is"])

    def watched(self) -> dict:
        """The first call over again in a process of its own, for its peak alone: the same
        case, empty wisdom, and the driver asked each ms."""
        torch, dev = self.torch, self.dev
        manifest, cases = self.given["manifest"], cases_module()
        once, threads = Once(dev), torch.get_num_threads()
        out = dict(polled=True, wisdom_empty=self.no_wisdom(), cold_state="fresh_process")
        torch.set_num_threads(1)
        try:
            a = as_shots_are(cases.make(manifest, self.given["about"]["id"], once))
        finally:
            torch.set_num_threads(threads)
        op, x, shots = a["op"], a["x"], Shots.of(a["op"])
        out["hashes"] = a["hashes"]
        self.sync()
        if self.card:  # its peak counts from here, as that of the first process from its own
            free, total = torch.cuda.mem_get_info()
            out["baseline_bytes"], out["limit_bytes"] = total - free, free
        Path(self.given["begun"]).touch()
        faulthandler.dump_traceback_later(WATCHDOG, exit=True)
        self.witness.begin()
        y, told = self.first(op, x, watched=True)
        out["plan"] = self.witness.end(op if shots is None else shots, trial=True)
        if a["reference"] is not None:
            want = a["reference"](x)
        else:
            op._kept.clear()
            want = a["by_hand"](x)
        out["error"], out["max_abs"], out["worst"] = self.distance(y, want)
        if MeanOfHands.asked(self.row):
            mean = MeanOfHands(self.given["mean"])
            out |= dict(error_to_mean=mean.distance(y), mean_sha256=mean.sha256)
            out["mean_spent"] = mean.spent
        out["libraries_mapped"] = mapped_libraries()
        out["libraries_loaded"] = loaded_libraries(out["libraries_mapped"])
        faulthandler.cancel_dump_traceback_later()
        return out | told

    def _where(self, once, x, row) -> None:
        """Where the tensors of the case lie, each moved to the device once for all routes.
        One that no operator holds as it is was only made into others."""
        mine = {t["at"] for t in lying(self.calls["C"], 1)} | {x.data_ptr()}
        mine |= {t["at"] for t in lying(self.shot_op("C"), 1)}
        self.once = once
        self.shared, row["allocated"], row["made_into_others"] = {}, [], []
        for k, (_, t) in enumerate(once.there):
            kind = str(t.dtype).removeprefix("torch.")
            name = "x" if t is x else f"{k} {kind} {'x'.join(map(str, t.shape))}"
            row["allocated"].append(name)
            if t.data_ptr() in mine and t.data_ptr():
                self.shared[name] = t.data_ptr()
            else:
                row["made_into_others"].append(name)
        row["storage"] = self.shared
        row["addresses_mod_2mib"] = {k: v % PAGE for k, v in self.shared.items()}

    def shot_op(self, name: str):
        """The operator that a route calls."""
        called = self.calls[name]
        if isinstance(called, Shots):
            return called.op
        return self.b["op"] if isinstance(called, types.FunctionType) else called

    def _parts(self, b, theirs, told, x) -> None:
        """The kernels of the parts, where the call may choose them."""
        from mrlang import _apply, _composed, _lattice

        row, why = self.row, None
        states = {c["name"]: c["state"] for c in told["candidates"]}
        row["kernels_structurally_absent"] = False
        if theirs is not None:
            why = "the kernels of a shot are what runs by hand"
        elif _composed.PARTS not in states:
            why = "a part has no kernel of its own, or nothing moves"
        elif (found := self._apart(_lattice.stand_in(b["op"], self.dev))) is None:
            why = "a part goes by passes itself"
        else:
            parts = found[0]
            row["expected_plans"]["K"] = [self.witness.plan(parts)]
            # Of the call that is forced to them, on a copy that is dropped: in slabs each
            # slab may still decide, for one of these and nothing else.
            c = self._forced(b["op"], "K")
            row["foreseen_K"] = [self.witness.plan(c)]
            self.admissible = row["admissible_K"] = self.witness.admissible(c)
            del c
            self.calls["K"] = parts
            try:
                y = self.route("K", lambda v: _apply._run(parts, v), x)
                row["kernels_warm_error"] = self.distance(y, self.wants["K"])[0]
            except Exception as e:
                self.routes.pop("K", None)
                self.runs.pop("K", None)
                why = clean(f"{type(e).__name__}: {e}")
            if why:
                row["kernels_absent_reason"] = why
                return
        if why:
            row["kernels_absent_reason"] = why
            row["kernels_structurally_absent"] = True

    def _once(self, ways) -> dict:
        """Takes the short name of a way off the list where a call has one form alone
        (listed lines) and the way as given is the same: all that the library says of
        their launches.  Which names went, and what they are now."""
        gone = {}
        for name, made in list(ways.made.items()):
            same = ways.made.get(name.replace("short / ", "given / ", 1))
            if same is None or same is made:
                continue
            if self.witness.passes(made) == self.witness.passes(same):
                gone[name] = name.replace("short / ", "given / ", 1)
                del ways.made[name]
        ways.candidates = [w for w in ways.candidates if w["name"] not in gone]
        ways.selected = gone.get(ways.selected, ways.selected)
        return gone

    def _forced(self, op, name: str):
        """``op`` over again, on the same arrays, as one that goes this way when called."""
        from mrlang import _composed, _lattice

        c = alike(op)
        asked = _composed.PARTS
        if name != "K":
            form, way = name.split(" / ", 1)
            called = _lattice.stand_in(c, self.dev)
            if f"{form}: " in _composed._forms(called, self.dev):
                asked = f"{form}: {way}"
            elif (called is c) == (form == "given"):  # the one form that a call has
                asked = way
            else:
                raise ValueError(f"a call has no form that is {form}")
        _composed.force(c, self.dev, asked)
        return c

    def _decided(self, op) -> None:
        """What the slabs of the kernels of the parts have decided at their first call,
        read from what they keep and held against what was admissible before it."""
        w, row = self.witness, self.row
        if w.bare:
            return
        name = w.plan(op)
        each = w.each if name.startswith("in ") else [name]
        allowed = self.admissible
        if len(each) != len(allowed) or any(
            e not in a for e, a in zip(each, allowed, strict=True)
        ):
            raise RuntimeError(f"K decided for {each}, which was not foreseen")
        row["expected_plans"]["K"] = [name]

    def _public(self, op, shots, x) -> dict:
        """All routes as ordinary calls, in the terms of schedule_v2_score_contract.md.
        The ways of the shots of a whole ``ShotSense`` are that already: their shots go by
        them inside its call.  Every image is held against by hand of the encoding that its
        route is a copy of: b for all but C.  Beside each call stands what it ran."""
        outer, runs, wants, calls = self.routes, self.runs, self.wants, dict(self.calls)
        expected, refused, aliases, plans = self.row["expected_plans"], {}, {}, {}
        kept, where, order_of, derived = {}, {}, [], {}
        against = {n: "C" if n == "C" else "H" for n in runs}
        size = lambda v: float(v.norm())  # noqa: E731
        norms = {n: size(wants[n]) for n in "CH"}
        hashes = {n: digest(wants[n]) for n in "CH"}
        self.routes, self.runs = {}, {}
        self.wants = {n: wants[against[n]] for n in runs}
        self.settle()
        began, stop = time.perf_counter(), {}
        try:
            for name, run in runs.items():
                stop[name] = [time.time()]
                try:
                    if name not in ("C", "H") and shots is None:
                        before = self.held()
                        run = self.calls[name] = self._forced(op, name)
                        y = run(x)
                        self.resident.pop(name, None)
                        self.keeps(name, before, y)
                        del y
                        if name == "K":
                            self._decided(run)
                    elif name not in self.resident:  # a way of the shots
                        self.resident[name] = self._tables(run.__self__.each)
                    kept[name] = self.resident[name]
                    some = plans[name] = dict(peak=[], warm=[], rounds=[])
                    y = self.route(name, run, x, some["peak"])
                    self.note(name, y)
                    del y
                    order_of.append(name)
                    there = {t["at"] for t in lying(self.shot_op(name), 1)}
                    derived[name] = self._derived(self.shot_op(name))
                    where[name] = {
                        k: at if k == "x" or at in there else 0
                        for k, at in self.shared.items()
                    }
                except Exception as e:
                    for found in (self.routes, self.runs, plans, kept, where):
                        found.pop(name, None)
                    refused[name] = clean(f"{type(e).__name__}: {e}")
                    # Listed lines have one form in a call, whose ways are named as given.
                    same = name.replace("short / ", "given / ", 1)
                    if same != name and expected.get(same) == expected[name]:
                        aliases[name] = same
                stop[name].append(time.time())
            self.settle()
            rng, names = random.Random(self.given["order_seed"] ^ 2), sorted(self.runs)
            order = [rng.sample(names, len(names)) for _ in range(ROUNDS)]
            self.rounds(names, x, order, plans)
            found = self.routes
            took = time.perf_counter() - began
            # What a route keeps lay there before its peaks were read: once in each.  Of
            # what is not PyTorch's, code and tables that one process loads once are
            # nobody's own: only what a second copy of the route takes from the driver.
            again = {}
            for n in kept:
                kept[n] = dict(kept[n], first_beside=kept[n]["beside"], beside=0)
                if self.card and shots is None:
                    kept[n]["beside"], again[n] = self._beside_again(n, op, x)
                kept[n]["library_work"] = self._works_with(self.runs[n], x)
            total = {
                n: k["torch"] + k["beside"] + k["library_work"] for n, k in kept.items()
            }
            for n, r in found.items():
                r["peak_without_resident_bytes"] = r["peak_bytes"]
                r["peak_bytes"] = [p + total[n] for p in r["peak_bytes"]]
            ran = {n: self.st._ran(run, x) for n, run in self.runs.items()} if self.card else {}
            seen = {n: signature(some) for n, some in ran.items()}
            said = {n: self._launches(n, shots) for n in ran}
            if self.card and not self.witness.bare:
                if shots is not None:
                    executed = self._executed_shots(seen, x)
                else:
                    executed = {
                        n: contradiction(seen[n], said[n], expected[n], again[n]) for n in seen
                    }
            else:
                executed = {}
            self.kept_bytes = total
        finally:
            self.routes, self.runs, self.wants = outer, runs, wants
            self.public_calls, self.calls = self.calls, calls
        told = dict(routes=found, refused=refused, aliases=aliases, plans=plans)
        told |= dict(order=order, elapsed_s=took, against=against_of(against, found))
        told |= dict(reference_hashes=hashes, reference_norms=norms, storage=where)
        told |= dict(setup_order=order_of, setup_at=stop, resident_bytes=total)
        named = self.row.get("ran", {})
        other = [n for n in ran if seen[n] != signature(named.get(n, []))]
        told |= dict(launches_said=said, derived=derived, second_copies=again)
        told |= dict(contradictions={n: why for n, why in executed.items() if why})
        told |= dict(
            verified={
                n: dict(
                    by="each shot alone" if shots is not None else "a second copy",
                    counted=bool(said[n]),
                    launches=len(seen[n]),
                    agrees=why is None,
                )
                for n, why in executed.items()
            }
        )
        return told | dict(kept=kept, ran=ran, other_launches_than_named=other)

    def _executed_shots(self, seen: dict, x) -> dict:
        """As ``contradiction``, for calls of a whole ``ShotSense``: each shot's launches
        are seen alone inside a call.  Those of passes have to be as many as they count,
        all have to lie in the whole call in order, and what is left, which moves the
        volume, has to be the same in every route."""
        w, out, rest, alone = self.witness, {}, {}, {}
        w.apart_by = self.st._ran
        for n, run in self.runs.items():
            w.apart = {}
            try:
                run(x)
                each = {s: signature(some) for s, some in w.apart.items()}
            finally:
                w.apart = None
            alone[n] = {s: len(some) for s, some in each.items()}
            rest[n] = between_shots(seen[n], each)
            ours, why = self.calls[n], None
            if [s for s in each if each[s] or s in ours.some] != ours.some:
                why = f"shots {list(each)} ran of {ours.some}"
            for s, some in each.items():
                said = ours.launches_of(s, w) if s in ours.some else None
                if said and ours_alone(some) not in said:
                    why = why or f"shot {s}: {ours_alone(some)} launches ran, said {said}"
                if not some and s in ours.some:
                    why = why or f"shot {s}: no launch was seen"
            if rest[n] is None:
                why = why or "the launches of the shots are not in the call as they were alone"
            out[n] = why
        for n in out:
            if out[n] is None and rest[n] != rest["H"]:
                out[n] = "other launches between the shots than by hand"
        self.row["launches_of_shots"] = alone
        self.row["launches_between_shots"] = {n: r and len(r) for n, r in rest.items()}
        return out

    def _derived(self, op) -> list[dict]:
        """The arrays of a route that are none of the case's as given: made from them, or
        views into them, with the place of each, so that two routes can be held against
        each other."""
        own = set(self.shared.values())
        ends = [(t.data_ptr(), t.data_ptr() + t.numel() * t.element_size())
                for _, t in self.once.there]  # fmt: skip
        out = []
        for t in lying(op, 1 << 10):
            if t["at"] not in own:
                view = any(a <= t["at"] < b for a, b in ends)
                keep = {k: t[k] for k in ("name", "shape", "at")}
                out.append(keep | dict(view_of_given=view))
        return out

    def _launches(self, name: str, shots) -> list[int] | None:
        return None if shots is not None or self.witness.bare else (
            None
            if isinstance(self.calls[name], types.FunctionType) or name == "H"
            else self.witness.launches(self.calls[name])
        )

    def _beside_again(self, name: str, op, x) -> tuple[int, dict]:
        """What the driver gives for good to a second copy of a route, and what that copy
        launches by the profiler, with its plan as the witness reads it."""

        def again(run, called) -> dict:
            self.witness.begin()
            run(x)
            plan = self.witness.end(called)
            return dict(plan=plan, signature=signature(self.st._ran(run, x)))

        if isinstance(self.calls[name], types.FunctionType):  # the kernel itself
            return 0, again(self.runs[name], self.calls[name])
        if name in ("C", "H"):
            c, hand = alike(self.calls[name]), name == "H"
            told = _told_of_choice(self.calls["C"], self.dev)
            if name == "C" and told is not None:
                from mrlang import _composed

                _composed.force(c, self.dev, told)
        else:
            c, hand = self._forced(op, name), False
        before, old = self.held(), os.environ.get("MRLANG_COMPOSED")
        if hand:
            os.environ["MRLANG_COMPOSED"] = "0"
        try:
            y = c(x)
            after = self.held()
            del y
            return max(0, after[1] - before[1]), again(c, c)
        finally:
            if hand:
                os.environ.pop("MRLANG_COMPOSED")
                if old is not None:
                    os.environ["MRLANG_COMPOSED"] = old

    def _tables(self, each) -> dict:
        """What the ways of the shots hold that no other tensor of the case is, each once."""
        own = {t["at"] for t in lying(self.b["op"], 1)} | set(self.shared.values())
        made = [e.kept if hasattr(e, "kept") else e._held for e in each or ()]
        found = {}

        def look(v, deep=0):
            if isinstance(v, self.torch.Tensor):
                if v.device.type == "cuda" and v.data_ptr() not in own:
                    of = v.untyped_storage()
                    found[of.data_ptr()] = of.nbytes()
            elif isinstance(v, (list, tuple, dict)) and deep < 6:
                for w in v.values() if isinstance(v, dict) else v:
                    look(w, deep + 1)
            elif hasattr(v, "_held") and deep < 6:
                look(v._held, deep + 1)
            elif hasattr(v, "_kept") and deep < 6:
                look(v._kept, deep + 1)

        look(made)
        return dict(torch=sum(found.values()), beside=0)

    def _in_place(self, a, b, x, ways: dict) -> dict:
        """One shot's normal where ``ShotSense`` calls it: the image goes in and the result
        comes out in one place, and passes that cannot do so copy.  Each route is measured
        by itself, its three images checked, on the operator that its public call is of."""
        from mrlang import _rigid

        dev, out = self.dev, {}
        works = lambda op: op._kept.get(("composed", dev))  # noqa: E731
        made = dict(H=None, C=works(a), K=None) | ways
        for name in self.runs:
            passes, op = made[name], a if name == "C" else b
            if name != "H" and name in self.public_calls and name not in ("C", "K"):
                passes = works(self.public_calls[name]) or passes

            def go(v, passes=passes, op=op):
                if passes is not None:
                    done = _rigid._ShotLines._ran(passes, v, v)
                else:
                    done = _rigid._written(op, v, v)
                if not done:
                    raise RuntimeError("no way in place")
                return v

            v, peaks, errors, plans, apart = None, [], [], [], []
            for _ in range(3):

                def once(_):  # the place of the result is made inside, so it counts
                    v = x.clone()
                    self.witness.begin()
                    return go(v)

                del v
                v, most = self.st._peak(once, x, self.card)
                peaks.append(most or 0)
                said, self.witness.said = self.witness.said, None
                said = [e for e in said if e[0] in ("passes", "kernel")]
                name_of = dict(kernel=self.witness.kernel, passes=self.witness.passes)
                ran = [name_of[e[0]](e[1]) for e in said]
                plans.append(ran if len(ran) == 1 else [f"ran {ran}"])
                errors.append(self.distance(v, self.wants["C" if name == "C" else "H"])[0])
                if self.mean is not None:
                    apart.append(self.mean.distance(v))
            more = getattr(self, "kept_bytes", {}).get(name, 0)
            out[name] = dict(peak_bytes=[p + more for p in peaks], errors=errors)
            out[name] |= dict(plans=dict(peak=plans), resident_bytes=more)
            if self.mean is not None:
                out[name]["errors_to_mean"] = apart
            del v
        return out

    def _apart(self, op):
        """The kernels of the parts as the choice asks for them (``_composed._taken``):
        without the bound on memory a part may go by passes, and there are none."""
        from mrlang import _composed

        end = 8 * max(math.prod(op.ishape), math.prod(op.oshape))
        made = _composed._forms(op, self.dev).values()
        made = [_composed.composed(form, self.dev) for form in made]
        work = next((8 * m.work for m in made if not isinstance(m, str)), 0)
        most = 8 * math.prod(op.oshape) + max(work, end)
        return _composed._apart_from(op, self.dev, most)

    def _retirement(self, make, x) -> dict:
        """The public call where no choice may fall on kernels by hand, chosen by an
        encoding of its own with empty wisdom, in turns with by hand."""
        from mrlang import _composed, _lattice

        self.wisdom.forget()
        self.wisdom.path().unlink(missing_ok=True)
        began, hand = time.perf_counter(), self.runs["H"]
        Shots.asked.clear()
        c, kept = make(), _composed._apart_from
        c["x"], op = None, c["op"]
        _composed._apart_from = lambda *_, **__: None
        try:
            y, first = self.first(op, x)
            shots = Shots.of(op)
            if shots is not None:
                told = shots.told()
                passes = all(told.get("by_passes", [True]))
            else:
                mine = _lattice.stand_in(op, self.dev)
                told = mine._kept.get(("choice", self.dev), {})
                passes = mine._kept.get(("composed", self.dev)) is not None
            if not passes:
                raise RuntimeError("the call has no generated way of its own choice")
            want = self.wants["H"]
            if c["reference"] is None:
                left = dict(op._kept)
                op._kept.clear()
                want = c["by_hand"](x).clone()
                op._kept.clear()
                op._kept.update(left)
            outer, self.routes = self.routes, {}
            try:
                self.wants |= dict(R=want)
                error = self.distance(y, want)[0]
                more = {} if self.mean is None else dict(
                    first_error_to_mean=self.mean.distance(y)
                )
                del y
                self.route("R", op, x)
                self.route("H", hand, x)
                rng = random.Random(self.given["order_seed"] ^ 1)
                order = [rng.sample("HR", 2) for _ in range(ROUNDS)]
                self.rounds("HR", x, order)
                found = self.routes
            finally:
                self.routes = outer
        finally:
            _composed._apart_from = kept
        return dict(found, order=order, first_error=error, selected=told.get("selected")) | (
            more | dict(elapsed_s=time.perf_counter() - began, first=first)
        ) | dict(cold_peak_bytes=first["driver_peak_bytes"])


def shipped_libraries() -> list[Path]:
    """All of the build under test: one folder, whose names are all different, and in
    which nothing may be written until the run has ended."""
    files = sorted(Path("src").rglob("*.so"))
    if not files or len({f.name for f in files}) != len(files):
        raise ValueError("no libraries, or two of one name")
    return files


def about(args, manifest: dict) -> dict:
    """What there is to say of the run, from a process of its own."""
    import dataclasses

    import torch
    from mrlang import _choices, _composed, _runtime

    from bench import schedule_times as st

    card = args.device == "cuda"
    dev = torch.device("cuda", 0) if card else torch.device("cpu")
    files = shipped_libraries()
    out = dict(
        now(args),
        protocol=2,
        mode=manifest["mode"],
        starts=args.starts,
        torch=torch.__version__,
        python=sys.version.split()[0],
        threads=torch.get_num_threads(),
        libraries_sha256={f.name: sha(f) for f in files},
        libraries_stamp={f.name: stamp(f) for f in files},
        libraries_place={f.name: place(f) for f in files},
        libraries_folder=sorted({str(f.parent) for f in files}),
        library_bytes=sum(f.stat().st_size for f in files),
        tolerance=st.CLOSE,
        rounds=ROUNDS,
        warm_up_rounds=WARM,
        limit_s=COUNTS,
        watchdog_s=WATCHDOG,
        trials=_choices.TRIALS,
        patience_s=_choices.PATIENCE,
        precision="complex64",
        clocks="not set, as that takes rights that we do not have; read each second",
        memory_is="PyTorch's peak and what the libraries hold beside it after the run, in "
        "bytes, above what was held before, the output among it",
    )
    if card:
        raw = _choices.raw(dev)
        shipped = _choices._known()["MACHINES"].get(torch.cuda.get_device_name())
        used = {"card": _runtime.card_libraries()}
        used["lines"] = [_composed._library(dev)._name]
        ask = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        ran = subprocess.run(ask, capture_output=True, text=True)
        out |= dict(
            card=torch.cuda.get_device_name(),
            card_bytes=torch.cuda.get_device_properties(0).total_memory,
            driver=ran.stdout.split()[0],
            cuda=torch.version.cuda,
            identity=_runtime.identity("cuda"),
            libraries_used={k: sorted(Path(f).name for f in v) for k, v in used.items()},
            calibration=dict(
                source="shipped" if raw == shipped else "timed at the start",
                raw=dataclasses.asdict(raw),
                reached=dataclasses.asdict(_choices.machine(dev)),
                machines_h_sha256=sha("runtime/common/machines.h"),
            ),
        )
    return out


def now(args) -> dict:
    """What a freeze names, as it is here."""
    names = "schedule_v2", "schedule_v2_core", "schedule_v2_composition", "schedule_v2_score"
    return dict(
        commit=commit(),
        manifest_sha256=sha(args.manifest),
        runner_sha256=sha(HERE),
        generator_sha256={n: sha(f"bench/{n}.py") for n in names},
    )


# -- all rows ----------------------------------------------------------------------------


class Card:
    """NVIDIA's management library, for what other processes do on the card and how the
    card feels.  Numbers alone, never the name of a program."""

    def __init__(self) -> None:
        self.nv = ctypes.CDLL("libnvidia-ml.so.1")
        self.at = ctypes.c_void_p()
        self.ok(self.nv.nvmlInit_v2())
        first = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
        get = self.nv.nvmlDeviceGetHandleByIndex_v2
        self.ok(get(int(first), ctypes.byref(self.at)))

    @staticmethod
    def ok(code: int) -> None:
        if code:
            raise RuntimeError(f"the driver answers {code}")

    def processes(self) -> dict[int, int]:
        """The bytes of each that computes, by its number; -1 where they are not told."""

        class Info(ctypes.Structure):
            _fields_ = [
                ("pid", ctypes.c_uint),
                ("used", ctypes.c_ulonglong),
                ("gpu", ctypes.c_uint),
                ("compute", ctypes.c_uint),
            ]

        some, many = (Info * 64)(), ctypes.c_uint(64)
        ask = self.nv.nvmlDeviceGetComputeRunningProcesses_v3
        self.ok(ask(self.at, ctypes.byref(many), some))
        return {p.pid: -1 if p.used >= 2**63 else p.used for p in some[: many.value]}

    def name(self, pid: int) -> str:
        text = ctypes.create_string_buffer(256)
        if self.nv.nvmlSystemGetProcessName(pid, text, 256):
            return ""
        return Path(text.value.decode(errors="replace")).name

    def feels(self) -> dict:
        """MHz of the processor and the memory, degrees, watts and why it holds back."""
        nv, v, w = self.nv, ctypes.c_uint(), ctypes.c_ulonglong()
        out = {}
        for name, ask, *what in (
            ("sm_mhz", nv.nvmlDeviceGetClockInfo, 1),
            ("memory_mhz", nv.nvmlDeviceGetClockInfo, 2),
            ("degrees", nv.nvmlDeviceGetTemperature, 0),
            ("milliwatts", nv.nvmlDeviceGetPowerUsage),
        ):
            out[name] = None if ask(self.at, *what, ctypes.byref(v)) else v.value
        ask = nv.nvmlDeviceGetCurrentClocksThrottleReasons
        out["throttle"] = None if ask(self.at, ctypes.byref(w)) else w.value
        return out


class Watch(threading.Thread):
    """Looks four times a second who else is on the card, once a second how it feels."""

    def __init__(self, card: Card, own: set, service: str | None) -> None:
        super().__init__(daemon=True)
        self.card, self.own, self.end = card, own, threading.Event()
        self.service, self.seen, self.felt = service, {}, []

    def run(self) -> None:
        k, before = 0, time.time()
        while not self.end.wait(0.25):
            now, there = time.time(), self.card.processes()
            for pid, used in there.items():
                if pid not in self.own:
                    if pid not in self.seen:
                        known = self.service and self.service == self.card.name(pid)
                        new = dict(since=before, until=None, readings=0, bytes=0)
                        self.seen[pid] = new | dict(service=bool(known))
                    o = self.seen[pid]
                    o.update(readings=o["readings"] + 1, bytes=max(o["bytes"], used))
                    o["until"] = None
            for pid, o in self.seen.items():
                if pid not in there and o["until"] is None:
                    o["until"] = now
            if k % 4 == 0:
                self.felt.append(self.card.feels())
            k, before = k + 1, now

    def told(self) -> dict:
        """``others``: each that was seen, from the last look before it to the first one
        after it; ``service``: whether it is the one that was named beforehand."""
        self.end.set()
        self.join()
        spans = {}
        for name in ("sm_mhz", "memory_mhz", "degrees", "milliwatts"):
            seen = [f[name] for f in self.felt if f[name] is not None]
            spans[name] = [min(seen), statistics.median(seen), max(seen)] if seen else None
        reasons = sorted({f["throttle"] for f in self.felt if f["throttle"] is not None})
        return dict(card=spans, throttle=reasons, others=list(self.seen.values()))


def overlaps(row: dict) -> dict:
    """How many of a route's nine times and three peaks another process may have touched,
    and whether the ordinary call's first run and trials."""
    others = row["watch"].get("others", [])
    spans = [(o["since"], o["until"] or math.inf) for o in others]
    met = lambda a, b: any(a <= t and s <= b for s, t in spans)  # noqa: E731

    def of(routes: dict) -> dict:
        out = {}
        for name, r in routes.items():
            times = zip(r["ms_at"], r["ms"], strict=False)
            ms = [k for k, (a, t) in enumerate(times) if met(a, a + t / 1e3)]
            peaks = [k for k, at in enumerate(r["peak_at"]) if met(*at)]
            if ms or peaks:
                out[name] = dict(ms=ms, peaks=peaks)
        return out

    p = row.get("phases", {})
    chose = "first call" in p and "warm call" in p
    out = dict(routes=of(row.get("routes", {})))
    if "public" in row:
        out["public"] = of(row["public"]["routes"])
    return out | dict(choice=chose and met(p["first call"], p["warm call"]))


@contextmanager
def held(lock: Path | None, card: Card | None):
    """The card for one row: the lock, and nobody else on it.  Where there is somebody the
    lock is given back while this waits."""
    while True:
        with open(lock or os.devnull, "a") as file:
            if lock:
                fcntl.flock(file, fcntl.LOCK_EX)
            if card is None or not card.processes():
                yield
                return
        time.sleep(1)


def one(args, given: dict, card: Card | None) -> dict:
    """A row in a process of its own."""
    asked = time.time()
    with held(args.lock, card), tempfile.TemporaryDirectory() as d:
        files = {k: f"{d}/{k}" for k in ("given", "row", "begun", "wisdom")}
        given = given | dict(row=files["row"], begun=files["begun"])
        Path(files["given"]).write_text(json.dumps(given))
        env = os.environ | dict(MRLANG_WISDOM=files["wisdom"])
        ask = [sys.executable, "-u", str(HERE), files["given"], "--row"]
        ask += ["--device", args.device]
        again = dict(given, row=f"{d}/watched", begun=f"{d}/begun again")
        Path(f"{d}/again").write_text(json.dumps(again))
        a = time.time()
        with open(f"{d}/log", "w+") as log:
            p, late = subprocess.Popen(ask, env=env, stdout=log, stderr=log), None
            watch = Watch(card, {p.pid}, args.service) if card else None
            if watch:
                watch.start()
            begun, second = Path(files["begun"]), {}
            while p.poll() is None:
                since = begun.stat().st_mtime if begun.exists() else None
                if time.time() - (since or a) > (3 * WATCHDOG + 60 if since else MAKING):
                    late = "after its first call" if since else "before its first call"
                    p.kill()
                time.sleep(0.02)
            process_s = time.time() - a
            log.seek(0)
            last = clean(" ".join(log.read().split()[-60:]))
            # The first call once more in a process of its own, for its memory alone.
            if Path(files["row"]).exists() and args.public:
                ask[3], more = f"{d}/again", ["--watched"]
                env |= dict(MRLANG_WISDOM=f"{d}/wisdom again")
                stop = time.time() + WATCHDOG  # it begins on a card that nobody is on
                while card and card.processes() and time.time() < stop:
                    time.sleep(0.05)
                p = subprocess.Popen(ask + more, env=env, stdout=log, stderr=log)
                if watch:
                    watch.own.add(p.pid)
                with suppress(subprocess.TimeoutExpired):
                    p.wait(MAKING + WATCHDOG)
                p.kill()
                p.wait()
                with suppress(FileNotFoundError):
                    second = json.loads(Path(again["row"]).read_text())
                second |= dict(process_s=time.time() - a - process_s)
            began = begun.stat().st_mtime if begun.exists() else None
        if Path(files["row"]).exists():
            row = json.loads(Path(files["row"]).read_text())
            if second:
                row["watched"] = second
                peaks = row.get("cold_peak_bytes"), second.get("driver_peak_bytes")
                if None not in peaks:
                    row["cold_peak_bytes"] = max(peaks)
        else:
            over = began and time.time() - began >= COUNTS
            why = f"no end {late}" if late else f"the process ended with {p.returncode}"
            status = "timeout" if over else "crashed" if began else "lost"
            row = dict(given["about"], status=status, reason=why, last=last)
        row |= dict(process_s=process_s, began_at=a, waited_s=a - asked)
        row["watch"] = watch.told() if watch else {}
        others = row["watch"].get("others", [])
        row["touched"] = overlaps(row)
        return row | dict(contaminated=bool(others))


def mean_of(args, given: dict, card: Card | None) -> dict:
    """What there is to say of the mean by hand of a case, made if it is not there: once for
    all starts, in a process of its own with an empty wisdom."""
    folder = Path(f"{args.out}.means")
    folder.mkdir(exist_ok=True)
    name = given["about"]["id"]
    told, mean = folder / f"{name}.json", folder / f"{name}.mean"
    if not told.exists():
        with held(args.lock, card), tempfile.TemporaryDirectory() as d:
            ask = dict(manifest=given["manifest"], about=given["about"], order_seed=0)
            ask |= dict(row=str(told), mean=str(mean))
            Path(f"{d}/given").write_text(json.dumps(ask))
            run = [sys.executable, "-u", str(HERE), f"{d}/given", "--row", "--hands"]
            env = os.environ | dict(MRLANG_WISDOM=f"{d}/wisdom")
            run += ["--device", args.device]
            subprocess.run(run, check=True, env=env, timeout=MAKING + WATCHDOG)
    return dict(mean=str(mean), mean_by_hand=json.loads(told.read_text()))


def said(row: dict) -> str:
    text = f"{row['block']} {row['place']:3} {row['id']} {row['size']}x{row['coils']} "
    text += f"{row['name']} {row['way']}: "
    if row["status"] != "ok":
        return text + f"{row['status'].upper()} at {row.get('stopped_at')}: {row['reason']}"
    public = row.get("public")
    if public is None:
        text += f"NO PUBLIC ROUNDS {row.get('public_absent_reason')} "
    row = row | dict(routes=public["routes"] if public else row["routes"])
    ms = {k: statistics.median(r["ms"]) for k, r in row["routes"].items()}
    middle = {k: sorted(r["peak_bytes"])[1] or 0 for k, r in row["routes"].items()}
    rules = (public or {}).get("aliases", {}).get(row["rules"], row["rules"])
    cap = max(middle["H"], middle.get(rules, 0))
    best = min((k for k in ms if middle[k] <= cap), key=ms.get)
    text += f"C {ms['C']:.3f} H {ms['H']:.3f} B {ms[best]:.3f} {best}, C/B "
    text += f"{ms['C'] / ms[best]:.3f}, {len(ms)} routes; {row['decision']} {row['selected']}"
    text += f"; first {1e3 * row['first_s']:.0f} ms"
    if "retirement" in row:
        r = row["retirement"]
        pairs = zip(r["R"]["ms"], r["H"]["ms"], strict=True)
        text += f"; R/H {sorted(a / b for a, b in pairs)[-2]:.3f}"
    elif "retirement_absent_reason" in row:
        text += f"; no R: {row['retirement_absent_reason']}"
    wrong = {k: max(r["errors"]) for k, r in row["routes"].items()} | dict(
        first=row["first_error"]
    )
    wrong = {k: v for k, v in wrong.items() if not v < 2e-6}
    return text + (f"  WRONG {wrong}" if wrong else "")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--row", action="store_true", help="of this program's own processes")
    p.add_argument("--watched", action="store_true", help="the same, its cold memory")
    p.add_argument("--hands", action="store_true", help="the same, the mean by hand")
    p.add_argument("--about", type=Path, help="the same")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--frozen", type=Path, help="commit and hashes, or nothing is run")
    p.add_argument("--starts", type=int, default=3)
    p.add_argument("--only", help="ids that begin with one of these, with commas")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--of", default="A40", help="whose blocks of the manifest")
    p.add_argument("--lock", type=Path, help="held for each row")
    p.add_argument("--service", help="a program of the system that comes and goes")
    p.add_argument("--no-retirement", action="store_true")
    p.add_argument("--public", action="store_true", help="every way as a call too")
    args = p.parse_args()
    if args.row:
        given = json.loads(args.out.read_text())
        it = Row(given, args.device)
        run = it.hands if args.hands else it.watched if args.watched else it.run
        row = finite(run())
        beside = Path(given["row"] + ".new")
        beside.write_text(json.dumps(row, allow_nan=False))
        beside.rename(given["row"])
        sys.stdout.flush()
        os._exit(0)  # the row is written: nothing that ends late may change it

    manifest = json.loads(args.manifest.read_text())
    if args.about:
        args.about.write_text(json.dumps(finite(about(args, manifest)), indent=1))
        return
    if manifest["mode"] == "final":
        frozen = json.loads(args.frozen.read_text()) if args.frozen else {}
        here = now(args)
        here.pop("manifest_sha256")  # drawn behind the freeze, which it names
        apart = [k for k, v in here.items() if frozen.get(k) != v]
        if not args.frozen or manifest["freeze_sha256"] != sha(args.frozen):
            apart.append("the freeze record")
        if apart:
            sys.exit(f"not what was frozen: {', '.join(apart)}")
        if args.only or args.starts != 3:
            sys.exit("the drawn cases run whole, three times")
    cases = {c["id"]: c for c in manifest["cases"]}
    env = dict(manifest_sha256=sha(args.manifest), freeze_sha256=manifest["freeze_sha256"])
    beside = Path(f"{args.out}.run.json")
    if not beside.exists():
        with tempfile.TemporaryDirectory() as d:
            ask = [sys.executable, str(HERE), *sys.argv[1:], "--about", str(beside)]
            wisdom = os.environ | dict(MRLANG_WISDOM=f"{d}/wisdom")
            subprocess.run(ask, check=True, env=wisdom)
    done = set()
    with suppress(FileNotFoundError):
        done = {(r["block"], r["id"]) for r in map(json.loads, args.out.open())}
    card = Card() if args.device == "cuda" else None
    whole, limit = time.time(), json.loads(beside.read_text()).get("card_bytes", 2**62)
    asked = lambda n: not args.only or n.startswith(tuple(args.only.split(",")))  # noqa: E731
    means = {}
    for name in sorted(cases):  # all before the first row
        if asked(name) and MeanOfHands.asked(cases[name]):
            about_it = dict(id=name, suite=cases[name]["suite"])
            means[name] = mean_of(args, dict(manifest=manifest, about=about_it), card)
            print(f"mean by hand of {name}: {means[name]['mean_by_hand']['s']:.1f} s", flush=True)
    for block in range(1, args.starts + 1):
        for place, name in enumerate(manifest["devices"][args.of][block - 1], 1):
            if (block, name) in done:
                continue
            if not asked(name):
                continue
            told = {k: v for k, v in cases[name].items() if k != "index"}
            told |= dict(env, device=args.of, block=block, place=place)
            given = dict(manifest=manifest, about=told | dict(device_limit_bytes=limit))
            given["retirement"] = not args.no_retirement
            given["public"] = args.public
            given |= means.get(name, {})
            given["order_seed"] = manifest["order_seeds"][args.of][block - 1][name]
            row = one(args, given, card)
            with args.out.open("a") as f:
                f.write(json.dumps(finite(row), allow_nan=False) + "\n")
            other = f"  ANOTHER: {row['touched']}" if row["contaminated"] else ""
            print(f"{said(row)}{other}  [{row['process_s']:.0f} s]", flush=True)
    # The hashes once more, behind the last row: nothing was exchanged in between.
    then = json.loads(beside.read_text())
    then["libraries_sha256_after"] = {f.name: sha(f) for f in shipped_libraries()}
    beside.write_text(json.dumps(then, indent=1))
    if then["libraries_sha256_after"] != then["libraries_sha256"]:
        print("THE LIBRARIES CHANGED DURING THE RUN")
    print(f"{time.time() - whole:.0f} s")


if __name__ == "__main__":
    main()
