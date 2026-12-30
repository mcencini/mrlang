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
from contextlib import contextmanager, suppress
from pathlib import Path

WATCHDOG, COUNTS, MAKING = 300, 180, 300  # s: collection, protocol, before the first call
ROUNDS, WARM = 9, 2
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

    op, asks = case["op"], getattr(_rigid._ShotLines, "_in_place", None)
    if asks is not None and op.__dict__.get("_spends"):
        maps = op._factors()[-1].weights  # (coils, z, y, x)
        op._spends = asks(types.SimpleNamespace(maps=maps), _rigid.NORMAL)
    return case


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


def lying(op) -> list[dict]:
    """Where the tensors that an operator is made of lie, the large ones."""
    import torch

    found, seen = {}, set()

    def look(v, name, deep=0) -> None:
        if id(v) in seen or deep > 8:
            return
        seen.add(id(v))
        if isinstance(v, torch.Tensor):
            if v.numel() >= 1 << 12:
                told = dict(name=name, shape=list(v.shape), at=v.data_ptr())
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
        return off

    def route(self, name: str, run, x):
        """Three readings of its peak, and its image."""
        seen, at = [], []
        for _ in range(3):
            y, a = None, time.time()
            y, most = self.st._peak(run, x, self.card)
            at.append([a, time.time()])
            seen.append(0 if most is None else most)
        self.routes[name] = dict(ms=[], peak_bytes=seen, errors=[], max_abs=0.0, worst=[])
        self.routes[name] |= dict(ms_at=[], peak_at=at, out_at=[])  # when, to hold against others
        self.runs[name] = run
        return y

    def rounds(self, names, x, order: list) -> None:
        """The runs of these in the order given, two rounds of it before the clock runs."""
        for k, turn in enumerate(order[-WARM:] + order):
            if sorted(turn) != sorted(names):
                raise ValueError("a round has other names")
            for name in turn:
                run = self.runs[name]
                self.sync()
                at, a = time.time(), time.perf_counter_ns()
                y = run(x)
                self.sync()
                ms = (time.perf_counter_ns() - a) / 1e6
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
        a = make()
        op, x = a["op"], a["x"]
        ours = Shots.of(op)
        row["hashes"], row["realized"] = a["hashes"], a.get("realized")
        row["wisdom_was_empty"] = not self.wisdom.path().exists() and not (
            self.wisdom._known()["winners"]
        )
        self.sync()

        # The ordinary call, first of all.
        self.step("first call")
        Path(self.given["begun"]).touch()
        faulthandler.dump_traceback_later(WATCHDOG, exit=True)
        began = time.perf_counter()
        early, row["first"] = self.first(op, x)
        row["first_s"] = row["first"]["ms"] / 1e3
        row["cold_peak_bytes"] = row["first"]["driver_peak_bytes"]
        self.step("warm call")
        got = self.route("C", op, x)

        # Only now, so that the first call has the card as a user's.
        b = make()
        b["x"] = None
        theirs = Shots.of(b["op"])
        if a["hashes"] != b["hashes"]:
            raise ValueError("two encodings of other tensors")
        row["tensors_apart"] = once.apart
        row["by_hand_is"] = b["by_hand_is"]

        self.step("by hand")

        def by_hand(v):
            if theirs is not None:
                theirs.go(None)
            return b["by_hand"](v)

        image = self.route("H", by_hand, x)
        self.step("reference")
        told_first = ours.told() if ours is not None else None  # before a runs by hand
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
        row["warm_error"] = self.distance(got, self.wants["C"])[0]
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

        self.step("kernels of the parts")
        self._parts(b, theirs, told, x)

        self.step("every way")
        by = b["product"]
        if theirs is not None:
            ways = theirs.ways()
        else:
            short = _lattice.stand_in(by, dev)
            forms = {"given": by} if short is by else {"short": short, "given": by}
            ways = st.Ways(forms, dev)
        for way in ways.candidates:
            way.pop("counts", None)
            if way["state"] != "eligible":
                self.refused[way["name"]] = clean(way["reason"])
                continue
            name = way["name"]
            self.wants[name] = want
            try:
                y = self.route(name, ways.made[name]._apply_native, x)
                way["warm_error"] = self.distance(y, want)[0]
                del y
            except Exception as e:  # the others are worth a run
                self.routes.pop(name, None)
                self.runs.pop(name, None)
                self.refused[name] = clean(f"{type(e).__name__}: {e}")
        row["ways"], row["refused"] = ways.candidates, self.refused
        row["generated"] = [n for n in self.runs if n not in ("C", "H", "K")]
        row["listed"], row["x_at"] = list(self.runs), x.data_ptr()
        row["rules"] = ways.selected if ways.selected in self.runs else None
        if row["rules"] is None:
            why = self.refused.get(ways.selected) or " / ".join(ways.why)
            row["rules_absent_reason"] = clean(why or "no way is listed")

        self.step("rounds")
        rng, names = random.Random(self.given["order_seed"]), sorted(self.runs)
        row["order"] = [rng.sample(names, len(names)) for _ in range(ROUNDS)]
        self.rounds(names, x, row["order"])
        row["elapsed_s"] = time.perf_counter() - began
        faulthandler.cancel_dump_traceback_later()

        self.step("launches")
        if self.card:
            row["ran"] = {n: st._ran(run, x) for n, run in self.runs.items()}
        if self.given["public"]:
            self.step("public")
            faulthandler.dump_traceback_later(WATCHDOG, exit=True)
            try:
                row["public"] = self._public(b["op"], theirs, x)
            except Exception as e:
                row["public_absent_reason"] = clean(f"{type(e).__name__}: {e}")
            faulthandler.cancel_dump_traceback_later()
        row["lie_at"] = dict(C=lying(op), ways=lying(b["op"]))
        if "_spends" in op.__dict__ and row["way"] == "N":
            self.step("in place")
            row["in_place"] = self._in_place(b["op"], x, ways.made)
        if self.given["retirement"]:
            self.step("retirement")
            faulthandler.dump_traceback_later(WATCHDOG, exit=True)
            try:
                row["retirement"] = self._retirement(make, x)
            except Exception as e:
                row["retirement_absent_reason"] = clean(f"{type(e).__name__}: {e}")
            faulthandler.cancel_dump_traceback_later()
        self.step("cold peak")
        faulthandler.dump_traceback_later(WATCHDOG, exit=True)
        row["watched"] = self._watched(make, x)
        row["cold_peak_bytes"] = max(
            row["cold_peak_bytes"], row["watched"]["driver_peak_bytes"]
        )
        faulthandler.cancel_dump_traceback_later()
        self.step("written")

    def _watched(self, make, x) -> dict:
        """The first call over again, last of all, on an encoding of its own with empty
        wisdom and with the driver asked each ms: for its peak alone."""
        self.wisdom.forget()
        self.wisdom.path().unlink(missing_ok=True)
        Shots.asked.clear()
        c = make()
        c["x"] = None
        return self.first(c["op"], x, watched=True)[1]

    def _parts(self, b, theirs, told, x) -> None:
        """The kernels of the parts, where the call may choose them."""
        from mrlang import _apply, _composed, _lattice

        row, why = self.row, None
        states = {c["name"]: c["state"] for c in told["candidates"]}
        if theirs is not None:
            why = "the kernels of a shot are what runs by hand"
        elif _composed.PARTS not in states:
            why = "a part has no kernel of its own, or nothing moves"
        elif (found := self._apart(_lattice.stand_in(b["op"], self.dev))) is None:
            why = "a part goes by passes itself"
        else:
            parts = found[0]
            try:
                y = self.route("K", lambda v: _apply._run(parts, v), x)
                row["kernels_warm_error"] = self.distance(y, self.wants["K"])[0]
            except Exception as e:
                self.routes.pop("K", None)
                self.runs.pop("K", None)
                why = clean(f"{type(e).__name__}: {e}")
        if why:
            row["kernels_absent_reason"] = why

    def _forced(self, op, name: str):
        """``op`` over again, on the same arrays, as one that goes this way when called."""
        from mrlang import _composed, _lattice

        c = copy.copy(op)
        for k in ("_given", "_in_lines", "_whole", "_spends"):  # one shot's lines
            if k in op.__dict__:
                c.__dict__[k] = op.__dict__[k]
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

    def _public(self, op, shots, x) -> dict:
        """All routes as ordinary calls, each with the plan that it kept to the end.  The ways of the shots of a whole ``ShotSense``
        are that already: their shots go by them inside its call."""
        from mrlang import _lattice

        outer, runs, refused, went, forced = self.routes, self.runs, {}, {}, {}
        wants, against = dict(self.wants), {}
        self.routes, self.runs = {}, {}
        began = time.perf_counter()
        try:
            for name, run in runs.items():
                try:
                    if name not in ("C", "H") and shots is None:
                        run = forced[name] = self._forced(op, name)
                    y = self.route(name, run, x)
                    # Kernels by hand on two copies of an operator off the grid differ by
                    # their rounding (``copy_error``); a copy more is like one of the two.
                    if name != "H":
                        near = min("HC", key=lambda n: self.distance(y, wants[n])[0])
                        self.wants[name], against[name] = wants[near], near
                    self.routes[name]["errors"].append(self.distance(y, self.wants[name])[0])
                    del y
                except Exception as e:
                    self.routes.pop(name, None)
                    self.runs.pop(name, None)
                    refused[name] = clean(f"{type(e).__name__}: {e}")
            rng, names = random.Random(self.given["order_seed"] ^ 2), sorted(self.runs)
            order = [rng.sample(names, len(names)) for _ in range(ROUNDS)]
            self.rounds(names, x, order)
            found = self.routes
            for name, c in forced.items():
                kept = _lattice.stand_in(c, self.dev)._kept.get(("choice", self.dev), {})
                went[name] = kept.get("selected") if kept.get("decision") == "forced" else None
            ran = {n: self.st._ran(run, x) for n, run in self.runs.items()} if self.card else {}
        finally:
            self.routes, self.runs, self.wants = outer, runs, wants
        took = time.perf_counter() - began
        told = dict(routes=found, refused=refused, order=order, elapsed_s=took)
        launches = lambda some: [(k["kernel"], k["blocks"], k["threads"]) for k in some]
        named = self.row.get("ran", {})
        other = [n for n in ran if launches(ran[n]) != launches(named.get(n, []))]
        return told | dict(against=against, went=went, ran=ran, other_launches_than_named=other)

    def _in_place(self, op, x, ways: dict) -> dict:
        """The peaks of one shot's normal where ``ShotSense`` calls it: the image goes in
        and the result comes out in one place, and passes that cannot do so copy."""
        from mrlang import _rigid

        def by_kernel(v):
            if not _rigid._written(op, v, v):
                raise RuntimeError("no kernel in place")

        out = {}
        for name in ("H", *(n for n in self.runs if n in ways)):
            run = by_kernel
            if name != "H":
                run = lambda v, w=ways[name]: _rigid._ShotLines._ran(w, v, v)
            v = x.clone()
            run(v)
            off = self.distance(v, self.wants["H"])[0]
            seen = [self.st._peak(run, v.copy_(x), self.card)[1] or 0 for _ in range(3)]
            out[name] = dict(peak_bytes=seen, errors=[off])
        out["K"] = out["H"]
        took = self.row["selected"]
        if self.row["decision"] is None or took == "kernels":
            out["C"] = out["H"]
        else:
            form, _, way = took.partition(": ")
            out["C"] = out.get(f"{form} / {way}" if way else f"given / {took}")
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
            dict(elapsed_s=time.perf_counter() - began, first=first)
        ) | dict(cold_peak_bytes=first["driver_peak_bytes"])


def about(args, manifest: dict) -> dict:
    """What there is to say of the run, from a process of its own."""
    import dataclasses

    import torch
    from mrlang import _choices, _composed, _runtime

    from bench import schedule_times as st

    card = args.device == "cuda"
    dev = torch.device("cuda", 0) if card else torch.device("cpu")
    files = sorted(Path("src").rglob("*.so"))
    out = dict(
        now(args),
        protocol=2,
        mode=manifest["mode"],
        starts=args.starts,
        torch=torch.__version__,
        python=sys.version.split()[0],
        threads=torch.get_num_threads(),
        libraries_sha256={f.name: sha(f) for f in files},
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

    def __init__(self, card: Card, own: int, service: str | None) -> None:
        super().__init__(daemon=True)
        self.card, self.own, self.end = card, own, threading.Event()
        self.service, self.seen, self.felt = service, {}, []

    def run(self) -> None:
        k, before = 0, time.time()
        while not self.end.wait(0.25):
            now, there = time.time(), self.card.processes()
            for pid, used in there.items():
                if pid != self.own:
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
        a = time.time()
        with open(f"{d}/log", "w+") as log:
            p, late = subprocess.Popen(ask, env=env, stdout=log, stderr=log), None
            watch = Watch(card, p.pid, args.service) if card else None
            if watch:
                watch.start()
            begun = Path(files["begun"])
            while p.poll() is None:
                since = begun.stat().st_mtime if begun.exists() else None
                if time.time() - (since or a) > (3 * WATCHDOG + 60 if since else MAKING):
                    late = "after its first call" if since else "before its first call"
                    p.kill()
                time.sleep(0.02)
            process_s = time.time() - a
            log.seek(0)
            last = clean(" ".join(log.read().split()[-60:]))
            began = begun.stat().st_mtime if begun.exists() else None
        if Path(files["row"]).exists():
            row = json.loads(Path(files["row"]).read_text())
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


def said(row: dict) -> str:
    text = f"{row['block']} {row['place']:3} {row['id']} {row['size']}x{row['coils']} "
    text += f"{row['name']} {row['way']}: "
    if row["status"] != "ok":
        return text + f"{row['status'].upper()} at {row.get('stopped_at')}: {row['reason']}"
    ms = {k: statistics.median(r["ms"]) for k, r in row["routes"].items()}
    middle = {k: sorted(r["peak_bytes"])[1] or 0 for k, r in row["routes"].items()}
    cap = max(middle["H"], middle.get(row["rules"], 0))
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
        row = finite(Row(given, args.device).run())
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
    for block in range(1, args.starts + 1):
        for place, name in enumerate(manifest["devices"][args.of][block - 1], 1):
            if (block, name) in done:
                continue
            if args.only and not name.startswith(tuple(args.only.split(","))):
                continue
            told = {k: v for k, v in cases[name].items() if k != "index"}
            told |= dict(env, device=args.of, block=block, place=place)
            given = dict(manifest=manifest, about=told | dict(device_limit_bytes=limit))
            given["retirement"] = not args.no_retirement
            given["public"] = args.public
            given["order_seed"] = manifest["order_seeds"][args.of][block - 1][name]
            row = one(args, given, card)
            with args.out.open("a") as f:
                f.write(json.dumps(finite(row), allow_nan=False) + "\n")
            other = f"  ANOTHER: {row['touched']}" if row["contaminated"] else ""
            print(f"{said(row)}{other}  [{row['process_s']:.0f} s]", flush=True)
    print(f"{time.time() - whole:.0f} s")


if __name__ == "__main__":
    main()
