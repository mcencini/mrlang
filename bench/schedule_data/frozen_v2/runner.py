"""The A40 runner of protocol v2 (issue 412): one clean process a direction and start.

    runner.py OUT.jsonl --manifest M.json --frozen RUN.json     the drawn cases, once
    runner.py OUT.jsonl --develop 192x8,256x8 [--starts 1]      bench/groups.py, to try it
    runner.py OUT.jsonl --develop 64x3 --device cpu --only ID   without a card

Each start is a shuffled block of all rows, and each row a process of its own with an empty
wisdom file.  Started again, it goes on behind the rows that OUT has.  A row whose process
dies, or does not end within WATCHDOG seconds of its first call, is written as such.  The
first line of OUT is about the run, each other one about a row (or a restart, or the end).

The cases come from ``bench/schedule_v2.py`` (``cases(manifest)``, ``make(manifest, id, on)``,
interface: issue 412, comment 8198172445) or, with --develop, from ``Develop`` below.

What a row holds, in the order it is done: ``first``, the ordinary call before anything else;
``peaks`` of the ordinary call and of by hand (three warm readings each, the middle counts);
``told``, all that the compiler had to choose from; every way by its name, for its image and
peak; nine shuffled rounds of ordinary call, by hand, the kernels of the parts and every way;
the launches by a profiler; and last ``retired``: a third encoding that chooses anew with the
kernels by hand out of the choice, in turns with by hand.  ``elapsed_s`` ends before that."""

import argparse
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
from pathlib import Path

WATCHDOG, COUNTS, MAKING = 300, 180, 300  # s: collection, protocol, before the first call
ROUNDS, WARM = 9, 2
CALL, RETIRED = "ordinary", "without by hand"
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


# -- the cases ------------------------------------------------------------------------


class Develop:
    """bench/groups.py in the shape of ``bench/schedule_v2.py``, on sizes that are spent
    or were never kept back."""

    SIZES = 64, 96, 128, 192, 256

    @staticmethod
    def manifest(cells: str) -> dict:
        cells = [[int(v) for v in c.split("x")] for c in cells.split(",")]
        if any(size not in Develop.SIZES for size, _ in cells):
            sys.exit(f"development sizes are {Develop.SIZES}")
        return {"development": True, "cells": cells, "order_seed": 412}

    @staticmethod
    def cases(manifest: dict) -> list[dict]:
        from bench import schedule_holdout

        return [
            dict(id=f"{size}x{coils}/{group}/{j}/{way}", suite="core", cell=k)
            | dict(group=group, ordinal=j, way=way, size=size, coils=coils)
            for k, (size, coils) in enumerate(manifest["cells"])
            for group, encodings in schedule_holdout.GROUPS.items()
            for j, ways in enumerate(encodings)
            for way in ways.split()
        ]

    @staticmethod
    def make(manifest: dict, name: str, on) -> dict:
        from bench import groups

        cell, group, j, way = name.split("/")
        size, coils = (int(v) for v in cell.split("x"))
        hashes = {}

        def moved(t):
            data = t.contiguous().view(-1).numpy().tobytes()
            hashes[f"stream {len(hashes)}"] = hashlib.sha256(data).hexdigest()
            return on(t)

        for k, (_, A, _) in enumerate(groups.GROUPS[group](size, coils, moved)):
            if k == int(j):
                break
            hashes.clear()
        op = {"N": lambda: A.N, "A": lambda: A, "AH": lambda: A.H}[way]()
        x = moved(groups._cplx(*op.ishape, seed=3))
        hashes["input"] = hashes.popitem()[1]
        made = dict(op=op, product=op, reference=None, x=x, hashes=hashes)
        if hasattr(A, "by_passes"):
            hand = groups._by_hand(groups._shot_by_hand(op))
            passes = A.by_passes[way]
            return made | dict(
                op=passes, product=passes, by_hand=hand, by_hand_is="monolithic"
            )
        hand = groups._by_hand(getattr(op, "by_hand", op))
        return made | dict(by_hand=hand, by_hand_is="monolithic")


def source(manifest: dict):
    if manifest.get("development"):
        return Develop
    from bench import schedule_v2

    return schedule_v2


# -- a whole ShotSense: the ways are those of its shots ----------------------------------


class _ShotWay:
    """All shots of a ``ShotSense`` by one way, as ``bench/schedule_times.py`` wants it."""

    def __init__(self, shots, name: str, each: list) -> None:
        self.shots, self.way, self.each = shots, name, each
        some = [w for w in each if hasattr(w, "passes")]
        self._lib = None  # so that no launches are asked for: they are those of a shot
        self.passes = some[0].passes if some else 0
        self.work = max((w.work for w in some), default=0)
        self.moved = sum(w.moved for w in some)
        self.launches = sum(w.launches for w in some)

    def _apply_native(self, x):
        self.shots.go(self.each)
        return self.shots.op(x)


class Shots:
    """The ways of the shots inside a public call.  ``None`` if it has no shots."""

    def __init__(self, op, lines) -> None:
        from mrlang import _rigid

        self.op, self.lines, self.device = op, lines, lines.maps.device
        read, spread, both = _rigid.READ, _rigid.SPREAD, _rigid.NORMAL
        self.way = both if lines.normal else spread if lines.adjoint else read
        self.some = [s for s, t in enumerate(lines.shots) if t["row"].numel()]
        #: Whole transforms with the pattern of the lines, where the call takes those.
        self.patterns = self.way == both and lines._by_compiler(self.some[0])

    @staticmethod
    def of(op):
        from mrlang import _rigid

        seen, todo = set(), [op]
        while todo:
            f = todo.pop()
            if id(f) in seen:
                continue
            seen.add(id(f))
            if isinstance(f, _rigid._ShotLines):
                return Shots(op, f)
            todo += [g for g in f._factors() if g is not f]
            todo += [v for v in (getattr(f, "op", None),) if v is not None]
        return None

    def product(self, s: int):
        if self.patterns:
            return self.lines._by_compiler(s)
        return self.lines._by_passes(s, self.way)

    def go(self, each) -> None:
        """From now on every shot goes this way; None: by the kernels by hand."""
        for s, way in zip(self.some, each or [None] * len(self.some), strict=True):
            if self.patterns:
                op = self.lines._by_compiler(s)
                op._kept.clear()
                if each:
                    op._kept.update(way.kept)
            else:
                self.lines.shots[s].setdefault("taken", {})[self.way, self.device] = way

    def told(self) -> dict:
        """What the ordinary call decided for each shot, to be read before ``go``."""
        from mrlang import _composed, _lattice

        if self.patterns:
            return _composed.told(self.lines._by_compiler(self.some[0]), self.device)
        kept = {str(k): v for k, v in self.lines._ways.items()}
        taken = [self.lines.shots[s].get("taken", {}) for s in self.some]
        taken = [t.get((self.way, self.device)) for t in taken]
        op = _lattice.stand_in(self.product(self.some[0]), self.device)
        every = _composed.told(op, self.device)["candidates"]
        name = next((v[0][0] for v in self.lines._ways.values() if v), None)
        return dict(selected=name, decision="of the shots", trial_ms={}) | dict(
            of_shots=kept, by_passes=[w is not None for w in taken], candidates=every
        )

    def ways(self):
        """In the shape of ``schedule_times.Ways``."""
        from mrlang import _composed

        first = _composed.ways(self.product(self.some[0]), self.device)
        out = types.SimpleNamespace(
            made={}, candidates=[], why=[], selected=None, unforced=None, complete=True
        )
        blank = dict.fromkeys(("launches", "predicted_s", "counts", "ran"))
        for name, made in first.items():
            full = f"given / {name}"
            each = [made]
            for s in self.some[1:] if not isinstance(made, str) else ():
                each.append(_composed.composed(self.product(s), self.device, name))
            refused = next((w for w in each if isinstance(w, str)), None)
            if refused is not None:
                state = dict(name=full, state="not_compiled", reason=clean(refused))
                out.candidates.append(state)
                continue
            if self.patterns:
                each = [self._kept(s, name) for s in self.some]
            way = _ShotWay(self, name, each)
            way.work, way.moved = made.work, made.moved * len(self.some)
            way.passes, way.launches = made.passes, made.launches
            out.selected = out.selected or full
            out.made[full] = way
            told = dict(passes=way.passes, launches=way.launches)
            told |= dict(work_bytes=8 * way.work, moved_bytes=way.moved)
            state = dict(name=full, state="eligible", reason="") | blank | told
            out.candidates.append(state)
        return out

    def _kept(self, s: int, name: str):
        from mrlang import _composed

        op = self.lines._by_compiler(s)
        _composed.force(op, self.device, name)
        kept = dict(op._kept)
        op._kept.clear()
        return types.SimpleNamespace(kept=kept)


# -- one row ---------------------------------------------------------------------------


class Row:
    """One direction in this process."""

    def __init__(self, given: dict, device: str) -> None:
        import torch
        from mrlang import _runtime
        from mrlang import _wisdom

        from bench import groups
        from bench import schedule_times as st
        from bench.schedule_experiment import measure

        self.given, self.st, self.timing = given, st, measure
        self.card = device == "cuda"
        self.dev = torch.device("cuda", 0) if self.card else torch.device("cpu")
        self.sync = torch.cuda.synchronize if self.card else lambda: None
        self.clock = groups._Clock(self.card, ROUNDS)
        self.torch, self.runtime, self.wisdom = torch, _runtime, _wisdom
        self.errors, self.readings, self.order = [], [], []
        self.extra, self.saved = {}, {}
        self.reference = None  # the independent result, once there is one
        self.once, self.off = st._peak, st._off
        self.asked_by_hand = False
        st._peak, st._off, st.measure = self.peak, self.distance, self.rounds
        self.row = dict(given["case"], start=given["start"], place=given["place"])
        self.row |= dict(attempt=given["attempt"], unresolved=False, step="made")
        self.row["phases"] = {}

    def step(self, name: str) -> None:
        self.row["step"] = name
        self.row["phases"][name] = time.time()

    # What is put in the place of three functions of bench/schedule_times.py.

    def peak(self, run, x, card):
        """The middle of three, all kept: what the libraries take is told by the driver,
        now and then wrongly.  The image of by hand is held against the reference, and
        gives way to it."""
        seen = []
        for _ in range(3):
            y = None
            y, most = self.once(run, x, card)
            seen.append(most)
        who = getattr(getattr(run, "__self__", None), "way", None)
        self.readings.append({"way": who, "bytes": seen})
        if self.asked_by_hand:
            self.asked_by_hand = False
            if self.reference is not None:
                y = self.reference
        return y, None if None in seen else sorted(seen)[1]

    def distance(self, got, want) -> float:
        """Relative, in the 2-norm; also the largest error of a number, and where."""
        got = got.reshape(want.shape)
        off = got - want
        size = float(want.norm())
        apart = float(off.norm())
        apart = apart / size if size else (0.0 if apart == 0 else math.inf)
        at = int(off.abs().argmax())
        most = float(off.view(-1)[at].abs())
        place = [int(v) for v in self.torch.unravel_index(self.torch.tensor(at), want.shape)]
        self.errors.append({"off": apart, "max_abs": most, "at": place})
        return apart

    def rounds(self, runs, **how):
        """The rounds of ``schedule_times.timed`` with the ordinary call and the kernels
        of the parts among them, and the order they went in."""
        runs = {n: r for n, r in runs.items() if n != self.st.CALLED} | self.extra
        names = sorted(runs)
        at, seen = {n: i for i, n in enumerate(names)}, []

        def noted(n, run):
            return lambda: (seen.append(at[n]), run())[1]

        how |= dict(repeats=ROUNDS, warmup=WARM, seed=self.given["round_seed"])
        ms = self.timing({n: noted(n, r) for n, r in runs.items()}, **how)
        k = len(names)
        turns = [seen[i : i + k] for i in range(0, len(seen), k)][-ROUNDS:]
        self.order.append(dict(names=names, rounds=turns))
        self.saved.update({n: ms.pop(n) for n in self.extra})
        self.saved[self.st.HAND] = ms.get(self.st.HAND)
        return ms

    def first(self, run, x):
        """One call that nothing went before: output, ms, bytes at the highest as the
        driver tells them (looked at each ms) and as PyTorch does, and what stays."""
        torch = self.torch
        gc.collect()
        self.sync()
        if not self.card:
            a = time.perf_counter()
            y = run(x)
            return y, dict(ms=1e3 * (time.perf_counter() - a))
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
        t.start()
        try:
            a = time.perf_counter()
            y = run(x)
            self.sync()
            ms = 1e3 * (time.perf_counter() - a)
        finally:
            end.set()
            t.join()
        peak = cuda.max_memory_allocated() - before
        self.runtime._give_back()
        stays = free - cuda.mem_get_info()[0] - (cuda.memory_reserved() - held)
        told = dict(ms=ms, torch_peak_bytes=peak, beside_torch_bytes=beside[0])
        return y, told | dict(driver_peak_bytes=most[0], stays_bytes=stays)

    def run(self) -> dict:
        row = self.row
        began = [time.perf_counter()]
        try:
            self._run(began)
        except Exception as e:
            row["stopped"] = clean(f"{type(e).__name__}: {e}")
            row["stopped_at"] = row["step"]
            row["unresolved"] |= "by_hand_peak_bytes" not in row
        if "elapsed_s" not in row:
            row["elapsed_s"] = time.perf_counter() - began[0]
        row["over_limit"] = row["elapsed_s"] > COUNTS
        row["readings"], row["errors"] = self.readings, self.errors
        if "stopped" not in row:
            row.pop("step")
        return row

    def _run(self, began: list) -> None:
        from mrlang import _apply, _composed, _lattice

        row, st, dev, CLOSE = self.row, self.st, self.dev, self.st.CLOSE
        manifest, name = self.given["manifest"], row["id"]
        cases = source(manifest)
        make = lambda: cases.make(manifest, name, lambda t: t.to(dev))
        self.step("made")
        a, b = make(), make()
        row["hashes"], row["by_hand_is"] = a["hashes"], b["by_hand_is"]
        row["alike"] = a["hashes"] == b["hashes"]
        op, x, hand = a["op"], a["x"], b["by_hand"]
        row["wisdom_was_empty"] = not self.wisdom.path().exists() and not (
            self.wisdom._known()["winners"]
        )
        self.sync()

        # The ordinary call, first of all.
        self.step("first call")
        Path(self.given["begun"]).touch()
        faulthandler.dump_traceback_later(WATCHDOG, exit=True)
        began[0] = time.perf_counter()
        early, row["first"] = self.first(op, x)
        self.step("warm call")
        got, row["peak_bytes"] = st._peak(op, x, self.card)

        self.step("by hand")
        want = None
        try:
            want, row["by_hand_peak_bytes"] = st._peak(hand, x, self.card)
        except Exception as e:
            row["unresolved"] = True
            row["no_by_hand"] = clean(f"{type(e).__name__}: {e}")
        if want is not None:  # sums in no fixed order
            row["by_hand_twice_off"] = max(st._off(hand(x), want) for _ in range(3))
        if a["reference"] is not None:
            self.step("reference")
            self.reference = a["reference"](x)
            if want is not None:
                row["by_hand_off_reference"] = st._off(want, self.reference)
            want = self.reference
        if want is not None:
            row["first"]["off"], row["off"] = st._off(early, want), st._off(got, want)
            if not row["off"] < CLOSE and self.reference is None:
                # Off the grid two encodings made alike add in another order.
                kept = getattr(a["product"], "_kept", None)
                left = dict(kept) if kept is not None else {}
                if kept is not None:
                    kept.clear()  # or by hand would take the launch of the call again
                row["off_same_encoding"] = st._off(got, a["by_hand"](x))
                if kept is not None:
                    kept.clear()
                    kept.update(left)
        del got, early, want

        self.step("told")
        t = time.perf_counter()
        shots, theirs = Shots.of(op), Shots.of(b["op"])
        asked = {}
        if shots is not None:
            told = shots.told()
        else:
            told = _composed.told(a["product"], dev)
            asked = _lattice.stand_in(a["product"], dev)._kept.get(("choice", dev), {})
        row["told_s"], row["told"] = time.perf_counter() - t, told
        row |= {k: told[k] for k in ("selected", "decision", "trial_ms")}
        row["shortlist"] = list(asked.get("candidates", {}))
        row["memory_limit_of_the_choice"] = asked.get("most")
        PARTS, picked = _composed.PARTS, row["selected"]
        states = {c["name"]: c["state"] for c in told["candidates"]}
        row["kernels_are_a_choice"] = states.get(PARTS) == "eligible"
        form, _, bare = (picked or "").partition(": ")
        row["chosen_name"] = (
            None
            if picked is None
            else picked
            if picked == PARTS
            else f"{form} / {bare}"
            if form in ("short", "given")
            else f"given / {picked}"
        )
        no_kernel_of_the_call = a["op"] is not a["product"] or "lines/" in name

        self.step("every way")
        self.extra[CALL] = lambda: op(x)
        by = b["product"]
        if row["kernels_are_a_choice"] and shots is None:
            self._parts(_composed, _apply, by, x, hand)
        else:
            row["by_hand_is_the_kernels"] = shots is not None
        if row["chosen_name"] is None and row["by_hand_is_the_kernels"]:
            row["chosen_name"] = PARTS
        if row["chosen_name"] is None and not no_kernel_of_the_call:
            row["chosen_name"] = st.HAND  # no choice was made: no passes, so the kernels
        whole = st.Ways
        if theirs is not None:
            forms = {}
            st.Ways = lambda *_: theirs.ways()
            by_hand = lambda v: (theirs.go(None), hand(v))[1]
        else:
            short = _lattice.stand_in(by, dev)
            forms = {"given": by} if short is by else {"short": short, "given": by}
            by_hand = hand
        self.asked_by_hand = True
        shim = types.SimpleNamespace(by_hand=by_hand)
        case = row["id"]
        fixed, st.decision = st.decision, lambda row, ms: self._decided(row, ms)
        try:
            every = st.timed(shim, x, forms, case, dev, self.clock, ROUNDS)
        finally:
            st.Ways, st.decision = whole, fixed
        every["wrong_results"] = {k: clean(v) for k, v in every["wrong_results"].items()}
        for c in every["candidates"]:
            c.pop("counts", None)
        row["every_way"] = every
        row["rules_way"] = every["selected"]
        row["no_ways"] = None if every["candidates"] else every["skip_reason"]
        row["rules_peak_bytes"] = (every.get("reference") or {}).get("picked_peak_bytes")
        row["timing_order"] = self.order[-1]
        row["rounds_ms"] = {k: v for k, v in self.saved.items() if v}
        row["ms"] = {k: statistics.median(v) for k, v in row["rounds_ms"].items()}
        row["ms"] |= every["median_ms"]
        row["wrong_images"] = self._wrong(every, CLOSE)
        same = (every["controls"].get(st.UNFORCED) or {}).get("ms")
        named = row["ms"].get(row["rules_way"])
        row["same_way_twice_ms"] = [statistics.median(same), named] if same and named else None
        row["peaks_apart"] = [r for r in self.readings if len(set(r["bytes"])) > 1]
        self.sync()
        row["elapsed_s"] = time.perf_counter() - began[0]
        if self.given["retired"]:
            self.step("without by hand")
            faulthandler.cancel_dump_traceback_later()
            faulthandler.dump_traceback_later(WATCHDOG, exit=True)
            try:
                row["retired"] = self._retired(make, hand, x)
            except Exception as e:
                row["retired"] = {"none": clean(f"{type(e).__name__}: {e}")}
        faulthandler.cancel_dump_traceback_later()

    @staticmethod
    def _decided(row: dict, ms: dict) -> dict:
        """The times beside the row, without the checks of ``schedule_trace``, which want
        the case of the first protocol."""
        return row | dict(
            ms=ms, median_ms={k: statistics.median(v) for k, v in ms.items()}
        )

    def _parts(self, _composed, _apply, by, x, hand) -> None:
        """The kernels of the parts, which the call may choose, and whether those are
        what runs by hand."""
        from mrlang import _lattice

        row, st, PARTS = self.row, self.st, _composed.PARTS
        parts = _composed._apart_from(_lattice.stand_in(by, self.dev), self.dev)[0]
        run = lambda v: _apply._run(parts, v)
        want = hand(x) if self.reference is None else self.reference
        y, most = st._peak(run, x, self.card)
        row["kernels"] = dict(peak_bytes=most, off=st._off(y, want))
        del y, want
        if row["kernels"]["off"] < st.CLOSE:
            self.extra[PARTS] = lambda: run(x)
        row["by_hand_is_the_kernels"] = False
        if self.card:
            ran = [
                [(e["kernel"], e["blocks"]) for e in st._ran(f, x)] for f in (hand, run)
            ]
            row["by_hand_is_the_kernels"] = ran[0] == ran[1]
            by_hand, launches = ([k[:90] for k, _ in r] for r in ran)
            row["kernels"] |= dict(launches=launches, launches_by_hand=by_hand)

    def _wrong(self, every: dict, close: float) -> list[str]:
        row, out = self.row, []
        if not row.get("off_same_encoding", 1) < close:
            out += ["first"] * (not row["first"].get("off", 0) < close)
            out += ["warm"] * (not row.get("off", 0) < close)
        out += ["by hand"] * (not row.get("by_hand_off_reference", 0) < close)
        out += ["kernels"] * (not row.get("kernels", {}).get("off", 0) < close)
        return out + list(every["wrong_results"])

    def _retired(self, make, hand, x) -> dict:
        """The public call where no choice may fall on kernels by hand, chosen by an
        encoding of its own with empty wisdom, in turns with by hand."""
        from mrlang import _composed, _lattice

        self.wisdom.forget()
        self.wisdom.path().unlink(missing_ok=True)
        gc.collect()
        if self.card:
            self.runtime._give_back()
            self.torch.cuda.empty_cache()
        c, kept = make(), _composed._apart_from
        _composed._apart_from = lambda *_, **__: None
        try:
            y, first = self.first(c["op"], x)
        finally:
            _composed._apart_from = kept
        want = hand(x) if self.reference is None else self.reference
        out = dict(first=first, off=self.st._off(y, want))
        del y, want
        shots = Shots.of(c["op"])
        if shots is not None:
            told = shots.told()
            out |= dict(selected=told["selected"], by_passes=told["by_passes"]) if (
                "by_passes" in told
            ) else dict(selected=told["selected"], by_passes=True)
        else:
            op = _lattice.stand_in(c["product"], self.dev)
            asked = op._kept.get(("choice", self.dev), {})
            out |= dict(selected=asked.get("selected"), decision=asked.get("decision"))
            out["by_passes"] = op._kept.get(("composed", self.dev)) is not None
        _, out["peak_bytes"] = self.st._peak(c["op"], x, self.card)
        runs = {self.st.HAND: lambda: hand(x), RETIRED: lambda: c["op"](x)}
        how = dict(repeats=ROUNDS, warmup=WARM, seed=self.given["round_seed"] + 1)
        ms = self.timing(
            runs, check=lambda *_: None, synchronize=self.sync, **how
        )
        ratios = [
            r / h for r, h in zip(ms[RETIRED], ms[self.st.HAND], strict=True)
        ]
        return out | dict(rounds_ms=ms, ratios=ratios, second_largest=sorted(ratios)[-2])


def about(args, manifest: dict, cases: list[dict]) -> dict:
    """What there is to say of the run, from a process of its own."""
    import dataclasses

    import torch
    from mrlang import _choices, _composed, _runtime

    from bench import schedule_times as st

    card = args.device == "cuda"
    dev = torch.device("cuda", 0) if card else torch.device("cpu")
    libraries = {f.name: sha(f) for f in sorted(Path("src").rglob("*.so"))}
    out = dict(
        about="run",
        protocol=2,
        commit=commit(),
        manifest_sha256=hashlib.sha256(
            json.dumps(manifest, sort_keys=True).encode()
        ).hexdigest(),
        runner_sha256=sha(HERE),
        generator_sha256=sha(sys.modules[source(manifest).__module__].__file__)
        if manifest.get("development")
        else sha(source(manifest).__file__),
        rows=len(cases),
        starts=args.starts,
        torch=torch.__version__,
        python=sys.version.split()[0],
        threads=torch.get_num_threads(),
        libraries_sha256=libraries,
        library_bytes=sum(f.stat().st_size for f in Path("src").rglob("*.so")),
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
        used = {
            "card": _runtime.card_libraries(),
            "lines": [_composed._library(dev)._name],
        }
        ask = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        out |= dict(
            card=torch.cuda.get_device_name(),
            card_bytes=torch.cuda.get_device_properties(0).total_memory,
            driver=subprocess.run(ask, capture_output=True, text=True).stdout.split()[0],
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


# -- all rows ----------------------------------------------------------------------------


class Watch:
    """What the card says each second while a row runs: clocks, watts, and whether another
    process computes on it.  Numbers alone, never the name of a program."""

    CARD = "clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active"

    def __init__(self, on: bool) -> None:
        self.on = on

    def __enter__(self):
        self.files, self.asks = [], []
        for what in (f"--query-gpu={self.CARD}", "--query-compute-apps=pid,used_memory"):
            if self.on:
                file = tempfile.TemporaryFile("w+")
                ask = ["nvidia-smi", what, "--format=csv,noheader,nounits", "-l", "1"]
                self.files.append(file)
                self.asks.append(
                    subprocess.Popen(ask, stdout=file, stderr=subprocess.DEVNULL)
                )
        return self

    def __exit__(self, *_):
        for ask in self.asks:
            ask.terminate()
            ask.wait()

    def told(self, own: int) -> dict:
        if not self.on:
            return {}
        lines = []
        for file in self.files:
            file.seek(0)
            lines.append([l.strip().split(", ") for l in file if l.strip()])
            file.close()
        card, apps = lines
        number = lambda v: float(v) if re.fullmatch(r"[\d.]+", v) else None
        spans = {}
        for k, field in enumerate(self.CARD.split(",")[:4]):
            seen = [n for r in card if len(r) == 5 and (n := number(r[k])) is not None]
            spans[field] = [min(seen), statistics.median(seen), max(seen)] if seen else None
        others = [r for r in apps if len(r) == 2 and r[0].isdigit() and int(r[0]) != own]
        mib = [number(r[1]) for r in others]
        return dict(
            card=spans,
            throttle=sorted({r[4] for r in card if len(r) == 5}),
            others=dict(
                processes=len({r[0] for r in others}),
                readings=len(others),
                most_mib=max((m for m in mib if m is not None), default=None),
            ),
        )


def one(args, given: dict) -> dict:
    """A row in a process of its own, with the card locked meanwhile."""
    lock = open(args.lock, "a") if args.lock else None
    if lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        with tempfile.TemporaryDirectory() as d:
            files = {k: f"{d}/{k}" for k in ("given", "row", "begun", "wisdom")}
            given |= dict(row=files["row"], begun=files["begun"])
            Path(files["given"]).write_text(json.dumps(given))
            env = os.environ | dict(MRLANG_WISDOM=files["wisdom"])
            ask = [sys.executable, "-u", str(HERE), files["given"], "--row"]
            ask += ["--device", args.device]
            a = time.time()
            with Watch(args.device == "cuda") as watch, open(f"{d}/log", "w+") as log:
                p = subprocess.Popen(ask, env=env, stdout=log, stderr=log)
                late = None
                while p.poll() is None:
                    begun = Path(files["begun"])
                    since = begun.stat().st_mtime if begun.exists() else None
                    limit = 2 * WATCHDOG + 60 if since else MAKING
                    if time.time() - (since or a) > limit:
                        late = "after its first call" if since else "before its first call"
                        p.kill()
                    time.sleep(0.05)
                log.seek(0)
                last = clean(" ".join(log.read().split()[-40:]))
                begun = Path(files["begun"]).exists()
            if Path(files["row"]).exists():
                row = json.loads(Path(files["row"]).read_text())
            else:
                why = f"no end {late}" if late else f"the process ended with {p.returncode}"
                row = dict(given["case"], stopped=why, stopped_at="unknown", last=last)
                row |= {k: given[k] for k in ("start", "place", "attempt")}
                row |= dict(began=begun, time_limit=begun, unresolved=True)
            row["process_s"] = time.time() - a
            return row | dict(began_at=a, watch=watch.told(p.pid))
    finally:
        if lock:
            lock.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out", type=Path)
    p.add_argument("--row", action="store_true", help="of this program's own processes")
    p.add_argument("--about", type=Path, help="the same")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--frozen", type=Path, help="commit and hashes, or nothing is run")
    p.add_argument("--develop", help="SIZExCOILS, with commas")
    p.add_argument("--starts", type=int, default=3)
    p.add_argument("--only", help="ids that hold one of these texts, with commas")
    p.add_argument("--device", default="cuda")
    p.add_argument("--lock", type=Path, help="held for each row")
    p.add_argument("--no-retired", action="store_true")
    p.add_argument("--repeat-disturbed", action="store_true")
    args = p.parse_args()
    if args.row:
        given = json.loads(args.out.read_text())
        row = finite(Row(given, args.device).run())
        beside = Path(given["row"] + ".new")
        beside.write_text(json.dumps(row, allow_nan=False))
        beside.rename(given["row"])
        sys.stdout.flush()
        os._exit(0)  # the row is written: nothing that ends late may change it

    if bool(args.develop) == bool(args.manifest):
        p.error("--develop, or --manifest with --frozen")
    if args.develop:
        manifest = Develop.manifest(args.develop)
    else:
        manifest = json.loads(args.manifest.read_text())
        frozen = json.loads(args.frozen.read_text()) if args.frozen else p.error("frozen?")
        from bench import schedule_v2

        now = dict(commit=commit(), manifest_sha256=sha(args.manifest))
        now |= dict(runner_sha256=sha(HERE), generator_sha256=sha(schedule_v2.__file__))
        if apart := [k for k, v in now.items() if frozen.get(k) != v]:
            sys.exit(f"not what was frozen: {', '.join(apart)}")
        if args.only or args.starts != 3:
            sys.exit("the drawn cases run whole, three times")
    cases = source(manifest).cases(manifest)
    if args.about:
        args.about.write_text(json.dumps(finite(about(args, manifest, cases))))
        return
    if args.only:
        cases = [c for c in cases if any(t in c["id"] for t in args.only.split(","))]

    def write(row: dict) -> None:
        with args.out.open("a") as f:
            f.write(json.dumps(finite(row), allow_nan=False) + "\n")

    if args.out.exists():
        write(dict(about="started again", at=time.time()))
    else:
        with tempfile.TemporaryDirectory() as d:
            env = os.environ | dict(MRLANG_WISDOM=f"{d}/wisdom")
            ask = [sys.executable, str(HERE), *sys.argv[1:], "--about", f"{d}/about"]
            subprocess.run(ask, check=True, env=env)
            write(json.loads(Path(f"{d}/about").read_text()))
    rows = [json.loads(line) for line in args.out.open()]
    done = {(r["start"], r["id"], r["attempt"]): r for r in rows if "id" in r}
    seed, whole = manifest["order_seed"], time.time()
    for start in range(args.starts):
        block = sorted(cases, key=lambda c: c["id"])
        random.Random(f"{seed} {start}").shuffle(block)
        todo = [(c, k, 0) for k, c in enumerate(block)]
        while todo:
            case, place, attempt = todo.pop(0)
            row = done.get((start, case["id"], attempt))
            if row is None:
                about_row = dict(manifest=manifest, case=case, start=start, place=place)
                about_row |= dict(attempt=attempt, retired=not args.no_retired)
                about_row["round_seed"] = random.Random(
                    f"{seed} {start} {case['id']}"
                ).getrandbits(31)
                row = one(args, about_row)
                write(row)
                ms, first = row.get("ms", {}), row.get("first", {})
                said = f"{start} {place:3} {case['id']}: "
                if "stopped" in row:
                    said += f"STOPPED at {row['stopped_at']}: {row['stopped']}"
                else:
                    ways = row["every_way"]["median_ms"]
                    best = min(ways, key=ways.get) if ways else "none"
                    r = row.get("retired", {})
                    said += (
                        f"call {ms[CALL]:.3f} hand {ms.get('by hand', 0):.3f} best "
                        f"{ways.get(best, 0):.3f} {best} of {len(ways)}; {row['decision']} "
                        f"{row['selected']}; first {first.get('ms', 0):.0f} ms; without by "
                        f"hand {r.get('second_largest') or 0:.3f} {r.get('none', '')}"
                    )
                    said += f"  WRONG {row['wrong_images']}" if row["wrong_images"] else ""
                others = row["watch"].get("others", {}).get("processes")
                said += f"  ANOTHER PROCESS ({others})" if others else ""
                print(f"{said}  [{row['process_s']:.0f} s]", flush=True)
            others = row.get("watch", {}).get("others", {}).get("processes")
            if others and not attempt and args.repeat_disturbed:
                todo.append((case, place, 1))  # behind its block, both are kept
    write(dict(about="end", at=time.time(), seconds=time.time() - whole))


if __name__ == "__main__":
    main()
