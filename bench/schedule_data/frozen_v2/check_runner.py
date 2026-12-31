"""Whether the instruments of runner.py see what they are there to see:  check_runner.py [cuda]

Each is given something wrong on purpose, or a quantity that is known from elsewhere.  No
image or time of a campaign comes from here.
1. Plans: a call that is made to go another way than its decision says is found out, and on
   a card the kernels that a profiler saw are those of the way that was named.  In a product
   of several passes one left out, run twice or out of order is found out, and so is a slab
   that decides for what was not foreseen.  What a trial made is not held by the witness.
2. Storage: an operator of other arrays is told from one of the same.
3. References: by hand is held against sums in double precision that share no code with it.
4. Peaks: a function that takes a known number of bytes, from PyTorch and from the driver.
5. In place: a shot written over its input against its own out-of-place image."""

import ctypes
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runner  # noqa: E402

MIB = 2**20


def makes(device: str):
    given = dict(about=dict(id="check"), manifest=None, order_seed=0)
    row = runner.Row(given, device)
    return row, row.dev


def cplx(*shape, dev, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g).to(dev)


def sense(dev, n=64, coils=4):
    import mrlang as mr

    g = torch.Generator().manual_seed(2)
    mask = (torch.rand((n, n, 1), generator=g) < 0.4).float().to(dev)
    maps = cplx(coils, n, n, n, dev=dev)
    return mr.Sense(maps, mask=mask), maps, mask


def plans(row, dev) -> dict:
    """A forced way, and four ways to go wrong behind its back."""
    from mrlang import _composed, _lattice

    A, maps, _ = sense(dev)
    op, x, out = A, cplx(64, 64, 64, dev=dev), {}
    w, by_name = row.witness, {}
    forms = _composed._forms(_lattice.stand_in(op, dev), dev)
    for form, written in forms.items():
        for name, way in _composed.ways(written, dev, False).items():
            by_name[form + name] = w.passes(way)
    # Two passes that move and work differently, whatever they are called.
    names = list({v.split("#")[1]: k for k, v in by_name.items()}.values())
    first, second = names[0], names[-1]
    assert by_name[first] != by_name[second]

    def forced(name):
        c = runner.alike(op)
        _composed.force(c, dev, name)
        return c

    def ran(c, calls=3):
        for _ in range(calls):
            w.begin()
            c(x)
            told = w.end(c)
        return told[0]

    c = forced(first)
    out["the way that was asked for"] = ran(c, 1) == ran(c) == by_name[first]
    c = forced(first)
    c(x)
    c(x)
    other = forced(second)
    other(x)
    other(x)
    c._kept["ready"] = other._kept["ready"]  # C++ now starts the kernels of the other
    out["another launch behind a decision"] = ran(c) != by_name[first]
    c = forced(first)
    c(x)
    c(x)
    inner = _lattice.stand_in(c, dev)
    kept = inner._kept["composed", dev]  # noqa: F841  its launch is still started
    inner._kept["composed", dev] = _lattice.stand_in(other, dev)._kept["composed", dev]
    out["a decision that changed after the launch was kept"] = ran(c) != by_name[first]
    c = forced(first)
    c._kept.clear()  # as if somebody forgot that it was forced
    _composed.force(c, dev, _composed.PARTS)
    out["the kernels in place of passes"] = ran(c) != by_name[first]
    hand = runner.alike(op)
    expected = w.by_hand(hand)
    out["by hand named before it runs"] = ran(c) == expected
    if dev.type == "cuda":  # the profiler reads names of kernels, not what mrlang says
        seen = {}
        for name in (first, second, _composed.PARTS):
            c = forced(name)
            c(x)
            c(x)
            events = row.st._ran(c, x)
            seen[name] = [(e["kernel"], e["blocks"], e["threads"]) for e in events]
            way = _lattice.stand_in(c, dev)._kept["composed", dev]
            if way is not None:
                out[f"as many launches as {name} says"] = len(events) == way.launches
        out["the profiler tells the three apart"] = len({repr(v) for v in seen.values()}) == 3
    return out


class Steps(list):
    """The steps of a plan, which ``_apply._run`` alone walks through wrongly."""

    def __init__(self, steps, wrong) -> None:
        super().__init__(steps)
        self.wrong = wrong

    def __iter__(self):
        run = sys._getframe(1).f_code.co_name == "_run"
        return iter(self.wrong(list(super().__iter__())) if run else list(super().__iter__()))


def nested(row, dev) -> dict:
    """Two encodings one after the other, each by passes of its own: one left out, one run
    twice, and both the other way round; and slabs that decide for what is not foreseen."""
    from mrlang import _composed, _lattice, _places, _stream

    _places.alone = lambda *_: None  # a processor's shortcut, a few places at a time
    one, two = sense(dev)[0].N, sense(dev, coils=3)[0].N
    op, x, w = two @ one, cplx(64, 64, 64, dev=dev), row.witness
    out = {}

    def ran(wrong=None):
        c = runner.alike(op)
        c(x)
        inner = _lattice.stand_in(c, dev)
        plans = inner._kept["plans"][torch.complex64]
        parts = list(plans[dev].steps)
        for s in parts:  # each goes by passes, whatever a trial says here
            part = _lattice.stand_in(s.op, dev)
            way = next(iter(_composed.ways(part, dev, False)))
            _composed.force(s.op, dev, way)
        c._kept.pop("ready", None)
        c._kept.pop("again", None)
        inner._kept.pop("again", None)
        if wrong is not None:
            plans[dev].steps = Steps(parts, wrong)
        expected = w.plan(c)
        w.begin()
        c(x)
        said = w.end(c)[0]
        return said, expected, len(parts)

    said, expected, many = ran()
    out["two encodings, each by its passes"] = many == 2 and said == expected
    out["they are two passes"] = expected.count("passes ") >= 2
    for what, wrong in (
        ("left out", lambda s: s[:1]),
        ("run twice", lambda s: [s[0], *s]),
        ("in the other order", lambda s: s[::-1]),
    ):
        said, expected, _ = ran(wrong)
        out[f"nested passes {what}"] = said != expected

    # In slabs of two coils, whatever fits: what a slab may take is known before.
    plain = _stream.choose

    def choose(split, *a, **k):
        import dataclasses

        c = plain(split, *a, **k)
        slabs = -(-split.count // 2)
        if split.count <= 2:
            return c
        made = dataclasses.replace(c, slab=2, slabs=slabs)
        if w.choice is c:  # what the witness saw is what is made of it here
            w.choice = made
        return made

    _stream.choose, whole = choose, _stream.whole
    _stream.whole = lambda s, d: s.whole(d) if type(s) is _stream.Passes else s.count <= 2
    try:
        c = runner.alike(sense(dev)[0].N)
        _composed.force(c, dev, _composed.PARTS)
        allowed = w.admissible(c)
        c(x)
        w.begin()
        c(x)
        said, now = w.end(c)[0], w.plan(c)
        out["slabs run what they decided"] = said == now and said.startswith("in 2 slabs")
        each = list(w.each)
        out["and nothing that was not foreseen"] = all(
            e in a for e, a in zip(each, allowed, strict=True)
        )
        row.admissible = [[n for n in a if n != e] for a, e in zip(allowed, each, strict=True)]
        try:
            row._decided(c)
            out["a slab that decides for something else"] = False
        except RuntimeError:
            out["a slab that decides for something else"] = True
    finally:
        _stream.choose, _stream.whole = plain, whole
    return out


def leaves(row, dev) -> dict:
    """The witness holds nothing that a trial made: the passes of a dropped operator go."""
    import gc
    import weakref

    from mrlang import _composed, _lattice

    w, x = row.witness, cplx(64, 64, 64, dev=dev)
    c = sense(dev)[0].N
    way = next(iter(_composed.ways(_lattice.stand_in(c, dev), dev, False)))
    _composed.force(c, dev, way)
    w.begin()
    c(x)
    w.end(c)
    made = weakref.ref(_lattice.stand_in(c, dev)._kept["composed", dev])
    alive = made() is not None
    del c
    gc.collect()
    out = {"passes go with their operator": alive and made() is None}
    if dev.type == "cuda":  # nor the arrays of a call, which would hide them in a peak
        c = sense(dev)[0].N
        _composed.force(c, dev, way)
        c(x)
        most = {}
        for watched in (True, False):
            for _ in range(2):

                def go(v, watched=watched):
                    if watched:
                        w.begin()
                    return c(v)

                y, most[watched] = row.st._peak(go, x, True)
                w.said = None
                del y
        told = [round(v / MIB, 1) for v in most.values()]
        out[f"the same peak watched and not, {told} MiB"] = abs(told[0] - told[1]) < 0.1
    return out


def shots(row, dev) -> dict:
    """A ShotSense whose passes are taken away from one shot."""
    import mrlang as mr

    n, some, w, out = 64, 3, row.witness, {}
    g = torch.Generator().manual_seed(3)
    at = torch.stack([torch.randperm(24 * n, generator=g)[:400] for _ in range(some)])
    at = torch.stack([at // n, at % n], -1)
    scan = mr.ShotSense(cplx(4, 24, n, n, dev=dev), positions=at.to(dev))
    turns = 0.02 * torch.randn(some, 3, 3, generator=g)
    turns = torch.matrix_exp(turns - turns.mT)
    scan = scan.posed(turns, 0.5 * torch.randn(some, 3, generator=g))
    x = cplx(24, n, n, dev=dev)
    for name, op in (("A", scan), ("N", scan.N)):
        ours = runner.Shots.of(op)
        if ours is None:
            out[f"{name}: no shots found"] = False
            continue
        if not ours.pattern:
            out[f"{name}: a kernel that a choice asks is not the call's"] = asked(ours, op, x, w)
        ways = ours.ways()
        if not ways.made:
            out[f"{name}: no way for these shots"] = None
            continue
        way = next(iter(ways.made.values()))
        said = ours.plans(w, way.each)
        w.begin()
        way._apply_native(x)
        out[f"{name}: every shot by its passes"] = w.end(ours) == said
        # One shot goes by hand while the others keep their passes.
        s = ours.some[1]
        if ours.pattern:
            continue
        ours.lines.shots[s]["taken"][ours.way, dev] = None
        w.begin()
        op(x)
        told = w.end(ours)
        out[f"{name}: one shot that falls back"] = [a == b for a, b in zip(told, said)] == [
            True,
            False,
            True,
        ]
    return out


def asked(ours, op, x, w) -> bool | None:
    """A first call whose choice runs the kernel of a shot to see whether there is one."""
    from mrlang import _composed

    plain, asks = _composed.chosen, []

    def chosen(product, *a, **k):
        if (as_called := product.__dict__.get("_as_called")) is not None:
            go = as_called(_example(product, ours.lines.maps.device))
            asks.append(go is not None and go(None) is not None)
        return None  # by the kernels

    for s in ours.some:
        ours.lines.shots[s].pop("taken", None)
    ways, ours.lines._ways = ours.lines._ways, {}
    _composed.chosen = chosen
    try:
        w.begin()
        op(x)
        told = w.end(ours)
    finally:
        _composed.chosen, ours.lines._ways = plain, ways
        for s in ours.some:
            ours.lines.shots[s].pop("taken", None)
    if not any(asks):
        return None  # no kernel here to ask
    return all(name.startswith("kernel ") for name in told)


def executed(row, dev) -> dict:
    """What the profiler tells of a call, made wrong in every way that has to be found."""
    A, B, C = (("one", 8, 64), ("two", 8, 64), ("three", 4, 32))
    copy = ("void at::native::copy", 1, 1)
    plan, good = ["passes a"], [A, B, copy, B]
    again = dict(plan=plan, signature=good)
    tell = runner.contradiction
    shots, between = {0: [A, B], 2: [B, C]}, runner.between_shots
    return {
        "a call as its plan says": tell(good, [2, 3], plan, again) is None,
        "a plan that counts nothing": tell(good, None, plan, again) is None,
        "a launch left out": tell([A, copy], [2, 3], plan, again) is not None,
        "a launch left out, not counted": tell(good[:-1], None, plan, again) is not None,
        "two launches the other way round": tell([B, A, copy, B], [3], plan, again) is not None,
        "other blocks": tell([("one", 9, 64), *good[1:]], [3], plan, again) is not None,
        "a copy that decided otherwise": tell(good, [3], ["passes b"], again) is not None,
        "nothing seen": tell([], None, plan, dict(again, signature=[])) is not None,
        "shots between moves": between([C, A, B, C, B, C, C], shots) == [C, C, C],
        "a shot left out": between([C, A, B, C], shots) is None,
        "shots the other way round": between([C, B, C, A, B, C], shots) is None,
    }


def _example(product, dev):
    return torch.zeros(product.ishape, dtype=torch.complex64, device=dev)


def storage(row, dev) -> dict:
    A, maps, mask = sense(dev)
    same, other = runner.alike(A.N), sense(dev)[0].N
    mine = {t["at"] for t in runner.lying(same, 1)}
    theirs = {t["at"] for t in runner.lying(other, 1)}
    return {
        "a copy holds the same maps": maps.data_ptr() in mine,
        "equal numbers elsewhere are told apart": maps.data_ptr() not in theirs,
    }


def references(row, dev) -> dict:
    """SENSE with a mask, its adjoint and both, by sums of ``torch.fft`` in double."""
    A, maps, mask = sense(dev)
    m, w = maps.cdouble(), mask.double()
    axes, out = (-3, -2, -1), {}
    turn = lambda t, f: torch.fft.fftshift(  # noqa: E731
        f(torch.fft.ifftshift(t, dim=axes), dim=axes, norm="ortho"), dim=axes
    )
    there = lambda x: w * turn(m * x, torch.fft.fftn)  # noqa: E731
    back = lambda y: (m.conj() * turn(w * y, torch.fft.ifftn)).sum(0)  # noqa: E731
    x, y = cplx(64, 64, 64, dev=dev), cplx(4, 64, 64, 64, dev=dev, seed=5)
    for name, op, v, want in (
        ("A", A, x, there(x.cdouble())),
        ("AH", A.H, y, back(y.cdouble())),
        ("N", A.N, x, back(there(x.cdouble()))),
    ):
        got = row.st.groups._by_hand(runner.alike(op))(v)
        off = float((got.cdouble().reshape(want.shape) - want).norm() / want.norm())
        out[f"by hand, {name}, from double precision: {off:.1e}"] = off < 1e-6
    return out


def mean(row, dev) -> dict:
    """The mean by hand: of calls that scatter by a known part, and of equal ones."""
    x, turn = cplx(32, 32, 32, dev=dev), iter(range(runner.HANDS))
    off = cplx(32, 32, 32, dev=dev, seed=7)
    off *= 1e-3 * x.norm() / off.norm()
    with tempfile.TemporaryDirectory() as d:
        scatter = lambda v: v + (1 if next(turn) % 2 else -1) * off  # noqa: E731
        made = runner.MeanOfHands.make(scatter, x, f"{d}/scatter")
        same = runner.MeanOfHands.make(lambda v: v.clone(), x, f"{d}/same")
        row.mean, watched = (runner.MeanOfHands(f"{d}/scatter") for _ in range(2))
    row.wants["m"], row.routes["m"] = x, dict(errors=[], max_abs=0.0, worst=[])
    try:
        for image in (x + off, x, x + math.nan):
            row.note("m", image)
        told, read = row.routes["m"], row.mean
    finally:
        row.mean = None
        row.wants.pop("m"), row.routes.pop("m")
    near = lambda a, b: abs(a - b) < 1e-5  # noqa: E731
    first, second, third = told["errors_to_mean"]
    return {
        "each call as far from the mean as it was moved": all(near(e, 1e-3) for e in made["each"]),
        "equal calls lie on their mean": max(same["each"]) == 0,
        "an image that was moved, then one that was not": near(first, 1e-3) and second < 1e-5,
        "a number that is none stays none": runner.finite(third) is None,
        "errors to one call stay as they were": near(told["errors"][0], 1e-3)
        and told["errors"][1] == 0,
        "as many calls as were said": next(turn, None) is None and made["calls"] == 16,
        "a row and its watched process read what was made": made["sha256"]
        == read.sha256
        == watched.sha256
        and watched.distance(x + off) == first,
        "nothing of it stays on the card": read.mean.device.type == read.host.device.type == "cpu",
    }


def peaks(row, dev) -> dict:
    if dev.type != "cuda":
        return {"peaks are read on a card alone": None}
    lib = ctypes.CDLL("libcuda.so.1")
    x, out = torch.zeros(8 * MIB, dtype=torch.uint8, device=dev), {}

    def by_torch(v):
        t = torch.empty(96 * MIB, dtype=torch.uint8, device=dev)
        t.zero_()
        del t
        return v.clone()

    def by_driver(v):  # as the libraries take their scratch, and give it back
        at = ctypes.c_uint64()
        assert lib.cuMemAlloc_v2(ctypes.byref(at), ctypes.c_size_t(64 * MIB)) == 0
        time.sleep(0.02)
        assert lib.cuMemFree_v2(at) == 0
        return v.clone()

    near = lambda got, want: want <= got <= want + 4 * MIB  # noqa: E731
    _, told = row.first(by_torch, x, watched=False)
    out["96 MiB of PyTorch in a first call"] = near(told["driver_peak_bytes"], 96 * MIB)
    _, told = row.first(by_torch, x, watched=True)
    out["the same, watched"] = near(told["driver_peak_bytes"], 96 * MIB)
    _, told = row.first(by_driver, x, watched=True)
    # What came and went is seen by the watched call alone, which is why it is made.
    out["64 MiB of the driver that are given back, watched"] = near(
        told["driver_peak_bytes"], 64 * MIB
    ) or near(told["driver_peak_bytes"], 72 * MIB)
    _, told = row.first(by_driver, x, watched=False)
    out["the first call itself does not see them"] = told["driver_peak_bytes"] < 16 * MIB
    _, most = row.st._peak(by_torch, x, True)
    out["96 MiB in a warm call"] = near(most, 96 * MIB)
    before = row.held()
    kept = torch.empty(24 * MIB, dtype=torch.uint8, device=dev)
    row.keeps("a table", before)
    out["24 MiB that stay"] = near(row.resident["a table"]["torch"], 24 * MIB)
    del kept
    return out


def in_place(row, dev) -> dict:
    """A way of a shot's normal, over its input and beside it."""
    from mrlang import _composed, _rigid

    A, *_ = sense(dev)
    op, x = A.N, cplx(64, 64, 64, dev=dev)
    way = next(iter(_composed.ways(op, dev, False).values()))
    want, v = way._apply_native(x), x.clone()
    done = _rigid._ShotLines._ran(way, v, v)
    off = float((v - want.reshape(v.shape)).norm() / want.norm())
    out = {f"the image over its input: {off:.1e}": done and off < 1e-6}
    if dev.type == "cuda":

        def go(_):
            v.copy_(x)
            _rigid._ShotLines._ran(way, v, v)
            return v

        beside = row.st._peak(lambda t: way._apply_native(t), x, True)[1]
        over = row.st._peak(go, x, True)[1]
        out[f"MiB beside {beside / MIB:.1f}, over {over / MIB:.1f}"] = over <= beside + 2 * MIB
    return out


def main() -> None:
    row, dev = makes(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    told = {}
    for part in (plans, nested, leaves, shots, executed, storage, references, mean, peaks, in_place):
        try:
            told[part.__name__] = part(row, dev)
        except Exception as e:
            told[part.__name__] = {f"stopped: {type(e).__name__}: {runner.clean(e)}": False}
    print(json.dumps(told, indent=1, default=str))
    wrong = [k for part in told.values() for k, v in part.items() if v is False]
    print("all instruments answer" if not wrong else f"WRONG: {wrong}")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
