"""The choice between ways to run an operator: counted, measured, remembered."""

import collections
import dataclasses
import functools
import json
import math
import os
import pathlib
import subprocess
import sys
import types

import pytest
import torch

import mrlang as mr
from mrlang import (
    _apply,
    _choices,
    _composed,
    _cost,
    _counts,
    _host,
    _lattice,
    _layout,
    _linop,
    _runtime,
    _stream,
    _wisdom,
)
from mrlang._linop import FFT, Coils, Diagonal, Pad, Sampling, _Compose

HOST = torch.device("cpu")


def spread(*shape, dtype=torch.complex64):
    return torch.ones((), dtype=dtype).expand(shape)


def cartesian(coils, *n, over=3):
    """Transformed ``over`` the last axes, a pattern for all images in front."""
    shape = (coils, *n)
    first = max(1, 1 + len(n) - over)
    C, F = Coils(spread(*shape), n), FFT(shape, axes=range(first, 1 + len(n)))
    S = Sampling(spread(*shape[first:], dtype=torch.float32), shape)
    return _Compose([C.H, F.H, S.H, S, F, C])


def zero_filled(coils, *n):
    small, big = (coils, *n), (coils, *(2 * m for m in n))
    C, Z = Coils(spread(*small), n), Pad(small, big, corner=True)
    F = FFT(big, axes=range(1, 1 + len(n)), centred=False)
    D = Diagonal(spread(*big[1:], dtype=torch.float32), big)
    return _Compose([C.H, Z.H, F.H, D, F, Z, C])


def test_the_passes_of_a_plain_kernel():
    """A transform along each axis, a loop before, between and after them,
    and the mask read once for ``M^H M``."""
    coils, n = 2, (8, 16, 4)
    v = coils * 8 * 16 * 4
    found = _counts.plain(cartesian(coils, *n))
    assert [p.library for p in found] == [False, *[True] * 3, False, *[True] * 3, False]
    assert [p.work for p in found if p.library] == [v * 3, v * 4, v * 2] * 2
    assert found[4].moved == 2 * 8 * v + 4 * v
    assert found[0].moved == 8 * (v // coils) + 8 * v + 8 * v


def test_the_passes_of_a_line_kernel():
    """One an axis, but one for the two of the axis where the transforms
    meet; what is known to be zero is neither read nor written."""
    coils, n = 1, (8, 16, 4)
    found = _counts.lines(zero_filled(coils, *n))
    assert len(found) == 5
    v = 8 * 16 * 4
    # Along the first axis: the image and its maps in, twice as many out.
    assert found[0].moved == 8 * v + 8 * 2 * v + 8 * v
    assert found[1].moved == 8 * 2 * v + 8 * 4 * v
    # The middle one: lines of the image's length in and out, the function.
    assert found[2].moved == 2 * 8 * 4 * v + 4 * 8 * v
    assert found[2].work == 2 * (8 * v) * 3
    # Volumes one after the other, the inner passes of a large one in slabs.
    assert [p.calls for p in found] == [1] * 5
    assert sum(p.calls for p in _counts.lines(zero_filled(3, *n))) == 3 * 5
    large = _counts.lines(zero_filled(1, 128, 128, 160))
    assert [p.calls for p in large] == [1, 4, 4, 4, 1]


def test_a_volume_on_its_own_grid_takes_three_passes():
    """The second axis goes with the two others (cube.cuh), on a card alone: as much
    arithmetic, and the volume between the passes twice less."""
    coils = 2
    five = _counts.lines(cartesian(coils, 160, 192, 160))
    three = _counts.lines(cartesian(coils, 160, 192, 160), 84)
    assert [p.calls for p in three] == [coils] * 3
    assert sum(p.work for p in three) == pytest.approx(sum(p.work for p in five))
    v = coils * 160 * 192 * 160
    left = sum(p.moved for p in five) - sum(p.moved for p in three)
    assert left == 2 * 16 * v
    # No such factors, and zero-filled.
    assert len(_counts.lines(cartesian(coils, 160, 144, 160), 84)) == 5
    assert len(_counts.lines(zero_filled(coils, 160, 192, 160), 84)) == 5


def test_segments_of_a_flat_image_are_counted_on_a_card():
    """The matrix runs over the segments, which the image does not have."""
    n = (16, 16)

    def some(*shape):
        return torch.randn(shape, dtype=torch.complex64)

    E = mr.Sense(some(3, *n), mask=(torch.rand(n[0], 1) < 0.5).float())
    A = mr.Segmented(E, some(4, n[1]), some(4, *n), form="basis")
    assert _counts.lines(A.N, 84)


def test_a_pattern_folded_whole_counts_the_same_in_a_solver(monkeypatch):
    """There the maps lie with the places in front, in a class of their own, and no
    transform is left to count instead: a card's solve stopped with an error."""
    known = next(iter(_choices._known()["MACHINES"].values()))
    monkeypatch.setattr(_choices, "raw", lambda device: known)
    mask = (torch.arange(6) % 2 == 0).float()[:, None, None].expand(6, 8, 10)
    maps = torch.ones(3, 6, 8, 10, dtype=torch.complex64)
    normal = _lattice.stand_in(mr.Sense(maps, mask=mask).N, HOST, torch.complex64)
    _, *folds, C = normal._factors()
    assert [type(f).__name__ for f in (folds[-1], C)] == ["Fold", "Coils"]
    P = _layout._Placed(maps, C.ishape, False)
    placed = _Compose([P.H, *folds, P])
    for way in ("plain", "lines"):
        card = torch.device("cuda")
        want = _choices.predicted(normal, way, card)
        assert _choices.predicted(placed, way, card) == want > 0


def test_a_wave_leaves_lines_out_between_its_transforms():
    """Transforms that do not cancel: axes that are not finished."""
    coils, z, y, x, long = 2, 8, 8, 16, 48
    psf = torch.ones(z, y, long, dtype=torch.complex64)
    maps = torch.ones(coils, z, y, x, dtype=torch.complex64)
    N = mr.Wave(maps, long, psf, mask=torch.ones(z, y, long)).N
    plain, lines = _counts.plain(N), _counts.lines(N)
    assert len(lines) == 5 and sum(p.apart for p in plain) == 4
    assert sum(p.moved for p in lines) < 0.6 * sum(p.moved for p in plain)


def test_calls_against_the_cache():
    """What the fixed size of 160 x 160 stood for: many small calls cost
    launches, one large one falls out of the cache."""
    card = _choices.Machine(4e11, 2e12, 6 * 2**20, 1e13, 1e11, 4e11, 7e-6)

    def seconds(n, frames):
        op = _choices._items(8, frames, 1, (n, n), False, HOST, _choices._spread)
        return 20 // frames * _choices.seconds(_counts.plain(op), card)

    assert seconds(96, 20) < seconds(96, 1)
    assert seconds(256, 20) > seconds(256, 1)


def test_a_new_machine_is_asked_once(tmp_path, monkeypatch):
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "w.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    monkeypatch.setattr(_choices, "_name", lambda kind, index: "nobody knows")
    monkeypatch.setattr(_host, "SIZES", (1, 2))
    m = _choices.processor()
    assert m.threads == torch.get_num_threads()
    assert min(m.along, m.across, m.within, m.along_alone, m.fresh, m.region) > 0
    assert all(rate > 0 for _, rate in (*m.moving, *m.moving_alone))
    monkeypatch.setattr(_host, "measured", lambda *_: pytest.fail("again"))
    monkeypatch.setattr(_wisdom, "_KNOWN", None)  # as another process would
    assert _choices.processor() == m
    _wisdom.use(False)
    assert _choices.processor() == _host.shipped(m.threads, m.library)


FOUR = _host.shipped(4, "torch")
ONCE = dict.fromkeys(_choices.REACHED["cpu"], 1.0)


def took(trip, m=FOUR, **of):
    return _host.seconds([trip], m, dict.fromkeys(ONCE, 0.0) | (of or ONCE))


def test_a_rate_between_the_sizes_probed():
    """From the nearest cache as fast as the smallest probe, from the memory as
    slow as the largest, and between two probes between their rates."""
    rates = [FOUR.rate(2.0**k, 4) for k in range(10, 34)]
    assert rates == sorted(rates, reverse=True)
    assert rates[0] == FOUR.moving[0][1] and rates[-1] == FOUR.moving[-1][1]
    (a, x), (b, y) = FOUR.moving[1:3]
    assert y < FOUR.rate((a + b) / 2, 4) < x


def test_threads_that_have_nothing_to_do():
    """Three coils on four threads, each a piece: as long as four would take.
    One alone has a core to itself, and one thread can be given anything."""
    work = {n: _host.Trip(lines=((n * 1e6, 256, 0),), pieces=n) for n in (1, 3, 4, 8)}
    alone = _host.shipped(1, "torch")

    def by(n, m=FOUR):
        return took(work[n], m, along=1.0)

    assert by(3) == pytest.approx(by(4))
    assert by(8) == pytest.approx(2 * by(4))
    assert by(1) == pytest.approx(by(1, alone), rel=0.02)
    assert by(3, alone) == pytest.approx(3 * by(1, alone))


def test_the_price_of_a_length():
    """oneMKL has no code of its own for 17 and 31: an EPI matrix of 496 or 310
    costs it several times what 512 and 320 do.  Our own library, by the
    largest prime, little more."""
    ours = _host.shipped(4, "built-in")
    for n, near in ((496, 512), (310, 320), (136, 128)):
        a, b = (_host.Trip(lines=((1e6, k, 0),)) for k in (n, near))
        assert took(a) > 2 * took(b)
        assert took(a, ours) < 2 * took(b, ours)


def test_products_that_do_not_fill_a_register():
    """In a line kernel three coefficients cost nearly what four do; where
    registers are narrow, they fill them as well."""

    def by(rank, m, panels=True):
        trip = _host.Trip(mixed=1e6 * rank**2, rank=rank, panels=panels)
        return took(trip, m, paired=1.0, mixed=1.0)

    # The shipped model follows the host architecture (narrow on Arm).
    # Exercise both register widths regardless of the machine running the test.
    wide, narrow = (FOUR._replace(wide=w) for w in (True, False))
    assert by(3, wide) == pytest.approx(by(4, wide), rel=0.05)
    assert by(3, narrow) == pytest.approx(9 / 16 * by(4, narrow))
    for m in (wide, narrow):
        assert by(3, m, panels=False) == pytest.approx(9 / 16 * by(4, m, panels=False))


def test_pages_are_new_where_malloc_gives_them_back():
    mib = 2.0**20

    def cleared(*sizes):
        return took(_host.Trip(regions=0, filled=sizes), fresh=1.0) * FOUR.fresh

    assert cleared(20 * mib, 30 * mib) == 0
    assert cleared(40 * mib, 20 * mib) == pytest.approx(40 * mib)
    assert cleared(24 * mib, 24 * mib, 24 * mib) == pytest.approx(72 * mib)
    # Compiled code keeps 256 MiB of its own, in blocks.
    for sizes, new in (((100, 100), 0), ((100, 100, 100), 100), ((300,), 300)):
        trip = _host.Trip(regions=0, held=tuple(n * mib for n in sizes))
        assert took(trip, fresh=1.0) == 0
        assert took(trip, huge=1.0) * FOUR.fresh == pytest.approx(new * mib)


def test_coils_in_uneven_groups():
    assert _host.groups(6, 4) == [(1, 4), (1, 2)]
    assert _host.groups(8, 4) == [(2, 4)]
    assert _host.groups(3, 3) == [(1, 3)]


def test_volumes_against_the_slabs_they_would_run_in(monkeypatch):
    """The plain kernel takes a few coils at a time, the line kernel walks them
    itself: compared, and tried, as each would run."""
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    maps = torch.ones(20, 64, 64, 64, dtype=torch.complex64)
    N = mr.Sense(maps, mask=torch.ones(64, 64, 64)).N
    parts = _choices.calls(N)
    assert [n for n, _ in parts] == [2, 1]
    assert [part._factors()[-1].oshape[0] for _, part in parts] == [8, 4]
    # The slabs add up to the whole.
    x = torch.randn(64, 64, 64, dtype=torch.complex64)
    whole = N(x)
    assert (sum(n * part(x) for n, part in parts) - whole).norm() < 1e-5 * whole.norm()
    # Few coils: all of them at once.
    few = mr.Sense(maps[:3], mask=torch.ones(64, 64, 64)).N
    assert _choices.calls(few) == [(1, few)]


@pytest.mark.parametrize("covers", [False, True])
def test_a_slab_is_the_same_kernel_as_the_whole(monkeypatch, covers):
    """One mask for a slab and its adjoint, also where it is written out for a while:
    a trial gives the arrays of a slab to the kernel of the whole."""
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    monkeypatch.setattr(_linop.Spread, "LEAST", 1)
    maps = torch.ones(20, 64, 64, 64, dtype=torch.complex64)
    mask = torch.ones(20 if covers else 1, 1, 64, 64)
    C = mr.Coils(maps, (64, 64, 64))
    F = mr.FFT(C.oshape, axes=(-3, -2, -1))
    N = (mr.Sampling(mask if covers else mask[0], C.oshape) @ F @ C).N
    how = {"device": torch.device("cpu"), "dtype": torch.complex64}
    text, weights = _linop.form(N, **how)
    parts = _choices.calls(N)
    assert len(parts) > 1
    for _, part in parts:
        its, given = _linop.form(part, **how)
        assert its == text
        assert len(given) == len(weights) == 2


def test_a_coil_of_several_is_timed_with_its_sum(monkeypatch):
    """Maps made from kernels go a coil at a time.  The line kernels add a coil's image
    as they store it, the library's transform needs a launch more: a trial of the coil
    alone took one for the other, and A^H of 192^3 went from 5.2 to 6.7 ms."""
    maps = torch.randn(3, 8, 8, 8, dtype=torch.complex64)
    A = mr.Sense(maps, mask=torch.ones(8, 8, 8)).H
    y = torch.randn(A.ishape, dtype=torch.complex64)
    want, seen = A(y), []
    chosen = _stream.choose(_stream.find_split(A), HOST)
    alone = dataclasses.replace(chosen, slab=1, slabs=3)

    def one(op, x, out=None, spend=False, add=False):
        seen.append(op.__dict__.get("_added"))
        return _apply._run(op, x, out=out, spend=spend, add=add)

    A = mr.Sense(maps, mask=torch.ones(8, 8, 8)).H
    monkeypatch.setattr(_stream, "choose", lambda *a, **k: alone)
    got = _stream.run(A, y, one)
    assert (got - want).norm() < 1e-6 * want.norm()
    assert seen == [True] * 3


@pytest.mark.parametrize("adds", [False, True])
def test_a_trial_adds_as_the_call_does(adds):
    """Whether the kernel can add or not, the array gets the image once a run."""
    x, there = torch.ones(4), []

    class Launch:
        def run(self, x, out, spend, add):
            there.append((out is not None, add))
            return out.add_(x) if adds and add else x.clone()

    sum_ = torch.zeros(4)
    for times in (1, 2):
        _apply._onto(Launch(), x, sum_)
        assert torch.equal(sum_, times * x)
    _apply._onto(Launch(), x, None)
    assert there == [(True, True)] * 2 + [(False, False)]


def test_a_sum_is_a_choice_of_its_own(tmp_path, monkeypatch):
    """What was remembered of a coil alone does not decide for one that is added."""
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "w.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    cases = []

    def pick(what, case, *args, **kwargs):
        cases.append(case)
        return "plain"

    monkeypatch.setattr(_choices, "pick", pick)
    op = _product_of_lines((32, 32, 32), 1)
    for added in (False, True):
        _choices.kernel_of(op, "form", None, HOST, ("plain",), added)
    assert cases[1] == (*cases[0], "added")


def test_what_a_processor_goes_over(monkeypatch):
    """The plain kernel leaves the volumes of all images between its passes, a
    line kernel with an image for each thread only what a thread has at hand."""
    op = _choices._items(8, 6, 1, (256, 256), False, HOST, _choices._spread)
    plain, lines = _host.plain(op, 4), _host.lines(op, 4)
    points = 8 * 6 * 256 * 256
    for trips in (plain, lines):
        done = sum(p for t in trips for p, _, _ in t.lines)
        assert done == 4 * points  # two axes, there and back
    near = 8 * _host.OWN
    far = [sum(b for t in ts for b, d in t.moved if d > near) for ts in (plain, lines)]
    assert far[1] < 0.2 * far[0]
    assert sum(t.pieces for t in lines if t.lines) == 6
    # One image for four threads: the line kernel hands it to the plain one,
    # and there is nothing to choose or to time.
    one = _choices._items(1, 1, 1, (256, 256), False, HOST, _choices._spread)
    assert _host.lines(one, 4) == _host.plain(one, 4)
    # Images beyond a core's cache go a coil a thread as well, into one sum, also
    # where a thread or two have none; a single one is the plain kernel's.
    for coils, apart in ((8, True), (5, True), (2, True), (1, False)):
        large = _choices._items(coils, 1, 4, (512, 512), False, HOST, _choices._spread)
        assert (_host.lines(large, 4) != _host.plain(large, 4)) == apart
        assert not apart or len(_host.lines(large, 4)) == 1
    never = lambda: pytest.fail("not to be tried")  # noqa: E731
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    assert _choices.kernel_of(one, "form", never, HOST, ("plain", "lines")) == "plain"


def test_close_ways_are_tried_and_remembered(tmp_path, monkeypatch):
    now = [0.0]  # a clock of its own: a busy machine may sleep longer than asked

    def way(seconds):
        def run():
            now[0] += seconds

        return run

    clock = types.SimpleNamespace(perf_counter=lambda: now[0])
    monkeypatch.setattr(_choices, "time", clock)
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "w.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    ways = {"a": way(4e-3), "b": way(1e-3)}

    def pick(costs, runs=lambda: ways, case=(1,)):
        return _choices.pick("test", case, costs, runs, HOST)

    never = lambda: pytest.fail("not to be tried")  # noqa: E731
    # Far apart: the formula is enough.  Close: they run, and the formula's
    # favourite loses.
    assert pick({"a": 0.1, "b": 0.3}, never) == "a"
    back = []
    monkeypatch.setattr(_runtime, "release_scratch", back.append)
    assert pick({"a": 0.1, "b": 0.11}) == "b"
    assert set(back) == {HOST} and len(back) > 1  # what each one tried would keep
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    assert pick({"a": 0.1, "b": 0.11}, never) == "b"
    (entry,) = json.loads((tmp_path / "w.json").read_text())["winners"].values()
    assert entry["pick"] == "b" and entry["ms"]["a"] > entry["ms"]["b"] > 0.9
    # Another case, and a trial that would take minutes.
    assert pick({"a": 50.0, "b": 51.0}, never, case=(2,)) == "a"
    # Off: nothing is read, tried or written.
    _wisdom.use(False)
    assert pick({"a": 0.1, "b": 0.11}, never) == "a"


def test_a_trial_on_a_card_counts_what_the_host_does_before_a_launch(monkeypatch):
    """Milliseconds of a plane on an A40: the kernels keep the card busy for as long as
    the passes, and the host for longer, which calls in a queue do not show."""
    now = {"host": 0.0, "card": 0.0}

    def way(host, card):
        def run():
            now["host"] += 1e-3 * host
            now["card"] = max(now["card"], now["host"]) + 1e-3 * card

        return run

    def wait(device=None):
        now["host"] = max(now.values())

    clock = types.SimpleNamespace(perf_counter=lambda: now["host"])
    monkeypatch.setattr(_choices, "time", clock)
    monkeypatch.setattr(torch.cuda, "synchronize", wait)
    monkeypatch.setattr(_choices, "_give_back", lambda device: 0)
    ways = {"kernels": way(0.066, 0.198), "passes": way(0.039, 0.201)}
    card, patience = torch.device("cuda", 0), lambda: 0.0
    queued = {n: 1e3 * _choices._best(w, card, least=0.02) for n, w in ways.items()}
    took, _ = _choices._in_turns(ways, list(ways), card, patience)
    assert queued["kernels"] < queued["passes"]
    assert took["passes"] < took["kernels"]
    # One that keeps the card busy for less is still the faster one.
    ways["kernels"] = way(0.066, 0.150)
    took, _ = _choices._in_turns(ways, list(ways), card, patience)
    assert took["kernels"] < took["passes"]


def test_calls_behind_others_are_timed_by_the_card(monkeypatch):
    """Milliseconds of A^H of a motion shot on an A40: the kernels are faster on the
    card, the host takes long before their first launch, and few calls are timed."""
    now = {"host": 0.0, "card": 0.0}

    def way(first, card):
        def run():
            idle = now["host"] >= now["card"]
            now["host"] += 1e-3 * (first if idle else 0.02)
            now["card"] = max(now["card"], now["host"]) + 1e-3 * card

        return run

    def wait(*_):
        now["host"] = max(now.values())

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self, stream):
            self.at = max(now.values())

        synchronize = wait

        def elapsed_time(self, other):
            return 1e3 * (other.at - self.at)

    clock = types.SimpleNamespace(perf_counter=lambda: now["host"])
    monkeypatch.setattr(_choices, "time", clock)
    monkeypatch.setattr(torch.cuda, "synchronize", wait)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: None)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(_choices, "_give_back", lambda device: 0)
    ways = {"kernels": way(0.3, 2.36), "passes": way(0.02, 2.41)}
    card, patience = torch.device("cuda", 0), lambda: 0.0
    alone, _ = _choices._in_turns(ways, list(ways), card, patience)
    assert alone["passes"] < alone["kernels"]
    took, _ = _choices._in_turns(ways, list(ways), card, patience, behind=True)
    assert took == pytest.approx({"kernels": 2.36, "passes": 2.41})


def test_one_late_call_does_not_lose_the_fastest_of_many(monkeypatch):
    """Of many ways each gets a short first look.  Here the call that it times is late
    for the fastest: 0.45 ms for 0.15 on an A40, once in two starts."""
    now, calls = [0.0], {}

    def way(name, ms, late=0.0):
        def run():
            calls[name] = calls.get(name, 0) + 1
            now[0] += 1e-3 * (ms + (late if calls[name] == 3 else 0.0))

        return run

    clock = types.SimpleNamespace(perf_counter=lambda: now[0])
    monkeypatch.setattr(_choices, "time", clock)
    monkeypatch.setattr(_choices, "_give_back", lambda device: 0)
    ways = {str(n): way(str(n), 0.2 + 0.01 * n) for n in range(_choices.MANY + 1)}
    ways["best"] = way("best", 0.15, late=0.3)
    took, timed = _choices._in_turns(ways, list(ways), HOST, lambda: 0.0)
    assert min(took, key=took.get) == "best" and "best" in timed


def test_a_card_times_the_best_of_two_manners_and_the_way_by_the_rules():
    costs = {"a / planes 1": 9.0, "a / planes 4": 3.0, "b / planes 4": 4.0}
    costs |= {"b / launches 2": 6.0, "b / images": 7.0}
    lead = ["a / planes 1", "a / planes 4", "b / launches 2"]
    assert _choices.leading(costs) == lead
    assert _choices.leading({"a / planes 1": 1.0, "a / planes 4": 2.0}) == lead[:1]


def test_a_card_times_two_plans_that_the_others_do_not_have():
    # One plan has the four best places by the formula: the next two are timed too,
    # once each.  The same passes of another form of the operator are no other plan.
    costs = {f"short: a / launches {n}": 1.0 + 0.1 * n for n in (1, 2, 4)}
    costs |= {
        "given: a / images": 1.5,
        "given: b / images": 1.6,
        "short: c / images": 2,
        "short: d / images": 3,
    }
    lead = ["short: a / launches 1", "given: a / images", "given: b / images"]
    lead.append("short: c / images")
    assert _choices.leading({**costs, "short: b / launches 1": 1.7}) == [
        lead[0],
        "short: a / launches 2",
        *lead[1:],
    ]


def test_a_way_more_costs_no_faster_one_its_trial():
    # GPT's example (issue 412), in milliseconds: four ways are cheap together, and a
    # slow one more made them dear, so that only the nearest two were left.
    few = {"a": 2e-3, "b": 2.38e-3, "c": 3.74e-3, "d": 3.85e-3}
    assert _choices.near(few) == list(few)
    assert _choices.near({**few, "e": 9e-3}) == list(few)
    g = torch.Generator().manual_seed(7)
    for _ in range(300):
        size = 10.0 ** float(torch.rand((), generator=g) * 5 - 5)
        many = torch.rand(int(torch.randint(1, 8, (), generator=g)), generator=g)
        costs = {str(k): size * (0.2 + float(v)) for k, v in enumerate(many)}
        slow = 10 * max(costs.values()) * float(torch.rand((), generator=g))
        slow = max(slow, max(costs.values()))
        alone, more = _choices.near(costs), _choices.near({**costs, "slow": slow})
        assert more[: len(alone)] == alone


def test_many_ways_are_looked_at_once_and_the_near_ones_again(tmp_path, monkeypatch):
    """And a trial that takes longer than the formula said ends with what it has."""
    now = [0.0]  # a clock of its own: a busy machine must not decide
    monkeypatch.setattr(_choices.time, "perf_counter", lambda: now[0])
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "w.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    seconds = {n: 1e-3 * (12 - k) for k, n in enumerate("abcdefghij")}
    ran = collections.Counter()

    def way(n):
        ran[n] += 1
        now[0] += seconds[n]

    def pick(case):
        ran.clear()
        costs, told = dict.fromkeys(seconds, 1e-4), {}
        runs = {n: functools.partial(way, n) for n in seconds}
        found = _choices.pick("many", case, costs, lambda: runs, HOST, told=told)
        return found, told

    found, told = pick(1)
    assert found == "j" and told["decision"] == "trial"
    assert len(told["trial_ms"]) == 10 and ran["j"] > ran["a"]
    origin = told["origin"]
    assert len(origin["trial_id"]) == 32
    entry = _wisdom.get("winners", origin["wisdom_key"])
    assert entry["trial_id"] == origin["trial_id"]
    assert origin["libraries"] == _runtime.identity("cpu")
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    assert pick(1) == ("j", {"decision": "wisdom", "origin": origin}) and not ran
    _wisdom.forget()
    again = pick(1)[1]["origin"]
    assert again["wisdom_key"] == origin["wisdom_key"]
    assert again["trial_id"] != origin["trial_id"]
    monkeypatch.setattr(_choices, "PATIENCE", 1e-3)
    found, told = pick(2)
    assert found == "b" and set(ran) == {"a", "b"}


def test_pass_finalists_survive_screen_and_reload(tmp_path, monkeypatch):
    file = tmp_path / "wisdom.json"
    monkeypatch.setenv("MRLANG_WISDOM", str(file))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    monkeypatch.setattr(_choices, "near", list)
    monkeypatch.setattr(_choices, "MANY", 2)
    # x is predicted but cannot be bound. It must leave the shortlist.
    costs = dict.fromkeys("zxba", 0.001)
    times = dict(z=4, b=3, a=5)

    def best(name, device, least, **kwargs):
        # The loser of the screen looks fastest in the combined table.
        return (times[name] if not least else times[name] + 4) / 1000

    monkeypatch.setattr(_choices, "_best", best)
    told = {}

    def choose():
        return _choices.pick(
            "passes",
            ("screen",),
            costs,
            lambda: {n: n for n in times},
            HOST,
            held=dict.fromkeys(costs, 1024),
            told=told,
        )

    assert choose() == "b"
    assert told["shortlist"] == list("zba")
    assert told["preliminary_ms"] == times
    assert told["finalists"] == ["b", "z"]
    assert told["trial_ms"] == dict(z=8, b=7, a=5)
    entry = json.loads(file.read_text())["winners"][told["origin"]["wisdom_key"]]
    for k in ("shortlist", "preliminary_ms", "finalists"):
        assert entry[k] == told[k]
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    assert choose() == "b"
    assert told["decision"] == "wisdom"
    assert not told.keys() & {"shortlist", "trial_ms", "preliminary_ms", "finalists"}


def test_trial_deadline_stops_inside_final_round(monkeypatch):
    monkeypatch.setattr(_choices, "near", list)
    monkeypatch.setattr(_choices, "_best", lambda name, device, **kwargs: 0.004)
    # First five calls to spent() cover four screen checks and one final check.
    clock = iter([0.0] * 4 + [10.0])
    names = list("edcba")
    preliminary = {}
    took, timed = _choices._in_turns(
        dict.fromkeys(names), names, HOST, lambda: next(clock), preliminary=preliminary
    )
    assert list(preliminary) == list(took) == names
    assert timed == names[:2]


def test_pass_trial_origin_survives_reload(tmp_path, monkeypatch):
    file = tmp_path / "wisdom.json"
    monkeypatch.setenv("MRLANG_WISDOM", str(file))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    monkeypatch.setattr(_choices, "near", list)
    monkeypatch.setattr(
        _choices, "processor", lambda: _host.shipped(1, _runtime.fft_library())
    )
    maps = torch.randn(4, 16, 16, 16, dtype=torch.complex64)
    mask = torch.rand(16, 16, 16)

    def report():
        return _composed.told(mr.Sense(maps, mask=mask).N, HOST)

    def timings(ways, close, *args):
        return {name: 1.0 + i for i, name in enumerate(close)}, close

    monkeypatch.setattr(_choices, "_in_turns", timings)
    cold = report()
    assert cold["trial_ms"] and cold["origin"]["trial_id"]
    assert set(cold["trial_ms"]) <= set(cold["shortlist"])
    assert cold["finalists"] == cold["shortlist"]
    assert cold["preliminary_ms"] == {}
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    pick = _choices.pick

    def others(name, *args, **kwargs):
        # The one kernel beside the passes has a choice of its own.
        assert name != "passes", "retried"
        return pick(name, *args, **kwargs)

    monkeypatch.setattr(_choices, "pick", others)
    warm = report()
    assert warm["decision"] == "wisdom" and warm["trial_ms"] == {}
    assert warm["origin"] == cold["origin"]
    assert warm["shortlist"] is None
    assert warm["preliminary_ms"] is warm["finalists"] is None
    assert warm["selected"] == cold["selected"]
    key = warm["origin"]["wisdom_key"]
    saved = json.loads(file.read_text())
    del saved["winners"][key]["trial_id"]
    del saved["winners"][key]["libraries"]
    file.write_text(json.dumps(saved))
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    assert report()["origin"] == {
        "wisdom_key": key,
        "trial_id": None,
        "libraries": None,
    }


def test_a_leaner_way_is_worth_a_little_time(monkeypatch):
    held = {"plain": 384 << 20, "lines": 64 << 20}

    def pick(plain, lines, held=held):
        costs = {"plain": plain, "lines": lines}
        return _choices.pick("test", (), costs, None, HOST, held=held)

    assert pick(1.0, 1.04) == "lines"
    assert pick(1.0, 1.06) == "plain"
    assert pick(1.0, 1.04, None) == "plain"
    # Not for the few bytes a small one takes; and never the other way round.
    assert pick(1.0, 1.04, {"plain": 24 << 20, "lines": 0}) == "plain"
    assert pick(1.04, 1.0) == "lines"
    # Volumes go by what each way holds, flat images by their time alone.
    seen = []
    monkeypatch.setattr(_choices, "pick", lambda *a, held=None: seen.append(held))
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    for op in (cartesian(8, 32, 32, 32), cartesian(8, 256, 256)):
        _choices.kernel_of(op, "form", None, HOST)
    assert seen == [{"lines": 8 * 32**3, "plain": 8 * 8 * 32**3}, None]


def test_wisdom_by_hand(tmp_path, monkeypatch):
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "mine.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    _wisdom.put("winners", "k", {"pick": "x", "what": "this", "ms": {"x": 1.0}})
    assert "this: x" in mr.wisdom.table()
    given = mr.wisdom.save(tmp_path / "given.json")
    mr.wisdom.forget()
    assert not (tmp_path / "mine.json").exists()
    assert _wisdom.get("winners", "k") is None
    assert mr.wisdom.load(given) == 1
    assert _wisdom.get("winners", "k")["pick"] == "x"
    # A damaged file, one of another format and a missing one.
    (tmp_path / "mine.json").write_text('{"format": 1, "winners": {"k"')
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    assert _wisdom.get("winners", "k") is None
    (tmp_path / "mine.json").write_text('{"format": 99, "winners": {"k": {}}}')
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    assert _wisdom.get("winners", "k") is None
    with pytest.raises(FileNotFoundError):
        mr.wisdom.load(tmp_path / "none.json")


def test_processes_write_one_file(tmp_path):
    """Several at once, as the ranks of ``mr.distribute``: nothing is lost."""
    file = tmp_path / "w.json"
    code = (
        "import sys; from mrlang import _wisdom as w\n"
        "for i in range(8): w.put('winners', f'{sys.argv[1]}.{i}', {'pick': 'x'})"
    )
    paths = [str(pathlib.Path(mr.__file__).parents[1]), os.environ.get("PYTHONPATH")]
    env = {
        **os.environ,
        "MRLANG_WISDOM": str(file),
        "PYTHONPATH": os.pathsep.join(p for p in paths if p),
    }
    running = [
        subprocess.Popen([sys.executable, "-c", code, str(k)], env=env)
        for k in range(3)
    ]
    assert [p.wait() for p in running] == [0, 0, 0]
    assert len(json.loads(file.read_text())["winners"]) == 24
    assert os.listdir(tmp_path) == ["w.json"]


def test_an_entry_waits_for_a_file_that_is_held(tmp_path, monkeypatch):
    """By another process, for longer than one waits for it."""
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "w.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    held = tmp_path / "w.json.lock"
    held.touch()
    _wisdom.put("winners", "k", {"pick": "x"})
    assert not (tmp_path / "w.json").exists()
    held.unlink()
    _wisdom.put("winners", "l", {"pick": "y"})
    assert set(json.loads((tmp_path / "w.json").read_text())["winners"]) == {"k", "l"}
    assert not _wisdom._OWED


def test_a_folder_that_cannot_be_written(tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "file" / "w.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    _wisdom.put("winners", "k", {"pick": "x"})
    assert _wisdom.get("winners", "k")["pick"] == "x"  # for this process


def test_both_kernels_of_an_operator_agree(monkeypatch):
    """The choice is one of speed: the answer is the same."""
    g = torch.Generator().manual_seed(4)
    n, frames = (32, 48), 6
    maps = torch.randn(3, *n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(frames, *n, generator=g) < 0.4).float()
    x = torch.randn(frames, *n, dtype=torch.complex64, generator=g)
    found = []
    for asked in ("0", "1"):
        monkeypatch.setenv("MRLANG_LINES", asked)
        found.append(mr.Sense(maps, mask=mask, basis=(None,)).N(x))
    assert (found[0] - found[1]).norm() < 1e-6 * found[0].norm()


def test_a_scaled_normal_of_coefficients_runs():
    """The number in front is a step of its own, not part of the kernel."""
    g = torch.Generator().manual_seed(5)
    traj = 32 * torch.rand(8, 1, 64, 2, generator=g) - 16
    basis = torch.linalg.qr(torch.randn(8, 3, generator=g))[0].mT.contiguous()
    N = mr.NUFFT(traj, (2, 3, 32, 32), basis=basis).N
    x = torch.randn(N.ishape, dtype=torch.complex64, generator=g)
    wanted = 0.5 * N(x)
    assert ((0.5 * N)(x) - wanted).norm() < 1e-6 * wanted.norm()


def _gridded(coils, rank, shape, places=None, kept=None):
    """The normal operator of samples on the grid with a basis, its matrix
    kept where they lie; shapes only."""
    from mrlang._linop import _Compose, keep_places

    full = (coils, rank, *shape)
    F = mr.FFT(full, axes=(2, 3, 4), centred=True)
    if places is None:
        near = torch.rand(shape, generator=torch.Generator().manual_seed(0)) < 0.3
        T = torch.zeros((), dtype=torch.bfloat16).expand(rank * (rank + 1) // 2, *shape)
        weights, places = keep_places(T, near)
    else:
        kept = int(places.max()) + 1 if kept is None else kept
        weights = torch.zeros(()).expand(rank * (rank + 1) // 2, kept)
    K = mr.Mix(weights, full, axis=1, packed=True, places=places)
    maps = torch.ones((), dtype=torch.complex64).expand(coils, 1, *shape)
    C = mr.Coils(maps, (rank, *shape))
    return _Compose([C.H, F.H, K, F, C])


@pytest.mark.parametrize(
    "n, coils, timed",
    [(192, 8, (54.78, 61.76, 83.26)), (256, 6, (87.09, 108.86, 150.01))],
)
def test_the_library_transform_with_the_rest_inside_it(n, coils, timed):
    """On a card, gridded samples with a basis: two transforms for a coil and a
    coefficient, and nothing between them but the matrix where samples lie.
    Timed on the A40 at 8789f1d0, ms by lines, callbacks and plain kernels; the line
    kernels have become the fastest."""
    m = _choices._reached(_choices.MACHINES["NVIDIA A40"], "cuda")
    shape = (n,) * 3
    places = torch.zeros((), dtype=torch.int32).expand(shape)
    op = _gridded(1, 4, shape, places, kept=round(0.393 * n**3))
    took = {
        way: 1e3 * coils * _choices.seconds(getattr(_counts, way)(op), m)
        for way in ("lines", "callbacks", "plain")
    }
    assert sorted(took, key=took.get) == list(took)
    assert list(took.values()) == pytest.approx(timed, rel=0.2)


def test_what_runs_inside_the_library_transform(monkeypatch):
    """Two samples that share an entry of the matrix would share one of the
    gathered spectrum.  Those of a readout may: the transforms along it cancel,
    and every point of the readout keeps spectra of its own."""
    shape = (4, 6, 8)
    own = torch.arange(4 * 6 * 8, dtype=torch.int32).reshape(shape)
    own = torch.where(own % 3 == 0, own // 3, -1)
    shared = torch.where(own >= 0, own // 2, own)
    readouts = torch.arange(4 * 6, dtype=torch.int32).reshape(4, 6, 1)
    readouts = readouts.expand(shape).contiguous()
    how = [_choices.inside(_gridded(2, 2, shape, t)) for t in (own, shared, readouts)]
    assert how == [0, None, 1]
    # A pattern given in full is found to be one of whole readouts.
    monkeypatch.setattr(_choices, "ALWAYS_PLANES", True)
    n = (8, 8, 8)
    F = FFT((2, *n), axes=(1, 2, 3))
    for last, alone in ((1, 1), (8, 0)):
        mask = torch.rand(8, 8, last, generator=torch.Generator().manual_seed(1)) < 0.4
        S = Sampling(mask.float().expand(n).contiguous(), (2, *n))
        op = _Compose([F.H, S.H, S, F])
        assert _choices.inside(op) == alone
        passes = [p for p in _counts.callbacks(op) if p.library]
        assert len(passes) == (4 if alone else 6)


@pytest.mark.parametrize("planes", [0, 1, 2])
def test_callback_plane_switch_preserves_legality(monkeypatch, planes):
    """A full transform cannot gather the same packed entry for every point
    of a readout. Disabling plane callbacks must not enable that transform."""
    monkeypatch.setattr(_choices, "PLANES", planes)
    monkeypatch.setattr(_choices, "ALWAYS_PLANES", True)
    shape = (4, 6, 74)
    own = torch.arange(math.prod(shape), dtype=torch.int32).reshape(shape)
    own = torch.where(own % 3 == 0, own // 3, -1)
    shared = torch.where(own >= 0, own // 2, own)
    rows = torch.arange(math.prod(shape[:-1]), dtype=torch.int32).reshape(
        *shape[:-1], 1
    )
    readouts = rows.expand(shape).contiguous()
    for table, expected in ((own, 0), (shared, None), (readouts, planes or None)):
        assert _choices.inside(_gridded(1, 6, shape, table)) == expected

    # Both modes are legal for an unpacked pattern constant along the readout.
    F = FFT((1, *shape), axes=(1, 2, 3))
    S = Sampling(torch.ones(shape), F.ishape)
    assert _choices.inside(_Compose([F.H, S.H, S, F])) == planes


def test_slices_in_the_cards_cache_as_timed():
    """A40, 8789f1d0, ms: passes and planes, all coils in one call
    (bench/plane_in_cache), none of them among the timings the formula is fitted to.
    It tells the passes a fifth to a third too fast; slices take them only where planes
    do not fit."""
    raw = _choices.MACHINES["NVIDIA A40"]
    m = _choices._reached(raw, "cuda")
    timed = {
        (8, 256, 256): (19.3, 10.8),
        (8, 192, 192): (8.55, 4.41),
        (32, 256, 256): (76.5, 42.6),
        (8, 256, 128): (4.74, 2.06),
        (8, 512, 64): (2.28, 1.63),
        (8, 64, 384): (12.4, 8.32),
        (8, 20, 384): (3.44, 2.37),
        (8, 20, 512): (5.94, 5.16),
    }
    for (coils, items, n), (passes, planes) in timed.items():
        op = cartesian(coils, items, n, n, over=2)
        many = _counts.lines(op)
        (one,) = _counts.lines(op, int(raw.processors))
        assert len(many) == 3 and one.meanwhile
        assert 0.67 < 1e3 * _choices.seconds(many, m) / passes < 1
        assert abs(1e3 * _choices.seconds([one], m) / planes - 1) < 0.25
        ways, numbers = ("plain", "lines", "callbacks"), _choices._numbers(m)
        counted = _counts.counted(op)
        took = {w: counted.on_card(_counts.way(op, w), numbers) for w in ways}
        assert min(took, key=took.get) == "lines"


def test_readouts_turned_in_front_of_their_planes_are_counted():
    """runtime/cuda/lines/columns.cuh, `columned_ahead`: image and maps are read and
    written once more each, and no coil's volume is moved at all."""
    coils, n = 8, (256, 256, 256)
    for storage, item in ((None, 8), (torch.bfloat16, 4)):
        C = Coils(_choices._spread((coils, *n), torch.complex64, "cpu"), n, storage)
        F = FFT(C.oshape, axes=(1, 2), centred=False)
        w = _choices._spread((*n[:2], 1), torch.float32, "cpu")
        op = _Compose([C.H, F.H, _layout._Lines(w, C.oshape), F, C])
        assert len(_counts.lines(op)) == 3
        turns, planes = _counts.lines(op, 84)
        points, maps = math.prod(n), item * coils * math.prod(n)
        assert planes.meanwhile and not turns.work
        assert turns.moved == 4 * 8 * points + 2 * maps
        assert 0 <= planes.moved - (2 * 8 * points + maps) < 2**20
        # Too few slices for that many processors: the passes.
        assert len(_counts.lines(op, 50000)) == 3


@pytest.mark.parametrize(
    "shape, coils, planes, passes",
    [  # ms on an A40 (bench/thin.py)
        ((16, 256, 256), 8, 2.44, 1.34),
        ((24, 256, 256), 8, 5.38, 1.98),
        ((40, 256, 256), 32, 24.46, 12.54),
        ((96, 256, 256), 8, 8.70, 7.39),
        ((40, 128, 256), 8, 2.77, 1.63),
        ((64, 256, 256), 8, 4.42, 5.00),
        ((64, 192, 192), 32, 8.94, 12.15),
        ((192, 192, 192), 8, 7.4, 10.3),
    ],
)
def test_planes_of_few_slices_go_by_passes(shape, coils, planes, passes):
    """planes.h, ``pays``, which the kernel asks as well."""
    C = Coils(_choices._spread((coils, *shape), torch.complex64, "cpu"), shape)
    F = FFT(C.oshape, axes=(1, 2), centred=False)
    w = _choices._spread((*shape[:2], 1), torch.float32, "cpu")
    op = _Compose([C.H, F.H, _layout._Lines(w, C.oshape), F, C])
    assert (len(_counts.lines(op, 84)) == 2) == (planes < passes)


def test_all_coils_of_a_few_places_are_counted():
    """runtime/cuda/lines/strips.cuh: with a basis the image is read once for all coils
    and the answer written once, and a map once for all coefficients."""
    coils, rank, n = 8, 4, (192, 192, 192)
    shape = (coils, rank, *n)
    C = Coils(_choices._spread((coils, 1, *n), torch.complex64, "cpu"), shape[1:])
    F = FFT(shape, axes=(2, 3), centred=False)
    w = _choices._spread((rank * (rank + 1) // 2, *n[:2], 1), torch.float32, "cpu")
    op = _Compose([C.H, F.H, _layout._LineMix(w, shape), F, C])
    apart, together = _counts.lines(op), _counts.lines(op, 84)
    voxels = rank * math.prod(n)
    assert [round(p.moved / voxels) for p in apart] == [192, 160, 192]
    assert [round(p.moved / voxels) for p in together] == [88, 160, 88]
    assert [p.calls for p in together] == [8, 8, 8]


def test_a_kernel_that_keeps_one_volume_is_given_every_coil(monkeypatch):
    """Inside the library's transform the coils and coefficients take turns
    in one volume: the planner neither cuts them into slabs nor counts
    theirs.  Where the card has room for the plain kernel's volumes the two are
    compared; where it has not, there is no choice."""
    from mrlang import _runtime, _stream

    n, coils, rank = 128, 6, 4
    op = _gridded(coils, rank, (n,) * 3)
    device = torch.device("cuda", 0)
    split = _stream.find_split(op)
    assert split.count == coils and split.summed
    volume = 8 * n**3
    monkeypatch.setattr(_stream, "_here", lambda take, w: w)
    monkeypatch.setattr(_stream, "_device", lambda d: device)
    monkeypatch.setattr(_runtime, "release_scratch", lambda device=None: 0)
    monkeypatch.setattr(type(split), "weights", [])
    monkeypatch.setattr(_stream, "_in_one", lambda split, device: True)
    monkeypatch.setattr(_stream, "free_memory", lambda _: 20 * volume)
    choice = _stream.choose(split, device, lock=False)
    assert choice.slab == coils and choice.slabs == 1
    # Its own volume, cuFFT's, and a third of four coefficients' spectra.
    assert 3 * volume < choice.working < 3.5 * volume
    m = _choices._reached(_choices.MACHINES["NVIDIA A40"], "cuda")
    monkeypatch.setattr(_choices, "machine", lambda _: m)
    monkeypatch.setattr(_choices, "name", lambda _: "a card")
    ways = ("plain", "callbacks")
    trials = []

    def runs():
        trials.append(1)

    for room in (20, 40, 1000):
        monkeypatch.setattr(_stream, "available", lambda _, r=room: r * volume)
        assert _choices.kernel_of(op, "form", runs, device, ways) == "callbacks"
    assert not trials or _wisdom.on()


def _product_of_lines(shape, coils=8):
    """A normal operator on the grid: what a card's planner counts, and no arrays."""
    items, spatial = (1, shape) if len(set(shape)) == 1 else (shape[0], shape[1:])
    of = coils, items, 1, spatial, False, torch.device("cpu"), _choices._spread
    return _choices._items(*of)


@pytest.mark.parametrize(
    "shape, plain, called",
    [((40, 255, 255), 8.2, 11.1), ((225,) * 3, 36.8, 24.6), ((135,) * 3, 7.72, 5.1)],
)
def test_a_callback_at_an_awkward_length_has_its_price(shape, plain, called):
    """A40, 8 coils, ms.  The plain kernels read phases at odd lengths, which the
    formula leaves out, so they are told up to a third too fast."""
    m = _choices._numbers(_choices._reached(_choices.MACHINES["NVIDIA A40"], "cuda"))
    op = _product_of_lines(shape)
    ways = ("plain", "callbacks")
    told = [1e3 * _counts.counted(op).on_card(_counts.way(op, w), m) for w in ways]
    assert (told[0] < told[1]) == (plain < called)
    assert 0.65 * plain < told[0] < 1.05 * plain
    assert told[1] == pytest.approx(called, rel=0.2)


@pytest.mark.parametrize("n, way", [(255, "plain"), (225, "callbacks")])
def test_a_budget_leaves_the_plain_kernel_a_coil_at_a_time(monkeypatch, n, way):
    """Eight coils at once are more than the room, but the planner runs that kernel in
    slabs.  A40, 255^3 in 512 MiB, CG: 359 ms with it, 479 inside the library."""
    m = _choices._reached(_choices.MACHINES["NVIDIA A40"], "cuda")
    monkeypatch.setattr(_choices, "machine", lambda _: m)
    monkeypatch.setattr(_choices, "name", lambda _: "a card")
    op, volume, device = _product_of_lines((n,) * 3), 8 * n**3, torch.device("cuda")
    assert [k for k, _ in _choices.calls(op, 7 * volume)] == [4]

    def chosen(op, room):
        monkeypatch.setattr(_stream, "available", lambda _: room)
        ways = "plain", "callbacks"
        return _choices.kernel_of(op, "form", None, device, ways)

    room = 3 * volume  # two arrays, and as much for the library
    assert chosen(op, room) == way
    assert chosen(_choices.calls(op, room)[0][1], room) == way  # and for each slab
    assert chosen(op, room - 1) == "callbacks"  # not one coil: no candidate


@pytest.mark.parametrize("places, one_pass", [(3, True), (7, False)])
def test_a_regular_pattern_on_a_card_takes_its_kernel(monkeypatch, places, one_pass):
    """Where the library has one, without a trial and whatever the formula says."""
    lines, n = 2 * places, 6
    mask = torch.zeros(1, lines, 1)
    mask[:, ::places] = 1
    N = mr.Sense(torch.ones(4, 1, lines, n, dtype=torch.complex64), mask=mask).N
    monkeypatch.setattr(_cost, "shortened", lambda *a: True)
    op = _lattice.stand_in(N, HOST)
    assert op is not N and _choices._folds(op)
    monkeypatch.setattr(_runtime, "folds", lambda *of: one_pass)
    monkeypatch.setattr(
        _choices, "predicted", lambda op, way, _: {"plain": 1}.get(way, 2)
    )
    monkeypatch.setattr(_stream, "available", lambda _: 1 << 30)
    monkeypatch.setattr(_choices, "name", lambda _: "a card")
    way = _choices.kernel_of(op, "form", None, torch.device("cuda"))
    assert way == ("lines" if one_pass else "plain")


def test_the_kernels_of_parts_are_not_timed_on_more_than_the_passes_hold(monkeypatch):
    """Nor is anything of that size made to compare them with the passes."""
    with _choices.within(8 * 4 - 1):
        assert _choices.example((1, 4), torch.complex64, HOST) is None
    assert _choices.example((1, 4), torch.complex64, HOST).shape == (1, 4)
    limits, plan = [], _apply._plan

    def seen(*of):
        limits.append(_choices._WITHIN.get())
        return plan(*of)

    monkeypatch.setattr(_apply, "_plan", seen)
    op = mr.Sense(
        torch.randn(8, 32, 48, dtype=torch.complex64), mask=torch.ones(32, 48)
    )
    op(torch.randn(op.ishape, dtype=torch.complex64))
    work = _composed.composed(op, HOST).work
    out = math.prod(op.oshape)
    assert 8 * (out + max(work, out)) in limits
    assert _choices._WITHIN.get() is None


def test_one_limit_inside_another_and_after_an_error():
    seen = _choices._WITHIN.get
    with _choices.within(100):
        with _choices.within(200):
            assert seen() == 100
        with _choices.within(None):
            assert seen() == 100
        with pytest.raises(ValueError), _choices.within(50):
            assert seen() == 50
            raise ValueError
        assert seen() == 100
    assert seen() is None


@pytest.mark.parametrize("gaps", [False, True])
def test_a_trial_counts_the_output_and_a_copy_of_a_view(gaps, monkeypatch):
    """What the caller gave costs nothing, a view of it with gaps is copied, and nothing
    is made where there is no room."""
    x = torch.randn(4, 12, dtype=torch.complex64)
    x = x[:, ::2] if gaps else x[:, :6]
    x = x if gaps else x.contiguous()
    token = _choices._LENT.set(x)
    try:
        with _choices.within(100 + gaps * 8 * 24):
            found = _choices.example((4, 6), x.dtype, HOST, 100)
            assert torch.equal(found, x) and found.is_contiguous()
            assert (found.data_ptr() == x.data_ptr()) is not gaps
            for made in ("ones", "empty"):
                monkeypatch.setattr(torch, made, None)
            monkeypatch.setattr(torch.Tensor, "contiguous", None)
            assert _choices.example((4, 6), x.dtype, HOST, 101) is None
            assert _choices.example((6, 4), x.dtype, HOST, 101) is None
    finally:
        _choices._LENT.reset(token)


def test_the_parts_of_parts_are_planned_within_the_limit_too(monkeypatch):
    limits, between = [], _composed._between

    def seen(*of):
        limits.append(_choices._WITHIN.get())
        return between(*of)

    monkeypatch.setattr(_composed, "_between", seen)
    op = mr.Sense(
        torch.randn(4, 16, 24, dtype=torch.complex64), mask=torch.ones(16, 24)
    )
    assert _composed._apart_from(op.N, HOST, 12345) is not None
    assert limits and set(limits) == {12345}


def test_where_no_way_is_within_the_limit_the_one_that_holds_least_runs(monkeypatch):
    op = mr.Sense(
        torch.randn(8, 32, 48, dtype=torch.complex64), mask=torch.ones(32, 48)
    )
    monkeypatch.setattr(_composed, "_apart_from", lambda *of: None)
    monkeypatch.setattr(_stream, "available", lambda device: 4)
    x = torch.randn(op.ishape, dtype=torch.complex64)
    op(x)
    told = op._kept["choice", HOST]
    ways = _composed._every_way(op, HOST, lacking=False).values()
    assert told["decision"] == "memory"
    held = told["candidates"][told["selected"]]["work_bytes"]
    assert held == 8 * min(w.work for w in ways)


def test_a_trial_reads_what_the_caller_gave(tmp_path, monkeypatch):
    """The first call holds no second input: for ``A^H`` the images of all coils."""
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "wisdom.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    monkeypatch.setattr(_choices, "near", list)  # all ways, however far apart
    example, read = _choices.example, []

    def seen(*of):
        read.append(example(*of))
        return read[-1]

    monkeypatch.setattr(_choices, "example", seen)
    maps = torch.randn(4, 32, 48, dtype=torch.complex64)
    A = mr.Sense(maps, mask=torch.rand(32, 48) < 0.4)
    y = torch.randn(A.oshape, dtype=torch.complex64)
    A.H(y)
    assert read and all(x.data_ptr() == y.data_ptr() for x in read)
    assert _choices._LENT.get() is None
    _wisdom.use(False)


def test_what_a_way_tries_for_itself_is_not_its_time(tmp_path, monkeypatch):
    """A first run may hold trials of its own, longer than the patience for all."""
    monkeypatch.setenv("MRLANG_WISDOM", str(tmp_path / "w.json"))
    monkeypatch.setattr(_wisdom, "_ON", None)
    monkeypatch.setattr(_wisdom, "_KNOWN", None)
    monkeypatch.setattr(_choices, "PATIENCE", 0.2)
    now = [0.0]
    monkeypatch.setattr(_choices.time, "perf_counter", lambda: now[0])

    def waits(seconds):
        return lambda: now.__setitem__(0, now[0] + seconds)

    def plans():
        inner = {"x": waits(0.06), "y": waits(0.05)}
        assert (
            _choices.pick("inner", (1,), dict(x=1e-3, y=1.1e-3), lambda: inner, HOST)
            == "y"
        )
        waits(4e-3)()

    ways = {n: waits(3e-3) for n in "acde"} | {"b": plans, "f": waits(1e-3)}
    costs = {n: 1e-3 * (1 + k / 100) for k, n in enumerate("abcdef")}
    told = {}
    assert _choices.pick("outer", (1,), costs, lambda: ways, HOST, told=told) == "f"
    assert set(told["trial_ms"]) == set(costs)
    assert _choices._INNER.get() is None


def test_plans_that_move_twice_the_bytes_are_timed_too(monkeypatch):
    # Bytes moved do not know what stays in a cache: the plan with the most of them may
    # be the fastest, so one way of each is near enough to be timed.
    g = torch.Generator().manual_seed(4)
    n = (64, 128, 128)
    maps = torch.randn(2, *n, dtype=torch.complex64, generator=g)
    lines = (torch.rand(*n[:2], 1, generator=g) < 0.4).float()
    N = mr.Sense(maps, mask=lines.expand(n).contiguous()).N
    asked = []

    def pick(what, case, costs, *rest, **more):
        if what == "passes":
            asked.append(costs)
        return next(iter(costs))

    monkeypatch.setattr(_choices, "tries", lambda: True)
    monkeypatch.setattr(_choices, "pick", pick)
    N(torch.randn(*n, dtype=torch.complex64, generator=g))
    # Of the products that were asked for, the one whose plans lie furthest apart.
    costs = max(asked, key=lambda c: max(c.values()) / next(iter(c.values())))
    first, plans = next(iter(costs.values())), {}
    for name, cost in costs.items():
        plans.setdefault(_choices.plan_of(name), []).append(cost / first)
    assert len(plans) > 3 and max(max(p) for p in plans.values()) > 1.6
    # Through the filter itself, for times that are not cheap and leave patience.
    unit = 0.01 / first
    timed = _choices.near({n: unit * cost for n, cost in costs.items()})
    assert {_choices.plan_of(n) for n in timed} == set(plans)
    assert len(timed) < len(costs)


@pytest.mark.parametrize("over", [False, True])
def test_kernels_that_hold_too_much_to_run_do_not_widen_the_limit(over, monkeypatch):
    A = mr.Sense(
        torch.randn(8, 32, 32, 32, dtype=torch.complex64), mask=torch.ones(32, 32, 32)
    )
    N, shape = A.N, A.ishape
    end = 8 * math.prod(shape)
    parts = _composed._apart_from(N, HOST)[0]
    between = 4 * end if over else end
    monkeypatch.setattr(_composed, "_apart_from", lambda *of: (parts, between))
    monkeypatch.setattr(_choices, "SMALL", 0)
    monkeypatch.setattr(_choices, "tries", lambda: True)
    monkeypatch.setattr(
        _choices, "pick", lambda what, case, costs, *a, **k: [*costs][0]
    )
    monkeypatch.setattr(_stream, "available", lambda device: 1 << 40)
    N(torch.randn(shape, dtype=torch.complex64))
    told = N._kept["choice", HOST]
    ways = {n: way["work_bytes"] for n, way in told["candidates"].items()}
    assert told["rules"][2] == 0 and ways
    assert (max(b for n, b in ways.items() if n != "kernels") == 0) == over


@pytest.mark.parametrize("spends", [False, True])
def test_a_remembered_way_is_held_to_the_memory_that_a_new_choice_is(
    spends, monkeypatch
):
    maps = torch.randn(4, 32, 32, 32, dtype=torch.complex64)
    mask = (torch.rand(32, 32, 32) < 0.4).float()
    x = torch.randn(32, 32, 32, dtype=torch.complex64)
    monkeypatch.setattr(_choices, "tries", lambda: True)
    monkeypatch.setattr(
        _choices, "pick", lambda what, case, costs, *a, **k: [*costs][0]
    )

    def told(room, name=None):
        """The choice with ``room`` bytes, where ``name`` was the winner once."""
        monkeypatch.setattr(_stream, "available", lambda device: room)
        monkeypatch.setattr(
            _choices,
            "remembered",
            lambda *of: (name, {"trial_id": "previous"}) if name else None,
        )
        N = mr.Sense(maps, mask=mask).N
        N._whole, N._spends = True, spends
        _composed.chosen(N, HOST, torch.complex64)
        return N._kept["choice", HOST]

    names = {n for n in told(1 << 40)["candidates"] if n != "kernels"}
    end, refused = 8 * x.numel(), 0
    for room in (4 * end - 4, 4 * end, 6 * end, 8 * end, 16 * end, 1 << 40):
        new = told(room)
        for name in names:
            old = told(room, name)
            if old.get("decision") == "wisdom":
                assert name in new.get("candidates", ()), (name, room / end)
            else:
                refused += 1
                assert "origin" not in old
                assert old["selected"] == new["selected"]
    assert refused


def test_a_way_that_the_limit_holds_back_has_the_kernels_read():
    times, held = {"a": 3.0, "b": 2.0, "c": 1.0}, {"a": 10, "b": 50, "c": 90}
    held_back = functools.partial(_composed._held_back, times, held)
    assert held_back(20, 100) and held_back(20, 60)  # b or c would be let in
    assert not held_back(20, 40)  # there is no room for either
    assert not held_back(50, 60)  # b is within the limit, c is not let in
    assert not held_back(90, 100)
    # Two ways through one plan, the slower by the score in more memory, tell nothing
    # new; another plan does, as the score orders plans less well than ways of one.
    times, held = {"a / launches 1": 1.0, "a / launches 2": 2.0}, {}
    held |= {"a / launches 1": 10, "a / launches 2": 50}
    assert not _composed._held_back(times, held, 20, 100)
    times, held = {**times, "b / launches 1": 3.0}, {**held, "b / launches 1": 60}
    assert _composed._held_back(times, held, 20, 100)
    assert not _composed._held_back(times, held, 20, 55)


def test_a_card_times_the_leanest_way_of_the_best_plan_too():
    costs = {f"a / launches {n}": 1.0 + 0.1 * n for n in (4, 3, 2)}
    costs |= {"a / launches 1": 1.6, "b / images": 1.2}
    held = {f"a / launches {n}": 10 * n for n in (4, 3, 2, 1)} | {"b / images": 5}
    assert "a / launches 1" not in _choices.leading(costs)
    lead = _choices.leading(costs, held)
    assert "a / launches 1" in lead and lead == [n for n in costs if n in lead]
    assert len(lead) == len(_choices.leading(costs)) + 1
    # Where it is among them as it is, nothing is added.
    first = _choices.leading(costs)
    assert _choices.leading(costs, {**held, first[0]: 0}) == first


def test_a_trial_on_a_card_runs_each_way_as_a_call_does(monkeypatch):
    A = mr.Sense(torch.randn(2, 16, 24, dtype=torch.complex64), mask=torch.ones(16, 24))
    x = torch.randn(16, 24, dtype=torch.complex64)
    y, kept = A(x), dict(A._kept)
    ways = _composed.ways(A, HOST, lacking=False)
    went = []
    for name in ("launch_of", "_apply_native"):
        given = getattr(_composed.Composed, name)
        monkeypatch.setattr(
            _composed.Composed,
            name,
            lambda way, *of, given=given, **k: went.append(way) or given(way, *of, **k),
        )
    for way in (*ways.values(), None):
        run = _composed._called(A, HOST, way)
        went.clear()
        for _ in range(2):  # as new, and by what the first run kept
            assert (run(x) - y).norm() < 1e-5 * y.norm()
        assert went if way is not None else True
        assert all(w is way for w in went) or way is None
    assert A._kept.keys() == kept.keys()  # what it keeps is as it was
    assert all(A._kept[k] is kept[k] for k in kept)


def test_what_kernels_work_in_by_themselves_is_read_after_a_run(monkeypatch):
    A = mr.Sense(torch.randn(2, 16, 24, dtype=torch.complex64), mask=torch.ones(16, 24))
    parts = _composed._apart_from(A, HOST)
    kept, ran = [70, 40], []  # the first run may try ways that are not taken
    given = _apply._run
    monkeypatch.setattr(_apply, "_run", lambda *of: ran.append(of) or given(*of))
    monkeypatch.setattr(_choices, "_give_back", lambda device: kept.pop(0))
    assert _composed._own_of(parts, A, HOST) == 40 and len(ran) == 2
    kept += [70, 40]
    takes = iter([[300], [200, 250]])  # of PyTorch's memory, kernel after kernel

    def run(*of):
        for size in next(takes):
            _runtime.room(size, HOST)

    monkeypatch.setattr(_apply, "_run", run)
    assert _composed._own_of(parts, A, HOST) == 40 + 250
    monkeypatch.undo()
    monkeypatch.setattr(_choices, "example", lambda *of: None)  # no room for a trial
    assert _composed._own_of(parts, A, HOST) == 0


def tries_all(monkeypatch, name=_composed.PARTS) -> list[str]:
    """Has every way of a product run in a trial, and ``name`` win where it is one of
    them, else the first.  Gives the names of the last trial."""
    took = []

    def pick(what, case, costs, runs, *_, **__):
        if what != "passes":
            return next(iter(costs))
        for run in runs().values():
            run()
        took[:] = costs
        return name if name in costs else next(iter(costs))

    monkeypatch.setattr(_choices, "pick", pick)
    monkeypatch.setattr(_choices, "tries", lambda: True)
    # Not from the wisdom of a whole run (MRLANG_TEST_WISDOM): then nothing is tried.
    monkeypatch.setattr(_choices, "remembered", lambda *_: None)
    return took


def kept_by(op) -> list[torch.Tensor]:
    """The arrays that ``op``, its parts and their plans keep."""
    keepers, plans, passes = _composed._keepers(op)
    runs = [p.held for p in plans], [p._held for p in passes]
    return _composed._arrays([keepers, runs], "cpu")


def test_a_trial_leaves_what_the_way_it_took_runs_with(monkeypatch):
    """Not what the others needed: 270 MiB of written-out weights for ten volumes at
    192^3 on an A40, whose kernels had lost."""
    n = (12, 24, 32)
    maps = torch.randn(3, *n, dtype=torch.complex64)
    lines = (torch.rand(5, *n[:2], 1) < 0.4).float()
    x = torch.randn(5, *n, dtype=torch.complex64)

    def made():
        C = mr.Coils(maps[:, None], (5, *n))
        F = mr.FFT(C.oshape, axes=(2, 3, 4))
        return (mr.Sampling(lines, F.oshape) @ F @ C).N

    def kept(op) -> int:
        """The bytes that what it is made of keeps."""
        held = [t.untyped_storage() for t in kept_by(op)]
        return sum({t.data_ptr(): t.nbytes() for t in held}.values())

    took = tries_all(monkeypatch)
    want = made()(x)
    more = 0
    for name in list(took):
        tries_all(monkeypatch, name)
        op, alone = made(), made()
        assert (op(x) - want).norm() < 1e-5 * want.norm()
        _composed.force(alone, HOST, name)
        alone(x)
        assert kept(op) <= kept(alone), name
        with monkeypatch.context() as m:
            m.setattr(_composed, "_leave", lambda *_: None)
            (op := made())(x)
            more += kept(op) > kept(alone)
        assert (op(x) - want).norm() < 1e-5 * want.norm()
    assert more and _composed.PARTS in took


@pytest.mark.parametrize("which", ["A", "H", "N"])
@pytest.mark.parametrize("basis", [True, False])
@pytest.mark.parametrize("lines", ["", "0"])
def test_nothing_reads_what_a_trial_dropped(monkeypatch, which, basis, lines):
    """A plan of a part had the address of coil maps made for a trial, and read them
    once they were gone: garbage in 3 of 1,000 random encodings."""
    monkeypatch.setenv("MRLANG_LINES", lines)
    if basis:
        kernels = torch.randn(9, 1, 6, dtype=torch.complex64)
        image, frames = (3, 1, 9, 8), (3, 6, 1, 8)
        how = {"basis": [None, torch.randn(1, 6, dtype=torch.complex64)]}
    else:
        kernels = torch.randn(3, 1, 3, 2, dtype=torch.complex64)
        image, frames, how = (2, 10, 10, 10), (2, 10, 10, 10), {}
    how |= {"mask": (torch.rand(frames) < 0.5).float()}

    def whole():
        A = mr.Sense(kernels, kernels=True, image_shape=image, **how)
        return {"A": A, "H": A.H, "N": A.N}[which]

    x = torch.randn(whole().ishape, dtype=torch.complex64)
    want, dropped = whole()(x), []
    leave = _composed._leave

    def overwrites(before, op, taken, device):
        made = kept_by(op)
        leave(before, op, taken, device)
        left = [*kept_by(op), *(taken._held if taken is not None else [])]
        left = {t.untyped_storage().data_ptr() for t in _composed._arrays(left, "cpu")}
        for t in made:
            numbers = t.is_floating_point() or t.is_complex()
            if numbers and t.untyped_storage().data_ptr() not in left:
                dropped.append(t.fill_(1e9))

    took = tries_all(monkeypatch)
    whole()(x)
    monkeypatch.setattr(_composed, "_leave", overwrites)
    entries = max(x.numel(), want.numel())
    for name in {*took, _composed.PARTS}:
        tries_all(monkeypatch, name)
        for budget in (None, 8 * entries):
            with mr.memory(budget=budget):
                op = whole()
                for _ in range(3):
                    assert (op(x) - want).norm() < 1e-5 * want.norm(), name
    assert dropped


def way_taken(op) -> str:
    return op._kept["choice", HOST]["selected"]


def test_a_budget_asks_for_another_way(monkeypatch):
    """A way chosen without a budget may work in more than one set later.  Then a leaner
    way runs, not slabs, and without the budget the first one again."""
    g = torch.Generator().manual_seed(5)
    shape = 20, 24, 32
    maps = torch.randn(8, *shape, dtype=torch.complex64, generator=g)
    mask = (torch.rand(shape, generator=g) < 0.4).float()
    x = torch.randn(shape, dtype=torch.complex64, generator=g)
    N = mr.Sense(maps, mask=mask).N
    entry = 8 * x.numel()
    ways = _composed._every_way(N, HOST, lacking=False)
    works = {n: 8 * w.work for n, w in ways.items() if not isinstance(w, str)}
    wide = max(works, key=works.get)
    assert works[wide] > entry
    monkeypatch.setattr(
        _choices, "remembered", lambda kind, case, among, device: (wide, "a test")
    )
    want = N(x)
    assert way_taken(N) == wide

    seen = []
    choose = _stream.choose

    def noted(*args, **kwargs):
        seen.append(choose(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(_stream, "choose", noted)
    # The second is less than any way needs.
    for budget in (works[wide] - 1, entry // 4):
        with mr.memory(budget=budget):
            got = N(x)
            lean = way_taken(N)
            assert works.get(lean, 0) <= max(budget, entry)
            kept = N._kept["composed", HOST]
            N(x)
            assert N._kept["composed", HOST] is kept  # chosen once
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-4)
    assert all(c.whole for c in seen)
    N(x)
    assert way_taken(N) == wide


def test_the_same_way_stays_under_a_budget_that_holds_it():
    shape = 16, 24, 32
    maps = torch.randn(4, *shape, dtype=torch.complex64)
    N = mr.Sense(maps, mask=(torch.rand(shape) < 0.4).float()).N
    x = torch.randn(shape, dtype=torch.complex64)
    N(x)
    way = N._kept["composed", HOST]
    with mr.memory(budget=1 << 30):
        N(x)
    assert N._kept["composed", HOST] is way


@pytest.mark.parametrize("threads", [1, 2, 4])
def test_flat_images_walk_under_any_budget(threads):
    """The line kernel of a processor holds an image a thread.  Slabs of one coil hold
    more, and were taken for a count of what a card's kernel holds."""
    shape = 48, 32, 40  # planes along the first axis, whole readouts of it apart
    before = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        maps = torch.randn(8, 32, 40, dtype=torch.complex64)
        mask = (torch.rand(48, 32, 1) < 0.4).float().expand(shape).clone()
        N = mr.Sense(maps, shape, mask=mask).N
        split = _stream.find_split(N)
        assert _stream._flat(split)
        assert _stream._line_volumes(split, HOST) == 8 * 32 * 40 * threads
        for budget in (1 << 30, 1 << 10):
            with mr.memory(budget=budget):
                assert _stream.choose(split, HOST).whole
    finally:
        torch.set_num_threads(before)


def test_the_core_of_a_model_s_normal_goes_whole_under_a_budget(monkeypatch):
    """No way takes the Jacobian, the encoding and both adjoints, but the encoding has
    ways of its own, which work in less than a slab of one coil."""
    shape = 12, 16, 20
    echoes = mr.MultiEcho(torch.linspace(0.002, 0.02, 6), shape)
    mask = (torch.rand(6, *shape) < 0.5).float()
    maps = torch.randn(8, *shape, dtype=torch.complex64)
    A = mr.Sense(maps, mask=mask, image_shape=echoes.oshape)
    J = echoes.linearize(echoes.initial(R2=20.0, water=0.9))
    N = J.H @ A.N @ J
    split = _stream.find_split(N)
    assert split is not None and split.pre and split.post
    x = torch.randn(N.ishape, dtype=torch.complex64)
    want = N(x)
    core = _stream._product(split.core)
    ways = _composed._every_way(core, HOST, lacking=False)
    works = {n: 8 * w.work for n, w in ways.items() if not isinstance(w, str)}
    lean = min(works, key=works.get)
    monkeypatch.setattr(
        _choices, "remembered", lambda kind, case, among, device: (lean, "a test")
    )
    monkeypatch.setattr(_stream, "_walks", lambda *_: False)  # the plain kernel's slabs
    split.cache.clear()
    with mr.memory(budget=max(works[lean], 1)):
        assert not _stream.choose(split, HOST).whole
        got = N(x)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-3)
    assert not any("stage" in k for k in split.cache if isinstance(k, tuple))


def test_workspace_is_local_to_a_trial():
    from concurrent.futures import ThreadPoolExecutor

    with _runtime.measuring_room(HOST) as peak:
        _runtime.room(17, HOST)
        with ThreadPoolExecutor(1) as pool:
            pool.submit(_runtime.room, 180, HOST).result()
        _runtime.room(230, torch.device("meta"))
        with pytest.raises(RuntimeError, match="stop"):
            with _runtime.measuring_room(HOST) as nested:
                _runtime.room(200, HOST)
                assert nested() == 200
                raise RuntimeError("stop")
        assert peak() == 17
    with _runtime.measuring_room(HOST) as peak:
        assert peak() == 0
