"""Which schedule a normal operator off the grid takes on a card
(mrlang._schedules): the predictions against the A40's timings, the rule, and
what NUFFT makes of it.  No card needed."""

import dataclasses

import mrlang as mr
import pytest
import torch
from mrlang import _choices, _schedules, _stream

GiB = 1 << 30


@pytest.fixture
def a40():
    return _choices._reached(_choices.MACHINES["NVIDIA A40"], "cuda")


def every(m, n, coils, rank, storage=2, **more):
    long = tuple(2 * k for k in n)
    found = _schedules.found(m, coils, rank, n, long, storage=storage, **more)
    return {s.label: s for s in found}


def test_the_orders_that_were_measured(a40):
    """192^3 and 256^3 at rank 4 (roadmap, "On a card"): the convolution whole
    before in four units, before the doubled grid with library transforms,
    before the sets one by one."""
    for n, coils in ((192, 4), (192, 8), (256, 2)):
        s = every(a40, (n,) * 3, coils, 4, fast=lambda splits: splits in (0, 2))
        times = [s[k].seconds for k in ("lines", "lines/4", "grid", "sets")]
        assert times == sorted(times)


def test_units_hold_less_and_take_longer(a40):
    s = every(a40, (160, 192, 224), 4, 3)
    units = [s[k] for k in ("lines", "lines/2", "lines/4", "lines/8")]
    assert [u.held for u in units] == sorted((u.held for u in units), reverse=True)
    assert units[-1].held < units[0].held / 3
    assert units[-1].seconds > units[0].seconds


def test_twice_the_coils_twice_the_time_and_no_more_memory(a40):
    one, two = (every(a40, (128,) * 3, c, 2) for c in (4, 8))
    for name in one:
        assert two[name].held == one[name].held or name == "sets"
        assert two[name].seconds == pytest.approx(2 * one[name].seconds, rel=0.3)


def test_the_fastest_that_fits_and_the_leanest_of_equals():
    of = _schedules.Schedule

    def best(each, budget):
        return _schedules.best(each, budget, 1, (8, 8, 8))

    fast, equal = of("lines", 1.00, 4 * GiB), of("lines", 1.01, 1 * GiB, 1)
    lean = of("sets", 3.0, GiB // 4)
    assert best([fast, equal, lean], 40 * GiB) == equal
    slower = dataclasses.replace(equal, seconds=1.4)
    assert best([fast, slower, lean], 40 * GiB) == fast
    assert best([fast, slower, lean], 4 * GiB) == slower
    assert best([fast, slower, lean], GiB // 4) == lean  # nothing fits


def test_with_little_memory_a_schedule_gives_up_a_slot_and_not_its_kernel(a40):
    """A40, 256^3, 6 coils, rank 4, 6 GB free: four units with one slot, not eight
    units, which take longer than those do."""
    n, long, entries = (256,) * 3, (512,) * 3, 10
    found = _schedules.found(a40, 6, 4, n, long, storage=2, fast=lambda k: k == 2)
    units = [s for s in found if s.label.startswith("lines/4")]
    assert [s.slots for s in units] == [2, 1]
    assert units[0].held - units[1].held == 2 * 2 * entries * 256**3
    assert 1.05 < units[1].seconds / units[0].seconds < 1.3
    # A solve keeps two vectors on the card, and two coil maps.
    needs = units[0].held + 2 * 8 * (4 + 1) * 256**3
    assert _schedules.best(found, needs, 4, n) == units[0]
    tight = _schedules.best(found, needs - 1, 4, n)
    assert tight == units[1]
    assert "one slot" in "\n".join(_schedules.table(found, tight))


def test_most_of_the_budget_goes_only_to_what_can_shrink(a40):
    """A function that is on the card leaves half of the budget to others.  One in units
    from the host leaves a fifth, and a third with one unit at a time."""
    of = _schedules.Schedule
    whole = of("lines", 1.0, 60)
    two, one = of("lines", 1.2, 75, 1, 2), of("lines", 1.5, 60, 1, 1)
    least = of("lines", 9.0, 10, 3, 1)

    def best(*each):
        return _schedules.best(list(each), 100, 0, ())

    assert best(whole, two, one, least) == two
    assert best(whole, two, one, least).lent and not best(whole, one, least).lent
    assert best(whole, one, least) == one
    assert best(whole, least) == least
    assert best(two, dataclasses.replace(one, held=66), least) == least


@pytest.mark.parametrize("rank, samples", [(1, 256**2 * 64), (4, 200 * 48 * 384)])
@pytest.mark.parametrize("n, long", [(192, 384), (256, 512)])
def test_a_budget_never_takes_a_way_both_slower_and_larger(a40, n, long, rank, samples):
    """Than another that leaves a solve its vectors; the Toeplitz function counts."""
    image, coils = (n,) * 3, 4
    found = _schedules.found(
        a40, coils, rank, image, (long,) * 3, storage=2, fast=lambda k: False
    )
    found.append(_schedules.gridded(a40, coils, rank, image, samples, 1e-3, 1.25))
    beside = 2 * 8 * (rank + 1) * n**3
    for budget in range(GiB // 4, 8 * GiB, GiB // 16):
        took = _schedules.best(found, budget, rank, image)
        for other in found:
            if other.held <= min(took.held, budget - beside):
                # Within a fiftieth of the time the leaner one is taken.
                assert took.seconds <= 1.02 * other.seconds, (budget, took, other)


@pytest.mark.parametrize(
    "n, runs", [(8, 10), (104, 144), (136, 180), (192, 240), (208, 270), (232, 300)]
)
def test_gridding_counts_the_grid_that_runs(a40, n, runs):
    """FINUFFT rounds 1.25 n up to an even length of 2, 3 and 5: 170 = 2 * 5 * 17, for
    136, never runs, and by its price gridding looked slower than it is."""
    samples = 1000
    way = _schedules.gridded(a40, 1, 1, (n,) * 3, samples, 1e-3, 1.25)
    assert way.held == 8 * runs**3 + 16 * samples


def test_a_function_on_the_host_crosses_behind_the_work(a40):
    m = dataclasses.replace(a40, crossing=1e9)
    unit = 10**8  # a tenth of a second
    assert _schedules.crossed(0.2, unit, 4, 2, m) == pytest.approx(0.8)
    # Of four units, two are there from the application before.
    assert _schedules.crossed(0.05, unit, 4, 2, m) == pytest.approx(0.3)
    assert _schedules.crossed(0.05, unit, 2, 2, m) == pytest.approx(0.1)
    assert 0.4 < _schedules.crossed(0.05, unit, 4, 1, m) < 0.5
    assert _schedules.crossed(0.05, unit, 1, 1, m) == pytest.approx(0.05)


@pytest.fixture
def card(monkeypatch, a40):
    """What a NUFFT finds where its samples are on a card."""
    from mrlang import _nufft

    monkeypatch.setattr(_stream, "free_memory", lambda device: 1 << 40)
    monkeypatch.setattr(_choices, "machine", lambda device: a40)
    fake = type("D", (), {"type": "cuda", "index": 0})()

    def of(A):
        A.traj = type("T", (), {"device": fake})()
        A.__dict__.setdefault("_grid_axes", (False,) * len(A.spatial))
        return A

    monkeypatch.setattr(_nufft, "_slots", lambda slot, device: 2)
    return of


def _samples(n, frames=None):
    lead = (200,) if frames is None else (frames, 200)
    return (torch.rand(*lead, len(n)) - 0.5) * min(n)


def test_a_schedule_asked_for_by_name_is_held_to_the_budget(card):
    """``toeplitz="lines"`` takes units by parity until its function fits."""
    n = (16, 16, 16)
    A = card(
        mr.NUFFT(_samples(n, 4), (2, *n), basis=torch.randn(2, 4), toeplitz="lines")
    )
    assert A._scheduled().splits == 0
    with mr.memory(budget=1100 << 10):
        assert A._scheduled().splits == 1
    with mr.memory(budget=1 << 10):
        assert A._scheduled().splits == 3
    A.toeplitz = "grid"
    assert A._scheduled().name == "grid"


def test_slots_that_are_there_count_in_a_budget_set_by_hand(monkeypatch):
    """What is free is less by them already, and a budget set by hand is not (A40,
    256^3, rank 4, 4.8 GiB: a solver's vectors stayed on the card for want of it)."""
    from mrlang import _nufft, _stream

    monkeypatch.setattr(_stream, "free_memory", lambda device: 1 << 30)
    fake = type("D", (), {"type": "cuda", "index": 0})()
    host = torch.empty(4, 256)
    unit = host[0].numel() * host.element_size()
    asks = [({"wanted": 2}, 2), ({"wanted": 2, "slots": [host[0]]}, 1)]
    for state, more in asks:
        assert _nufft._to_come(host, fake, state, True) == more * unit
        with mr.memory(budget=1 << 20):
            assert _nufft._to_come(host, fake, state, True) == 2 * unit
        with mr.memory(budget=1 << 34):  # more than there is
            assert _nufft._to_come(host, fake, state, True) == more * unit


def test_a_large_real_function_is_kept_in_half_precision(card, monkeypatch):
    monkeypatch.setenv("MRLANG_HALVES", "1")
    n, some, many = (16, 16, 16), 32**3, 256**3
    A = card(mr.NUFFT(_samples(n), n))
    assert A._narrow(some) is None and A._narrow(many) is torch.bfloat16
    A = card(mr.NUFFT(_samples(n), n, psf_tolerance=1e-5))  # as asked
    assert A._narrow(many) is None
    A = card(mr.NUFFT(_samples(n), n, storage=torch.float32))
    assert A._narrow(many) is None and A._unrounded


def test_the_default_follows_the_budget(card, card_kernels):
    n = (128, 128, 128)
    A = card(mr.NUFFT(_samples(n, 6), (4, 4, *n), basis=torch.randn(4, 6)))
    whole = A._scheduled()
    assert (whole.name, whole.splits) == ("lines", 0)
    with mr.memory(budget=whole.held):  # half of it is what a schedule may take
        assert A._scheduled().held <= whole.held / 2
    C = card(
        mr.NUFFT(
            _samples(n, 6), (4, 4, *n), basis=torch.randn(4, 6, dtype=torch.cfloat)
        )
    )
    assert {s.name for s in C._schedules()} == {"sets", "grid"}
    out = type("Out", (), {})()
    A._schedule = A._scheduled()  # as when the function is made
    A._count_costs(out)
    text = "\n".join(_schedules.table(out._costs["found"], out._costs["chosen"]))
    assert "* lines " in text and "MiB" in text


def test_plans_that_follow_one_another_leave_the_same_headroom(monkeypatch):
    """Each takes all it may: together no more than 80 % of a card, not of what the
    last one left; where the user's arrays fill it, there is still something."""
    whole, settings = 8000, _stream.Settings()
    own = 0
    for part in (0.5, 1.0, 1.0, 1.0):
        left = whole - own
        more = int(part * _stream._allowed(left, own, settings))
        assert own + more <= 0.8 * whole or more <= left / 2
        own += more
    assert _stream._allowed(whole, 0, settings) == 0.8 * whole
    assert _stream._allowed(1000, 7000, settings) == 500
    by_hand = _stream.Settings(budget=100)
    assert _stream._allowed(1000, 7000, by_hand) == 100
    # What a solver keeps in host memory is decided on it too.
    free, held = 4000, 4000
    monkeypatch.setattr(_stream, "free_memory", lambda device: free)
    monkeypatch.setattr(_stream, "_own", lambda device: held)
    assert _stream.available(torch.device("cpu")) == 2400


def test_weights_go_between_after_the_normal_operator_was_made():
    """``A^H W A`` is again a convolution, also of an ``A`` whose own has run."""
    g = torch.Generator().manual_seed(0)
    A = mr.NUFFT((torch.rand(6, 40, 2, generator=g) - 0.5) * 16, (16, 16))
    W = mr.Diagonal(torch.rand(6, 40, generator=g), A.oshape)
    x = torch.randn(16, 16, dtype=torch.complex64, generator=g)
    fresh = (A.H @ W @ A)(x)
    A.N(x)
    N = A.H @ W @ A
    assert not any(f is A for f in N._factors())
    assert (N(x) - fresh).norm() < 1e-6 * fresh.norm()
