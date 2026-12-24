"""The counts of mrlang._cost, and how far its card numbers are from the
RTX 4060 timings on record.  Nothing here decides a schedule."""

import math

import pytest
import torch
from mrlang import _cost


def test_counts_of_the_sets_and_the_doubled_grid():
    s = _cost.sets((8, 16, 32), coils=3)
    v = 8 * 16 * 32
    assert s.function == 4 * 8 * v
    assert s.launches == 8 * 5 * 3
    assert s.work == 8 * 3 * 2 * v * (3 + 4 + 5)
    assert s.transit == 16 * v
    g = _cost.grid((8, 16, 32), coils=3)
    assert g.function == 4 * 8 * v  # as much as the eight sets
    assert g.launches == 15
    assert g.work == 3 * 2 * 8 * v * (4 + 5 + 6)
    assert g.transit == 8 * s.transit


def test_coils_run_together_share_their_launches():
    apart = _cost.sets((64, 64), coils=8)
    together = _cost.sets((64, 64), coils=8, together=8)
    assert apart.launches == 8 * together.launches
    assert apart.moved == together.moved
    assert together.transit == 8 * apart.transit


def test_the_five_passes_of_the_octet():
    n, p = (4, 8, 16), (8, 16, 32)
    e = _cost.octet(n, lengths=p)
    assert e.launches == 5
    assert e.function == 4 * 8 * 16 * 32
    # z in and out: 8 x 16 lines of length 8; y in and out: 8 x 16 lines
    # of 16; x there and back: 8 x 16 lines of 32.
    work = 2 * (8 * 16 * 8 * 3) + 2 * (8 * 16 * 16 * 4) + 2 * (8 * 16 * 32 * 5)
    assert e.fused == work and e.work == 0
    one = _cost.octet((16,), lengths=(32,))
    assert one.launches == 1 and one.fused == 2 * 32 * 5


def test_pairs_take_four_turns_at_the_image_size():
    n = (16, 16, 16)
    e = _cost.pairs(n)
    assert e.launches == 4 * 5
    assert e.function == 4 * 8 * 16**3
    assert e.fused < 4 * _cost.octet(n).fused


def test_candidates_say_what_is_missing():
    found = {e.name: e for e in _cost.candidates((64, 64, 64), coils=2)}
    assert set(found) == {"sets", "doubled grid", "pairs", "octet", "lines"}
    assert found["sets"].available and not found["octet"].available
    found = _cost.candidates((64, 64), has={"lines": (128, 128)})
    assert [e.name for e in found] == ["sets", "doubled grid", "lines"]
    assert found[2].available
    text = _cost.table(found, _cost.DEVICES["cuda"], chosen="sets")
    assert "* sets" in text and "launches" in text


def test_the_card_numbers_against_the_timings_on_record():
    device = _cost.DEVICES["cuda"]
    model = {}
    for name, spatial, coils, together, (lo, hi) in _cost.MEASURED:
        t = _cost.estimate(name, spatial, coils, together).seconds(device) * 1e3
        model[name, spatial, coils] = t
        # Within a factor 2.5 of the measured range: this is a count of
        # bytes and stages, not a simulation.
        assert lo / 2.5 <= t <= hi * 2.5, (name, spatial, coils, t)
    # And every order that was measured comes out the same way.
    cube = (192, 192, 192)
    assert model["octet", cube, 4] < model["pairs", cube, 4] < model["sets", cube, 4]
    assert model["octet", cube, 1] < model["pairs", cube, 1]
    assert model["octet", (128, 160, 192), 4] < model["sets", (128, 160, 192), 4]
    assert model["octet", (64, 64, 64), 4] < model["sets", (64, 64, 64), 4]
    assert model["doubled grid", (256, 256), 8] < model["sets", (256, 256), 8]


@pytest.mark.parametrize("spatial", [(32,), (48, 64), (24, 32, 40)])
def test_times_grow_with_the_coils(spatial):
    device = _cost.DEVICES["cuda"]
    for make in (_cost.sets, _cost.grid, _cost.octet):
        one, four = make(spatial, 1), make(spatial, 4)
        assert math.isclose(four.seconds(device), 4 * one.seconds(device))


def test_a_normal_operator_keeps_its_candidates_for_the_plan():
    import mrlang as mr
    import torch
    from mrlang import _apply

    torch.manual_seed(0)
    n = (24, 32)
    traj = (torch.rand(500, 2) - 0.5) * torch.tensor(n) * 0.99
    maps = torch.randn(3, *n, dtype=torch.complex64)
    N = mr.Sense(maps, traj=traj, toeplitz="sets").N
    (costs,) = _apply._costs(N, [])
    assert costs["spatial"] == n and costs["chosen"] == "sets"
    # No device numbers for a CPU yet, so its plan prints no estimate.
    assert ("estimated per coil" in N.plan()) == ("cpu" in _cost.DEVICES)
    costs = dict(costs, device="cuda", has={"lines": (64, 64)})
    N._costs = costs
    for _, term in _apply._terms(N):
        term._costs = None
    text = _apply.describe(N, torch.device("cpu"))
    assert "estimated per coil" in text and "* sets" in text


def test_memory_first_rule_at_rank_four():
    """A generated schedule is a default only where it holds no more than
    bartorch's streamed sets, or the extra is free within the budget."""
    from mrlang import _cost

    GiB = 2**30
    for n in (192, 256):
        spatial = (n, n, n)
        whole = _cost.shared(spatial, rank=4)
        sets = _cost.streamed(spatial, rank=4)
        pairs = _cost.streamed(spatial, rank=4, unit=2, storage=2)
        assert pairs == sets  # two sets in bfloat16 are one in float32
        assert whole > 2 * sets  # the inner passes go a slab at a time
        # an 8 GB card with its headroom: not at 256^3, whatever the type
        assert not _cost.accepted(whole, sets, int(0.8 * 8 * GiB)) or n == 192
        assert _cost.accepted(sets, sets, 0)
    assert _cost.shared((256,) * 3, rank=4) > 6 * GiB
    assert _cost.streamed((256,) * 3, rank=4) < 2.4 * GiB
    assert _cost.streamed((256,) * 3, rank=4, storage=2) < 1.7 * GiB


def test_the_cpu_default_gives_way_to_the_sets_under_a_small_budget():
    import mrlang as mr

    g = torch.Generator().manual_seed(2)
    n = 16
    maps = torch.randn(2, n, n, n, dtype=torch.complex64, generator=g)
    traj = (torch.rand(3000, 3, generator=g) - 0.5) * n
    assert "zero-filled" in mr.Sense(maps, traj=traj).N.plan()
    with mr.memory(budget=64 * 1024):
        plan = mr.Sense(maps, traj=traj).N.plan()
    assert "zero-filled" not in plan and "sum of 8 terms" in plan


def test_a_unit_crossing_hides_behind_compute():
    from mrlang import _cost

    # 192^3, rank 4, bfloat16: 566 MiB of function; 8 coils at 60 ms each.
    function = 10 * 8 * 192**3 * 2
    assert _cost.smallest_hidden(function, 8 * 0.060) == 8
    # One coil: the crossing of everything (95 ms) is longer than the work,
    # in any number of units, since both divide alike; the units are then
    # as few as wait least.
    ok, extra = _cost.hidden(function // 4, 0.060 / 4)
    assert not ok and extra > 0


def test_what_the_plan_says_a_line_kernel_holds():
    """The printed working memory of a zero-filled convolution on a card is
    what its kernel keeps between passes, not a volume for every coil
    (A40, 192^3, rank 4: 13.5 GiB was printed where 2.9 were used)."""
    import mrlang as mr
    from mrlang import _stream

    g = torch.Generator().manual_seed(5)
    n, rank, coils = 16, 3, 5
    basis = torch.randn(rank, 5, generator=g)
    traj = (torch.rand(5, 400, 3, generator=g) - 0.5) * n
    maps = torch.randn(coils, n, n, n, dtype=torch.complex64, generator=g)
    N = mr.Sense(maps, traj=traj, basis=basis, toeplitz="lines").N
    split = _stream.find_split(N)
    assert split is not None and split.zero_filled and split.count == coils
    card = torch.device("cuda", 0)
    held = _stream._line_volumes(split, card)
    assert held == 8 * rank * (2 * n * n * n + 2 * n * 2 * n * n // 4)
    # Taken by parity along some axes or all: fewer are zero-filled.
    for splits in (1, 2, 3):
        A = mr.Sense(maps, traj=traj.clone(), basis=basis, toeplitz="lines")
        nufft = next(f for f in A._factors() if isinstance(f, mr.NUFFT))
        nufft._splits = splits
        unit = _stream.find_split(A.N.terms[0][1])
        assert unit is not None and unit.zero_filled
        assert 0 < _stream._line_volumes(unit, card) <= held
    function = rank * (rank + 1) // 2 * (2 * n) ** 3 * _cost.REAL
    assert held == _cost.shared((n,) * 3, rank) - function
    # On the CPU, where its kernel is among those built, the same: a volume,
    # and the planes the threads are at.  Under a budget that this meets the
    # coils go into one call.
    from mrlang import _runtime

    if _runtime.cpu_lines() is None:
        return
    cpu = torch.device("cpu")
    first = 8 * rank * 2 * n * n * n
    planes = 8 * rank * (2 * n) ** 2 * torch.get_num_threads()
    x = torch.randn(N.ishape, dtype=torch.complex64, generator=g)
    want, before = N(x), dict(_runtime.LINE_CALLS)
    with mr.memory(budget=first + planes):
        choice = _stream.choose(split, cpu)
        assert choice.whole and choice.working == first + planes
        assert torch.equal(N(x), want)
    assert _runtime.LINE_CALLS["fused"] == before["fused"] + 1


def test_the_length_an_axis_is_zero_filled_to():
    """386 = 2 * 193 has no fast transform at its own length; at 768 oneMKL
    takes more than twice as long a point as at 784."""
    assert _cost.zero_filled(386, "torch") == 784
    assert _cost.zero_filled(384, "torch") == 784
    assert _cost.zero_filled(384, "pocketfft") == 768
    assert _cost.zero_filled(256, "torch") == 512
    for n in range(2, 400):
        assert _cost.zero_filled(n, "torch") >= 2 * n


def test_frequency_sets_or_zero_filling_is_a_matter_of_time_and_memory():
    def gain(spatial, whole):
        lengths = tuple(
            n if w else _cost.zero_filled(n, "torch")
            for n, w in zip(spatial, whole, strict=True)
        )
        return _cost.convolved(spatial, whole, "torch") / _cost.convolved(
            spatial, whole, "torch", lengths
        )

    assert gain((96, 96, 96), (False,) * 3) > gain((384, 384), (False,) * 2) > 1
    assert gain((386, 386), (False,) * 2) > 3  # the sets are at a slow length


def test_pair_kernels_are_counted_with_the_slots_they_take(monkeypatch):
    import mrlang as mr
    from mrlang import _nufft, _stream

    monkeypatch.setattr(_stream, "free_memory", lambda device: 40 << 30)
    card = torch.device("cuda")
    # A pair of sets at rank 4 in bfloat16, 256^3 and 192^3.
    large, small = (2 * 2 * 10 * n**3 for n in (256, 192))
    with mr.memory(budget=2 << 30):
        assert _nufft._slots(large, card) == 1
        assert _nufft._pairs_fit(large, True, card)
        assert _nufft._pairs_fit(small, True, card)
        assert not _nufft._pairs_fit(large, False, card)
    with mr.memory(budget=1 << 30):
        assert not _nufft._pairs_fit(large, True, card)
    with mr.memory(budget=8 << 30):
        assert _nufft._slots(large, card) == 2
        assert _nufft._pairs_fit(large, True, card)
