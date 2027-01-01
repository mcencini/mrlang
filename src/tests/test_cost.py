"""What a schedule holds, and which lengths and layouts pay (mrlang._cost)."""

import math
import types

import mrlang as mr
import pytest
import torch
from mrlang import _cost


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


def test_a_small_budget_does_not_bring_the_sets_on_a_processor():
    """There they hold their whole function too, and take four times as long."""
    import mrlang as mr

    g = torch.Generator().manual_seed(2)
    n = 16
    maps = torch.randn(2, n, n, n, dtype=torch.complex64, generator=g)
    traj = (torch.rand(3000, 3, generator=g) - 0.5) * n
    assert "zero-filled" in mr.Sense(maps, traj=traj, toeplitz=True).N.plan()
    with mr.memory(budget=64 * 1024):
        assert "zero-filled" in mr.Sense(maps, traj=traj, toeplitz=True).N.plan()


def test_zero_filling_alone_is_no_convolution():
    """A stack of two slices, one coil (random case 724051 on a card): the transform
    mixes the slices, so of ``A^H A`` only the zero-filling goes a slice at a time.  The
    planner read the axes of a transform that was not in that part."""
    from mrlang import _stream
    from mrlang._linop import Pad

    small, long = (2, 96, 64), (2, 192, 128)
    fill, F = Pad(small, long, corner=True), mr.FFT(long, axes=(0, 1, 2))
    N = fill.H @ F.H @ mr.Diagonal(torch.rand(long), long) @ F @ fill
    split = _stream.find_split(N)
    assert [type(f) for f in split.core] == [Pad] and split.count == 2
    assert not split.zero_filled
    with pytest.raises(RuntimeError, match="not a zero-filled convolution"):
        split.cut.volumes(True, 1)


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
    # The first axis zero-filled, and the second: all of it at once, being small.
    assert held == 8 * rank * (2 * n * n * n + 2 * n * 2 * n * n)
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
    from mrlang import _composed, _runtime

    if _runtime.cpu_lines() is None:
        return
    cpu = torch.device("cpu")
    first = 8 * rank * 2 * n * n * n
    planes = 8 * rank * (2 * n) ** 2 * torch.get_num_threads()
    x = torch.randn(N.ishape, dtype=torch.complex64, generator=g)
    _composed.force(N, cpu, _composed.PARTS)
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


def test_a_compiled_kernel_holds_the_array_it_transforms(monkeypatch):
    """Where the core is one kernel, slabs under a budget are as large as what
    it works in allows, and the answer it writes in place is none of that."""
    from mrlang import _stream

    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    coils, frames, rank, n = 8, 16, 3, (64, 64)
    maps = torch.randn(coils, *n, dtype=torch.complex64)
    basis = torch.randn(rank, frames)
    A = mr.Sense(maps, mask=torch.rand(frames, *n).round(), basis=basis)
    volumes = 8 * rank * 64 * 64  # of one coil
    host = torch.device("cpu")

    def planned(op, budget):
        with mr.memory(budget=budget):
            op._kept.pop("split", None)
            return _stream.choose(_stream.find_split(op), host)

    monkeypatch.setattr(_stream, "WHOLE_UP_TO", 0)
    for op in (A, A.H):
        for coils_that_fit in (1, 3):
            c = planned(op, coils_that_fit * volumes + 100)
            assert c.slab == coils_that_fit
    # Without a basis the transform works in the answer.
    A = mr.Sense(maps, mask=torch.rand(*n).round())
    assert planned(A, 100).slabs == 1 and planned(A.H, 100).slabs == coils


def test_a_line_kernel_of_slices_gets_all_coils_in_one_call(monkeypatch):
    """Given the coils one by one it reads and writes the image for each of them:
    40 bytes a point where 24 are enough (A40, 256 slices of 256^2, 8 coils)."""
    from mrlang import _runtime, _stream

    if _runtime.lines() is None:
        pytest.skip("no line kernels for cards are built")
    monkeypatch.setenv("MRLANG_LINES", "1")
    coils, items, n = 8, 16, 64
    g = torch.Generator().manual_seed(3)
    maps = torch.randn(coils, items, n, n, dtype=torch.complex64, generator=g)
    C = mr.Coils(maps, (items, n, n))
    F = mr.FFT((coils, items, n, n), axes=(2, 3))
    K = mr.Diagonal(torch.rand(n, n, generator=g), (coils, items, n, n))
    split = _stream.find_split(C.H @ F.H @ K @ F @ C)
    card = torch.device("cuda", 0)
    assert split.count == coils and not split.zero_filled
    assert _stream._walks(split, card, [], False)
    # Without a line kernel the transform's own memory is a volume a coil.
    monkeypatch.setenv("MRLANG_LINES", "0")
    split = _stream.find_split(C.H @ F.H @ K @ F @ C)
    assert not _stream._walks(split, card, [], False)


@pytest.mark.parametrize(
    "n, coils, rank, segments, per, one",
    [
        ((256, 256), 8, 1, 6, 3, True),  # A40: chains 3.99 ms, one operator 0.93
        ((256, 256), 8, 4, 2, 1, True),  # 2.99, 1.20
        ((128, 128, 128), 4, 1, 6, 1, True),  # 61.3, 27.3
        ((192, 192), 8, 5, 6, 4, False),  # 11.1, 14.3: 30 images, too many for a block
    ],
)
def test_segments_go_together_where_a_block_holds_them(
    monkeypatch, n, coils, rank, segments, per, one
):
    from mrlang import _choices, _encodings, _nufft, _runtime
    from mrlang._call import extension

    a40 = _choices._reached(_choices.MACHINES["NVIDIA A40"], "cuda")
    monkeypatch.setattr(_choices, "machine", lambda device: a40)
    monkeypatch.setattr(
        _nufft, "_line_lengths", lambda n, device: tuple(2 * k for k in n)
    )
    monkeypatch.setattr(_runtime, "lines", lambda: True)
    monkeypatch.setattr(_runtime, "series_fits", lambda length, images: images <= 8)
    samples = per * math.prod(n)
    F = types.SimpleNamespace(
        traj=torch.zeros(0),
        spatial=n,
        _asked=lambda: ((coils, 1, n), (samples, 1e-3, 1.25)),
    )
    images = rank * segments
    both = _encodings._segments_by_score(F, images)
    given = images, samples, math.prod(n), len(n), 38 << 30, True
    assert extension().segments_stacked(*given, *both) == one


def test_segments_in_one_operator_or_chains_as_an_a40_timed_them():
    """Points off the grid by chains, and what lies on it in one operator."""
    from mrlang._call import extension

    stacked, beside = extension().segments_stacked, extension().segments_in_cache
    room = 38 << 30
    for images, samples, spatial in (
        (30, 48 * 8 * 384, (192, 192)),
        (30, 48 * 8 * 512, (256, 256)),
        (6, 128**3, (128, 128, 128)),
    ):
        given = images, samples, math.prod(spatial), len(spatial), room
        assert not stacked(*given, True, 0.0, 0.0)
    many = 20 * 192**2
    assert stacked(4, many, 192**2, 2, room, True, 0.0, 0.0)  # and few segments
    few = int(1.33 * 192**2)
    assert stacked(4, few, 192**2, 2, room, False, 0.0, 0.0)  # four cores
    for coils, segments, n in ((8, 6, 192), (8, 2, 192), (4, 4, 256)):
        assert beside(segments, coils * n**3, room, True)
        assert not beside(segments, coils * n**3, room, False)
        assert not beside(segments, coils * n**3, 1 << 29, True)


def test_native_line_grid_and_callbacks():
    """Compare every padding threshold against direct enumeration of
    admissible lengths, including the 1/8 preference for smooth lengths."""
    from mrlang._call import extension

    planner = extension()
    smooth, lengths = [], []
    for n in range(4, 1025, 4):
        odd = n // (n & -n)
        if odd in (1, 3):
            smooth.append(n)
        if odd in (1, 3, 5, 7, 9, 15, 21, 25):
            lengths.append(n)
    for need in range(1, 1025):
        fastest = next(n for n in smooth if n >= need)
        shortest = next(n for n in lengths if n >= need)
        expected = fastest if fastest <= 1.125 * need else shortest
        assert planner.line_length(need) == expected
        # The original modular test recognizes factors of 2,3,5,7,11,13 only.
        callback = pow(30030, 64, need) == 0
        assert planner.line_callbacks((4, need, 15), False) == callback
        assert planner.line_callbacks((4, need, 15), True)
    for need in (0, -1, 1025, 2**63 - 1):
        assert planner.line_length(need) == 0
        assert planner.line_grid((3, need), (False, False), True) == ()
    assert planner.line_grid((512, 514), (False, True), True) == (1024, 514)
    assert planner.line_grid((512, 514), (False, False), True) == ()
    assert planner.line_grid((3, 5), (False, True), False) == ()
    assert planner.line_grid((3, 5), (True, True), False) == (3, 5)


def test_native_longer_cost_boundaries():
    from mrlang._call import extension

    planner = extension()
    for cached, threshold in ((False, 0.9), (True, 1.05)):
        for plain, callbacks in ((1.0, math.inf), (2.0, 1.0), (1.0, 3.0)):
            assert planner.longer_grid(plain, callbacks, threshold, cached, 0.9, 1.05)
            above = math.nextafter(threshold, math.inf)
            assert not planner.longer_grid(plain, callbacks, above, cached, 0.9, 1.05)
