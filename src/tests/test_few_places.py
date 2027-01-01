"""Whole solves a few places at a time, along any axis that no factor looks along, by a
rule of the factors (runtime/common/cut.h) and not by the kind of product."""

import mrlang as mr
import pytest
import torch
from mrlang import _composed, _items, _places
from mrlang._algebra import _Block
from mrlang._linop import FFT, Diagonal, Gradient, RealPart
from test_one_place import _complex, _product

CPU = torch.device("cpu")


def _swapped(seed: int, kernels: bool = False):
    """An operator whose places lie along an axis in the middle or at the end, with
    coil maps or with ``kernels`` that they are made from."""
    g = torch.Generator().manual_seed(seed)

    def some(low, high):
        return int(torch.randint(low, high, (1,), generator=g))

    shape = [2 * some(3, 9) + some(0, 2) for _ in range(3)]
    axis, coils = some(0, 3), some(1, 5)
    full = (coils, *shape)
    C = mr.Coils(_complex(full, g), shape)
    if kernels:
        size = [some(1, min(n, 9) + 1) for n in shape]
        scale = 0.5 + torch.rand(shape, generator=g) if some(0, 2) else None
        over = float(some(1, 3))
        C = mr.CoilKernels(_complex((coils, *size), g), shape, over, scale)
    axes = tuple(a - 3 for a in range(3) if a != axis)
    F = FFT(full, axes=axes, centred=bool(some(0, 2)))
    pattern = [1 if a == axis and some(0, 2) else n for a, n in enumerate(shape)]
    M = Diagonal(torch.rand(pattern, generator=g), full)
    # There and back again is nothing.  A centred transform with an odd length has
    # phases on both sides that vary along all axes: refused.
    phases = F.centered and any(n % 2 for n in shape)
    if pattern[axis] == 1 and not phases and some(0, 2):
        F = FFT(full, axes=(-3, -2, -1), centred=F.centered)
    right = F @ C
    if some(0, 2):
        right = right @ Diagonal(_complex(shape, g), shape)
    if some(0, 2):
        right = right @ RealPart(shape, shape[0])
    return right.H @ M @ right, _complex(shape, g), axis, g


@pytest.mark.parametrize("seed", range(80))
@pytest.mark.parametrize("kernels", [False, True])
def test_a_few_places_alone_are_the_product_there(seed, kernels, monkeypatch):
    if seed % 2 or kernels:
        monkeypatch.setattr(_composed, "WHOLE_MAPS", 0)  # however small they are
        op, x, axis, g = _swapped(seed, kernels)
    else:
        op, x = _product(seed)
        axis, g = 0, torch.Generator().manual_seed(seed)
    passes = _composed.composed(op, CPU)
    if not isinstance(passes, _composed.Composed):
        pytest.skip(passes)
    count = op.ishape[axis]
    size = int(torch.randint(1, count + 1, (1,), generator=g))
    # Maps from kernels are made once for all runs on the same places, or in each.
    most = int(torch.randint(0, 2, (1,), generator=g)) << 40
    few = _composed.few(passes, axis, size, CPU, most)
    assert few is not None
    want = passes._apply_native(x)
    for first in {0, (count - size) // 2, count - size}:
        given = x.narrow(axis, first, size).contiguous()
        got = few.at(first)._apply_native(given.movedim(axis, few.axis))
        there = want.narrow(axis, first, size).movedim(axis, few.axis)
        there = there.reshape(got.shape)
        assert (got - there).norm() <= 2e-6 * there.norm() + 1e-30
        # Its adjoint, which gradients ask for, is of these places too.
        again = few.H._apply_native(given.movedim(axis, few.axis))
        assert again.shape == got.shape
        assert (again - got).norm() <= 2e-6 * got.norm() + 1e-30


def test_the_adjoint_of_a_few_places_that_is_another_product():
    """Weights on one side of the product alone: no product of a solve, but the plainest
    that is not its own adjoint."""
    N, x = _phased()
    g = torch.Generator().manual_seed(3)
    op = N @ Diagonal(_complex(x.shape, g), x.shape)
    few = _composed.few(_composed.composed(op, CPU), 2, 3, CPU)
    back, want = few.H, op.H(x)
    assert back is not few
    for first in (5, 0, 7):
        few.at(first)
        given = x.narrow(2, first, 3).movedim(2, 0).contiguous()
        there = want.narrow(2, first, 3).movedim(2, 0)
        assert _rel(back._apply_native(given), there) < 1e-5


@pytest.mark.parametrize("grid", [(12, 12), (12, 10), (10, 12)])
def test_places_of_slices_excited_together(grid):
    """The maps read the image as other axes than the factor before them leaves it: on a
    square grid the places once went on along the lines."""
    g, (lines, count) = torch.Generator().manual_seed(4), grid
    mask = (torch.rand(7, lines, 1, generator=g) < 0.5).float()
    phase = _complex((4, 7, lines, 1), g)
    basis = torch.linalg.qr(torch.rand(7, 2, generator=g))[0].T.contiguous()
    maps = _complex((4, 3, *grid), g)
    A = mr.Sense(maps, mask=mask, slice_phase=phase / phase.abs(), basis=(basis,))
    x = _complex(A.ishape, g)
    want = A.H(A(x))
    few = _composed.few(_composed.composed(A.N, CPU), 3, 2, CPU)
    got = torch.stack(
        [
            few.at(k)._apply_native(x[..., k : k + 2].movedim(-1, 0).contiguous())
            for k in range(0, count, 2)
        ]
    )
    assert _rel(got.flatten(0, 1).movedim(0, -1), want) < 1e-5


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("kernels", [False, True])
def test_the_way_through_a_product_by_places(seed, threads, kernels, monkeypatch):
    """``places`` of any.cu, into an array and on top of what it holds."""
    monkeypatch.setattr(_composed, "WHOLE_MAPS", 0)
    op, x, _, _ = _swapped(seed, kernels)
    before = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        way = _composed.composed(op, CPU, _by_places(op))
        assert isinstance(way, _composed.Composed), way
        want = op.H(x)
        there = want.flip(0)  # as large as the answer, or the sum rounds it away
        onto = there.clone()
        assert _rel(way._apply_native(x), want) < 1e-5
        way._apply_native(x, onto, add=True)
        assert _rel(onto - there, want) < 1e-5
    finally:
        torch.set_num_threads(before)


def test_what_stays_in_a_cache_is_not_counted_as_moved():
    """Between the passes of a small place nothing goes to memory, so a trial that has
    time for some ways only comes to this one early."""
    shape = (16, 24, 20)
    C = mr.CoilKernels(_complex((3, 4, 4, 4), torch.Generator()), shape)
    F = FFT(C.oshape, axes=(-3, -2, -1))
    op = (Diagonal(torch.rand(1, *shape[1:]), F.oshape) @ F @ C).N
    ways = _composed.ways(op, CPU, lacking=False)
    strips = _by_places(op).replace("places", "strips")
    assert ways[_by_places(op)].moved < ways[strips].moved


def _by_places(op) -> str:
    ways = _composed.ways(op, CPU, lacking=False)
    return next(name for name in ways if name.endswith("/ places"))


def _rel(got, want) -> float:
    return float((got - want).norm() / want.norm())


def test_axes_that_a_factor_looks_along_are_refused():
    op, _, axis, _ = _swapped(1)
    passes = _composed.composed(op, CPU)
    for a in range(3):
        assert (_composed.few(passes, a, 2, CPU) is not None) == (a == axis)


def _phased(shape=(12, 14, 10), coils=3, seed=0, varies=True):
    """A phase before the maps, a pattern of its own at every place of the readout: no
    kind of product that _layout.py knows."""
    g = torch.Generator().manual_seed(seed)
    full = (coils, *shape)
    pattern = shape if varies else (*shape[:2], 1)
    M = Diagonal((torch.rand(pattern, generator=g) > 0.4).float(), full)
    F = FFT(full, axes=(-3, -2))
    phase = torch.polar(torch.ones(shape), torch.randn(shape, generator=g))
    A = F @ mr.Coils(_complex(full, g), shape) @ Diagonal(phase, shape)
    return A.H @ M @ A, _complex(shape, g)


@pytest.mark.parametrize("size", [1, 3, 4])
def test_a_solve_takes_a_few_places_after_others(size, monkeypatch):
    N, b = _phased()
    monkeypatch.setenv("MRLANG_PLACES", "0")
    want = mr.cg(N, b, iters=40, lam=0.3)
    monkeypatch.setenv("MRLANG_PLACES", str(size) if size > 1 else "1")
    parts = _places.plan(N, [], b, CPU, 12, 4)
    if size > 1:
        assert isinstance(parts, _items.Items) and parts.few is not None
        assert parts.found.axes == (2,) and parts.size == size
    got = mr.cg(N, b, iters=40, lam=0.3)
    assert (got - want).norm() <= 1e-3 * want.norm()


def test_a_prior_along_the_places_keeps_them_together(monkeypatch):
    monkeypatch.setenv("MRLANG_PLACES", "2")
    N, b = _phased()
    assert (
        _places.plan(N, [mr.priors.TotalVariation((0, 1, 2), 0.1)], b, CPU, 12, 4)
        is None
    )
    assert _places.plan(N, [], b, CPU, 12, 4, [Gradient(b.shape, (2,))]) is None
    assert _places.plan(N, [], b, CPU, 12, 4, [Gradient(b.shape, (0, 1))]) is not None


@pytest.mark.parametrize("prior", ["l1", "tv"])
def test_a_whole_solver_takes_a_few_places_after_others(prior, monkeypatch):
    N, b = _phased()
    lam = 0.02 * float(b.abs().max())
    p = {
        "l1": lambda: mr.priors.L1(lam),
        "tv": lambda: mr.priors.TotalVariation((-3, -2), lam),
    }[prior]
    monkeypatch.setenv("MRLANG_PLACES", "0")
    want = mr.admm(N, b, [p()], iters=12)
    monkeypatch.setenv("MRLANG_PLACES", "5")
    got = mr.admm(N, b, [p()], iters=12)
    assert (got - want).norm() <= 2e-3 * want.norm()


def test_the_step_of_every_part_is_its_own(monkeypatch):
    """What one part's largest eigenvalue allows is far too long a step for the next,
    whose maps are larger."""
    N, b = _phased((12, 14, 12))
    louder = Diagonal(torch.linspace(0.3, 2, 12).expand(12, 14, 12).contiguous())
    N = louder @ N @ louder
    prior = mr.priors.TotalVariation((0, 1), 0.02 * float(b.abs().mean()))
    monkeypatch.setenv("MRLANG_PLACES", "0")
    want = mr.pridu(N, b, prior, iters=3000)
    monkeypatch.setenv("MRLANG_PLACES", "3")
    parts = _places.plan(N, [prior], b, CPU, 12, 4)
    assert isinstance(parts, _items.Items) and parts.few is not None
    assert _rel(mr.pridu(N, b, prior, iters=3000), want) < 1e-2


def test_a_network_learns_on_a_few_places_after_others(monkeypatch):
    """The gradient goes back through the adjoint of every part's product: it was
    that of the whole image, and wrote past the arrays of the part."""
    N, b = _phased()
    weight = 0.02 * float(b.abs().mean())

    def run(places):
        monkeypatch.setenv("MRLANG_PLACES", places)
        given = b.clone().requires_grad_()
        prior = mr.priors.TotalVariation(
            (0, 1), torch.nn.Parameter(torch.tensor(weight))
        )
        block = mr.ADMMBlock(prior, rho=0.5, cg_iters=60, cg_tol=1e-7)
        x = mr.Unrolled(block.requires_grad_(), 3)(N, given)
        value = (x * x.conj().roll(3, 1)).real.sum()
        return torch.autograd.grad(value, [given, *block.parameters()])

    for got, want in zip(run("3"), run("0"), strict=True):
        assert _rel(got, want) < 1e-3


@pytest.mark.parametrize("threads", [1, 3, 4])
def test_parts_are_brought_and_put_back_by_all_threads(threads, monkeypatch):
    """Places along the last axis, what lies beside them in one piece: every thread has
    some of it, and none of them another's."""
    g = torch.Generator().manual_seed(7)
    shape = (70, 66, 20)
    pattern = (torch.rand(70, 66, 1, generator=g) < 0.5).float()
    A = mr.Sense(_complex((2, *shape), g), mask=pattern)
    b = _complex(shape, g)
    want = mr.cg(A.N, b, iters=30, lam=0.5)
    monkeypatch.setenv("MRLANG_PLACES", "7")
    parts = _places.plan(A.N, [], b, CPU, 12, 4)
    assert isinstance(parts, _items.Items) and parts.few is not None
    before = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        assert _rel(mr.cg(A.N, b, iters=30, lam=0.5), want) < 1e-3
    finally:
        torch.set_num_threads(before)


def test_the_passes_of_a_few_places_wait_for_the_next_solve():
    """Without what they packed, which would be maps that nobody reads."""
    N, _ = _phased()
    passes = _composed.composed(N, CPU)
    few = _composed.few(passes, 2, 3, CPU)
    at = few.at(4)._passes.at
    other = _composed.few(passes, 2, 3, CPU)
    assert other._passes.at != at  # two solves at once have one each
    del few
    again = _composed.few(passes, 2, 3, CPU)
    assert again._passes.at == at
    with pytest.raises(RuntimeError, match="did not run"):
        again._apply_native(torch.zeros(again.ishape, dtype=torch.complex64))


def _from_kernels():
    g = torch.Generator().manual_seed(8)
    shape = 64, 96, 80
    C = mr.CoilKernels(_complex((4, 9, 9, 9), g), shape)
    F = FFT(C.oshape, axes=(-3, -2, -1))
    A = (
        mr.Sampling((torch.rand(1, 96, 80, generator=g) < 0.5).float(), F.oshape)
        @ F
        @ C
    )
    return A, _complex(shape, g)


@pytest.mark.parametrize("budget", [None, 3 * 2**19])
def test_a_solve_makes_its_maps_once_where_they_fit(budget, monkeypatch):
    """Otherwise every iteration makes them, and holds a few numbers meanwhile."""
    monkeypatch.setattr(_composed, "WHOLE_MAPS", 0)
    monkeypatch.setenv("MRLANG_PLACES", "4")
    A, x = _from_kernels()
    asked, few = [], _composed.few

    def told(passes, axis, size, device, most=0):
        asked.append((size, most))
        return few(passes, axis, size, device, most)

    want = mr.cg(A.N, x, iters=6, lam=0.5)
    monkeypatch.setattr(_composed, "few", told)
    with mr.memory(budget=budget):
        got = mr.cg(A.N, x, iters=6, lam=0.5)
    assert _rel(got, want) < 1e-5
    size, most = asked[-1]
    full = 8 * 4 * size * 96 * 80
    assert most >= full if budget is None else 0 <= most < full


def _sum_or_frames(kind, shape=(10, 12, 14), coils=3, frames=4, kernels=False):
    """Shots with a phase and a pattern each, or frames with a pattern each, both alike
    along the last axis; or frames with maps of their own too, an encoding each."""
    g = torch.Generator().manual_seed(3)
    image = (frames, *shape) if kind == "frames" else shape
    if kind == "series":
        terms = [
            (1.0, _sum_or_frames("one", shape, n, kernels=kernels)[0])
            for n in (2, 3, 4, 3)
        ]
        return _Block(terms, 0, 0, True, True), _complex((4, *shape), g)
    full = (coils, *image)
    if kernels:
        C = mr.CoilKernels(_complex((coils, 5, 6, 7), g), image)
    else:
        C = mr.Coils(_complex((coils, *shape), g), image)
    right = FFT(full, axes=(-3, -2, -1)) @ C
    if kind != "shots":
        pattern = (torch.rand((*image[:-1], 1), generator=g) > 0.4).float()
        return right.H @ Diagonal(pattern, full) @ right, _complex(image, g)
    N = None
    for _ in range(3):
        phase = torch.polar(torch.ones(shape), torch.randn(shape, generator=g))
        shot = right @ Diagonal(phase, shape)
        pattern = (torch.rand((*shape[:2], 1), generator=g) > 0.6).float()
        term = shot.H @ Diagonal(pattern, full) @ shot
        N = term if N is None else N + term
    return N, _complex(shape, g)


@pytest.mark.parametrize("size", [1, 4])
@pytest.mark.parametrize("kind", ["frames", "series", "shots"])
@pytest.mark.parametrize("kernels", [False, True])
def test_sums_and_frames_go_a_few_places_at_a_time(kind, size, kernels, monkeypatch):
    """Frames with a pattern each together, and a sum term by term: cg and a network's
    gradient as with all places at once."""
    monkeypatch.setattr(_composed, "WHOLE_MAPS", 0)
    N, b = _sum_or_frames(kind, kernels=kernels)
    monkeypatch.setenv("MRLANG_PLACES", str(size + 1))
    plan = _places.plan(N, [], b, CPU, 30, 4)
    assert type(plan) is _items.Items
    assert plan.found.axes == (b.dim() - 1,) and plan.found.few is not None
    assert plan.size > 1

    def run():
        x = b.clone().requires_grad_()
        weight = torch.tensor(0.02, requires_grad=True)
        block = mr.ADMMBlock(mr.priors.L1(weight), rho=0.5, cg_iters=40, cg_tol=1e-7)
        y = mr.Unrolled(block, 3)(N, x)
        return (
            mr.cg(N, b, iters=80, lam=0.2, tol=1e-7),
            y.detach(),
            *torch.autograd.grad(y.abs().square().sum(), (x, weight)),
        )

    few = run()
    monkeypatch.setenv("MRLANG_PLACES", "0")
    for got, want in zip(few, run(), strict=True):
        assert _rel(got, want) < 1e-3


def test_refuse_unversioned_place_packing():
    """The old five-argument ABI interprets the new byte limit as a pointer."""

    class OldLibrary:
        @staticmethod
        def mrlang_lines_any_few(*args):
            pytest.fail("unsafe call to old place packing ABI")

    class Passes:
        _lib = OldLibrary()
        _kept = {}
        ishape = oshape = (3, 5)

    assert _composed.few(Passes(), 0, 1, CPU, most=32) is None
