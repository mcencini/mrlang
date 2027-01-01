"""One order of the axes for a whole solve (mrlang/_layout.py): the same
answer as with the arrays left as they are, whatever the solver and prior."""

import mrlang as mr
import pytest
import torch
from mrlang import _call, _layout, _runtime, _stream
from mrlang._coils import Made
from mrlang._native import Pool, Program


@pytest.fixture(autouse=True)
def single_precision(request, monkeypatch):
    """What these compare to a loop in Python is held as that holds it."""
    if "halves" not in request.node.name:
        monkeypatch.setenv("MRLANG_HALVES", "0")


P = mr.priors
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def _all_places(monkeypatch):
    """Solves of the whole volume; a few places at a time: test_places.py."""
    monkeypatch.setenv("MRLANG_PLACES", "0")


@pytest.fixture(autouse=True)
def _four_threads():
    """The line kernels leave these few planes to the plain kernel where most
    threads would have none (``side_by_side`` in lines.cuh)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 4))
    yield
    torch.set_num_threads(threads)


def _problem(rank=0, axis=2, storage=None, whole=False, shape=(16, 18, 20)):
    """A volume with a pattern alike along ``axis`` (given in full if
    ``whole``), and with ``rank`` a basis over 5 frames."""
    g = torch.Generator().manual_seed(3)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    size = [n if a != axis else 1 for a, n in enumerate(shape)]
    frames = (5,) if rank else ()
    mask = (torch.rand(*frames, *size, generator=g) < 0.6).float()
    if whole:
        mask = mask.expand(*frames, *shape).contiguous()
    basis = None
    if rank:
        basis = torch.linalg.qr(torch.randn(5, rank, generator=g))[0].T.contiguous()
    E = mr.Sense(maps, mask=mask, basis=basis, storage=storage)
    x = torch.randn(E.ishape, dtype=torch.complex64, generator=g)
    return E, E.H(E(x))


def _both(monkeypatch, run):
    """``run()`` with the axes left alone and in the solve's own order."""
    plans, plan = [], _layout.plan

    def seen(*args, **more):
        plans.append(plan(*args, **more))
        return plans[-1]

    monkeypatch.setattr(_layout, "plan", seen)
    monkeypatch.setattr(_layout, "ORDERED", False)
    left = run()
    assert not any(plans)
    monkeypatch.setattr(_layout, "ORDERED", True)
    turned = run()
    assert any(plans)
    return left, turned


def _close(a, b, limit=2e-5):
    assert a.shape == b.shape
    assert (a - b).norm() / a.norm() < limit


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("whole", [False, True])
def test_the_normal_operator_is_the_same_in_the_other_order(axis, rank, storage, whole):
    E, b = _problem(rank, axis, storage, whole)
    flat = _layout._flat(E.N)
    order = flat.order
    assert flat.coils == 3 and flat.count == max(rank, 1)
    lead = int(rank > 0)
    assert order[0] == lead + axis
    laid = _layout.Order(order, flat.normal())
    if not _runtime.line_kernel(laid.normal, CPU):
        pytest.skip("no CPU line kernels")
    x = laid.there(b)
    assert x.shape[0] == b.shape[lead + axis]
    assert torch.equal(laid.back(x), b)
    before = _runtime.LINE_CALLS["fused"]
    _close(E.N(b), laid.back(laid.normal(x)), 1e-6)
    assert _runtime.LINE_CALLS["fused"] > before


def test_a_pattern_that_varies_along_every_axis_stays():
    maps = torch.randn(3, 16, 18, 20, dtype=torch.complex64)
    E = mr.Sense(maps, mask=(torch.rand(16, 18, 20) < 0.5).float())
    assert _layout._flat(E.N) is None


PRIORS = {
    "l1": lambda j: P.L1(0.05, joint_axes=j),
    "wavelet": lambda j: P.Wavelet((-3, -2, -1), 0.05, joint_axes=j),
    "planes": lambda j: P.Wavelet((-1, -2), 0.05, joint_axes=j),
    "low rank": lambda j: P.LocallyLowRank((-3, -2, -1), 0.02, block=2),
    "in turn": lambda j: P.Successive(P.L1(0.05), P.NonNegative()),
}


@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("name", PRIORS)
@pytest.mark.parametrize("watched", [True, False])
def test_fista_in_another_order_of_the_axes(name, rank, watched, monkeypatch):
    """Not watched, nothing asks for a whole image between the iterations: the
    product runs in the same trip as the passes, place after place."""
    E, b = _problem(rank)
    joint = (0,) if rank else ()
    seen = []

    def run():
        prior = PRIORS[name](joint)  # with its random shifts from the start
        watch = lambda i, x: seen.append(x.clone())  # noqa: E731
        with torch.no_grad():
            return mr.fista(
                E.N, b, prior, iters=6, step=0.2, monitor=watch if watched else None
            )

    left, turned = _both(monkeypatch, run)
    _close(left, turned)
    assert len(seen) == 12 * watched
    for a, c in zip(seen[:6], seen[6:], strict=True):
        _close(a, c)


@pytest.mark.parametrize("rank", [0, 3])
def test_admm_in_another_order_of_the_axes(rank, monkeypatch):
    E, b = _problem(rank)
    joint = (0,) if rank else ()

    def run():
        priors = [
            P.TotalVariation((-3, -2, -1), 0.05, joint_axes=joint),
            P.Wavelet((-2, -1), 0.02, joint_axes=joint),
        ]
        with torch.no_grad():
            return mr.admm(E.N, b, priors, iters=5, cg_iters=4, x0=0.5 * b)

    _close(*_both(monkeypatch, run))


@pytest.mark.parametrize("name", ["l1", "box", "l2", "wavelet", "both"])
@pytest.mark.parametrize("rank", [0, 3])
def test_admm_whose_splits_share_a_trip_with_the_solve(name, rank, monkeypatch):
    """Without a transform the last step of a linear solve, those of the splits
    and the first product of the next solve go through the image together."""
    E, b = _problem(rank)
    joint = (0,) if rank else ()

    def run():
        priors = {
            "l1": [P.L1(0.05, joint_axes=joint)],
            "box": [P.NonNegative()],
            "l2": [P.L2(0.1)],
            "wavelet": [P.Wavelet((-2, -1), 0.02, joint_axes=joint)],
            "both": [P.L1(0.05), P.NonNegative(), P.Wavelet((-2, -1), 0.02)],
        }[name]
        seen = []
        with torch.no_grad():
            x = [
                mr.admm(E.N, b, priors, iters=7, cg_iters=3, **more)
                for more in (
                    {},
                    {"x0": 0.5 * b, "cg_tol": 1e-3},
                    {"rho": [1.0, 1.0, 0.5, 0.5]},
                    {"monitor": lambda i, x: seen.append(x.clone())},
                )
            ]
        return torch.stack([*x, *seen])

    _close(*_both(monkeypatch, run))


@pytest.mark.parametrize("rank", [0, 3])
def test_cg_in_another_order_of_the_axes(rank, monkeypatch):
    E, b = _problem(rank)

    def run():
        return torch.stack(
            [
                mr.cg(E.N, b, lam=0.1, iters=12, **more)
                for more in ({}, {"tol": 1e-3}, {"x0": 0.5 * b}, {"tol": 1e-2, "x0": b})
            ]
        )

    with torch.no_grad():
        _close(*_both(monkeypatch, run))


@pytest.mark.parametrize("alike", [True, False])
@pytest.mark.parametrize("solver", ["fista", "admm"])
def test_shots_with_a_phase_each_in_another_order_of_the_axes(
    solver, alike, monkeypatch
):
    """The shots have maps in common, or each its own; no copy of either."""
    g, shape = torch.Generator().manual_seed(4), (12, 16, 20)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g) / 4
    turns = 6 * torch.rand(3, *shape, generator=g)
    masks = (torch.rand(3, *shape[:2], 1, generator=g) < 0.4).float()
    A = mr.stack(
        [
            mr.Sense(maps if alike else (1 + 0.2 * i) * maps, mask=masks[i])
            @ mr.Diagonal(torch.polar(torch.ones(shape), turns[i]), shape)
            for i in range(3)
        ]
    )
    b = A.N(torch.randn(shape, dtype=torch.complex64, generator=g))
    tv, lies, ways = P.TotalVariation((-3, -2, -1), 0.02), _layout.Several.lies, []

    def seen(self, *args):
        ways.append(self)
        return lies(self, *args)

    monkeypatch.setattr(_layout.Several, "lies", seen)

    def run():
        if solver == "fista":
            return mr.fista(A.N, b, P.Wavelet((-3, -2, -1), 0.02), step=0.1, iters=20)
        return mr.admm(A.N, b, tv, rho=0.5, iters=20, cg_iters=10)

    with torch.no_grad():
        _close(*_both(monkeypatch, run))
        assert ways
        _close(run(), run())  # the operator and its plans serve again


@pytest.mark.parametrize("solver", ["fista", "admm", "a field"])
def test_gradients_in_another_order_of_the_axes(solver, monkeypatch):
    E, b = _problem()

    def run():
        data = b.clone().requires_grad_()
        weight = torch.tensor(0.05, requires_grad=True)
        if solver == "fista":
            x = mr.fista(E.N, data, P.L1(weight), iters=40, step=0.2)
        elif solver == "a field":  # whose directions are settled in another order
            tgv = P.TotalGeneralizedVariation((-3, -1), weight)
            x = mr.admm(E.N, data, tgv, iters=200, rho=1.0)
        else:
            tv = P.TotalVariation((-3, -1), weight)
            x = mr.admm(E.N, data, tv, iters=20, rho=1.0)
        x.abs().square().sum().backward()
        return torch.cat([data.grad.flatten(), weight.grad.reshape(1).to(b.dtype)])

    _close(*_both(monkeypatch, run), 1e-3)


def test_a_prior_that_cannot_say_leaves_the_axes_alone(monkeypatch):
    E, b = _problem()
    monkeypatch.setattr(_layout, "ORDERED", True)
    plan = _layout.plan
    assert plan(E.N, [lambda v, step: v], b, None, 50) is None
    low = -torch.ones(b.shape[-1], 1)  # another one at every place
    assert plan(E.N, [P.Box(low, -low)], b, None, 50) is None


@pytest.mark.parametrize("rank", [0, 3])
def test_what_a_kernel_says_of_its_places(rank):
    """What one place more along the first axis changes in the arguments: the
    addresses and the number of places, of the image, the maps, the answer."""
    from mrlang._native import PLACES

    if _runtime.cpu_lines() is None:
        pytest.skip("no CPU line kernels")
    E, b = _problem(rank)

    def moves(normal):
        x = torch.zeros(normal.ishape, dtype=torch.complex64)
        (step,) = Program(normal, Pool([x, x.clone()])).steps
        return [step.moves[i] for i in range(step.count)] if step.moves else None

    flat = _layout._flat(E.N).normal()
    if not _runtime.line_kernel(flat, CPU):
        pytest.skip("not built")
    found = moves(flat)
    # A kernel is told the shape of all three, passes how many places there are.
    assert found.count(PLACES) in (1, 3)
    assert max(found) == 8 * b.numel() // flat.ishape[0]
    assert moves(E.N) is None  # transformed along every axis


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("kind", ["phase", "real", "shots", "real shots"])
def test_a_phase_goes_into_the_maps_as_they_are_read(
    axis, rank, storage, kind, monkeypatch
):
    if rank and "real" in kind:
        pytest.skip("a real image has no coefficients of a complex basis")
    E, b = _problem(rank, axis, storage)
    shape = b.shape[-3:]
    g = torch.Generator().manual_seed(6)
    turn = lambda: torch.exp(1j * torch.rand(shape, generator=g))  # noqa: E731
    if kind == "phase":
        N = (E @ mr.Diagonal(turn(), b.shape)).N
    elif kind == "real":
        N = (E @ mr.RealImage(turn())).N
    else:
        each = [(E @ mr.Diagonal(turn(), b.shape)).N for _ in range(3)]
        N = each[0] + each[1] + each[2]
        if "real" in kind:
            R = mr.RealImage(turn())
            N = R.H @ N @ R
    b = N(b).detach()
    maps = E._factors()[-1].weights.clone()

    def run():
        prior = P.Wavelet((-3, -2, -1), 0.05)
        with torch.no_grad():
            return mr.fista(N, b, prior, iters=6, step=0.1)

    # Those in half precision are rounded once more, by as much as when stored.
    limit = 2e-5 if storage is None else 2e-2
    _close(*_both(monkeypatch, run), limit)
    assert torch.equal(maps, E._factors()[-1].weights)


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("rank", [0, 3])
def test_maps_and_phase_in_the_loop_are_those_of_a_copy(storage, rank):
    """The loop's own product of the two against PyTorch's, on the same kernel."""
    E, b = _problem(rank, 1, storage)
    flat = _layout._flat(E.N)
    g = torch.Generator().manual_seed(5)
    phase = torch.exp(1j * torch.rand(b.shape[-3:], generator=g))
    made = flat.lies(phase)
    if not _runtime.line_kernel(made, CPU):
        pytest.skip("no CPU line kernels")
    room = flat.room(flat.image[0], CPU)
    flat.fill(room, 0, phase)
    copied = flat.around(room, flat.between)
    turned = _layout.Order(flat.order, made).there(b)
    program = Program(made, Pool([turned, turned.clone()]))
    step = program.steps[0]
    assert step.gather
    # Passes read a phase beside maps in half precision, which are not rounded again.
    apart = storage is not None and not _runtime.compiled(made, CPU)
    assert apart or step.gather.contents.times
    with torch.no_grad():
        here = mr.cg(made, turned, lam=0.1, iters=8)
        there = mr.cg(copied, turned, lam=0.1, iters=8)
        # The copy was rounded once more where they are apart.
        _close(copied(turned), made(turned), 5e-3 if apart else 1e-6)
    # A product halfway between two bfloat16 may go to either: one in 10^4 does.
    _close(there, here, 1e-6 if storage is None else 1e-2 if apart else 5e-4)


def test_the_axes_along_which_a_prior_looks():
    P, every = mr.priors, _layout.EVERY
    looks = _layout.looks
    assert looks(P.L1(0.1), 3) == (0, False)
    assert looks(P.L1(0.1, joint_axes=0), 4) == (1, False)
    assert looks(P.L1(torch.ones(4, 5, 6)), 3) == (0, True)
    assert looks(P.TotalVariation((-2, -1), 0.1), 3) == (0b110, False)
    assert looks(P.Wavelet((-1,), 0.1), 3) == (0b100, False)
    assert looks(lambda v, step: v, 3) == (every, False)
    both = P.Average(P.Wavelet((-1,), 0.1), P.L1(0.1, joint_axes=0))
    assert looks(both, 4) == (0b1001, False)
    low = P.LocallyLowRank((-2, -1), 0.1, joint_axes=0)
    assert looks(low, 4) == (0b1101, False)
    assert looks(P.LocallyLowRank((-2, -1), 0.1), 4)[0] == every


def test_a_card_copies_the_maps_where_much_more_is_free():
    maps, points = 1 << 30, 256**3  # 8 coils: 1 GiB, and two images of 128 MiB
    as_they_lie, copied, lent = 0, 1, 2

    def way(applications, spare, copies=True, lend=False, asked=-1):
        given = applications, maps, points, spare << 30, copies, lend, asked
        return _call.extension().turned_on_card(*given)

    assert way(10, 10) == copied
    assert way(10, 9) == as_they_lie
    assert way(2, 40) == as_they_lie  # few products
    assert way(10, 10, copies=False) == as_they_lie
    assert way(5, 9, lend=True) == way(5, 40, copies=False, lend=True) == lent
    assert way(2, 40, lend=True) == way(5, 40, lend=True, asked=0) == as_they_lie
    assert way(2, 40, lend=True, asked=2) == lent
    assert way(10, 40, copies=False, lend=True, asked=1) == copied


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("storage", [None, torch.bfloat16])
def test_a_known_phase_goes_into_the_maps_of_that_order(
    axis, rank, storage, monkeypatch
):
    E, _ = _problem(rank, axis, storage)
    g = torch.Generator().manual_seed(4)
    maps = E._factors()[-1].weights.clone()
    phase = torch.polar(torch.ones(16, 18, 20), torch.randn(16, 18, 20, generator=g))
    R = E @ mr.RealImage(phase, E.ishape)
    b = R.H(R(torch.randn(R.ishape, generator=g) + 0j))
    limit = 1e-5 if storage is None else 5e-3  # maps rounded once more
    left, turned = _both(monkeypatch, lambda: mr.cg(R.N, b, lam=0.1, iters=8))
    _close(left, turned, limit)
    assert not turned.imag.any()
    # The start may have an imaginary part, which a real step leaves alone.
    x0 = torch.randn(R.ishape, dtype=torch.complex64, generator=g)
    solve = lambda: mr.cg(R.N, b, lam=0.1, x0=x0, iters=8)  # noqa: E731
    _close(*_both(monkeypatch, solve), limit)
    prior = P.TotalVariation((-2, -1), 1e-2)
    _close(*_both(monkeypatch, lambda: mr.admm(R.N, b, prior, iters=3)), limit)
    assert torch.equal(maps, E._factors()[-1].weights)


@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("slab", [1, 2, 3])
def test_a_few_coils_at_a_time_in_another_order_of_the_axes(rank, slab, monkeypatch):
    """Every slab has its own coils' maps, not the first ones or all of them."""
    monkeypatch.setattr(_layout, "ORDERED", True)
    E, b = _problem(rank)
    order, _ = _layout.plan(E.N, [], b, CPU, 10)
    turned = order.there(b)
    with mr.memory(slab=slab), torch.no_grad():
        _close(E.N(b), order.back(order.normal(turned)))


@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("solver", ["cg", "fista", "admm"])
@pytest.mark.parametrize("coils", [0.5, 2, 8])
def test_solves_under_a_small_budget(solver, rank, coils):
    """What the planner does by itself with less memory than the maps take, or
    little more, changes no image."""
    E, b = _problem(rank)

    def run():
        if solver == "cg":
            return mr.cg(E.N, b, lam=0.1, iters=12)
        if solver == "fista":
            return mr.fista(E.N, b, P.Wavelet((-3, -1), 0.05), iters=12, step=0.2)
        return mr.admm(E.N, b, P.TotalVariation((-3, -1), 0.05), iters=5, rho=1.0)

    with torch.no_grad():
        free = run()
        with mr.memory(budget=int(coils * b.numel() * b.element_size())):
            _close(free, run())


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
def test_places_that_lie_in_front_lose_their_transform_alone_too(storage):
    """A plain product, without a solve around it, on a card (``outermost``)."""
    if _runtime.lines() is None:
        pytest.skip("needs lines_cuda.so")
    g = torch.Generator().manual_seed(2)
    maps = torch.randn(3, 6, 16, 12, dtype=torch.complex64, generator=g)
    mask = (torch.rand(16, 12, generator=g) < 0.4).float()
    A = mr.Sense(maps, mask=mask, storage=storage)
    found = _layout._flat(A.N, axes=(0,))
    x = torch.randn(6, 16, 12, dtype=torch.complex64, generator=g)
    made = found.normal()
    assert _runtime.line_kernel(made, torch.device("cuda"))
    want = A.N(x)
    assert (made(x) - want).norm() / want.norm() < 1e-5
    # Maps in host memory go over a slab at a time, and a readout that lies
    # innermost has a kernel of its own (``columns``).
    assert _layout.outermost(A.N, torch.device("cuda")) is None
    other = (torch.rand(6, 16, 1, generator=g) < 0.4).float()
    B = mr.Sense(maps, mask=other.expand(6, 16, 12))
    assert _layout._flat(B.N, axes=(0,)) is None


def test_maps_are_held_twice_only_where_asked_for():
    assert not _stream.copies()
    with mr.memory(copies=True):
        assert _stream.copies()
        with mr.memory(budget="1GiB"):
            assert _stream.copies()
        with mr.memory(copies=False):
            assert not _stream.copies()
    assert not _stream.copies()


card = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")


@card
@pytest.mark.parametrize("dtype", [torch.complex64, torch.float32, torch.bfloat16])
def test_a_card_turns_arrays_by_squares(dtype):
    """``_layout.contiguous`` is ``contiguous``, whatever axis comes last."""
    x = torch.randn(3, 40, 33, 70, device="cuda").to(dtype)
    pairs = torch.randn(3, 40, 33, 70, 2, device="cuda").to(dtype)
    for order in [(0, 3, 1, 2), (3, 0, 1, 2), (0, 2, 1, 3), (3, 2, 1, 0)]:
        for y in (x.permute(order), x.permute(order)[:, 3:30], x[0].permute(2, 0, 1)):
            assert torch.equal(_layout.contiguous(y), y.contiguous())
        y = pairs.permute(*order, 4)
        assert torch.equal(_layout.contiguous(y), y.contiguous())


@card
@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("prior", ["wavelet", "tv"])
def test_a_solve_in_slice_order_on_a_card(prior, storage, monkeypatch):
    """With the maps copied in the order of the planes the iterates are the same."""
    g = torch.Generator().manual_seed(3)
    shape = (32, 48, 40)
    maps = torch.randn(4, *shape, dtype=torch.complex64, generator=g)
    maps = (maps / maps.abs().square().sum(0).sqrt()).cuda()
    mask = (torch.rand(32, 48, 1, generator=g) < 0.5).float().cuda()
    A = mr.Sense(maps, mask=mask, storage=storage)
    b = A.H(A(torch.randn(shape, dtype=torch.complex64, generator=g).cuda()))
    found = {}
    given = [(t, t.clone()) for t in (A.N._factors()[-1].weights, b)]
    for asked in ("0", "1", "2"):
        monkeypatch.setenv("MRLANG_TURNED", asked)
        laid = _layout.plan(A.N, [], b, None, 10)
        assert (laid is not None) == (asked == "1")
        if prior == "wavelet":
            P = mr.priors.Wavelet((0, 1, 2), 0.01, randshift=False)
            found[asked] = mr.fista(A.N, b, P, step=0.9, iters=8)
        else:
            P = mr.priors.TotalVariation((0, 1, 2), 0.01)
            found[asked] = mr.admm(A.N, b, P, rho=0.3, iters=6, cg_iters=4)
    for asked in ("1", "2"):
        assert (found[asked] - found["0"]).norm() / found["0"].norm() < 1e-4
    # Turned where they lie, the maps and the data came back.
    assert all(torch.equal(t, before) for t, before in given)


@pytest.mark.parametrize("kernels", [False, True], ids=["maps", "kernels"])
def test_a_basis_on_a_card_leaves_out_the_transform_along_the_readout(
    kernels, monkeypatch
):
    if _runtime.lines() is None or not _runtime.transforms(16):
        pytest.skip("needs lines_cuda.so")
    monkeypatch.setenv("MRLANG_COLUMNS", "1")
    monkeypatch.setattr(_runtime, "series_fits", lambda *a, **k: False)
    monkeypatch.setattr(_runtime, "strung_fits", lambda *a: False)
    g = torch.Generator().manual_seed(1)
    image = (3, 16, 16, 12)
    if kernels:
        given = torch.randn(4, 6, 6, 6, dtype=torch.complex64, generator=g)
        C = mr.CoilKernels(given, image)
    else:
        given = torch.randn(4, 1, *image[1:], dtype=torch.complex64, generator=g)
        C = mr.Coils(given, image)
    F = mr.FFT(C.oshape, axes=(2, 3, 4), centred=False)
    w = torch.randn(6, *image[1:3], 1, generator=g).expand(6, *image[1:])
    N = C.H @ F.H @ mr.Mix(w, C.oshape, axis=1, packed=True) @ F @ C
    assert _layout.columns(N, torch.device("cuda")) is None  # more than a block holds
    monkeypatch.setattr(_runtime, "series_fits", lambda *a, **k: True)
    made = _layout.columns(N, torch.device("cuda"))
    assert [f.axes for f in made._factors() if isinstance(f, mr.FFT)] == [(2, 3)]
    # Maps kept as kernels are made for the coils of a slab, beside the kernel.
    assert made._whole is not kernels
    x = torch.randn(image, dtype=torch.complex64, generator=g)
    want = N(x)
    assert (made(x) - want).norm() < 1e-6 * want.norm()
    # Or in it, for all coils of a few places, where a block holds that.
    monkeypatch.setattr(_runtime, "strung_fits", lambda *a: True)
    monkeypatch.setattr(_runtime, "line_kernel", lambda op, device: True)
    made = _layout.columns(N, torch.device("cuda"))
    assert made._whole and (type(made._factors()[-1]) is Made) is kernels
    assert (made(x) - want).norm() < 1e-6 * want.norm()


def test_what_a_solve_found_of_the_encoding_is_kept_until_a_weight_changes():
    E, b = _problem()
    N = E.N
    found = _layout._flat(N)
    assert found is not None and _layout._flat(N).between is found.between
    before = mr.cg(N, b, iters=5, lam=0.1)
    N._factors()[-1].weights.mul_(0.5)  # the maps
    assert _layout._flat(N) is not found
    again = mr.cg(N, b, iters=5, lam=0.1)
    fresh = mr.cg(lambda x: N(x), b, iters=5, lam=0.1)
    assert float((before - again).norm()) > 1e-2 * float(again.norm())
    assert float((again - fresh).norm()) < 1e-5 * float(again.norm())


@pytest.mark.parametrize("phased", [False, True])
def test_a_second_solve_plans_nothing_again(phased, monkeypatch):
    """The operator in the other order stays with the one it stands for, and what is
    planned for it with that, until a weight is written into."""
    monkeypatch.setattr(_layout, "ORDERED", True)
    E, b = _problem()
    maps = E._factors()[-1].weights
    if phased:
        g = torch.Generator().manual_seed(5)
        phase = torch.polar(torch.ones(b.shape), torch.rand(b.shape, generator=g))
        E = E @ mr.Diagonal(phase, b.shape)
    N = E.N
    laid, _ = _layout.plan(N, [], b, None, 20)
    again, _ = _layout.plan(N, [], b, None, 20)
    assert again.normal is laid.normal and again is not laid
    before = mr.cg(N, b, lam=0.1, iters=4)
    made, begin = [], type(laid.normal).__init__

    def counted(self, *given, **named):
        made.append(self)
        begin(self, *given, **named)

    monkeypatch.setattr(type(laid.normal), "__init__", counted)
    assert torch.equal(mr.cg(N, b, lam=0.1, iters=4), before)
    assert not made or phased  # what is inside the phase is a product of its own
    maps.mul_(0.5)
    changed, _ = _layout.plan(N, [], b, None, 20)
    assert changed.normal is not laid.normal
    after = mr.cg(N, b, lam=0.1, iters=4)
    monkeypatch.setattr(_layout, "ORDERED", False)
    _close(after, mr.cg(N, b, lam=0.1, iters=4))
    assert (after - before).norm() > 1e-2 * after.norm()


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("kind", ["maps", "phase", "basis", "basis and phase"])
def test_passes_run_a_place_at_a_time_in_a_solve(storage, kind, monkeypatch):
    """Those of one place, on the arrays of any, by several threads at once: as all
    places together, and as a kernel that was compiled for the product."""
    from mrlang import _composed

    E, b = _problem(3 if "basis" in kind else 0, 1, storage)
    flat = _layout._flat(E.N)
    g = torch.Generator().manual_seed(7)
    phase = torch.exp(1j * torch.rand(b.shape[-3:], generator=g))
    turned = _layout.Order(flat.order, None).there(b)

    def solved():
        made = flat.lies(phase if "phase" in kind else None)
        if not _runtime.line_kernel(made, CPU):
            pytest.skip("no CPU line kernels")
        with torch.no_grad():
            priors = P.Wavelet((-2, -1), 0.05)
            return made, mr.fista(made, turned, priors, iters=5, step=0.1)

    def undone():
        """No trial: on many cores it finds the kernels of the parts faster."""
        monkeypatch.undo()
        monkeypatch.setattr(_composed, "_taken", lambda op, passes, device: passes)

    undone()
    monkeypatch.setattr(_runtime, "compiled", lambda op, device: False)
    made, one = solved()
    passes = _composed.chosen(made, CPU, torch.complex64)
    assert passes is not None and passes.by_places() is not None
    program = Program(made, Pool([turned, turned.clone()]))
    assert program.steps[0].moves and not program.calls
    monkeypatch.setattr(_composed, "_by_places", lambda passes: None)
    limit = 1e-5 if storage is None else 2e-2
    _close(one, solved()[1], limit)
    undone()
    _close(one, solved()[1], limit)


@pytest.mark.parametrize("listed", [False, True])
def test_frames_with_lines_of_their_own_at_a_size_where_places_are_listed(
    listed, monkeypatch
):
    """By the general passes, and by the kernel of the list where it is asked for."""
    if listed:
        monkeypatch.setenv("MRLANG_COLUMNS", "1")
    g = torch.Generator().manual_seed(1)
    n, frames = (256, 256), 20
    maps = torch.randn(8, *n, dtype=torch.complex64, generator=g)
    lines = (torch.rand(frames, n[0], 1, generator=g) < 0.2).float()
    basis = torch.linalg.qr(torch.randn(frames, 4, generator=g))[0].T.contiguous()
    E = mr.Sense(maps, mask=lines.expand(frames, *n).contiguous(), basis=basis)
    x = torch.randn(E.ishape, dtype=torch.complex64, generator=g)
    N = E.N
    y = N(x)
    assert listed == any(getattr(f, "_in_lines", False) for f in N._kept.values())
    _close(E.H(E(x)), y, 1e-5)


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("solver", ["admm", "admm in halves", "fista"])
def test_real_images_are_turned_on_a_card_as_complex_ones_are(
    solver, known, monkeypatch
):
    """ADMM took twice as long for an image known to be real (A40, 192^3, 60 ms for 32):
    the constraint hid the encoding from the plan, whose kernel then turned the maps in
    every product.  Here the plan of a card with the kernels of a processor."""
    from mrlang import _composed, _places, _solvers

    monkeypatch.setenv("MRLANG_HALVES", str(int("halves" in solver)))
    g = torch.Generator().manual_seed(3)
    shape = 24, 28, 32
    maps = torch.randn(6, *shape, dtype=torch.complex64, generator=g)
    mask = (torch.rand(24, 28, 1, generator=g) < 0.5).float()
    turns = torch.polar(torch.ones(shape), 6 * torch.rand(shape, generator=g))
    A = mr.Sense(maps, mask=mask) @ mr.RealImage(turns if known else None, shape)
    b = A.H(A(torch.randn(shape, generator=g) + 0j))

    def solve():
        if solver == "fista":
            return mr.fista(A.N, b, mr.priors.L1(0.05), step=0.01, iters=5)
        prior = mr.priors.TotalVariation((0, 1, 2), 0.05)
        return mr.admm(A.N, b, prior, rho=0.3, iters=6, cg_iters=5)

    want = solve()

    class Lent(_layout.Lending):
        def maps(self, maps, order):
            return maps.permute(0, *(1 + a for a in order)).contiguous()

        def volume(self, x, order):
            volumes.append(tuple(x.shape))
            return x.permute(order).contiguous()

    class Extension:
        def __getattr__(self, name):
            return getattr(extension, name)

        def turned_on_card(self, *_):
            return _layout.LENT

    extension = _layout.extension()
    orders, pairs, volumes, in_pairs = [], [], [], _solvers._in_pairs

    def plan(normal, priors, b, device, times, lend=None):
        laid = _layout._on_card(normal, priors, b, times, lend)
        orders.append(laid and laid[0].order)
        return laid

    def seen(*given):
        made = in_pairs(*given)
        pairs.append(made and tuple(made[1].shape))
        return made

    monkeypatch.setattr(_layout, "extension", Extension)
    monkeypatch.setattr(_layout, "Lending", Lent)
    monkeypatch.setattr(_layout, "plan", plan)
    monkeypatch.setattr(_layout, "places", lambda *_: None)
    monkeypatch.setattr(_layout._runtime, "transforms", lambda n: True)
    monkeypatch.setattr(_layout._runtime, "line_kernel", lambda *_: True)
    monkeypatch.setattr(_layout._stream, "spare", lambda device: 1 << 33)
    monkeypatch.setattr(_places, "plan", lambda *_, **__: None)
    monkeypatch.setattr(_solvers, "PAIRED", ("cpu",))
    monkeypatch.setattr(_solvers, "_in_pairs", seen)
    solve()
    for found in orders, pairs, volumes:
        found.clear()
    tried, taken = [], _composed._taken

    def trial(op, *given):
        tried.append(op)
        return taken(op, *given)

    monkeypatch.setattr(_composed, "_taken", trial)
    got = solve()
    # The turned operator is new in each solve: a trial of its ways made FISTA take ten
    # times as long (A40, 192^3).
    assert not any(isinstance(f, mr.RealPart) for op in tried for f in op._factors())
    assert orders == [(2, 0, 1), None]  # turned once
    assert volumes == [shape] * known
    if solver != "fista":
        # With the duals in halves the whole image takes no more memory than pairs and
        # the two volumes around each of their products.
        whole = "halves" in solver and not known
        assert pairs == [(32, 24, 28 if whole else 14)]
    assert (got - want).norm() < 2e-4 * want.norm()
    assert not got.imag.any()
