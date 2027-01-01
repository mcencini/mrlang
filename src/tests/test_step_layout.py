"""Applying a solver's layout to the list before its arrays have addresses."""

from itertools import permutations

import mrlang as mr
import pytest
import torch
from mrlang import _call, _loops, _native
from test_places import _problem

pytestmark = pytest.mark.skipif(
    _call.extension() is None, reason="needs native solver lists"
)


@pytest.fixture(params=["cpu", "cuda"])
def layout_device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA execution requires a device")
    return request.param


def gradient(shape, *, masks=(0, 0), checked=0, room=()):
    return _loops._gradient(shape, room, checked, True, (1, 1, 4), 0, masks)


def test_native_permutations():
    for shape in [(5,), (3, 7), (3, 2, 7), (3, 2, 7, 5)]:
        image = torch.empty(shape, device="meta")
        for order in permutations(range(len(shape))):
            for size in (1, shape[order[0]]):
                step = gradient(shape)
                tile, extents, src, dst = step.by_places(order, size)
                view = image.permute(order)[:size]
                assert tile == tuple(view.shape)
                axes = (0, *range(5 - len(shape), 4))
                assert tuple(extents[a] for a in axes) == tile
                assert tuple(src[a] for a in axes) == view.stride()
                assert (
                    tuple(dst[a] for a in axes)
                    == torch.empty(tile, device="meta").stride()
                )
                assert all(
                    extents[a] == 1 and src[a] == dst[a] == 0
                    for a in set(range(4)) - set(axes)
                )
                # Includes all intermediates as well as inputs, starts and outputs.
                assert step.key() == gradient(tile).key()


@pytest.mark.parametrize(
    "order,size",
    [
        ((0, 1, 1), 2),
        ((1, 2), 1),
        ((-1, 1, 2), 1),
        ((1, 2, 3), 1),
        ((2, 0, 1), 0),
        ((1, 0, 2), 6),
    ],
)
def test_bad_partition_preserves_step(order, size):
    step = gradient((3, 5, 7))
    before = step.key()
    assert step.by_places(order, size) is None
    assert step.key() == before


@pytest.mark.parametrize(
    "kwargs",
    [
        {"checked": 2},
        {"masks": None},
        {"masks": (4, 0)},
        {"masks": (0, 4)},
        {"room": (20,)},
    ],
)
def test_coupled_or_unknown_unchanged(kwargs):
    step = gradient((3, 5, 7), **kwargs)
    before = step.key()
    assert step.by_places((2, 1, 0), 2) is None
    assert step.key() == before


def test_solve_inside_step_stays_whole():
    step = _call.extension().Step()
    shape = (3, 5, 7)
    b = step.array(shape)
    step.system(0, 1, (), 0.0, 0.0, 6, False)
    step.mixes(0, 0)
    x = step.add(_loops.SOLVE, ((1.0, -1, b),), 0, (1.0, 0), 0, shape, False)
    y = step.add(_loops.SUM, ((2.0, -1, x),), -1, (1.0, -1), 0, shape, False)
    step.finish((y,), (), -1, False)
    assert step.by_places((0, 1, 2), 2) is None


@pytest.mark.parametrize("kind", ["cg", "fista", "pogm"])
@pytest.mark.parametrize("axis,rank", [(0, 0), (2, 0), (1, 2), (2, 2)])
@pytest.mark.parametrize("started", [True, False])
def test_native_solver_carries(monkeypatch, kind, axis, rank, started, layout_device):
    """Nonleading and uneven cuts, grouped prior, and stacked right sides."""
    monkeypatch.setenv("MRLANG_HALVES", "0")
    E, rhs, *_ = _problem(rank, axis, (7, 8, 11))
    rhs = rhs.to(layout_device)
    b = torch.stack([rhs, 0.4 * rhs]).transpose(-2, -1).contiguous().transpose(-2, -1)
    start = 0.13 * b if started else None
    original = b.clone()
    seen = []
    pack = _native.parts_of

    def observe(places, *args):
        descriptor = pack(places, *args)
        if getattr(places, "placed", None) is not None:
            tile = places.placed
            assert tuple(descriptor.shape) == tile.shape
            assert tuple(descriptor.stride) == tile.stride
            assert tuple(descriptor.near) == tile.near
            assert tuple(places.like.shape) == tile.image
            seen.append(tile.image)
        return descriptor

    monkeypatch.setattr(_native, "parts_of", observe)

    def run():
        if kind == "cg":
            return mr.cg(E.N, b, lam=0.5, x0=start, iters=24, check=2, tol=1e-5)
        p = mr.priors.L1(0.025, joint_axes=(-4,) if rank else ())
        pqr = "optimized" if kind == "pogm" else (1.0, 1.0, 4.0)
        return mr.fista(E.N, b, p, x0=start, iters=7, pqr=pqr, step=0.02)

    monkeypatch.setenv("MRLANG_PLACES", "3")
    result = run()
    assert len(seen) == 1 and seen[0][0] == 3
    monkeypatch.setattr(_loops, "_can_place", lambda _: False)
    previous = run()
    assert len(seen) == 1
    torch.testing.assert_close(result, previous, atol=0, rtol=0)
    assert torch.equal(original, b)
    if started:
        assert torch.equal(start, 0.13 * original)
    if kind != "cg":
        monkeypatch.setenv("MRLANG_PLACES", "0")
        whole = run()
        assert (result - whole).norm() <= 4e-6 * whole.norm()
    else:
        residual = torch.stack([E.N(x) + 0.5 * x for x in result]) - b
        assert residual.norm() <= 1.1e-5 * b.norm()


@pytest.mark.parametrize("shape", [(8, 10, 12), (7, 9, 11)])
def test_multishot_layout_and_stopping_guard(monkeypatch, shape):
    """The sum shares the same spatial layout even when every shot has its own phase."""
    g = torch.Generator().manual_seed(151)
    maps = torch.randn(3, *shape, generator=g, dtype=torch.complex64)
    phases = torch.polar(torch.ones(2, *shape), 6 * torch.rand(2, *shape, generator=g))
    masks = (torch.rand(2, *shape[:2], 1, generator=g) < 0.6).float()

    def encode(mask):
        if not shape[-1] % 2:
            return mr.Sense(maps, mask=mask)
        # Odd centered transforms include modulations along every transformed
        # axis. Here make the independent spatial axis explicit.
        coil = mr.Coils(maps, shape)
        fft = mr.FFT(coil.oshape, axes=(1, 2))
        return mr.Sampling(mask, coil.oshape) @ fft @ coil

    shots = [
        encode(k) @ mr.Diagonal(p, shape) for k, p in zip(masks, phases, strict=True)
    ]
    n = mr.stack(shots).N
    b = torch.randn(*shape, generator=g, dtype=torch.complex64)
    seen = []
    pack = _native.parts_of

    def observe(places, *args):
        seen.append(getattr(places, "placed", None) is not None)
        return pack(places, *args)

    monkeypatch.setattr(_native, "parts_of", observe)
    monkeypatch.setenv("MRLANG_HALVES", "0")
    monkeypatch.setenv("MRLANG_PLACES", "3")

    def run(tol):
        return mr.fista(n, b, mr.priors.L2(0.1), iters=6, step=0.01, tol=tol)

    parts = run(0)
    assert seen == [True]
    run(1e-4)
    assert seen == [True, False]
    monkeypatch.setenv("MRLANG_PLACES", "0")
    torch.testing.assert_close(parts, run(0), atol=1e-6, rtol=4e-6)


@pytest.mark.parametrize("kind", ["cg", "fista", "pogm", "admm"])
@pytest.mark.parametrize("case", ["planes", "volumes", "contrasts first"])
@pytest.mark.parametrize("width", [1, 2])
def test_frames_and_inner_places(monkeypatch, kind, case, width):
    from test_items import cplx, problem

    monkeypatch.setenv("MRLANG_HALVES", "0")
    # 1 in the environment delegates to the cost model. Force one frame
    # here, retaining width 2 for the nested spatial cut.
    monkeypatch.setenv("MRLANG_PLACES", "2")
    if width == 1:
        monkeypatch.setattr(_call.extension(), "items", lambda *_: 1)
    a = problem(case)
    b = cplx(*a.ishape)
    seen = []
    pack = _native.parts_of

    def observe(places, *args):
        d = pack(places, *args)
        if getattr(places, "placed", None) is not None:
            seen.append(places.placed.image)
            assert tuple(places.like.shape) == places.placed.image
        return d

    monkeypatch.setattr(_native, "parts_of", observe)

    def run():
        if kind == "cg":
            return mr.cg(a.N, b, lam=0.5, iters=7)
        p = mr.priors.L1(0.01)
        if kind == "admm":
            return mr.admm(
                a.N,
                b,
                [p, mr.priors.L2(0.02)],
                rho=0.3,
                iters=4,
                cg_iters=7,
                x0=0.1 * b,
            )
        pqr = "optimized" if kind == "pogm" else (1.0, 1.0, 4.0)
        return mr.fista(a.N, b, p, step=0.02, iters=7, pqr=pqr)

    x = run()
    assert len(seen) == 1, seen
    monkeypatch.setattr(_loops, "_can_place", lambda _: False)
    y = run()
    assert len(seen) == 1
    torch.testing.assert_close(x, y, atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["l1", "joint", "l2", "nonnegative", "two"])
@pytest.mark.parametrize("started", [True, False])
def test_admm_local_residuals(monkeypatch, kind, started, layout_device):
    monkeypatch.setenv("MRLANG_HALVES", "0")
    monkeypatch.setenv("MRLANG_PLACES", "3")
    a, b, *_ = _problem(2, 2, (7, 8, 11))
    b = b.to(layout_device)
    p = {
        "l1": mr.priors.L1(0.01),
        "joint": mr.priors.L1(0.02, joint_axes=(0,)),
        "l2": mr.priors.L2(0.01),
        "nonnegative": mr.priors.NonNegative(),
        "two": [mr.priors.L1(0.02), mr.priors.L2(0.01)],
    }[kind]
    seen = []
    pack = _native.parts_of

    def observe(places, *args):
        seen.append(getattr(places, "placed", None) is not None)
        return pack(places, *args)

    monkeypatch.setattr(_native, "parts_of", observe)

    def run():
        return mr.admm(
            a.N, b, p, rho=0.3, iters=5, cg_iters=7, x0=0.1 * b if started else None
        )

    x = run()
    assert seen == [True]
    monkeypatch.setattr(_loops, "_can_place", lambda _: False)
    y = run()
    assert seen == [True, False]
    torch.testing.assert_close(x, y, atol=0, rtol=0)


@pytest.mark.parametrize("stride", [(3, 1), (3, 2, 1), (35, 1, 1), (35, 7, -1)])
def test_bad_frame_strides(stride):
    step = gradient((3, 5, 7))
    before = step.key()
    assert step.by_parts((0, 1, 2), 1, stride, 1, False) is None
    assert step.key() == before


@pytest.mark.parametrize("kind", ["cg", "fista", "pogm", "admm"])
@pytest.mark.parametrize("axis", [1, 2])
def test_whole_permutation(monkeypatch, kind, axis):
    from mrlang import _layout

    monkeypatch.setenv("MRLANG_PLACES", "0")
    monkeypatch.setenv("MRLANG_HALVES", "0")
    monkeypatch.setattr(_layout, "ORDERED", True)
    e, b, *_ = _problem(0, axis, (12, 16, 20))
    seen = []
    apply = _loops.Domain.apply

    def observe(domain, step, local=False):
        result = apply(domain, step, local)
        assert result is not None
        assert domain.size == domain.shape[domain.order[0]]
        assert domain.order[0] == axis
        assert result.image == tuple(b.shape[a] for a in domain.order)
        seen.append(result.image)
        return result

    monkeypatch.setattr(_loops.Domain, "apply", observe)

    def run():
        if kind == "cg":
            return mr.cg(e.N, b, lam=0.5, iters=7)
        # A prior that actually looks across the leading axis is legal here.
        p = mr.priors.L1(0.01, joint_axes=(axis,))
        if kind == "admm":
            return mr.admm(
                e.N, b, p, rho=0.3, iters=4, cg_iters=7, x0=0.1 * b, precond=None
            )
        pqr = "optimized" if kind == "pogm" else (1.0, 1.0, 4.0)
        return mr.fista(e.N, b, p, step=0.02, iters=7, pqr=pqr)

    x = run()
    assert len(seen) == 1
    monkeypatch.setattr(_loops, "_can_place", lambda _: False)
    y = run()
    assert len(seen) == 1
    torch.testing.assert_close(x, y, atol=0, rtol=0)


def _reference_layout(found, size):
    inner, at = found.inner, found.at
    part = (*inner[:at], size, *inner[at:])
    near = list(torch.empty(part, device="meta").stride())
    own, beside = near.pop(at), []
    for n, whole, few in zip(inner, found.stride[1:], near, strict=True):
        if n == 1:
            continue
        if beside and beside[-1][1:] == (n * whole, n * few):
            n *= beside.pop()[0]
        beside.append((n, whole, few))
    if len(beside) > 3:
        return None
    if len(beside) < 2:  # the second axis is one where an item is in one piece
        one = beside[0] if beside else (1, 1, 1)
        beside = [(1, 0, 0), one] if one[1] == 1 else [one, (1, 0, 0)]
    image, far, near = zip(*beside, strict=True)
    far, near = (found.stride[0], *far), (own, *near)
    return {"image": (found.count, *image), "far": far, "near": near}


def test_native_frame_compression():
    from mrlang import _items

    native = _call.extension().frame_layout
    # Include insertions in the middle and more than four logical axes.
    for inner in [(1, 1), (3, 7), (2, 3, 7), (2, 3, 4, 5), (2, 1, 7, 5, 3)]:
        for at in range(len(inner) + 1):
            whole = torch.empty((*inner[:at], 5, *inner[at:]), device="meta")
            view = whole.movedim(at, 0)
            found = _items.Separate(view, None, at, view.ndim)
            for size in (1, 2, 5):
                ref = _reference_layout(found, size)
                assert _items._lying(found, size) == ref
                actual = native(found.shape, found.stride, at, size)
                assert actual == (
                    None if ref is None else (ref["image"], ref["far"], ref["near"])
                )
                if view.ndim <= 4:
                    # Carry a compact view and retain the operator's logical axes.
                    step = gradient(found.shape)
                    order = tuple(range(view.ndim))
                    image, shape, far, near = step.by_parts(
                        order, size, found.stride, at, False
                    )
                    expected = inner if size == 1 else (*inner[:at], size, *inner[at:])
                    assert image == expected
                    pad = 4 - len(ref["image"])
                    assert shape == (size, *(1,) * pad, *ref["image"][1:])
                    for actual_stride, key in ((far, "far"), (near, "near")):
                        stride = ref[key]
                        assert actual_stride == (stride[0], *(0,) * pad, *stride[1:])
    assert native((3, 4, 5), (20, 5, 1), 3, 2) is None
    assert native((3, 4, 5), (20, 5, 1), 0, 4) is None
    for stride in ((0, 5, 1), (19, 5, 1), (20, 4, 1), (21, 5, 1), (-20, 5, 1)):
        assert native((3, 4, 5), stride, 0, 1) is None
    assert native((3, 1, 5), (5, 0, 1), 1, 1) is not None


@pytest.mark.parametrize("kind", ["tv", "tv+identity", "wavelet", "sparse", "low-rank"])
@pytest.mark.parametrize("axis", [0, 2])
@pytest.mark.parametrize("precision", [0, 1])
def test_local_fields_and_scratch(monkeypatch, kind, axis, precision, layout_device):
    monkeypatch.setenv("MRLANG_HALVES", str(precision))
    monkeypatch.setenv("MRLANG_PLACES", "3")
    e, b, axes, _ = _problem(2, axis, (7, 8, 11))
    b = b.to(layout_device)
    seen = []
    pack = _native.parts_of

    def observe(places, *args):
        seen.append(getattr(places, "placed", None) is not None)
        return pack(places, *args)

    monkeypatch.setattr(_native, "parts_of", observe)

    def run():
        if kind.startswith("tv"):
            p = [mr.priors.TotalVariation(axes, 0.02, scales=[0.5, 1.0])]
            if kind == "tv+identity":
                p.append(mr.priors.L1(0.01, joint_axes=(0,)))
            return mr.admm(
                e.N, b, p, rho=0.3, iters=4, cg_iters=7, x0=0.1 * b, precond=None
            )
        if kind == "wavelet":
            p = mr.priors.Wavelet(axes, 0.01, seed=5)
        elif kind == "sparse":
            p = mr.priors.LocallySparse(axes, 0.01, (0,), block=4, seed=5)
        else:
            p = mr.priors.LocallyLowRank(axes, 0.01, (0,), block=4, seed=5)
        return mr.fista(e.N, b, p, step=0.02, iters=6)

    x = run()
    assert seen == [True]
    monkeypatch.setattr(_loops, "_can_place", lambda _: False)
    y = run()
    assert seen == [True, False]
    torch.testing.assert_close(x, y, atol=0, rtol=0)


def test_refused_admm_restores_local_list(monkeypatch):
    """Retry a rejected trace before any solve, including the initial relaxed turn."""
    monkeypatch.setenv("MRLANG_HALVES", "0")
    monkeypatch.setenv("MRLANG_PLACES", "3")
    e, b, *_ = _problem(0, 2, (7, 8, 11))

    def run():
        return mr.admm(
            e.N,
            b,
            mr.priors.L1(0.03),
            rho=[0.5, 0.4, 0.3],
            iters=4,
            cg_iters=7,
            x0=0.1 * b,
            alpha=1.6,
            precond=None,
        )

    called = []

    def refuse(domain, step, local=False):
        called.append(local)
        return None

    monkeypatch.setattr(_loops.Domain, "apply", refuse)
    x = run()
    assert called == [True]
    monkeypatch.setattr(_loops, "_can_place", lambda _: False)
    torch.testing.assert_close(x, run(), rtol=0, atol=0)


def test_wrong_shape_cannot_be_a_field():
    step = _call.extension().Step()
    b = step.array((7, 8, 11))
    x = step.add(_loops.SUM, ((1.0, -1, b),), -1, (1.0, -1), 0, (2, 7, 9, 11), False)
    step.finish((x,), (), -1, False)
    before = step.key()
    assert step.by_parts((2, 0, 1), 3, (), 0, True) is None
    assert step.key() == before


@pytest.mark.parametrize(
    "shape,order", [((5, 3, 7), (2, 1, 0)), ((3, 5, 2, 7), (1, 3, 0, 2))]
)
def test_device_list_before_pairing(shape, order):
    # The host can compile both devices' solve lists, including assignment
    # of card-only paired storage, without an allocator or a CUDA context.
    def local(s, card):
        step = _call.extension().Step()
        b = step.array(s)
        step.system(0, 1, (), 0.0, 0.0, 6, False)
        step.mixes(0, 0)
        x = step.add(_loops.SOLVE, ((1.0, -1, b),), 0, (1.0, 0), 0, s, False)
        step.finish((x,), (), -1, card)
        return step

    for size in (1, 2, shape[order[0]]):
        host, card = local(shape, False), local(shape, True)
        tile = card.by_places(order, size)
        assert tile is not None and tile == host.by_places(order, size)
        reference = local(tile[0], True)
        assert card.key() == reference.key()
        for step in (card, reference):
            run = step.forward(None, (True,), (True,))
            run.linear_solve(0.1, 1, False, False)
            run.begin(0.0)


def test_frame_axis_provenance():
    """Unjoin only boundaries that really exist in the source image."""
    import itertools
    import math

    from mrlang._call import extension

    separate = extension().separate_frames
    for image in ((2, 3, 5, 7), (3, 1, 5, 2), (7, 2, 3, 5, 2)):
        x = torch.arange(math.prod(image)).view(image)
        for start in range(len(image)):
            for stop in range(start + 1, len(image) + 1):
                joined = x.flatten(start, stop - 1)
                for order in itertools.permutations(range(joined.ndim)):
                    v = joined.permute(order)
                    source = order[0]
                    span = (
                        list(range(start, stop))
                        if source == start
                        else [source if source < start else source + stop - start - 1]
                    )
                    axes = [a for a in span if image[a] != 1]
                    layout = separate(image, tuple(v.shape), v.stride(), source)
                    if not axes or axes[-1] - axes[0] + 1 != len(axes):
                        assert layout is None
                        continue
                    chosen, shape, stride, at = layout
                    assert list(chosen) == axes
                    assert 0 <= at < len(shape)
                    got = x.as_strided(shape, stride)
                    assert (
                        torch.equal(got.flatten(1), v.flatten(1))
                        if v.ndim > 1
                        else torch.equal(got.flatten(), v)
                    )
    # A frame axis crossing only part of an original dimension, an
    # overlapping view, a count mismatch or a bad insertion position.
    for shape, stride, at in (
        ((2, 6), (6, 1), 0),
        ((3, 4), (1, 1), 0),
        ((3, 5), (5, 1), 0),
        ((3, 4), (4, 1), 2),
    ):
        assert separate((3, 4), shape, stride, at) is None


def test_frame_dependencies_share_the_carry_order():
    plan = _call.extension().plan_frames

    def choose(reads=(), stride=(3, 18, 1), axes=(1,), coupled=True, grouped=True):
        return plan(
            (3, 6, 3),
            axes,
            (6, 3, 3),
            stride,
            1,
            coupled,
            reads,
            grouped,
            False,
            (False, 4, 10, 4.0, 0),
            2,
        )

    assert choose((1,)) is None
    assert choose((0, 2), (3, 1, 18)) is None
    assert choose((), (3, 1, 18), coupled=False) is not None
    assert choose(axes=(1, 1)) is None
    assert choose(axes=(2,)) is None
    assert (
        plan(
            (6, 6),
            (0,),
            (6, 6),
            (1, 6),
            0,
            False,
            (),
            True,
            False,
            (False, 4, 10, 4.0, 0),
            2,
        )
        is None
    )
    assert choose(reads=(3,)) is None
    assert choose((0, 2))[:4] == (2, (3, 2, 3), (1, 0, 2), (0, -2, 2))
    assert choose((0, 2), grouped=False)[:4] == (1, (3, 3), (1, 0, 2), (0, -2, 1))


def test_volume_direction_search():
    ext = _call.extension()
    for rank in (3, 4, 5):
        for axes in permutations(range(3)):
            for mask in range(8):
                calls = []

                def probe(axis, calls=calls, mask=mask):
                    calls.append(axis)
                    return (axis,) if mask & (1 << axis) else None

                order = ext.volume_order(rank, axes, False, probe)
                if mask == 0:
                    assert order is None and calls == list(axes)
                    continue
                chosen = next(a for a in axes if mask & (1 << a))
                first = rank - 3 + chosen
                assert order == (
                    (first, *(i for i in range(rank) if i != first)),
                    (chosen,),
                )
                assert calls == list(axes[: axes.index(chosen) + 1])
    assert ext.volume_orders(4, (), True) == ((3, 0, 1, 2), (2, 0, 1, 3), (1, 0, 2, 3))
    for rank, axes in ((2, (0,)), (33, (2,)), (4, ()), (3, (-1,)), (3, (3,))):
        assert ext.volume_order(rank, axes, False, pytest.fail) is None

    def fail(axis):
        raise ValueError("unavailable")

    with pytest.raises(ValueError, match="unavailable"):
        ext.volume_order(4, (), True, fail)
