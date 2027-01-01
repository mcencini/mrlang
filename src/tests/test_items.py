"""Frames, phases and contrasts solved one after another (``_items.py``)."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _apply, _coils, _items, _layout, _places, priors
from mrlang._call import extension

FRAMES = 5
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed + sum(shape))
    return torch.randn(*shape, dtype=torch.complex64, generator=g)


def close(a, b, tol=1e-4):
    assert float((a - b).norm()) <= tol * float(b.norm())


def rand(*shape, seed=3):
    return torch.rand(*shape, generator=torch.Generator().manual_seed(seed))


def problem(kind, device="cpu"):
    """An encoding of frames with samplings of their own."""
    return _problem(kind).to(device)


def _problem(kind, frames=FRAMES):
    plane, volume = (12, 14), (6, 12, 14)
    basis = torch.linalg.qr(torch.randn(4, 4))[0][:2]
    if kind == "planes":
        mask = (rand(frames, *plane) < 0.6).float()
        return mr.Sense(cplx(3, *plane), (frames, *plane), mask=mask)
    if kind == "bfloat16":
        mask = (rand(frames, *plane) < 0.6).float()
        how = {"mask": mask, "storage": torch.bfloat16}
        return mr.Sense(cplx(3, *plane), (frames, *plane), **how)
    if kind == "volumes":
        mask = (rand(frames, *volume[:2], 1) < 0.6).float()
        return mr.Sense(cplx(3, *volume), (frames, *volume), mask=mask)
    if kind == "kernels":
        mask = (rand(frames, *volume) < 0.6).float()
        how = {"mask": mask, "kernels": 5}
        return mr.Sense(cplx(3, *volume), (frames, *volume), **how)
    if kind == "contrasts":  # a basis on the second axis
        mask = (rand(frames, 4, *volume) < 0.6).float()
        return mr.Sense(cplx(3, *volume), mask=mask, basis=(None, basis))
    if kind == "contrasts first":
        mask = (rand(4, frames, *plane) < 0.6).float()
        return mr.Sense(cplx(3, *plane), mask=mask, basis=(basis, None))
    if kind == "radial planes":
        traj = (rand(frames, 150, 2) - 0.5) * 12
        return mr.Sense(cplx(3, *plane), traj=traj, basis=(None,), toeplitz=True)
    if kind == "radial":
        traj = (rand(frames, 900, 3) - 0.5) * 6
        return mr.Sense(cplx(3, *volume), traj=traj, basis=(None,), toeplitz=True)
    if kind == "gridded":
        traj = (rand(frames, 900, 3) - 0.5) * 6
        return mr.Sense(cplx(3, *volume), traj=traj, basis=(None,), toeplitz=False)
    if kind in ("slices", "slices, basis"):
        maps, more = cplx(2, 3, *plane), [(None,), (None, basis)][kind != "slices"]
        times = (frames, 4) if kind != "slices" else (frames,)
        phase = torch.polar(torch.ones(2, 12, 1), 6 * rand(2, 12, 1))
        how = {"mask": (rand(*times, 12, 1) < 0.6).float(), "slice_phase": phase}
        return mr.Sense(maps, basis=more, **how)
    raise ValueError(kind)


KINDS = (
    *("planes", "bfloat16", "volumes", "kernels", "contrasts", "contrasts first"),
    *("radial planes", "radial", "gridded", "slices", "slices, basis"),
)


@pytest.fixture(autouse=True)
def few(monkeypatch):
    monkeypatch.setenv("MRLANG_PLACES", "2")
    # Also so small slices excited together in one kernel, frames beside each other.
    monkeypatch.setattr(_layout, "takes_with_basis", lambda *_: True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
def test_items_together_are_the_whole(kind, device):
    A = problem(kind, device)
    found = _items.separate(A.N)
    assert found is not None and found.count == FRAMES
    x = cplx(*A.ishape).to(device)
    want = A.N(x)
    there, back = found.view(x), torch.empty_like(want)
    for i in range(FRAMES):
        found.view(back)[i] = found.one(i, 0)(there[i].contiguous())
    close(back, want)
    if found.whole:
        few = there[1:4].movedim(0, found.at).contiguous()
        close(found.one(1, 3)(few).movedim(found.at, 0), found.view(want)[1:4])


def test_what_joins_the_frames_has_no_items():
    plane = (12, 14)
    basis = torch.linalg.qr(torch.randn(4, 4))[0][:2]
    mask = (rand(4, *plane) < 0.6).float()
    A = mr.Sense(cplx(3, *plane), mask=mask, basis=basis)
    assert _items.separate(A.N) is None


def whole(run, monkeypatch):
    monkeypatch.setenv("MRLANG_PLACES", "0")
    x = run()
    monkeypatch.setenv("MRLANG_PLACES", "2")
    return x


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
def test_a_solve_goes_item_by_item(kind, device, monkeypatch):
    A = problem(kind, device)
    b = A.N(cplx(*A.ishape).to(device))
    b = b / b.abs().max()
    planned = []
    plan = _items.plan
    monkeypatch.setattr(
        _items, "plan", lambda *a: planned.append(plan(*a)) or planned[-1]
    )

    def cg():
        return mr.cg(A.N, b, iters=60, lam=0.1, tol=1e-6)

    close(cg(), whole(cg, monkeypatch), 1e-3)
    assert type(planned[0]) is _items.Items
    x = torch.zeros_like(b)

    def fista():
        return mr.fista(A.N, b, priors.L1(0.01), iters=8, step=0.05, x0=x)

    close(fista(), whole(fista, monkeypatch))
    tv = [priors.TotalVariation((-2, -1), 0.01), priors.L1(0.01)]

    def admm():
        return mr.admm(A.N, b, tv, rho=0.5, iters=6, cg_iters=40, cg_tol=1e-7)

    close(admm(), whole(admm, monkeypatch), 1e-3)
    assert [type(p) for p in planned if p is not None] == [_items.Items] * 3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
def test_linear_solves_beside_a_prior_along_time(kind, device, monkeypatch):
    A = problem(kind, device)
    b = A.N(cplx(*A.ishape).to(device))
    b = b / b.abs().max()
    at = _items.separate(A.N).axes[0]
    prior = priors.L1(0.05, joint_axes=(at,))
    made = []
    turns = _items.Turns
    monkeypatch.setattr(_items, "Turns", lambda *a: made.append(turns(*a)) or made[-1])

    def admm():
        return mr.admm(A.N, b, prior, rho=0.5, iters=6, cg_iters=40, cg_tol=1e-7)

    got = admm()
    assert made
    close(got, whole(admm, monkeypatch), 1e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["volumes", "contrasts", "radial"])
def test_unrolled_steps_and_their_gradient(kind, device, monkeypatch):
    A = problem(kind, device)
    b = A.N(cplx(*A.ishape).to(device))
    b = (b / b.abs().max()).requires_grad_()
    at = _items.separate(A.N).axes[0]

    def run():
        weight = torch.tensor(0.05, requires_grad=True, device=device)
        prior = priors.L1(weight, joint_axes=(at,))
        block = mr.ADMMBlock(prior, rho=0.5, cg_iters=40, cg_tol=1e-7)
        x = mr.Unrolled(block, 3)(A.N, b)
        return x, *torch.autograd.grad(x.abs().square().sum(), (b, weight))

    for got, want in zip(run(), whole(run, monkeypatch), strict=True):
        close(got.detach(), want.detach(), 2e-3)


@pytest.mark.parametrize("image", [True, False])
def test_what_the_function_of_a_prior_reads_gets_its_gradient(image, monkeypatch):
    """A prior of one's own, whose step has a tensor that only it knows of."""
    A = problem("volumes")
    b = A.N(cplx(*A.ishape))
    b = (b / b.abs().max()).requires_grad_(image)
    level = torch.tensor(0.1, requires_grad=True)

    class Own(priors.L1):
        def prox(self, v, step):
            return v / (1 + level * step)

    def run():
        x = mr.Unrolled(mr.ISTBlock(Own(0.1)), 4)(A.N, b)
        given = (b, level) if image else (level,)
        return x, *torch.autograd.grad(x.abs().square().sum(), given)

    for got, want in zip(run(), whole(run, monkeypatch), strict=True):
        close(got.detach(), want.detach(), 1e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("image", [True, False])
@pytest.mark.parametrize("step", [mr.ADMMBlock, mr.FISTABlock])
def test_a_weight_that_is_a_plain_tensor_gets_its_gradient(
    step, image, device, monkeypatch
):
    """Of a weight that some network made; with that by the data, and alone."""
    A = problem("volumes", device)
    b = A.N(cplx(*A.ishape).to(device))
    b = (b / b.abs().max()).requires_grad_(image)
    from_ = torch.tensor(0.2, requires_grad=True, device=device)
    plan, parts = _places.plan, []
    monkeypatch.setattr(
        _places, "plan", lambda *a, **k: parts.append(plan(*a, **k)) or parts[-1]
    )

    def run():
        prior = priors.L1(from_.square())
        x = mr.Unrolled(step(prior), 6)(A.N, b)
        given = (b, from_) if image else (from_,)
        return x, *torch.autograd.grad(x.abs().square().sum(), given)

    got = run()
    assert any(type(p) is _items.Items for p in parts)
    for a, want in zip(got, whole(run, monkeypatch), strict=True):
        close(a.detach(), want.detach(), 2e-2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
def test_the_largest_eigenvalue_over_the_items(kind, device):
    """The loop over the parts in C++ and that in Python find the same."""
    from mrlang import _each, _native, _places

    A = problem(kind, device)
    b = A.N(cplx(*A.ishape).to(device))
    parts = _places.plan(A.N, [], b, b.device, 12, 4)
    assert type(parts) is _items.Items
    found = _each.largest(parts, 12, _native.noise)
    want = parts.largest(mr.max_eig)
    assert found is not None and abs(found - want) < 1e-2 * want


def test_a_card_takes_small_frames_together():
    """Until the solver's vectors are 256 MiB; volumes one by one (cost.h)."""

    def at_once(items, *image):
        points = math.prod(image)
        return extension().items(items, points, True, False, (True, 4, 10, 4.0, 0), -1)

    assert at_once(200, 192, 192) == 0  # all
    assert at_once(2000, 192, 192) == 223
    assert at_once(16, 192, 192, 192) == 1


def test_a_card_takes_as_many_frames_as_the_budget_holds():
    def at_once(budget):
        solve = True, 4, 10, 4.0, budget
        return extension().items(16, 1 << 16, True, False, solve, -1)

    one = 8 << 16  # of an image
    assert at_once(0) == at_once(1 << 40) == at_once(4 * 16 * one) == 0  # all
    assert at_once(2 * 16 * one) == 2  # beside the image that they go into
    assert at_once(16 * one) == at_once(1) == 1


@pytest.mark.parametrize("prior", [None, "pixels", "plane", "time"])
def test_frames_that_share_their_maps_go_as_the_budget_says(prior, monkeypatch):
    """16 frames of 256^2 with lines of their own, in half the memory: conjugate
    gradients took 3.2 times as long with arrays in host memory, and FISTA did not keep
    to the budget (A40)."""
    from mrlang import _stream

    mask = (torch.rand(16, 24, 1) < 0.5).float().expand(16, 24, 32)
    N = mr.Sense(cplx(4, 24, 32), mask=mask, basis=(None,)).N
    b = cplx(16, 24, 32)
    sizes = []
    monkeypatch.delenv("MRLANG_PLACES", raising=False)  # by the rule
    # Without a card: what is asked for, and not the arrays of it.
    monkeypatch.setattr(_stream, "_device", lambda d: torch.device("cuda"))
    monkeypatch.setattr(_items, "Items", lambda *a: sizes.append(a[4]))
    priors = {
        None: [],
        "pixels": [mr.priors.L1(0.1)],
        "plane": [mr.priors.TotalVariation((-2, -1), 0.1)],
        "time": [mr.priors.TotalVariation((0,), 0.1)],
    }[prior]
    for images in (100, 3, 2, 1):
        monkeypatch.setattr(_stream, "budget", lambda d, n=images: n * 8 * b.numel())
        _places.plan(N, priors, b, "cuda", 50, 4)
    assert sizes == ([] if prior == "time" else [4, 2, 1])


@pytest.mark.parametrize("seen", [(-2, -1), (-3,), (-3, -2, -1)])
def test_slices_go_a_few_at_a_time_where_a_card_lacks_the_memory(seen, monkeypatch):
    """With a prior in their plane they went with half of the solver's arrays in host
    memory: 16 x 256^2, ADMM in half the memory took 3.3 times as long (A40)."""
    from mrlang import _stream

    s = 16, 24, 32
    N = mr.Sense(cplx(4, *s), mask=(torch.rand(24, 1) < 0.5).float()).N
    b = cplx(*s)
    one, made = 8 * b.numel(), []
    monkeypatch.delenv("MRLANG_PLACES", raising=False)  # by the rule

    class Places:  # without a card: what is asked for, and not the arrays of it
        def __init__(self, flat, priors, b, device, size, *_):
            made.append((flat.order[0], size))

    monkeypatch.setattr(_stream, "_device", lambda d: torch.device("cuda"))
    monkeypatch.setattr(_places, "Places", Places)
    prior = mr.priors.TotalVariation(seen, 0.1)
    for budget in (100 * one, 3 * one):
        monkeypatch.setattr(_stream, "budget", lambda d, n=budget: n)
        _places.plan(N, [prior], b, "cuda", 50, 6)
    if seen == (-2, -1):
        ((axis, size),) = made  # with memory for all of them, all of them
        assert axis == 0 and 1 <= size < 16
    elif seen == (-3,):
        assert {axis for axis, _ in made} == {2}
    else:
        assert not made


def test_passes_say_what_they_work_in():
    """ADMM took two volumes for granted, and arrays left the card for nothing."""
    from mrlang import _composed

    N = mr.Sense(cplx(4, 24, 28, 32), mask=(torch.rand(24, 28, 1) < 0.5).float()).N
    need = _composed.needed(N, torch.device("cpu"))
    assert 0 <= need <= 2 * 8 * 24 * 28 * 32
    assert need == _composed.needed(N, torch.device("cpu"))


@pytest.mark.parametrize("how", ["lines", "phases", "radial", "basis"])
def test_sets_of_maps_go_with_an_entry_of_other_axes_each(how):
    """Frames of slices excited together: each is the encoding it has alone."""
    maps, more, last = cplx(2, 4, 12, 16), {}, ()
    frames = (3, 5) if how == "basis" else (3,)
    if how == "radial":
        more["traj"] = 12 * (torch.rand(*frames, 7, 16, 2) - 0.5)
    else:
        more["mask"] = (torch.rand(*frames, 12, 1) < 0.6).float()
    if how == "phases":
        more["slice_phase"] = torch.polar(torch.ones(2, 12, 1), torch.rand(2, 12, 1))
    if how == "basis":
        last = (torch.linalg.qr(torch.randn(5, 5))[0][:2],)
    A = mr.Sense(maps, sets=True, basis=(None, *last), **more)
    x = cplx(*A.ishape)
    each = []
    for t in range(3):
        own = {k: v if k == "slice_phase" else v[t] for k, v in more.items()}
        one = mr.Sense(maps, sets=True, basis=last[0] if last else None, **own)
        each.append(one(x[t]))
    assert A.oshape == (4, 3, *each[0].shape[1:])
    close(A(x), torch.stack(each, 1), 1e-6)
    y = cplx(*A.oshape)
    inner = torch.vdot(A(x).flatten(), y.flatten())
    assert abs(inner - torch.vdot(x.flatten(), A.H(y).flatten())) < 1e-4 * abs(inner)
    close(A.N(x), A.H(A(x)), 5e-3)


@pytest.mark.parametrize("axis", [-5, -3])
def test_axes_of_one_length_that_change_places(axis, monkeypatch):
    """A frame alone has the three sets of maps before the three coefficients, and the
    prior looks along one of the two."""
    basis = torch.linalg.qr(rand(4, 4))[0][:3]
    mask = (rand(4, 6, 12, 1) < 0.6).float()

    def solve(places):
        monkeypatch.setenv("MRLANG_PLACES", places)
        A = mr.Sense(cplx(3, 4, 12, 16), sets=True, basis=(basis, None), mask=mask)
        assert A.ishape == (3, 6, 3, 12, 16)
        prior = priors.Wavelet((axis,), 3.0, edges="mirror", family="haar")
        b = A.N(cplx(*A.ishape))
        return mr.fista(A.N, b, prior, step=0.2, iters=6)

    close(solve("2"), solve("0"), 1e-5)


@pytest.mark.parametrize("sets, kept", [(2, 2), (3, 2), (2, 3)])
@pytest.mark.parametrize("prior", ["l1", "along the frames"])
@pytest.mark.parametrize("together", ["1", "2", "4"])
def test_linear_solves_of_frames_with_sets_and_coefficients(
    sets, kept, prior, together, monkeypatch
):
    """Those inside ADMM go frame by frame beside any prior, and a frame alone has the
    sets of maps before the coefficients."""
    basis = torch.linalg.qr(rand(4, 4))[0][:kept]
    mask = (rand(4, 6, 12, 1) < 0.6).float()
    maps, taken, own = cplx(sets, 4, 12, 16), [], _items.plan
    monkeypatch.setattr(
        _items, "plan", lambda *a, **k: taken.append(own(*a, **k)) or taken[-1]
    )

    def solve(places):
        monkeypatch.setenv("MRLANG_PLACES", places)
        A = mr.Sense(maps, sets=True, basis=(basis, None), mask=mask)
        assert A.ishape == (kept, 6, sets, 12, 16)
        torch.manual_seed(3)
        b = A.N(cplx(*A.ishape))
        some = {"l1": priors.L1(2.0, (0, 2)), "along the frames": priors.L1(2.0, (1,))}
        exact = {"cg_iters": 60, "cg_tol": 1e-7}
        return mr.admm(A.N, b, some[prior], rho=1.0, iters=3, **exact)

    want = solve("0")
    taken.clear()
    close(solve(together), want, 1e-5)
    assert together == "1" or any(taken)


class _Always:
    """The rules of ``runtime/common/cost.h``, but every series an image at a time."""

    def __getattr__(self, name):
        return (lambda *_: True) if name == "series_apart" else getattr(REAL, name)


REAL = extension()


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("kind", ["planes", "bfloat16", "volumes", "kernels"])
def test_a_series_an_image_after_the_other(kind, seed, monkeypatch):
    """Its products and solves are those of all images together."""
    A, cpu = problem(kind), torch.device("cpu")
    x, y = cplx(*A.ishape, seed=seed), cplx(*A.oshape, seed=seed)
    prior = priors.L1(0.05, joint_axes=(0,))

    def made(A):
        added = x.clone()
        started = _native_added(A.N, x, added)
        return (
            *(A(x), A.H(y), A.N(x), started),
            mr.fista(A.N, A.H(y), prior, iters=4, step=0.1),
            mr.cg(A.N, A.H(y), iters=4, lam=0.1),
        )

    whole = made(A)
    assert _items.apart(A.N, cpu) is None  # too small to pay
    monkeypatch.setattr(_items, "extension", _Always)
    A = problem(kind)
    for a, b in zip(made(A), whole, strict=True):
        close(a, b, 1e-5)
    for op in (A.N, A.H):
        found = _items.apart(op, cpu)
        assert found is None if kind == "kernels" else len(found.ones) == FRAMES
    assert _items.apart(A, cpu) is None


def _native_added(op, x, onto):
    """``onto + op(x)``, as a sum of operators makes it."""
    y = _apply._run(op, x, onto, add=True)
    return y if y.data_ptr() == onto.data_ptr() else onto + y


def test_large_images_of_a_series_go_one_by_one():
    maps, mask = cplx(3, 48, 120, 128), (rand(3, 1, 120, 128) < 0.5).float()
    A = mr.Sense(maps, mask=mask, image_shape=(3, 48, 120, 128))
    cpu = torch.device("cpu")
    assert len(_items.apart(A.N, cpu).ones) == 3
    alike = mr.Sense(maps, mask=mask[:1], image_shape=(3, 48, 120, 128))
    x = cplx(3, 48, 120, 128)
    for op in (A, alike):
        got = op.N(x)
        for t in range(3):
            m = mask[t if op is A else 0]
            close(got[t], mr.Sense(maps, mask=m, image_shape=maps.shape[1:]).N(x[t]))


@pytest.mark.parametrize("shape", [(1, 24, 20), (24, 1, 20), (24, 20, 1)])
@pytest.mark.parametrize("frames", [0, 1, 6])
def test_axes_of_length_one_keep_no_product_from_its_kernel(shape, frames):
    """Kernels are found by the axes of a product; those are of the one without them."""
    lead = (frames,) if frames else ()
    flat = tuple(n for n in (*lead, *shape) if n > 1)
    maps, x = cplx(4, *shape), cplx(*lead, *shape)
    mask = (rand(*lead, *shape) > 0.4).float()
    A = mr.Sense(maps, mask=mask, image_shape=(*lead, *shape))
    B = mr.Sense(maps.squeeze(), mask=mask.view(flat), image_shape=flat)
    y = A(x)
    assert torch.equal(y.flatten(), B(x.view(flat)).flatten())
    assert torch.equal(A.H(y).flatten(), B.H(y.view(B.oshape)).flatten())
    assert torch.equal(A.N(x).flatten(), B.N(x.view(flat)).flatten())
    for op in (A, A.H, A.N):
        assert ": 1 fused kernel" in op.plan()
    solved = [
        mr.cg(op.N, op.H(z), iters=5) for op, z in ((A, y), (B, y.view(B.oshape)))
    ]
    a, b = (x.flatten() for x in solved)
    assert (a - b).norm() < 1e-5 * b.norm()


def test_parts_of_a_series_keep_their_plans():
    A = mr.Sense(
        cplx(4, 32, 32), mask=(rand(12, 32, 32) > 0.4).float(), image_shape=(12, 32, 32)
    )
    found = _items.separate(A.N)
    assert found.one(0, 3) is found.one(0, 3)
    assert found.one(0, 3) is not found.one(3, 3)


def test_parts_of_a_series_overlap_little():
    each = 48 * 96 * 96
    items = extension().items
    assert items(8, each, True, False, (False, 4, 20, 4.0, 0), -1) == 2
    assert items(9, each, True, False, (False, 4, 20, 4.0, 0), -1) == 3
    # Maps that are brought together for them stay in the caches: four places a thread.
    assert items(128, 1 << 14, True, True, (False, 2, 20, 4.0, 0), -1) == 8


@pytest.mark.parametrize("back", [1, 2, 3])
@pytest.mark.parametrize("scaled", [False, True])
def test_maps_kept_as_kernels_at_one_place(back, scaled):
    spatial = (6, 9, 10)
    scale = 1 + rand(*spatial) if scaled else None
    C = _coils.CoilKernels(
        cplx(4, 3, 2, 5), (2, *spatial), 2.0 if scaled else 1.0, scale
    )
    x = cplx(2, *spatial)
    one = _coils.kernels_at(C, back, 4)
    whole, part = C(x).select(-back, 4), one(x.select(-back, 4))
    assert (part - whole).norm() < 1e-6 * whole.norm()


@pytest.mark.parametrize("lead", [(), (3,)])
def test_kernels_of_maps_beside_an_axis_of_length_one(lead):
    shape = (*lead, 24, 1, 20)
    maps = mr.kernels_to_maps(cplx(4, 5, 1, 8), shape[-3:])
    kept = _coils.KernelMaps(cplx(4, 5, 1, 8), shape[-3:])
    mask = (rand(24, 1, 20) > 0.4).float()
    x = cplx(*shape)
    with torch.no_grad():
        for C in (_coils.coils_of(kept, shape), _coils.coils_of(maps, shape)):
            A = mr.Sampling(mask, (4, *shape)) @ mr.FFT((4, *shape), (-3, -1)) @ C
            short = _items.without_ones(A.N, x.device, torch.complex64)
            want = A.H(A(x))
            assert (A.N(x) - want).norm() < 1e-5 * want.norm()
            assert short is None or (short(x) - want).norm() < 1e-5 * want.norm()


@pytest.mark.parametrize("frames", [6, 7])
@pytest.mark.parametrize("given", [False, True])
def test_generalized_variation_of_a_series_a_few_at_a_time(frames, given, monkeypatch):
    shape = (frames, 18, 20)
    A = mr.Sense(cplx(4, 18, 20), mask=(rand(*shape) > 0.4).float(), image_shape=shape)
    b, prior = A.H(A(cplx(*shape))), priors.TotalGeneralizedVariation((-2, -1), 0.01)
    x0 = cplx(*shape, seed=5) if given else None
    held = None if x0 is None else x0.clone()

    def solve():
        return mr.admm(A.N, b, prior, iters=8, cg_iters=5, x0=x0)

    monkeypatch.setenv("MRLANG_PLACES", "0")
    whole = solve()
    monkeypatch.setenv("MRLANG_PLACES", "3")
    few = solve()
    assert (few - whole).norm() < 1e-4 * whole.norm()
    assert x0 is None or torch.equal(x0, held)


@pytest.mark.parametrize("shape", [(1, 24, 20), (24, 1, 20)])
def test_an_axis_of_length_1_costs_nothing_from_the_second_call_on(shape):
    """The product without it is planned once: its launch takes the shapes with it."""
    torch.manual_seed(5)
    maps = torch.randn(3, *shape, dtype=torch.complex64)
    A = mr.Sense(maps, mask=(torch.rand(*shape) < 0.5).float())
    x = torch.randn(*shape, dtype=torch.complex64)
    for op, v in ((A, x), (A.H, A(x)), (A.N, x)):
        first = op(v)
        assert "ready" in op._kept and "again" in op._kept
        again = op(v)
        assert again.shape == first.shape == op.oshape
        assert torch.equal(again, first)
        out = torch.ones(op.oshape, dtype=v.dtype)
        got = _apply._run(op, v, out, add=True)
        assert torch.allclose(got - 1 if got is out else got, first, atol=1e-4)
