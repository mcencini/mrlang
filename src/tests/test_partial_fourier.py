"""Ramp resampling, images of known phase, projections onto convex sets, and
the partial Fourier tools: adjoints, gradients, and bartorch's numbers."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _runtime, _solvers, tools

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def cplx(*shape):
    return torch.randn(*shape, dtype=torch.complex64)


def real_dot(a, b):
    return float((a.conj() * b).sum().real)


def close(a, b, limit=1e-5):
    assert a.shape == b.shape
    assert float((a - b).norm() / b.norm()) < limit


@pytest.fixture(autouse=True, params=DEVICES)
def _device(request):
    torch.manual_seed(5)
    with torch.device(request.param):
        yield


def bartorchs(module, *names):
    """A module of bartorch, where it has these: older ones do not."""
    found = pytest.importorskip(f"bartorch.{module}")
    if missing := [name for name in names if not hasattr(found, name)]:
        pytest.skip(f"this bartorch has no {module}.{missing[0]}")
    return found


def ramps(samples, n):
    taken = 0.5 * torch.sin(torch.linspace(-1.4, 1.38, samples, dtype=torch.float64))
    return taken, (torch.arange(n, dtype=torch.float64) - n // 2) / n


# --- ramp resampling ------------------------------------------------------------


@pytest.mark.parametrize("n", [32, 31])
@pytest.mark.parametrize("samples", [48, 80])
@pytest.mark.parametrize("delay", [0.0, 0.7])
def test_resampling_and_its_adjoint_and_normal(n, samples, delay):
    taken, grid = ramps(samples, n)
    R = mr.RampResampling(taken, grid, n, (3, 5, samples), delay=delay)
    x, y = cplx(3, 5, samples), cplx(3, 5, n)
    close(R(x), x @ R.matrix.T)
    close(R.H(y), y @ R.matrix.conj())
    close(R.H.matrix, R.matrix.mH.resolve_conj())
    close(R.N(x), R.H(R(x)))
    close(R[:, 1:3](x), R(x)[:, 1:3])


@pytest.mark.parametrize("n, how", [(32, 3), (31, 1), (160, 3)])
@pytest.mark.parametrize("onto", ["grid", "ramps"])
def test_symmetric_readouts_take_half_the_products(n, how, onto):
    """The matrix is its own mirror image then, and the product the same."""
    taken = 0.5 * torch.sin(torch.linspace(-1.4, 1.4, 2 * n, dtype=torch.float64))
    grid = (torch.arange(n, dtype=torch.float64) - n // 2) / n
    if onto == "grid":
        R = mr.RampResampling(taken, grid, n, (3, 40, 2 * n))
    else:
        R = mr.RampResampling(grid, taken, n, (3, 40, n), regularization=0)
        how = 5 if how == 3 else how
    assert R._mirrored == how
    x, y = cplx(*R.ishape), cplx(*R.oshape)
    close(R(x), x @ R.matrix.T)
    close(R.H(y), y @ R.matrix.conj())
    close(R.N(x), R.H(R(x)))


@pytest.mark.parametrize("n", [32, 31])
def test_resampling_is_bartorchs(n):
    linop = bartorchs("linop", "RampResampling")
    taken, grid = ramps(70, n)
    R = mr.RampResampling(taken, grid, n, delay=0.4)
    theirs = linop.RampResampling(taken, grid, n, delay=0.4)
    assert float((R.matrix - theirs.matrix).abs().max()) < 1e-6


@pytest.mark.parametrize("n", [32, 31])
def test_resampling_the_other_way_is_the_transform_at_the_samples(n):
    taken, grid = ramps(70, n)
    image = cplx(4, n)
    pixels = torch.arange(n, dtype=torch.float64) - n // 2
    E = torch.exp(-2j * math.pi * torch.outer(taken, pixels)) / math.sqrt(n)
    S = mr.RampResampling(grid, taken, n, (4, n), regularization=0)
    F = mr.FFT((4, n), axes=1)
    want = image @ E.to(torch.complex64).T
    close((S @ F)(image), want)
    R = mr.RampResampling(taken, grid, n, (4, 70))
    close(F.H(R(want)), image, 1e-4)


def test_the_matrix_is_made_on_the_host_whatever_the_default_device():
    taken, grid = (p.cpu() for p in ramps(48, 32))
    want = mr.RampResampling(taken, grid, 32, delay=0.7).matrix
    with torch.device("meta"):  # computes nothing: whatever lands there is seen
        R = mr.RampResampling(taken, grid, 32, delay=0.7)
    assert torch.equal(R.matrix, want)


def test_the_real_and_the_complex_matrix_say_the_same(monkeypatch):
    from mrlang import _ramp

    taken, grid = ramps(48, 32)
    x, y = cplx(6, 48), cplx(6, 32)
    got = []
    for size in (0, 1 << 30):
        monkeypatch.setattr(_ramp, "REAL_FROM", dict.fromkeys(("cpu", "cuda"), size))
        R = mr.RampResampling(taken, grid, 32, (6, 48))
        got.append((R(x), R.H(y)))
    close(got[0][0], got[1][0])
    close(got[0][1], got[1][1])


def test_more_readouts_than_are_taken_at_a_time(monkeypatch):
    from mrlang import _ramp

    taken, grid = ramps(24, 16)
    R = mr.RampResampling(taken, grid, 16, (3, 7, 24))
    x = cplx(3, 7, 24)
    whole = R(x)
    monkeypatch.setattr(_ramp, "LINES_AT_ONCE", 4)
    monkeypatch.setattr(_ramp, "REAL_FROM", {"cpu": 0, "cuda": 0})
    close(R(x), whole, 1e-6)


def test_resampling_inside_an_encoding_and_a_solver():
    taken, grid = ramps(36, 18)
    maps = cplx(4, 6, 16, 18)
    A = mr.Sense(maps, mask=(torch.rand(6, 16, 1) < 0.7).float())
    S = mr.RampResampling(grid, taken, 18, A.oshape, regularization=0)
    E = S @ A
    x, y = cplx(6, 16, 18), cplx(4, 6, 16, 36)
    assert abs(real_dot(E(x), y) - real_dot(x, E.H(y))) < 1e-3 * abs(real_dot(E(x), y))
    close(E.N(x), E.H(E(x)))
    with mr.memory(slab=1):
        close((S @ A).N(x), E.H(E(x)))
    solved = mr.cg(E.N, E.H(E(x)), lam=0.1, iters=60, tol=1e-7)
    close(E.N(solved) + 0.1 * solved, E.H(E(x)), 1e-4)


def test_the_normal_of_an_encoding_on_the_ramps_has_one_matrix():
    """Back to the grid and onto the ramps again is one product a readout."""
    n, ny, samples = 32, 6, 40
    A = mr.Sense(cplx(2, ny, n), mask=(torch.arange(ny) % 3 > 0).float()[:, None])
    grid = (torch.arange(n) - n // 2) / n
    taken = 0.5 * torch.sin(torch.linspace(-1.5, 1.5, samples))
    for few in (1, 4):  # over a few samples the two cost less
        at = taken[::few]
        E = mr.RampResampling(grid, at, n, A.oshape, regularization=0) @ A
        ramps = [f for f in E.N._factors() if isinstance(f, mr.RampResampling)]
        assert len(ramps) == (1 if few == 1 else 2)
        x = cplx(ny, n)
        close(E.N(x), E.H(E(x)))


def test_the_gradient_through_resampling():
    taken, grid = ramps(20, 12)
    R = mr.RampResampling(taken, grid, 12, (2, 20))
    x, y = cplx(2, 20).requires_grad_(), cplx(2, 12)
    loss = (R(x) - y).abs().square().sum() / 2
    close(torch.autograd.grad(loss, x)[0], R.H(R(x) - y).detach())


def test_resampling_refuses_what_does_not_fit():
    taken, grid = ramps(20, 12)
    with pytest.raises(ValueError, match="data of shape"):
        mr.RampResampling(taken, grid, 12, (2, 21))
    with pytest.raises(ValueError, match="support"):
        mr.RampResampling(taken, grid, 0)
    with pytest.raises(ValueError, match="readout"):
        mr.RampResampling(taken[:1], grid, 12)


# --- a known phase ---------------------------------------------------------------


def problem(shape=(6, 16, 18), coils=4, kept=0.75):
    maps = cplx(coils, *shape)
    maps = maps / maps.abs().square().sum(0).sqrt()
    mask = torch.zeros(*shape[:-1], 1)
    mask[..., : round(kept * shape[-2]), :] = 1
    phase = torch.polar(torch.ones(shape), torch.randn(shape))
    return maps, mask, phase


@pytest.mark.parametrize("shape", [(16, 18), (6, 16, 18)])
@pytest.mark.parametrize("lead", [(), (3,), (2, 3)])
def test_an_image_of_known_phase(shape, lead):
    phase = torch.polar(torch.ones(shape), torch.randn(shape))
    P = mr.RealImage(phase, (*lead, *shape))
    x, y = cplx(*lead, *shape), cplx(*lead, *shape)
    close(P(x), phase * x.real)
    close(P.H(y), (phase.conj() * y).real + 0j)
    F = P @ P.H
    close(F(F(x)), F(x))


@pytest.mark.parametrize("how", ["mask", "traj", "basis", "sets", "kernels"])
def test_a_known_phase_in_any_encoding(how):
    maps, mask, phase = problem()
    if how == "mask":
        given = {"mask": mask}
    elif how == "traj":
        # Tight, as the normal is compared with the two halves it stands for.
        given = {"traj": (torch.rand(40, 3) - 0.5) * torch.tensor([18.0, 16.0, 6.0])}
        given |= {"tolerance": 1e-6, "upsampling": 2.0}
    elif how == "basis":
        given = {"mask": mask.expand(5, *mask.shape), "basis": torch.randn(2, 5)}
    elif how == "sets":
        maps, given = torch.stack([maps, maps.flip(1)]), {"mask": mask, "sets": True}
    else:
        maps = mr.coil_kernels(maps, 5)
        given = {"mask": mask, "kernels": True, "image_shape": (6, 16, 18)}
    A, E = mr.Sense(maps, **given), mr.Sense(maps, **given, phase=phase)
    x, y = cplx(*A.ishape), cplx(*A.oshape)
    close(E(x), A(phase * x.real))
    close(E.H(y), (phase.conj() * A.H(y)).real + 0j)
    close(E.N(x), E.H(E(x)), 2e-5 if how == "traj" else 1e-5)


def test_partial_fourier_data_determine_an_image_of_known_phase():
    _, mask, phase = problem()
    E = mr.Sampling(mask, phase.shape) @ mr.FFT(phase.shape, axes=(0, 1, 2))
    x = torch.randn(phase.shape) + 0j
    y = E(phase * x)
    R = E @ mr.RealImage(phase)
    close(mr.cg(R.N, R.H(y), iters=200, tol=1e-7), x, 2e-2)
    assert float((mr.cg(E.N, E.H(y), iters=50) - phase * x).norm() / x.norm()) > 0.3


def test_the_gradient_reaches_the_phase():
    maps, mask, phase = problem((8, 10), 3)
    angle = torch.randn(8, 10, requires_grad=True)
    x, y = cplx(8, 10), cplx(3, 8, 10)

    def loss(angle):
        E = mr.Sense(maps, mask=mask, phase=torch.polar(torch.ones(8, 10), angle))
        return (E(x) - y).abs().square().sum()

    (got,) = torch.autograd.grad(loss(angle), angle)
    A = mr.Sense(maps, mask=mask)
    held = torch.polar(torch.ones(8, 10), angle) * x.real
    left = 2 * (A(held) - y).detach()
    want = (A.H(left).conj() * 1j * held).real
    close(got, want.detach(), 1e-4)


def test_a_phase_of_another_shape_is_refused():
    with pytest.raises(ValueError, match="a phase over"):
        mr.RealImage(torch.ones(4, 5) + 0j, (5, 4))


# --- projections onto convex sets --------------------------------------------------


def test_the_sweeps_of_pocs_are_the_projections():
    maps, mask, phase = problem()
    A, P = mr.Sense(maps, mask=mask), mr.RealImage(phase)
    b = A.H(A(phase * torch.randn(phase.shape)))
    x = b
    for _ in range(6):
        x = phase * (phase.conj() * x).real
        x = x - A.N(x) + b
    close(mr.pocs(A.N, b, P @ P.H, iters=6), x)
    block = mr.POCSBlock([P @ P.H])
    state = block.start(A.N, b)
    for _ in range(6):
        state = block(state, A.N)
    close(block.output(state), x)
    x = x.real.clamp(min=0) + 0j
    x = phase * (phase.conj() * x).real
    want = x - A.N(x) + b
    prior = mr.priors.RealAbove()
    got = mr.pocs(A.N, b, [prior, P @ P.H], iters=1, x0=block.output(state))
    close(got, want)


def test_pocs_is_bartorchs():
    apps = bartorchs("apps", "PartialFourier")  # as old as method=
    _, mask, phase = problem()
    whole = mask.expand(phase.shape) > 0
    A = mr.Sampling(mask, phase.shape) @ mr.FFT(phase.shape, axes=(0, 1, 2))
    P = mr.RealImage(phase)
    b = A.H(A(cplx(*phase.shape)))
    theirs = apps.partial_fourier(b, whole, method="pocs", phase=phase, maxiter=9)
    close(mr.pocs(A.N, b, P @ P.H, iters=9), theirs)


def test_pocs_in_image_space_is_pocsense():
    apps = pytest.importorskip("bartorch.apps")
    maps, mask, _ = problem()
    lines = (torch.rand(mask.shape) < 0.6).float()
    A = mr.Sense(maps, mask=lines)
    y = A(cplx(*A.ishape))
    theirs = apps.pocsense(y, maps, maxiter=8, scaling=1.0)
    C = mr.Coils(maps, A.ishape)
    F = mr.FFT(C.oshape, axes=(1, 2, 3))
    # BART's sweep ends with the range of the maps, which is this iterate.
    x = mr.pocs(A.N, A.H(y), [], iters=7)
    close((F @ C)(x), theirs)


@pytest.mark.parametrize("native", [True, False])
def test_the_gradient_of_a_sweep(native):
    maps, mask, phase = problem((8, 10), 3)
    A, P = mr.Sense(maps, mask=mask), mr.RealImage(phase)
    block = mr.POCSBlock([mr.priors.L1(0.05), P @ P.H])
    block.native = native
    b, w = cplx(8, 10).requires_grad_(), cplx(8, 10)
    x0 = cplx(8, 10)

    def run(b, native):
        block.native = native
        state = block.start(A.N, b, x0)
        for _ in range(3):
            state = block(state, A.N)
        return (block.output(state) * w.conj()).sum().real

    (got,) = torch.autograd.grad(run(b, native), b)
    way = cplx(8, 10)
    step = 1e-2
    moved = run(b.detach() + step * way, native) - run(b.detach() - step * way, native)
    assert abs(float(moved) / (2 * step) - real_dot(got, way)) < 1e-2 * abs(
        real_dot(got, way)
    )


def test_the_gradient_of_pocs_is_that_of_its_steps():
    maps, _, phase = problem((8, 10), 3)
    A = mr.Sense(maps, mask=(torch.rand(8, 1) < 0.8).float())
    P = mr.RealImage(phase)
    b, w = cplx(8, 10).requires_grad_(), cplx(8, 10)
    x = mr.pocs(A.N, b, P @ P.H, iters=400, tol=1e-7)
    (got,) = torch.autograd.grad((x * w.conj()).sum().real, b)
    y = b
    for _ in range(400):
        y = phase * (phase.conj() * y).real
        y = y - A.N(y) + b
    (want,) = torch.autograd.grad((y * w.conj()).sum().real, b)
    close(got, want, 1e-3)


@pytest.mark.parametrize("places", [False, True])
@pytest.mark.parametrize("lead", [0, 3])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("kind", ["phase", "phase and positive", "sparse"])
def test_pocs_in_the_order_of_the_encoding(places, lead, axis, kind, monkeypatch):
    if torch.empty(0).device.type != "cpu":
        pytest.skip("a card keeps the caller's order")
    from mrlang import _layout, _places

    shape = (12, 20, 24)
    maps = cplx(3, *shape)
    maps = maps / maps.abs().square().sum(0).sqrt()
    lines = [1 if a == axis else n for a, n in enumerate(shape)]
    given = {"mask": (torch.rand(lines) < 0.6).float()}
    if lead:
        given["mask"] = (torch.rand(5, *lines) < 0.6).float()
        given["basis"] = torch.linalg.qr(torch.randn(5, lead))[0].T.contiguous()
    A = mr.Sense(maps, **given)
    P = mr.RealImage(torch.polar(torch.ones(shape), torch.randn(shape)), A.ishape)
    projections = {
        "phase": P @ P.H,
        "phase and positive": [P @ P.H, mr.priors.NonNegative()],
        "sparse": mr.priors.L1(0.05),
    }[kind]
    b = A.H(A(cplx(*A.ishape))).requires_grad_()
    seed = cplx(*A.ishape)

    def solved():
        x = mr.pocs(A.N, b, projections, iters=6)
        return x.detach(), torch.autograd.grad(x, b, seed)[0]

    monkeypatch.setattr(_layout, "ORDERED", False)
    monkeypatch.setenv("MRLANG_PLACES", "0")
    want = solved()
    used = []
    module = _places if places else _layout
    plan = module.plan
    monkeypatch.setattr(
        module, "plan", lambda *a, **k: used.append(plan(*a, **k)) or used[-1]
    )
    monkeypatch.setattr(_layout, "ORDERED", True)
    monkeypatch.setenv("MRLANG_PLACES", "5" if places else "0")
    if not places and not _runtime.cpu_lines():
        pytest.skip("no CPU line kernels")
    got = solved()
    assert any(p is not None for p in used)
    close(got[0], want[0], 1e-6)
    close(got[1], want[1], 1e-5)


@pytest.mark.parametrize("rank", [0, 2])
def test_a_known_phase_leaves_the_short_transforms(rank, monkeypatch):
    from mrlang import _lattice

    maps, _, phase = problem((8, 16, 18))
    mask = torch.zeros(8, 16, 1)
    mask[:, ::4] = 1
    given = {"mask": mask}
    if rank:
        given = {"mask": mask, "image_shape": (rank, 8, 16, 18)}
    case = given
    monkeypatch.setenv("MRLANG_SHORT", "0")
    x = cplx(*mr.Sense(maps, **given).ishape)
    want = mr.Sense(maps, **given, phase=phase).N(x)
    monkeypatch.setenv("MRLANG_SHORT", "1")
    A, E = mr.Sense(maps, **given), mr.Sense(maps, **given, phase=phase)
    close(E.N(x), want)
    if _lattice.stand_in(A.N, x.device) is A.N:
        pytest.skip("no kernel with short transforms for this")
    short = _lattice.stand_in(E.N, x.device)
    assert short is not E.N and any(type(f) is _lattice.Fold for f in short._factors())
    y = A(x)
    for op, given in ((E, x), (E.H, y)):  # one way alone too, and on a file's lines
        monkeypatch.setenv("MRLANG_SHORT", "0")
        written = mr.Sense(maps, **case, phase=phase)
        want = (written if op is E else written.H)(given)
        monkeypatch.setenv("MRLANG_SHORT", "1")
        ran = _lattice.stand_in(op, x.device)
        assert any(type(getattr(f, "op", f)) is _lattice.Fold for f in ran._factors())
        close(op(given), want)
    few = _lattice.from_lines(E.H, x.device)
    assert few is not None or rank
    if few is not None:
        rows = y.reshape(-1, y.shape[-1])[few[1]]
        close(few[0](rows.reshape(few[0].ishape)), want)
    b = E.H(E(x))
    solved = mr.cg(E.N, b, iters=60, lam=0.1, tol=1e-7)
    close(E.H(E(solved)) + 0.1 * solved, b, 1e-4)


def test_what_is_no_projection_is_refused():
    with pytest.raises(TypeError, match="ImplicitPrior"):
        mr.POCSBlock([lambda x: x])
    with pytest.raises(ValueError, match="shapes differ"):
        mr.POCSBlock(mr.Coils(cplx(3, 4, 4), (4, 4)))


# --- tools ------------------------------------------------------------------------


def smooth(*shape):
    grid = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in shape), indexing="ij")
    size = sum(g**2 for g in grid)
    angle = sum((i + 1) * 0.8 * g for i, g in enumerate(grid)) + size
    return torch.polar((size < 0.6) * (1 + 0.3 * torch.cos(9 * grid[-1])) + 0.05, angle)


def partial(shape, axis, high, kept=0.75):
    x, mask = smooth(*shape), torch.zeros(shape)
    n = shape[axis]
    k = round(kept * n)
    mask.narrow(axis, n - k if high else 0, k).fill_(1)
    F = mr.FFT(shape, axes=tuple(range(len(shape))))
    return x, mask, F.H(mask * F(x))


@pytest.mark.parametrize("shape", [(32, 40), (33, 40), (8, 33, 32)])
@pytest.mark.parametrize("axis", [-2, -1])
@pytest.mark.parametrize("high", [False, True])
def test_homodyne_and_the_phase_are_bartorchs(shape, axis, high):
    apps = bartorchs("apps", "partial_fourier")
    _, mask, image = partial(shape, axis, high)
    whole = tools.homodyne(image, mask)
    assert not whole.imag.any()
    close(whole, apps.partial_fourier(image, mask > 0))
    same = len({n % 2 for n in shape[-2:]}) == 1 or len(shape) == 3
    if same and hasattr(apps, "PartialFourier"):
        # bartorch 0.0.63 mirrors the wrong axis where one size of two is odd.
        phase = tools.partial_fourier_phase(image, mask)
        close(phase, apps.PartialFourier(mask > 0).phase(image))


@pytest.mark.parametrize("shape", [(32, 40), (33, 40), (32, 41), (33, 41)])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("high", [False, True])
def test_the_lines_kept_for_the_phase_mirror_each_other(shape, axis, high):
    _, mask, _ = partial(shape, axis, high)
    F = mr.FFT(shape, axes=(0, 1))
    turn = complex(math.cos(0.7), math.sin(0.7))
    image = F.H(mask * F(turn * (3 + torch.rand(shape))))
    phase = tools.partial_fourier_phase(image, mask)
    close(phase, torch.full(shape, turn, dtype=torch.complex64), 1e-5)


def test_leading_axes_are_done_one_by_one():
    _, mask, image = partial((32, 40), 0, False)
    series = torch.stack([image, 1j * image.flip(1), 2 * image])
    for f in (tools.homodyne, tools.partial_fourier_phase):
        close(f(series, mask), torch.stack([f(v, mask) for v in series]))


def test_a_given_phase_and_both_axes():
    x, mask, image = partial((32, 40), 0, False)
    got = tools.homodyne(image, mask, phase=x / x.abs())
    assert float((got.real - x.abs()).norm() / x.abs().norm()) < 0.1
    both = mask * partial((32, 40), 1, True)[1]
    with pytest.raises(ValueError, match="one axis"):
        tools.homodyne(image, both, phase=x / x.abs())
    assert tools.homodyne(image, both).shape == image.shape


def test_the_range_that_was_acquired():
    mask = torch.zeros(24, 20)
    mask[6:, ::2] = 1
    assert tools.partial_fourier_range(mask, 0) == (6, 23)
    assert tools.partial_fourier_range(mask, 1) is None
    image = cplx(24, 20)
    assert torch.equal(tools.homodyne(image, torch.ones(24, 20)), image)
    with pytest.raises(ValueError, match="less than half"):
        less = torch.zeros(24, 20)
        less[:10] = 1
        tools.homodyne(image, less)
    with pytest.raises(ValueError, match="a mask over"):
        tools.homodyne(image, torch.ones(20, 24))


def test_homodyne_is_the_real_part_without_the_phase_of_the_centre(monkeypatch):
    """As written out with the operator of a known phase, and its gradient."""
    x = cplx(3, 20, 12)
    mask = torch.ones(20, 12)
    mask[:6] = 0
    weights, centre = tools._homodyne_lines(20, 14 / 20, 0.0)
    weights, centre = tools._mirrored(weights), tools._mirrored(centre)
    phase = tools._unit(tools._filtered(x, -2, centre))
    want = mr.RealImage(phase, x.shape).H(tools._filtered(x, -2, weights))
    assert (tools.homodyne(x, mask) - want).norm() < 1e-6 * want.norm()
    assert not tools.homodyne(x * 0, mask).any()  # no phase to divide by
    monkeypatch.setattr(tools, "AT_ONCE", 1)
    assert torch.equal(tools.homodyne(x, mask), tools.homodyne(x[None], mask)[0])
    assert (tools.homodyne(x, mask) - want).norm() < 1e-6 * want.norm()
    v = x.clone().requires_grad_()
    tools.homodyne(v, mask).abs().square().sum().backward()
    assert v.grad.isfinite().all()


@pytest.mark.parametrize("kind", ["phase", "frames", "a learned phase", "a sum"])
@pytest.mark.parametrize("solver", ["cg", "admm", "a block", "a function"])
def test_gradients_of_real_images_take_the_real_part_of_a_loss(solver, kind):
    """A loss may see an imaginary part, which the solution has none of.  Finite
    differences say nothing of a constant one: the solve for the gradient grew
    without end."""
    g = torch.Generator(torch.get_default_device()).manual_seed(4)
    shape = (4, 12, 10)

    def random(*s):
        return torch.randn(*s, dtype=torch.complex64, generator=g)

    maps, phase = random(3, *shape), torch.randn(shape, generator=g)
    phase = torch.polar(torch.ones(shape), phase)
    frames = kind == "frames"
    mask = (torch.rand(*(3,) * frames, 4, 12, 1, generator=g) < 0.6).float()
    basis = torch.randn(2, 3, generator=g) if frames else None
    if kind == "a learned phase":
        phase.requires_grad_()
    A = mr.Sense(maps, mask=mask, phase=phase, basis=basis)
    N = A.N + 0.5 * A.N if kind == "a sum" else A.N
    given = A.H(random(*A.oshape)).detach()
    loss = random(*A.ishape)
    prior = mr.priors.TotalVariation((-1, -2), 0.3)
    how = {"rho": 1.0, "cg_iters": 60, "cg_tol": 1e-6}
    if solver == "a function" and kind == "a sum":
        pytest.skip("the same as a block")

    def gradients(loss):
        b = given.clone().requires_grad_()
        if solver == "cg":
            x = mr.cg(N, b, iters=60, tol=1e-6)
        elif solver == "admm":
            x = mr.admm(N, b, prior, iters=20, **how)
        elif solver == "a block":
            x = mr.Unrolled(mr.ADMMBlock([prior], **how), 3)(N, b)
        else:
            x = _solvers._penalised(
                N, b, [mr.Gradient(A.ishape, (-1, -2))], 1.0, None,
                {"iters": 60, "tol": 1e-6, "check": 1},
            )  # fmt: skip
        wanted = [b, *([phase] if phase.requires_grad else [])]
        return torch.autograd.grad((loss.conj() * x).real.sum(), wanted)

    for whole, real in zip(gradients(loss), gradients(loss.real + 0j), strict=True):
        assert (whole - real).norm() < 1e-3 * real.norm()


@pytest.mark.parametrize("phase", [True, False])
def test_a_real_image_is_solved_for_in_half_the_memory(phase):
    """As on a card: the same iterates on pairs of neighbours as on complex images."""
    from mrlang import _solvers

    g = torch.Generator(torch.get_default_device()).manual_seed(3)
    shape = (4, 16, 24)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    mask = (torch.arange(16) % 4 < 2)[None, :, None].float().expand(4, 16, 1)
    turns = torch.polar(torch.ones(shape), torch.rand(shape, generator=g))
    A = mr.Sense(maps, mask=mask, phase=turns if phase else torch.ones(shape) + 0j)
    x = torch.randn(shape, generator=g) + 0j
    b, start = A.N(x), 0.5 * x
    for x0 in (None, start):
        got = _solvers._cg_of_pairs(A.N, b, 1e-3, x0, 6, 0.0, 1, 0.0)
        if got is None:
            pytest.skip("the kernels of pairs are not installed")
        want = mr.cg(A.N, b, lam=1e-3, x0=x0, iters=6, tol=0.0)
        assert float((got - want).norm() / want.norm()) < 1e-5
    assert _solvers._cg_of_pairs(A.N, b + 1j, 1e-3, None, 6, 0.0, 1, 0.0) is None


@pytest.mark.parametrize("known", [True, False], ids=["phase", "real"])
@pytest.mark.parametrize("kind", ["tv", "along x", "apart", "several", "schedule"])
def test_admm_solves_for_a_real_image_in_half_the_memory(kind, known, monkeypatch):
    """As on a card: finite differences and shrinkage take two neighbours along the
    readout as one entry, and the iterates are those of the complex image."""
    from mrlang import _real, _solvers
    from mrlang.priors import L1, NonNegative, TotalVariation

    device = torch.get_default_device()
    g = torch.Generator(device).manual_seed(4)
    shape = (4, 10, 14)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    mask = (torch.arange(10) % 4 < 2)[None, :, None].float().expand(4, 10, 1)
    turns = torch.polar(torch.ones(shape), torch.rand(shape, generator=g))
    if known:
        A = mr.Sense(maps, mask=mask, phase=turns)
    else:
        A = mr.Sense(maps, mask=mask) @ mr.RealImage(None, shape)
    N = A.N
    if _real.halved(N, device) is None:
        pytest.skip("the kernels of pairs are not installed")
    x = torch.randn(shape, generator=g) + 0j
    b = N(x)
    priors = {
        "along x": [TotalVariation((-1,), 0.3)],
        "apart": [TotalVariation((-3, -1), 0.2, isotropic=False)],
        "several": [TotalVariation((-2, -1), 0.2), L1(0.1), NonNegative()],
    }.get(kind, [TotalVariation((-3, -2, -1), 0.3)])
    how = {"rho": 0.7, "iters": 12, "cg_iters": 3, "precond": None}
    if kind == "schedule":
        how["rho"] = [0.5, 0.7, 1.0, 1.4]
    monkeypatch.setenv("MRLANG_PLACES", "0")
    used, of, here = [], [], _solvers._in_pairs

    def seen(*a):
        of.append(a[0])
        used.append(here(*a))
        return used[-1]

    for x0, halves in ((None, "0"), (0.5 * x, "0"), (None, "1")):
        monkeypatch.setenv("MRLANG_HALVES", halves)
        with torch.no_grad():
            monkeypatch.setattr(_solvers, "PAIRED", ())
            want = mr.admm(N, b, priors, x0=x0, **how)
        assert float((want - x).norm()) > 1e-2 * float(x.norm())
        # On pairs, or on the whole image with the imaginary part dropped inside the
        # conjugate gradients, which takes more memory with many duals.
        for whole in (False, True):
            with torch.no_grad(), monkeypatch.context() as m:
                m.setattr(_solvers, "PAIRED", (device.type,))
                m.setattr(_solvers, "_in_pairs", seen)
                m.setattr(_solvers, "_whole_or_pairs", lambda *_, w=whole: w)
                got = mr.admm(N, b, priors, x0=x0, **how)
            # On a card a phase stays apart from the maps, and the image in pairs.
            whole &= "_inside" in _real.halved(of[-1], device).__dict__
            assert used[-1] is not None
            assert math.prod(used[-1][0].ishape) == (560 if whole else 280)
            assert not got.imag.any()
            close(got, want, 1e-5 if halves == "0" else 1e-3)


@pytest.mark.parametrize("kind", ["wavelet", "generalized"])
def test_priors_that_take_no_pairs_solve_for_a_real_image_whole(kind, monkeypatch):
    """Their steps look at whole entries, but keep a real image real."""
    from mrlang import _real, _solvers

    device = torch.get_default_device()
    g = torch.Generator(device).manual_seed(5)
    shape = (16, 16, 16)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    mask = (torch.arange(16) % 4 < 2)[None, :, None].float().expand(16, 16, 1)
    N = (mr.Sense(maps, mask=mask) @ mr.RealImage(None, shape)).N
    if _real.halved(N, device) is None:
        pytest.skip("the kernels of pairs are not installed")
    b = N(torch.randn(shape, generator=g) + 0j)
    axes = (-3, -2, -1)
    if kind == "wavelet":
        prior = mr.priors.Wavelet(axes, 0.3, randshift=False)
    else:
        prior = mr.priors.TotalGeneralizedVariation(axes, 0.3)
    how = {"rho": 0.7, "iters": 8, "cg_iters": 3, "precond": None}
    used, here = [], _solvers._dropping

    def seen(*a):
        used.append(here(*a))
        return used[-1]

    monkeypatch.setenv("MRLANG_PLACES", "0")
    monkeypatch.setattr(_solvers, "_dropping", seen)
    with torch.no_grad():
        monkeypatch.setattr(_solvers, "PAIRED", ())
        want = mr.admm(N, b, prior, **how)
        assert not used
        monkeypatch.setattr(_solvers, "PAIRED", (device.type,))
        got = mr.admm(N, b, prior, **how)
    assert len(used) == 1 and used[0] is not None
    assert not got.imag.any()
    close(got, want, 1e-3)


@pytest.mark.parametrize("step", ["sum", "start", "leap", "tolerance"])
@pytest.mark.parametrize("kind", ["soft", "positive", "above", "scaled", "variation"])
def test_fista_drops_the_imaginary_part_in_its_own_step(kind, step, monkeypatch):
    """As on a card: no pass around the product, nor a mark on the encoding's own."""
    from mrlang import _real, _solvers
    from mrlang import priors as P

    device = torch.get_default_device()
    g = torch.Generator(device).manual_seed(6)
    shape = (8, 10, 12)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g)
    mask = (torch.arange(10) % 4 < 2)[None, :, None].float().expand(8, 10, 1)
    E = mr.Sense(maps, mask=mask)
    N = (E @ mr.RealImage(None, shape)).N
    if _real.halved(N, device) is None:
        pytest.skip("the kernels of pairs are not installed")
    b, x0 = (N(torch.randn(shape, generator=g) + 0j) for _ in range(2))
    other = torch.randn(shape, dtype=torch.complex64, generator=g)
    before = E.N(other)
    prior = {
        "soft": P.L1(0.3),
        "positive": P.NonNegative(),
        "above": P.RealAbove(0.1),
        "scaled": P.L2(0.2),
        "variation": P.Wavelet((-3, -2, -1), 0.2, randshift=False),
    }[kind]
    how = {
        "sum": {},
        "start": {"x0": x0},
        "leap": {"pqr": "optimized"},
        "tolerance": {"tol": 1e-9, "check": 2},
    }[step]
    used, here = [], _solvers._dropping

    def seen(*a):
        used.append(here(*a))
        return used[-1]

    monkeypatch.setattr(_solvers, "_dropping", seen)
    with torch.no_grad():
        monkeypatch.setattr(_solvers, "PAIRED", ())
        want = mr.fista(N, b, prior, step=0.05, iters=7, **how)
        assert not used
        monkeypatch.setattr(_solvers, "PAIRED", (device.type,))
        got = mr.fista(N, b, prior, step=0.05, iters=7, **how)
    assert len(used) == 1 and used[0] is not None
    assert not got.imag.any()
    close(got, want, 1e-5)
    close(E.N(other), before, 1e-6)


def test_arrays_go_where_the_data_are_whatever_the_default_device(monkeypatch):
    """In ``with torch.device("cuda")`` data on the host are solved for there: here
    ``meta``, where an array made without a device has nothing in it."""
    from mrlang import _solvers

    with torch.device("cpu"):
        taken, grid = ramps(36, 18)
        maps, mask, phase = problem()
        A = mr.Sense(maps, mask=mask)
        S = mr.RampResampling(grid, taken, 18, A.oshape, regularization=0)
        R = mr.Sense(maps, mask=mask, phase=phase)
        x = cplx(*A.ishape)
        b, c = (S @ A).N(x), R.N(x)
    monkeypatch.setattr(_solvers, "PAIRED", ("cpu",))
    prior = mr.priors.TotalVariation((-3, -2, -1), 0.3)
    with torch.device("meta"):
        found = [
            mr.cg((S @ A).N, b, lam=0.1, iters=3),
            mr.cg(R.N, c, lam=0.1, iters=3),
            mr.fista(R.N, c, mr.priors.L1(0.1), iters=3),
            mr.admm(R.N, c, [prior], iters=3, cg_iters=3),
        ]
    assert all(v.device.type == "cpu" and v.isfinite().all() for v in found)
