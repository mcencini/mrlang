"""Off-resonance: the exact operator of echo-planar imaging (mrlang._line_times), time
segments as few as the tolerance allows, and an image of known phase under both."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _lattice, _line_times, _runtime

COILS = 3
DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=torch.complex64, generator=g)


def off(got, want):
    return float((got.cpu() - want.cpu()).norm() / want.norm())


def field(*shape):
    axes = torch.meshgrid(*[torch.linspace(-1, 1, n) for n in shape], indexing="ij")
    return 60 * axes[-1] + 40 * axes[-2] ** 2 + 25 * axes[0]


def mask(kind, nz, ny):
    z, y = torch.arange(nz)[:, None], torch.arange(ny)
    if kind == "lattice":
        m = ((z - (y // 2)) % 2 == 0) & (y % 2 == 0) & (y >= 4)
    elif kind == "lines":
        m = (y % 2 == 1).expand(nz, ny)
    else:
        g = torch.Generator().manual_seed(5)
        m = torch.rand(nz, ny, generator=g) < 0.4
    return m.float()[:, :, None]


def case(kind):
    """An encoding, its field map and the time of every line."""
    ny, nx = 20, 12
    times = (torch.arange(ny) - 9) * 1.1e-3
    if kind == "one slice":
        E = mr.Sense(cplx(COILS, ny, nx), mask=mask("lines", 1, ny)[0])
        return E, field(ny, nx), times
    if kind == "together":
        maps = cplx(4, COILS, ny, nx)
        phase = torch.polar(torch.ones(4, ny, 1), torch.rand(4, ny, 1))
        lines = mask("lines", 1, ny)[0]
        E = mr.Sense(maps, sets=True, mask=lines, slice_phase=phase)
        return E, field(4, ny, nx), times
    E = mr.Sense(cplx(COILS, 6, ny, nx), mask=mask(kind, 6, ny))
    return E, field(6, ny, nx), times


def written_out(E, f, times, x):
    """Every line from a transform of its own."""
    out = torch.zeros(E.oshape, dtype=torch.complex64)
    for j, t in enumerate(times):
        turned = x * torch.polar(torch.ones_like(f), 2 * math.pi * f * t)
        out[..., j, :] = E(turned)[..., j, :]
    return out


KINDS = ["lattice", "lines", "random", "one slice", "together"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
def test_every_line_has_its_own_time(kind, device, monkeypatch):
    monkeypatch.setitem(_line_times.TOGETHER, device, 1)  # some places at a time
    E, f, times = case(kind)
    A = mr.FieldCorrected(E.to(device), f, times[:, None])
    assert type(A) is _line_times.LineTimes and A.own.at_once == 4
    x, y = cplx(*E.ishape, seed=1), cplx(*E.oshape, seed=2)
    want = written_out(E, f, times, x)
    assert off(A(x.to(device)), want) < 2e-6
    a = torch.vdot(want.flatten(), y.flatten())
    b = torch.vdot(x.flatten(), A.H(y.to(device)).cpu().flatten())
    assert abs(a - b) < 1e-5 * want.norm() * y.norm()
    normal = A.H(A(x.to(device)))
    assert off(A.N(x.to(device)), normal) < 1e-6
    assert "lines by phase encodes" in A.N.plan(device)


def test_a_gradient_reaches_the_image():
    E, f, times = case("lattice")
    A = mr.FieldCorrected(E, f, times[:, None])
    x = cplx(*E.ishape, seed=1)
    x.requires_grad_()
    y = cplx(*E.oshape, seed=2)
    (A(x) * y.conj()).sum().real.backward()
    assert off(x.grad, A.H(y)) < 1e-6


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("kind", ["lattice", "one slice", "together"])
def test_a_solve_goes_a_few_places_at_a_time(kind, known, monkeypatch):
    E, f, times = case(kind)
    monkeypatch.setitem(_line_times.TOGETHER, "cpu", 1)
    P = mr.Identity(E.ishape)
    if known:
        angle = torch.randn(E.ishape, generator=torch.Generator().manual_seed(2))
        P = mr.RealImage(torch.polar(torch.ones(E.ishape), angle))
    A = mr.FieldCorrected(E, f, times[:, None]) @ P
    b = A.H(A(cplx(*E.ishape, seed=1)))
    brought = []
    fill = _line_times.Apart.fill
    monkeypatch.setattr(
        _line_times.Apart, "fill", lambda *a, **k: brought.append(1) or fill(*a, **k)
    )
    got = mr.cg(A.N, b, lam=5.0, iters=60)
    assert brought  # by places, each brought once for all iterations
    want = mr.cg(lambda v: A.H(A(v)), b, lam=5.0, iters=120)
    assert off(got, want) < 1e-4
    prior = mr.priors.L1(0.5)
    step = 0.5 / float(mr.max_eig(A.N, b))
    got = mr.fista(A.N, b, prior, step=step, iters=10)
    want = mr.fista(lambda v: A.H(A(v)), b, prior, step=step, iters=10)
    assert off(got, want) < 1e-5
    exact = {"rho": 5.0, "cg_iters": 60, "cg_tol": 1e-6}
    # The primal-dual steps at a length that is given: else it is of the largest
    # eigenvalue as twelve products find it, up to 4 % too low for these small images
    # and closer for places than for the whole.
    step = 0.9 / float(mr.max_eig(A.N, b))

    def primal_dual(N, b, prior, iters):
        block = mr.PRIDUBlock(prior, step=step, eigen=False)
        return mr.FixedPoint(block, iters, 0.0)(N, b)

    for solve, how in ((mr.admm, exact), (primal_dual, {})):
        brought.clear()
        got = solve(A.N, b, prior, iters=5, **how)
        assert brought
        monkeypatch.setenv("MRLANG_PLACES", "0")
        assert off(got, solve(A.N, b, prior, iters=5, **how)) < 1e-5
        monkeypatch.delenv("MRLANG_PLACES")


@pytest.mark.parametrize("along", ["lines", "samples"])
def test_off_resonance_comes_before_the_imaginary_part_is_dropped(along):
    """An encoding with a known phase takes the real image times the phase of the
    field too; the segments went between the two."""
    E, f, times = case("lattice")
    phase = torch.polar(torch.ones(E.ishape), torch.randn(E.ishape))
    P = mr.RealImage(phase)
    if along == "lines":
        t = times[:, None]
    else:
        t = times[:, None] + 1e-4 * torch.arange(12)
    x = torch.randn(E.ishape) + 0j
    with_phase = mr.FieldCorrected(E @ P, f, t)
    assert off(with_phase(x), mr.FieldCorrected(E, f, t)(phase * x)) < 1e-6
    b, c = cplx(2, 20, 12), cplx(2, *E.ishape)
    want = mr.Segmented(E, b[:, None, None], c)(phase * x)
    assert off(mr.Segmented(E @ P, b[:, None, None], c)(x), want) < 1e-6


@pytest.mark.parametrize("tolerance", [1e-2, 1e-4])
@pytest.mark.parametrize("count", [40, 5000])  # every time by itself, or by bins
def test_as_few_segments_as_the_tolerance_allows(tolerance, count):
    f = field(30, 40)
    times = torch.linspace(-4e-3, 20e-3, count).reshape(2, -1)
    b, c = _line_times.fitted(f, times, f, tolerance)
    exact = torch.polar(
        torch.ones(2, count // 2, 1200), 2 * math.pi * times[..., None] * f.flatten()
    )
    made = torch.einsum("lst,lv->stv", b, c.flatten(1))
    assert (made - exact).abs().max() < 1.5 * tolerance + 3e-5
    cycles = float(f.max() - f.min()) * 24e-3
    assert len(b) < 3 * cycles + 8  # mri-nufft takes 10 a cycle


def test_segments_are_chosen_for_other_trajectories():
    g = torch.Generator().manual_seed(1)
    traj = (torch.rand(6, 60, 2, generator=g) - 0.5) * 20
    f, times = field(20, 20), torch.linspace(0, 8e-3, 60)
    E = mr.Sense(cplx(COILS, 20, 20), traj=traj)
    A = mr.FieldCorrected(E, f, times)
    x = cplx(20, 20, seed=1)
    want = torch.zeros(A.oshape, dtype=torch.complex64)
    for j, t in enumerate(times):
        turned = x * torch.polar(torch.ones_like(f), 2 * math.pi * f * t)
        want[..., j] = E(turned)[..., j]
    assert off(A(x), want) < 1e-3
    with pytest.raises(ValueError, match="one value"):
        mr.FieldCorrected(E, torch.full((20, 20), 5.0), times)


@pytest.mark.parametrize("shots", [1, 3, 5, None])
def test_the_matrix_of_a_period_gives_all_of_them(shots):
    ny, nx = 64, 6
    lines = torch.arange(ny)
    if shots is None:
        times = 1e-3 * torch.rand(ny)
    else:  # one shot's lines between those of another, each a little later
        times = 1e-3 * (lines // shots) + 1e-4 * (lines % shots)
    E = mr.Sense(cplx(COILS, 2, ny, nx), mask=torch.ones(2, ny, 1))
    A = mr.FieldCorrected(E, field(2, ny, nx), times[:, None])
    assert A.own.period == {1: 8, 3: 9, 5: 10, None: None}[shots]
    f = A.own.field.permute(2, 0, 1)
    want = _line_times._matrices(f, A.own.times, A.own.lines)
    # Either is off by 3e-6 at most from the matrix in double precision, relative to
    # the size of an entry, as the angles are single.
    assert (A.own.matrices(0, nx) - want).abs().max() < 1e-5 * ny**-0.5


def echo_train(kind, nz, ny, nx):
    """An encoding of whole lines with a time each, in the ways ``_Tables`` knows: a
    lattice, every line, some shots, partitions sampled at random, slices together with
    any phases or with those of blips."""
    maps, y = cplx(COILS, nz, ny, nx), torch.arange(ny)
    z = torch.arange(nz)[:, None]
    times = (y - ny // 2) * 0.7e-3
    if kind == "shots":  # three, each a little later than the one before
        times = 2e-3 * (y // 6) + 1e-4 * (y // 2 % 3)
    if kind in ("together", "blipped"):
        phase = 2 * math.pi * torch.rand(nz, ny, 1)
        if kind == "blipped":  # evenly from slice to slice and from line to line
            phase = math.pi / 6 * (z * (y // 2 % 12))[..., None]
        phase = torch.polar(torch.ones(nz, ny, 1), phase.float())
        E = mr.Sense(
            maps.transpose(0, 1),
            sets=True,
            mask=((y % 2 == 0) & (y > 3)).float()[:, None],
            slice_phase=phase,
        )
    else:
        some = (y % 2 == 1).expand(nz, ny)
        if kind == "lattice":
            some = ((z - y) % 2 == 0) & (y > 4)
        if kind == "random":
            g = torch.Generator().manual_seed(7)
            some = (torch.rand(nz, ny, generator=g) < 0.5) | (z == 0)
        E = mr.Sense(maps, mask=some.float()[:, :, None])
    return mr.FieldCorrected(E, field(nz, ny, nx), times[:, None])


@pytest.mark.parametrize("few", [16, 1 << 12])  # partitions of a fold at a time
@pytest.mark.parametrize("nx", [1, 37])
@pytest.mark.parametrize(
    ("kind", "nz"),
    [
        ("lattice", 6),
        ("lines", 1),
        ("lines", 4),
        ("shots", 4),
        ("random", 5),
        ("together", 4),
    ],
)
def test_two_tables_are_the_matrices(kind, nz, nx, few, monkeypatch):
    """Of all places together, though a few are worked on at a time."""
    monkeypatch.setattr(_line_times, "FEW", few)
    monkeypatch.setattr(_line_times, "PLACES", 8)
    monkeypatch.setattr(_line_times, "WAY", "tables")
    N = echo_train(kind, nz, 36, nx).N
    own = N.own
    assert own.blocks is not None
    if not own.compiled():
        pytest.skip("the kernels of the two tables are not built")
    x = cplx(*N.ishape, seed=1)
    got = N(x)
    monkeypatch.setattr(own, "blocks", None)
    assert off(got, N(x)) < 1e-6


@pytest.mark.parametrize(
    ("coils", "nz", "ny", "nx", "folds", "shots", "lines"),
    [
        (3, 4, 11, 5, 2, 1, 7),
        (12, 2, 30, 37, 1, 2, 20),
        (17, 6, 40, 16, 3, 1, 41),
        (8, 1, 33, 64, 1, 3, 9),
        (12, 4, 90, 48, 4, 1, 64),
    ],
)
def test_a_train_on_a_processor_is_its_sums(coils, nz, ny, nx, folds, shots, lines):
    """Both ways and their product, of any number of lines, coils and places."""
    maps, f = cplx(coils, nz, ny, nx), field(nz, ny, nx)
    w = 0.2 + torch.rand(shots, lines, generator=torch.Generator().manual_seed(3))
    dt, dy, dz = 6e-4, 2.0 * shots, 1.0
    middle, shot = (lines - 1) / 2, torch.arange(shots)
    time = 1e-3 + dt * (middle + shot / shots)
    ky, kz = 2 * shot - ny // 2 + dy * middle, shot - 1 + dz * middle
    runs, steps = torch.stack([time, 2 * ky, 2 * kz], 1), torch.tensor([dt / 2, dy, dz])
    N = _line_times.echoes_normal(maps, f, runs, w, steps, folds, whole=True)
    if not _runtime.jit_enabled() and not _runtime.has_kernel(N, maps.device)[0]:
        pytest.skip("the kernels of echo trains are not built")
    back, turned, E, C = N._factors()

    y, z = (torch.arange(n).double() - n // 2 for n in (ny, nz))
    j = torch.arange(lines).double() - middle
    t, ky, kz = (r[:, None].double() for r in runs.unbind(1))
    along = f.double()[..., None, None] * (t + 2 * float(steps[0]) * j)
    along = along - (y / ny)[:, None, None, None] * (ky / 2 + dy * j)
    along = along - (z / nz)[:, None, None, None, None] * (kz / 2 + dz * j)
    G = torch.polar(w.double().expand(along.shape), 2 * math.pi * along)

    def there(x):
        v = torch.einsum("zyxsl,czyx->czslx", G, maps * x.to(torch.complex128))
        return v.unflatten(1, (folds, -1)).sum(1)

    def again(v):
        v = v.to(torch.complex128).repeat(1, folds, 1, 1, 1)
        v = torch.einsum("zyxsl,czslx->czyx", G.conj(), v)
        return (v * maps.conj()).sum(0)

    x, v = cplx(nz, ny, nx, seed=1), cplx(coils, nz // folds, shots, lines, nx, seed=2)
    assert off(N(x), again(there(x))) < 4e-7
    assert off((E @ C)(x), there(x)) < 4e-7
    assert off((back @ turned)(v), again(v)) < 4e-7


def test_a_field_map_alike_in_all_slices_need_not_be_written_out():
    maps, f = cplx(COILS, 4, 16, 9), field(16, 9).expand(4, -1, -1)
    rest = torch.zeros(1, 3), torch.ones(1, 8), torch.tensor([3e-4, 2.0, 1.0]), 2
    N, M = (_line_times.echoes_normal(maps, g, *rest, True) for g in (f, f.clone()))
    if not _runtime.jit_enabled() and not _runtime.has_kernel(N, maps.device)[0]:
        pytest.skip("the kernels of echo trains are not built")
    x = cplx(4, 16, 9, seed=1)
    assert torch.equal(N(x), M(x))


@pytest.mark.parametrize(
    ("kind", "nz"), [("lattice", 6), ("lines", 1), ("shots", 1), ("blipped", 4)]
)
def test_a_train_is_taken_for_one_on_a_processor(kind, nz, monkeypatch):
    """The encoding both ways, and a solve a few places at a time, are those by tables
    and matrices."""
    A = echo_train(kind, nz, 72, 37)
    if A.own.in_one() is None:
        assert not _runtime.jit_enabled()
        pytest.skip("the kernels of echo trains are not built")
    monkeypatch.setattr(_line_times, "WAY", "tables")
    B = echo_train(kind, nz, 72, 37)
    assert B.own.in_one() is None
    x, v = cplx(*A.ishape, seed=1), cplx(*A.oshape, seed=2)
    assert off(A(x), B(x)) < 2e-6
    assert off(A.H(v), B.H(v)) < 2e-6
    assert off(A.N(x), B.N(x)) < 2e-6
    assert A.N._apart.train is not None and B.N._apart.train is None
    b = A.H(A(x))
    got, want = (mr.cg(M.N, b, lam=1.0, iters=60) for M in (A, B))
    assert off(got, want) < 1e-5


@pytest.mark.parametrize("tables", [True, False])
@pytest.mark.parametrize("nz", [1, 4])  # of slices, and of volumes
def test_a_series_is_its_frames_with_one_field_map(nz, tables, monkeypatch):
    ny, nx, frames = 36, 20, 3
    shape = (nz, ny, nx)[nz == 1 :]
    maps, f, times = cplx(COILS, *shape), field(*shape), (torch.arange(ny) - 18) * 7e-4
    z, y = torch.arange(nz)[:, None], torch.arange(ny)
    some = (((z - y) % 2 == 0) & (y > 3)).float()[:, :, None]
    some = some[0] if nz == 1 else some
    one = mr.FieldCorrected(mr.Sense(maps, mask=some), f, times[:, None])
    E = mr.Sense(maps, (frames, *shape), mask=some)
    all_of_them = mr.FieldCorrected(E, f, times[:, None])
    assert type(all_of_them) is type(one) is _line_times.LineTimes
    if not tables:
        monkeypatch.setattr(_line_times.Lines, "compiled", lambda self: False)
        monkeypatch.setattr(_line_times.Lines, "in_one", lambda self: None)
    x, v = cplx(*E.ishape, seed=1), cplx(*E.oshape, seed=2)
    each = torch.stack([one(t) for t in x], 1)
    assert off(all_of_them(x), each) < 1e-6
    assert off(all_of_them.H(v), torch.stack([one.H(t) for t in v.unbind(1)])) < 1e-6
    assert off(all_of_them.N(x), torch.stack([one.N(t) for t in x])) < 1e-6
    b = all_of_them.H(each)
    got = mr.cg(all_of_them.N, b, lam=1.0, iters=60)
    want = torch.stack([mr.cg(one.N, t, lam=1.0, iters=60) for t in b])
    assert off(got, want) < 1e-4  # one step length for all, or one each


def test_frames_with_fields_of_their_own_are_not_a_series_of_one():
    ny, nx = 20, 12
    E = mr.Sense(cplx(COILS, ny, nx), (2, ny, nx), mask=mask("lines", 1, ny)[0])
    f = torch.stack([field(ny, nx), 2 * field(ny, nx)])
    times = (torch.arange(ny) - 9) * 1.1e-3
    A = mr.FieldCorrected(E, f, times[:, None])
    x = cplx(*E.ishape, seed=1)
    assert off(A(x), written_out(E, f, times, x)) < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize("known", [False, True])
def test_a_series_from_its_lines_on_a_card(known):
    """An echo train's frames come as the lines acquired; an image of known phase is
    solved for in real numbers.  Both give what the processor does."""
    nz, ny, nx = 4, 60, 16
    z, y = torch.arange(nz)[:, None], torch.arange(ny)
    taken = (y % 2 == 0) & (y >= 14) & ((z - y // 2) % 2 == 0)
    phase = torch.polar(torch.ones(nz, ny, nx), field(nz, ny, nx) / 90)
    f, times = field(nz, ny, nx), 4e-4 * (y // 2).float()[:, None]
    how = {"mask": taken.float()[:, :, None], "phase": phase if known else None}
    maps, images = cplx(COILS, nz, ny, nx), cplx(3, nz, ny, nx, seed=1)
    if known:
        images = images.real + 0j
    out = []
    for device in ("cpu", "cuda"):
        there = {k: None if v is None else v.to(device) for k, v in how.items()}
        A = mr.FieldCorrected(
            mr.Sense(maps.to(device), **there), f.to(device), times.to(device)
        )
        N = A.N

        def solve(b, N=N):
            return mr.cg(N, b, lam=1e-2, iters=30, tol=0.0)

        if device == "cuda" and _lattice.from_lines(A.H, torch.device(device)) is None:
            pytest.skip("the kernels of echo trains are not installed")
        frames = torch.stack([A(x.to(device)) for x in images]).cpu()
        got = mr.series(solve, frames, prepare=A.H, device=device)
        assert off(got[0], solve(A.H(frames[0].to(device)))) < 1e-3
        out.append(got)
    assert off(out[1], out[0]) < 1e-3


def test_an_image_of_known_phase_goes_into_the_kernel_of_a_train(monkeypatch):
    """On a card its solve has one launch for ``A^H A`` on real numbers, the phase
    inside; it is not a problem for each place along the readout."""
    from mrlang import _layout, _places, _real

    nz, ny, nx = 4, 60, 16
    y = torch.arange(ny)
    taken = (y % 2 == 0) & (y >= 14) & ((torch.arange(nz)[:, None] - y // 2) % 2 == 0)
    E = mr.Sense(
        cplx(COILS, nz, ny, nx),
        mask=taken.float()[:, :, None],
        phase=torch.ones(nz, ny, nx) + 0j,
    )
    A = mr.FieldCorrected(E, field(nz, ny, nx), 4e-4 * (y // 2).float()[:, None])
    monkeypatch.setattr(_line_times._runtime, "jit_enabled", lambda: True)
    inner, _ = _layout._constrained(A.N)
    inner.own._normal = (inner.own._as_train(),)  # as where the kernels are installed
    del inner.__dict__["_apart"]
    N = A.N
    got = _real.halved(N, torch.device("cpu"))
    assert [type(f).__name__ for f in got._factors()].count("Echoes") == 1
    assert got.ishape == (nz, ny, nx // 2) and len(got._factors()) == 6
    b = torch.ones(nz, ny, nx) + 0j
    assert _places.plan(N, [], b, torch.device("cpu"), 10, 4) is None
    assert _layout.plan(N, [], b, torch.device("cpu"), 10) is None


def test_a_field_map_given_once_for_all_slices_is_written_out(monkeypatch):
    """The kernel of an echo train reads the map without its strides."""
    nz, ny, nx = 4, 60, 16
    y = torch.arange(ny)
    taken = (y % 2 == 0) & (y >= 14) & ((torch.arange(nz)[:, None] - y // 2) % 2 == 0)
    E = mr.Sense(cplx(COILS, nz, ny, nx), mask=taken.float()[:, :, None])
    f = field(1, ny, nx).expand(nz, ny, nx)
    monkeypatch.setattr(_line_times._runtime, "jit_enabled", lambda: True)
    train = mr.FieldCorrected(E, f, 4e-4 * (y // 2).float()[:, None]).N.own._as_train()
    assert train is not None
    _, _, E, _ = train.normal._factors()
    assert all(t.is_contiguous() for t in E.given)


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("nz", [2, 3, 4])
@pytest.mark.parametrize("kind", ["no blips", "bands", "both", "neither goes on"])
@pytest.mark.parametrize("device", DEVICES)
def test_slices_excited_together_are_an_echo_train(device, kind, nz, known):
    """Without blips, and with a phase of its own for the band of every slice, one
    transform of the train gives all lines as well; and only what goes on is one."""
    ny, nx, y = 24, 10, torch.arange(24)
    times = (y - 11) * 0.7e-3
    given = {"mask": (y % 2 == 1).float()[:, None], "sets": True}
    if kind != "no blips":
        z = torch.arange(nz)[:, None]
        phase = 2 * math.pi / 3 * (z + 0.3) * (y // 2 % 3) * (kind != "bands")
        phase = phase + torch.tensor([0.4, 2.0, -1.0, 2.9])[:nz, None]
        if kind == "neither goes on":
            phase = phase + (z == nz - 1) * (y % 4 == 1)
        phase = torch.polar(torch.ones(nz, ny), phase.float())
        given["slice_phase"] = phase[..., None]
    E, f = mr.Sense(cplx(nz, COILS, ny, nx), **given), field(nz, ny, nx)
    A = mr.FieldCorrected(E.to(device), f, times[:, None])
    assert type(A) is _line_times.LineTimes
    if _runtime.jit_enabled():
        # Two slices go on evenly whatever their phases are.
        assert (A.own.in_one() is None) == (kind == "neither goes on" and nz > 2)
    x, v = cplx(*E.ishape, seed=1), cplx(*E.oshape, seed=2)
    want = written_out(E, f, times, x)
    assert off(A(x.to(device)), want) < 2e-6
    a = torch.vdot(want.flatten(), v.flatten())
    b = torch.vdot(x.flatten(), A.H(v.to(device)).cpu().flatten())
    assert abs(a - b) < 1e-5 * want.norm() * v.norm()
    if known:
        A = A @ mr.RealImage(torch.polar(torch.ones(E.ishape), f / 60).to(device))
    assert off(A.N(x.to(device)), A.H(A(x.to(device)))) < 1e-6


def test_the_two_maps_of_a_coil_go_by_the_lines_too():
    """Two sets of maps of one slice (ESPIRiT) see the same field map."""
    E = mr.Sense(cplx(2, COILS, 24, 10), sets=True, mask=torch.ones(24, 1))
    f, times = field(24, 10), torch.linspace(-9e-3, 9e-3, 24)
    A, x = mr.FieldCorrected(E, f, times[:, None]), cplx(2, 24, 10)
    assert type(A) is _line_times.LineTimes
    assert off(A(x), written_out(E, f, times, x)) < 2e-6


def several(kind, nz, sparse):
    """A series or an image with more than one map a coil, its field map and times, all
    of lines that go on evenly."""
    ny, nx, frames = 24, 10, 5
    shape = (nz, ny, nx)[nz == 1 :]
    z, y = torch.arange(nz)[:, None], torch.arange(ny)
    lines = ((z - y // 2) % 2 == 0) & (y % 2 == 0) if nz > 1 else (y % 2 == 0)[None]
    if not sparse:
        lines = torch.ones(nz, ny, dtype=torch.bool)
    # Shots that start a line later, and come back.
    of = [lines & (y > 3), (lines.roll(1, 1)) & (y > 4)]
    masks = torch.stack([of[t % 2] for t in range(frames)]).float()[..., None]
    masks = masks[:, 0] if nz == 1 else masks
    times = ((y - 11) * 0.7e-3)[:, None]
    basis = cplx(3, frames, seed=7)
    maps, two = cplx(COILS, *shape), cplx(2, COILS, *shape)
    if kind == "echoes":  # each some time after the one before
        times = times + 9e-3 * torch.arange(frames).view(-1, *(1,) * (len(shape)))
    if kind in ("frames", "echoes"):
        E = mr.Sense(maps, (frames, *shape), mask=masks)
    elif kind == "basis":
        E = mr.Sense(maps, mask=masks, basis=basis)
    elif kind == "short basis":  # more images than frames with the same lines
        E = mr.Sense(maps, mask=masks, basis=cplx(4, frames, seed=7))
    elif kind == "sets":
        E = mr.Sense(two, sets=True, mask=masks[0])
    elif kind == "sets and basis":
        E = mr.Sense(two, sets=True, mask=masks, basis=basis)
    elif kind == "kernels":
        some = cplx(COILS, *(3, 5, 5)[nz == 1 :])
        E = mr.Sense(some, shape, kernels=True, mask=masks[0])
    return E, field(*shape), times


def each_line(E, f, times, x):
    """``written_out``, with other times in every frame."""
    if times.dim() == 2:
        return written_out(E, f, times[:, 0], x)
    out = torch.zeros(E.oshape, dtype=torch.complex64)
    for t, own in enumerate(times.flatten(1)):
        out[:, t] = written_out(E, f, own, x)[:, t]
    return out


SEVERAL = "frames, echoes, basis, short basis, sets, sets and basis, kernels".split(
    ", "
)


@pytest.mark.skipif(not _runtime.jit_enabled(), reason="trains are not installed")
@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("nz", [1, 3, 4])
@pytest.mark.parametrize("kind", SEVERAL)
@pytest.mark.parametrize("device", DEVICES)
def test_whatever_is_beside_the_lines_stays_a_train(device, kind, nz, sparse):
    """Frames with other lines or times, a basis, two sets of maps and maps kept as
    kernels: exact as one image is, and one kernel for every frame."""
    if sparse and nz == 3:
        pytest.skip("a lattice of two does not fit three partitions")
    E, f, times = several(kind, nz, sparse)
    A = mr.FieldCorrected(E.to(device), f, times)
    trains = {
        "LineTimes": lambda: [A.own],
        "_Block": lambda: [E.own for _, E in A.terms],
        "OfBasis": lambda: [E.own for E, *_ in A.trains],
    }[type(A).__name__]()
    assert all(own.in_one() is not None for own in trains)
    if "basis" in kind:
        assert len(trains) == 2  # as many as there are kinds of frames
    x, v = cplx(*E.ishape, seed=1), cplx(*E.oshape, seed=2)
    want = each_line(E, f, times, x)
    assert off(A(x.to(device)), want) < 2e-6
    a = torch.vdot(want.flatten(), v.flatten())
    b = torch.vdot(x.flatten(), A.H(v.to(device)).cpu().flatten())
    assert abs(a - b) < 1e-5 * want.norm() * v.norm()
    assert off(A.N(x.to(device)), A.H(want.to(device))) < 3e-6


@pytest.mark.skipif(not _runtime.jit_enabled(), reason="trains are not installed")
@pytest.mark.parametrize("nz", [1, 4])
@pytest.mark.parametrize("kind", SEVERAL)
def test_solves_of_several_images_a_few_places_at_a_time(kind, nz, monkeypatch):
    E, f, times = several(kind, nz, True)
    A = mr.FieldCorrected(E, f, times)
    b = A.H(A(cplx(*E.ishape, seed=1)))
    got = mr.cg(A.N, b, lam=1.0, iters=80)
    monkeypatch.setenv("MRLANG_PLACES", "0")
    assert off(got, mr.cg(A.N, b, lam=1.0, iters=80)) < 1e-4
    assert off(A.N(got) + got, b) < 1e-4


@pytest.mark.skipif(not _runtime.jit_enabled(), reason="trains are not installed")
def test_maps_kept_as_kernels_are_made_a_coil_at_a_time():
    E, f, times = several("kernels", 4, True)
    A = mr.FieldCorrected(E, f, times)
    x = cplx(*E.ishape, seed=1)
    want = A.N(x)
    with mr.memory(slab=1):
        assert off(A.N(x), want) < 1e-6
        assert "slab(s) of 1" in A.own.in_one().normal.plan("cpu")
