"""Short transforms under regular patterns (mrlang._lattice): the same operator,
read off the pattern, and what is not regular left alone."""

import math
import pathlib
import sys

import mrlang as mr
import pytest
import torch
from mrlang import _choices, _coils, _cost, _lattice, _linop, _runtime, _stream, _wisdom

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "tools"))
import patterns  # noqa: E402

COILS = 3
DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    """On a card too, where the cost formula could say no."""
    monkeypatch.setenv("MRLANG_SHORT", "1")


def lines(shape, ry, rz=1, step=0, first=(0, 0), below=(0, 0)):
    """Every ``ry``-th line, at each every ``rz``-th partition, moved on by
    ``step`` a line; ``below``: partitions and lines left out at the start."""
    nz, ny = shape[:2]
    m = torch.zeros(nz, ny)
    for j, y in enumerate(range(first[1], ny, ry)):
        m[(first[0] + step * j) % rz :: rz, y] = 1
    m[: below[0]] = 0
    m[:, : below[1]] = 0
    return m[:, :, None]


CASES = {
    "one axis": ((5, 24, 10), lines((5, 24), 3, first=(0, 1))),
    "partitions": ((6, 8, 10), lines((6, 8), 1, 3)),
    "both": ((9, 16, 6), lines((9, 16), 2, 3, first=(2, 1))),
    "shifted": ((8, 24, 10), lines((8, 24), 2, 2, 1)),
    "shifted by part of a place": ((9, 16, 6), lines((9, 16), 2, 3, 1)),
    "five by two": ((10, 12, 6), lines((10, 12), 2, 5, 2)),
    "partial": ((8, 24, 10), lines((8, 24), 2, 2, 1, below=(0, 5))),
    "partial, by part": ((9, 16, 6), lines((9, 16), 2, 3, 1, below=(0, 5))),
    "partial twice": ((8, 24, 10), lines((8, 24), 2, 2, 1, (1, 1), (2, 5))),
    "partial, partitions": (
        (8, 24, 10),
        lines((8, 24), 2, 1, first=(0, 1), below=(3, 0)),
    ),
    # Three interleaved shots of acceleration 8, and a number between the usual.
    "many places": ((8, 48, 6), lines((8, 48), 12, 2, 1, below=(0, 20))),
    "seven places": ((4, 28, 6), lines((4, 28), 7, first=(0, 2))),
    "odd": ((5, 15, 7), lines((5, 15), 3, first=(0, 2), below=(0, 4))),
}


def problem(shape, storage=None):
    torch.manual_seed(0)
    maps = torch.randn(COILS, *shape, dtype=torch.complex64)
    if storage is not None:  # what is left of them is what both sides use
        maps = torch.view_as_complex(
            torch.view_as_real(maps).to(storage).to(torch.float32)
        )
    return maps, torch.randn(shape, dtype=torch.complex64)


def far(got, want):
    return float((got - want).norm() / want.norm())


def replaced(op, device="cpu"):
    """What runs with short transforms for ``op``; skips where the library does
    not have the kernel."""
    device = torch.device(device)
    ran = _lattice.stand_in(op, device)
    if ran is op:
        pytest.skip("the kernel is not in this library")
    assert "short transforms" in op.plan(device.type)
    return ran


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("name", CASES)
def test_short_transforms_are_the_same_operator(name, storage, device):
    shape, mask = CASES[name]
    maps, x = (t.to(device) for t in problem(shape, storage))
    mask = mask.to(device)
    A = mr.Sense(maps, mask=mask, storage=storage)
    axes = (1, 2, 3)
    y = mask * mr.FFT((COILS, *shape), axes)(maps * x)
    back = mr.FFT((COILS, *shape), axes).H(mask * y)
    want = (maps.conj() * back).sum(0)
    assert far(A(x), y) < 1e-6
    assert far(A.H(y), want) < 1e-6
    assert far(A.N(x), want) < 1e-6
    for op in (A, A.H, A.N):
        replaced(op, x.device)


@pytest.mark.parametrize("axis", [0, 1])
def test_flat_images_fold_along_either_axis(axis):
    shape = (12, 16)
    maps, x = problem(shape)
    mask = torch.zeros(shape[axis])
    mask[5::4] = 1
    mask = mask[:, None] if axis == 0 else mask
    A = mr.Sense(maps, mask=mask.expand(shape))
    F = mr.FFT((COILS, *shape), (1, 2))
    y = mask * F(maps * x)
    want = (maps.conj() * F.H(y)).sum(0)
    assert far(A(x), y) < 1e-6
    assert far(A.H(y), want) < 1e-6
    assert far(A.N(x), want) < 1e-6
    replaced(A.N)


def test_the_transforms_that_are_left():
    def of(name):
        shape, mask = CASES[name]
        ran = replaced(mr.Sense(problem(shape)[0], mask=mask).N)
        inner = [getattr(f, "op", f) for f in ran._factors()]
        return [f for f in inner if isinstance(f, mr.FFT)]

    assert of("shifted") == []  # an acceleration alone: none
    first, second = of("partial")  # the one along the lines, half as long
    assert first.axes == second.axes == (2,)
    assert first.oshape == (COILS, 4, 12, 10)


def test_weights_on_a_lattice_are_kept():
    shape, mask = CASES["shifted"]
    maps, x = problem(shape)
    ramp = torch.linspace(0.5, 2, shape[1])[:, None]
    A = mr.Sense(maps, mask=mask * ramp)
    F = mr.FFT((COILS, *shape), (1, 2, 3))
    y = mask * ramp * F(maps * x)
    assert far(A(x), y) < 1e-6
    assert far(A.N(x), (maps.conj() * F.H(mask * ramp * y)).sum(0)) < 1e-6


def test_weights_below_zero_on_shifted_lines():
    """They have no root that could go into the phases of a fold."""
    shape, pattern = CASES["shifted by part of a place"]
    F = mr.FFT(shape, (0, 1, 2), centred=True)
    x = problem(shape)[1]
    A = F.H @ mr.Diagonal(-1.5 * pattern, shape) @ F
    assert far(A(x), -1.5 * F.H(pattern * F(x))) < 1e-5


@pytest.mark.parametrize("kind", ["random", "centre", "full"])
def test_a_pattern_that_is_not_regular_is_left_alone(kind):
    shape = (8, 24, 10)
    mask = lines(shape, 2, 2, 1)
    if kind == "random":
        torch.manual_seed(1)
        mask = (torch.rand(8, 24, 1) < 0.4).float()
    elif kind == "centre":  # calibration lines sampled in full
        mask[2:6, 8:16] = 1
    else:
        mask = torch.ones(8, 24, 1)
    A = mr.Sense(problem(shape)[0], mask=mask)
    for op in (A, A.H, A.N):
        assert _lattice.stand_in(op, torch.device("cpu")) is op


@pytest.mark.parametrize("n, p, first", [(12, 3, 1), (270, 4, 2), (15, 5, 0)])
def test_reading_finds_the_coarsest_lattice_that_fits(n, p, first):
    pattern = torch.zeros(1, n)
    pattern[0, first::p] = 1
    got = _lattice.read(pattern)
    assert got.p == math.gcd(n, p)  # a spacing that does not divide the grid
    other, line = got.held()
    again = torch.zeros(1, n)
    again[other, line] = got.weights
    assert torch.equal(again, pattern)


def test_slabs_of_coils_give_the_same_answer():
    shape, mask = CASES["partial"]
    maps, x = problem(shape)
    N = mr.Sense(maps, mask=mask).N
    want = N(x)
    split = _stream.find_split(replaced(N))
    assert split is not None and split.count == COILS
    with mr.memory(slab=1):
        got = mr.Sense(maps, mask=mask).N(x)
    assert far(got, want) < 1e-6


@pytest.mark.parametrize("slab", [None, 1])
def test_maps_kept_as_kernels(slab):
    shape, mask = CASES["partial"]
    _, x = problem(shape)
    kernels = torch.randn(COILS, 5, 6, 4, dtype=torch.complex64)
    maps = _coils.CoilKernels(kernels, shape).weights
    F = mr.FFT((COILS, *shape), (1, 2, 3))
    y = mask * F(maps * x)
    want = (maps.conj() * F.H(y)).sum(0)
    with mr.memory(slab=slab):
        A = mr.Sense(kernels, shape, mask=mask, kernels=True)
        assert far(A(x), y) < 1e-6
        assert far(A.H(y), want) < 1e-6
        assert far(A.N(x), want) < 1e-6
    for op in (A, A.H, A.N):
        replaced(op)


def test_a_solve_takes_the_short_normal(monkeypatch):
    shape, mask = CASES["partial"]
    maps, x = problem(shape)

    def solved():
        A = mr.Sense(maps, mask=mask)
        return A, mr.cg(A.N, A.H(A(x)), lam=0.1, iters=20)

    A, got = solved()
    monkeypatch.setenv("MRLANG_SHORT", "0")
    whole, want = solved()
    assert _lattice.stand_in(whole.N, torch.device("cpu")) is whole.N
    assert far(got, want) < 5e-5  # rounding of 20 steps: 1.5e-5 on one processor
    monkeypatch.setenv("MRLANG_SHORT", "1")
    replaced(A.N)


def test_of_two_equal_readings_the_lines_fold_first():
    """Without partial Fourier every normal is free of transforms, but the
    way back alone transforms the lines before the partitions fold."""
    shape = (8, 24, 10)
    F = mr.FFT((COILS, *shape), axes=(1, 2, 3))
    on = mr.Sampling(lines(shape, 3, 2, 1), F.oshape)
    assert _lattice.regular([on]).found.p == 3


def test_weights_beside_the_mask_are_part_of_the_pattern():
    """Density weights and a mask in one encoding: read as one pattern."""
    shape, mask = CASES["shifted"]
    maps, x = problem(shape)
    F = mr.FFT((COILS, *shape), (1, 2, 3))
    w = torch.rand(*shape[:2], 1)
    A = (
        mr.Diagonal(w, F.oshape)
        @ mr.Sampling(mask, F.oshape)
        @ F
        @ mr.Coils(maps, shape)
    )
    replaced(A)
    assert far(A(x), w * mask * F(maps * x)) < 1e-6


def test_beside_a_step_of_its_own_the_encoding_is_still_shortened():
    """A known phase in front of the encoding is not part of the kernel."""
    shape, mask = CASES["partial"]
    maps, x = problem(shape)
    phase = torch.polar(torch.ones(shape), x.real)
    A = mr.Sense(maps, mask=mask, phase=phase)
    replaced(mr.Sense(maps, mask=mask).N)
    assert "Fold" in A.N.plan("cpu")
    F = mr.FFT((COILS, *shape), (1, 2, 3))
    back = F.H(mask * F(maps * (phase * x.real)))
    want = ((maps * phase).conj() * back).sum(0).real
    assert far(A.N(x.real), want) < 1e-6


@pytest.mark.parametrize("name", CASES)
def test_moved_to_a_card_the_form_stays_the_same(name):
    """The tables of a normal are shared by both halves, and stay so: the form
    moved apart had no kernel, and a card silently ran whole transforms."""
    shape, mask = CASES[name]
    F = mr.FFT((COILS, *shape), axes=(1, 2, 3))
    on = _lattice.regular([mr.Sampling(mask, F.oshape)])
    some = _lattice._made(_lattice.folded([F.H, on, F]))
    moved = _lattice._together(some, "cpu", copy=True)
    assert moved[0] is not some[0]
    forms = [_linop.form(_linop._Compose(f), device="cuda") for f in (some, moved)]
    assert forms[0][0] == forms[1][0]


def test_folds_of_both_axes_at_once_are_always_short(monkeypatch):
    """One after the other, a card asks the cost formula, but for one way alone."""
    monkeypatch.delenv("MRLANG_SHORT")
    card, host = torch.device("cuda"), torch.device("cpu")
    asked = [_cost.shortened(d, t) for d in (card, host) for t in (True, False)]
    assert asked == [True, None, True, True]
    assert _cost.shortened(card, False, False) is True


@pytest.mark.parametrize(
    "shape, every, pf, short",
    [
        ((90, 128, 128), (2, 3), 1.0, True),  # A40: 4.3 ms to 1.9
        ((5, 136, 156), (2, 5), 7 / 8, False),  # 0.40 ms to 0.53
    ],
)
def test_a_card_keeps_whole_transforms_where_they_are_faster(
    shape, every, pf, short, monkeypatch
):
    """Both patterns fold one axis after the other; the formula chooses."""
    monkeypatch.syspath_prepend(str(pathlib.Path(__file__).parents[2] / "tools"))
    from patterns import lattice

    monkeypatch.delenv("MRLANG_SHORT")
    monkeypatch.setattr(_runtime, "has_kernel", lambda op, device: (True, True))
    monkeypatch.setattr(_runtime, "folds", lambda *sizes: True)
    monkeypatch.setattr(_choices, "raw", lambda _: _choices.MACHINES["NVIDIA A40"])
    maps = torch.zeros(()).to(torch.complex64).expand(12, *shape)
    A = mr.Sense(maps, mask=lattice(shape, *every, pf)[..., None].float())
    found = _lattice._shortened(A.N, torch.device("cuda"))
    assert (found is not None) is short
    # Samples to image, or back, alone: 0.23 ms to 0.09, 0.24 to 0.11 at the smaller.
    for op in (A, A.H):
        assert _lattice._shortened(op, torch.device("cuda")) is not None


def test_dense_weights_are_not_read_as_a_pattern(monkeypatch):
    """A series has an encoding per image: a search through each one's
    function took longer than making it."""
    seen = []
    monkeypatch.setattr(_lattice, "read", lambda w: seen.append(w))
    F = mr.FFT((3, 32, 32), (1, 2))
    K = mr.Diagonal(1 + torch.rand(32, 32), F.oshape)
    N = F.H @ K @ F
    assert _lattice.stand_in(N, torch.device("cpu")) is N
    assert not seen


def test_a_pattern_is_read_on_the_host_whatever_the_default_device():
    mask = torch.zeros(1, 12, 8)
    mask[:, ::3] = 1
    N = mr.Sense(torch.ones(2, 5, 12, 8, dtype=torch.complex64), mask=mask).N
    with torch.device("meta"):
        made = _lattice.stand_in(N, torch.device("cpu"))
    assert made is not N
    x = torch.randn(5, 12, 8, dtype=torch.complex64)
    assert torch.equal(made(x), _lattice.stand_in(N, torch.device("cpu"))(x))


# --- ramp resampling on the lines that were acquired -----------------------------


def resampling(product):
    """The ramp resampling that runs in ``product``."""
    ran = _lattice.stand_in(product, torch.device("cpu"))
    found = [f for f in ran._factors() if isinstance(f, mr.RampResampling)]
    assert len(found) == 1
    return found[0]


def ramp(shape, samples):
    n = shape[-1]
    taken = 0.5 * torch.sin(torch.linspace(-1.4, 1.38, samples, dtype=torch.float64))
    grid = (torch.arange(n) - n // 2).to(torch.float64) / n
    return mr.RampResampling(taken, grid, n, (*shape[:-1], samples))


@pytest.mark.parametrize("samples", [24, 700])  # by the complex and the real matrix
@pytest.mark.parametrize("way", ["mask", "mask by partition", "bands"])
def test_ramps_are_resampled_on_acquired_lines_alone(way, samples):
    nz, ny, nx = shape = 4, 12, 16 if samples < 100 else 256
    g = torch.Generator().manual_seed(0)
    if way == "bands":
        keep = torch.zeros(ny)
        keep[1::3] = 1
        turn = torch.randn(1, 3, ny, 1, dtype=torch.complex64, generator=g)
        weights = (turn * keep[:, None]).expand(1, 3, ny, nx).contiguous()
        M = mr.Mix(weights, (COILS, 3, ny, nx), axis=1)
        R = ramp((COILS, ny, nx), samples)
        A = mr.FFT(M.ishape, axes=(2, 3)).H @ M.H
        A = A @ mr.Reshape((COILS, 1, ny, nx), (COILS, ny, nx)) @ R
    else:
        keep = lines((nz, ny), 3, 2 if way == "mask by partition" else 1, 1)[..., 0]
        P = mr.Sampling(keep[:, :, None], (COILS, *shape))
        R = ramp((COILS, *shape), samples)
        A = mr.FFT(P.ishape, axes=(1, 2, 3)).H @ P @ R
    x = torch.randn(A.ishape, dtype=torch.complex64, generator=g)
    y = torch.randn(A.oshape, dtype=torch.complex64, generator=g)
    for op, v in ((A, x), (A.H, y)):
        some = resampling(op)
        assert some._lines.tolist() == keep.flatten().nonzero().flatten().tolist()
        want = v
        for f in reversed(op._factors()):  # one step after the other
            want = f(want)
        got = op(v)
        assert (got - want).norm() < 1e-6 * want.norm()
    v = x.clone().requires_grad_()
    (A(v).conj() * y).sum().real.backward()
    assert (v.grad - A.H(y)).norm() < 1e-6 * v.grad.norm()


def test_ramps_are_resampled_everywhere_where_every_line_counts():
    shape = COILS, 12, 16
    R = ramp(shape, 24)
    mask = torch.ones(12, 1)
    assert resampling(mr.FFT(shape, axes=(1, 2)).H @ R)._lines is None
    assert resampling(mr.Sampling(mask, shape) @ R)._lines is None
    # The coils differ: a line one of them has is made for all.
    each = torch.zeros(COILS, 12, 1)
    each[0, 2] = each[1, 5] = 1
    P = mr.Sampling(each, shape)
    some = resampling(P @ R)
    assert some._lines.tolist() == [2, 5]
    x = torch.randn(R.ishape, dtype=torch.complex64)
    assert torch.equal((P @ R)(x), P(R(x)))
    assert "lines that were acquired" in (P @ R).plan()


def on_ramps(A, symmetric=True):
    """``A`` with its samples where ramps take them, and what ``A.N`` of it runs."""
    n = A.oshape[-1]
    grid = (torch.arange(n) - n // 2).to(torch.float64) / n
    end = 1.4 if symmetric else 1.3
    taken = 0.5 * torch.sin(torch.linspace(-1.4, end, 2 * n, dtype=torch.float64))
    E = mr.RampResampling(grid, taken, n, A.oshape, regularization=0) @ A
    return E, _lattice.stand_in(E.N, torch.device("cpu"))


LISTS = "plain", "phase", "frames", "weights", "partial", "flat", "slices"


@pytest.mark.parametrize("field", [False, True])
@pytest.mark.parametrize("kind", LISTS)
def test_the_normal_on_ramps_goes_by_lists_of_the_acquired_lines(
    kind, field, monkeypatch
):
    """Without the kernel that has the ramps as a convolution (``_convolved``)."""
    monkeypatch.setattr(_lattice, "_convolved", lambda *_: None)
    nz, ny, nx = shape = 4, 24, 32
    g = torch.Generator().manual_seed(4)
    maps = torch.randn(COILS, *shape, dtype=torch.complex64, generator=g)
    keep = lines((nz, ny), 3, 2, 1).float()
    phase = torch.polar(torch.ones(shape), torch.rand(shape, generator=g))
    images = shape
    if kind == "weights":
        keep = keep * (0.5 + torch.rand(keep.shape, generator=g))
    if kind == "partial":
        keep[:, :6] = 0
    if kind == "frames":
        images = (3, *shape)
    if kind == "flat":
        A = mr.Sense(maps[:, 0], mask=(torch.arange(ny) % 3 == 1).float()[:, None])
    elif kind == "slices":
        turn = torch.arange(nz)[:, None] * torch.arange(ny) / 9
        turn = torch.polar(torch.ones(nz, ny), 2 * math.pi * turn)
        A = mr.Sense(
            maps.transpose(0, 1),
            sets=True,
            mask=(torch.arange(ny) % 3 == 1).float()[:, None],
            slice_phase=turn[:, :, None],
        )
    else:
        A = mr.Sense(maps, images, mask=keep, phase=phase if kind == "phase" else None)
    if field:
        y, x = torch.meshgrid(
            *(torch.linspace(-1, 1, n) for n in (ny, nx)), indexing="ij"
        )
        off = 40 * y + 20 * x**2
        off = off if kind == "flat" else off.expand(shape).contiguous()
        A = mr.FieldCorrected(A, off, 5e-4 * torch.arange(ny)[:, None])
    listed = kind != "slices"  # their row of phases keeps the grid
    if field:  # only where the kernels of echo trains are
        train = next(f for f in A._factors() if hasattr(f, "on_lines"))
        listed = train.on_lines() is not None
        assert listed or kind == "weights" or not _runtime.jit_enabled()
    for symmetric in (True, False):
        E, ran = on_ramps(A, symmetric)
        (R,) = (f for f in ran._factors() if isinstance(f, mr.RampResampling))
        if listed:
            assert math.prod(R.ishape) < 0.75 * math.prod(A.oshape)
        x = torch.randn(E.ishape, dtype=torch.complex64, generator=g)
        x = x.real.to(x.dtype) if kind == "phase" else x
        want = E.H(E(x))
        assert (E.N(x) - want).norm() < 2e-6 * want.norm()


ONE_KERNEL = "plain", "partial", "flat", "phase", "2 mm", "any", "any flat"


@pytest.mark.parametrize("kind", ONE_KERNEL)
@pytest.mark.parametrize("storage", [None, torch.bfloat16])
def test_the_normal_on_ramps_is_one_kernel(kind, storage):
    """Lines on ramps: the folded ones go through a convolution, or, where they lie
    anyhow, those of the grid, with whole transforms."""
    shape = nz, ny, _ = 6 if kind == "2 mm" else 4, 24, 32
    g = torch.Generator().manual_seed(4)
    maps, _ = problem(shape, storage)
    keep = lines((nz, ny), 3, 2, 1).float()
    phase = torch.polar(torch.ones(shape), torch.rand(shape, generator=g))
    if kind == "partial":
        keep[:, :6] = 0
    if kind == "2 mm":  # shifted by part of a place: two folds
        keep = lines((nz, ny), 2, 3, 1).float()
    if kind.startswith("any"):
        keep = (torch.rand(nz, ny, 1, generator=g) < 0.3) * torch.rand(nz, ny, 1)
    if kind.endswith("flat"):
        keep = keep[0] if kind != "flat" else torch.arange(ny)[:, None] % 3 == 1
        A = mr.Sense(maps[:, 0], mask=keep.float(), storage=storage)
    else:
        given = {"phase": phase} if kind == "phase" else {}
        A = mr.Sense(maps, mask=keep, storage=storage, **given)
    x = torch.randn(A.ishape, dtype=torch.complex64, generator=g)
    x = x.real.to(x.dtype) if kind == "phase" else x
    for symmetric in (True, False):
        E, ran = on_ramps(A, symmetric)
        if any(isinstance(f, mr.RampResampling) for f in ran._factors()):
            pytest.skip("the kernel is not in this library")
        assert any(f._name() == "ZeroFill" for f in ran._factors())
        want = E.H(E(x))
        assert (E.N(x) - want).norm() < 2e-6 * want.norm()
        got = mr.cg(E.N, want, lam=0.1, iters=4)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_lattice, "_convolved", lambda *_: None)
            same = mr.cg(on_ramps(A, symmetric)[0].N, want, lam=0.1, iters=4)
        assert (got - same).norm() < 1e-5 * same.norm()


@pytest.mark.parametrize("kind", ["random", "all lines", "frames of their own"])
def test_the_normal_on_ramps_keeps_the_grid_where_a_list_does_not_pay(kind):
    shape = 4, 24, 32
    g = torch.Generator().manual_seed(4)
    maps = torch.randn(COILS, *shape, dtype=torch.complex64, generator=g)
    keep, images = torch.ones(4, 24, 1), shape
    if kind == "random":
        keep = (torch.rand(4, 24, 1, generator=g) < 0.3).float()
    if kind == "frames of their own":
        one = lines((4, 24), 3, 2, 1).float()
        keep, images = torch.stack([one, one.roll(1, 1)]), (2, *shape)
    E, ran = on_ramps(mr.Sense(maps, images, mask=keep))
    assert _lattice._between_lists(E.N, torch.device("cpu")) is None
    x = torch.randn(E.ishape, dtype=torch.complex64, generator=g)
    want = E.H(E(x))
    assert (E.N(x) - want).norm() < 2e-6 * want.norm()


# --- slices excited together -----------------------------------------------------


def bands(kind, count=4, ny=24, nx=10, p=3, below=0):
    """The row that adds slices up, each with a phase on every ``p``-th line."""
    j = torch.arange(ny)
    on = ((j % p == 1) & (j >= below)).float()
    if kind == "whole places":  # the shift is one of the short grid's places
        turns = torch.arange(count)[:, None] * (j - 1) / p / (ny // p) * 2
    elif kind == "part of a place":
        turns = torch.arange(count)[:, None] * (j - 1) / p / 5
    else:
        g = torch.Generator().manual_seed(3)
        turns = torch.rand(count, ny, generator=g)
    return torch.polar(on.expand(count, ny), 2 * math.pi * turns)


def together(row, nx=10, pairs=False):
    count, ny = row.shape
    g = torch.Generator().manual_seed(1)
    maps = torch.randn(COILS, count, ny, nx, dtype=torch.complex64, generator=g)
    C = mr.Coils(maps, (count, ny, nx))
    M = mr.Mix(row[None, :, :, None].expand(1, count, ny, nx), C.oshape, axis=1)
    return M @ mr.FFT(C.oshape, axes=(2, 3)) @ C


@pytest.mark.parametrize("below", [0, 8])
@pytest.mark.parametrize("kind", ["whole places", "part of a place", "any phase"])
@pytest.mark.parametrize("device", DEVICES)
def test_slices_excited_together(kind, below, device, monkeypatch):
    A = together(bands(kind, below=below)).to(device)
    g = torch.Generator().manual_seed(2)
    x = torch.randn(A.ishape, dtype=torch.complex64, generator=g).to(device)
    y = torch.randn(A.oshape, dtype=torch.complex64, generator=g).to(device)
    short = [A(x), A.H(y), A.N(x)]
    plan = A.N.plan(device)
    assert "4 slices that are told apart" in plan and "1 fused kernel" in plan
    ran = repr(_lattice.stand_in(A.N, torch.device(device)))
    # Whole places: bands and lines fold at once, and with the same weight on all
    # lines nothing is transformed at all.
    if kind == "whole places" and not below:
        assert "FFT" not in ran
    elif kind == "whole places":
        assert ran.count("Fold") == 2
    else:
        assert ran.count("Fold") == 4
    monkeypatch.setenv("MRLANG_SHORT", "0")
    A = together(bands(kind, below=below)).to(device)
    for got, want in zip(short, [A(x), A.H(y), A.N(x)], strict=True):
        assert (got - want).norm() < 2e-6 * want.norm()


def test_slices_with_phases_of_their_own_sizes_or_along_the_readout():
    row = bands("whole places") * torch.tensor([1.0, 2.0, 0.5, 1.0])[:, None]
    A = together(row)
    assert repr(_lattice.stand_in(A.N, torch.device("cpu"))).count("Fold") == 4
    x = torch.randn(A.ishape, dtype=torch.complex64)
    want = A.H(A(x))
    assert (A.N(x) - want).norm() < 1e-6 * want.norm()
    # A phase that changes along the readout keeps the transforms whole.
    C, F, M = (f for f in reversed(A._factors()))
    turn = torch.polar(torch.ones(10), torch.arange(10.0))
    other = mr.Mix(M.weights * turn, M.ishape, axis=1) @ F @ C
    assert _lattice.stand_in(other, torch.device("cpu")) is other


def test_slices_excited_together_a_coil_at_a_time_and_in_a_solve():
    A = together(bands("whole places", ny=48, below=20), nx=64)
    x = torch.randn(A.ishape, dtype=torch.complex64)
    b = A.H(A(x))
    want = mr.cg(lambda v: A.H(A(v)), b, lam=1.0, iters=8)
    got = mr.cg(A.N, b, lam=1.0, iters=8)
    assert (got - want).norm() < 1e-5 * want.norm()
    y = A(x)
    with mr.memory(slab=1):  # a coil at a time
        assert "3 slab(s) of 1 " in A.N.plan()
        assert (A.N(x) - b).norm() < 1e-6 * b.norm()
        assert (A.H(y) - b).norm() < 1e-6 * b.norm()


@pytest.mark.parametrize(
    "shape, ry, rz, part, coils",
    [((32, 432, 496), 4, 2, 0.75, 4), ((90, 128, 128), 2, 3, 1.0, 0)],
)
def test_a_cards_fold_kernel_is_given_all_coils(
    shape, ry, rz, part, coils, monkeypatch, card_kernels
):
    """It walks them itself, a few to a read of the image.  Given one by one the
    image was read for each, and the plain kernel, slower by half, was taken."""
    known = next(iter(_choices._known()["MACHINES"].values()))
    monkeypatch.setattr(_choices, "raw", lambda device: known)
    monkeypatch.setattr(_choices, "name", lambda device: "a card")
    monkeypatch.setattr(_stream, "free_memory", lambda device: 40 << 30)
    monkeypatch.setattr(_stream, "_own", lambda device: 0)
    monkeypatch.setattr(_wisdom, "_ON", False)
    card = torch.device("cuda")
    maps = torch.ones((), dtype=torch.complex64).expand(12, *shape)
    A = mr.Sense(maps, mask=patterns.lattice(shape, ry, rz, part)[:, :, None].float())
    N = _lattice.stand_in(A.N, card, torch.complex64)
    if not _runtime.has_kernel(N, card)[1]:
        pytest.skip("lines_cuda without this form (tools/build_lines.py)")
    split = _stream.find_split(N)
    assert _stream._walks(split, card, [], False)
    # The sums over the places that fall together, of the coils taken at once.
    sums = 8 * math.prod(shape) // (ry * rz)
    assert _stream._line_volumes(split, card) == coils * sums


def on_the_grid(positions, y, shape, w=None):
    """Listed samples among zeros, as many added up at a place as were listed."""
    y = y if w is None else y * w.conj()[:, None]
    grid = torch.zeros(len(y), *shape, dtype=y.dtype, device=y.device)
    back = grid.movedim(0, 2)
    return back.index_put(tuple(positions.T), y.movedim(0, 1), accumulate=True).movedim(
        2, 0
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("name", CASES)
def test_samples_given_as_a_list_take_short_transforms_too(name, weighted, device):
    """In any order, and those a partial Fourier scan leaves out are zeros."""
    shape, mask = CASES[name]
    maps, x = (v.to(device) for v in problem(shape))
    positions = mask[:, :, 0].nonzero()
    positions = positions[torch.randperm(len(positions))].to(device)
    w = torch.randn(len(positions), device=device) if weighted else None
    A = mr.Sense(maps, positions=positions, weights=w)
    F = mr.FFT(maps.shape, axes=(1, 2, 3), centred=True)
    full = F(maps * x)[(slice(None), *positions.T)]
    y = full if w is None else full * w[:, None]
    assert (A(x) - y).norm() < 1e-6 * y.norm()
    z = torch.randn_like(y)
    back = (F.H(on_the_grid(positions, z, shape, w)) * maps.conj()).sum(0)
    assert (A.H(z) - back).norm() < 1e-6 * back.norm()
    whole = F.oshape[1] * F.oshape[2]
    for op in (A, A.H):
        short = _lattice.stand_in(op, torch.device(device))
        folds = [
            f
            for f in map(_lattice._plainly, short._factors())
            if type(f) is _lattice.Fold
        ]
        if not folds:  # the libraries installed are older than the kernel it takes
            assert "partial" in name or name in ("many places", "odd")
            continue
        listed = next(f for f in folds if len(positions) in f.ishape)
        assert math.prod(listed.oshape[1:3]) < whole


@pytest.mark.parametrize("device", DEVICES)
def test_segments_over_a_regular_list_of_samples(device):
    """Weights on the samples stand behind the list; the short transforms' kernels have
    no form with them, and the normal operator stopped."""
    g = torch.Generator().manual_seed(4)
    noise = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    maps, x = noise(3, 6, 10, 8).to(device), noise(6, 10, 8).to(device)
    positions = torch.cartesian_prod(torch.arange(6), torch.arange(0, 10, 2))
    b, c = noise(2, 8).to(device), noise(2, 6, 10, 8).to(device)
    E = mr.Sense(maps, positions=positions.to(device))
    A = mr.Segmented(E, b[:, None], c, form="chains")
    k = torch.fft.ifftshift(maps * (c[:, None] * x), dim=(-3, -2, -1))
    k = torch.fft.fftshift(torch.fft.fftn(k, dim=(-3, -2, -1)), dim=(-3, -2, -1))
    want = (b[:, None, None] * k[:, :, positions[:, 0], positions[:, 1]]).sum(0)
    scale = torch.linalg.vecdot(want.flatten(), A(x).flatten()) / want.norm() ** 2
    assert (A(x) - scale * want).norm() < 1e-5 * A(x).norm()
    assert (A.N(x) - A.H(A(x))).norm() < 1e-5 * A.N(x).norm()


@pytest.mark.parametrize("kind", ["one twice", "no lattice", "a gradient"])
def test_listed_samples_that_are_no_plain_lattice_keep_whole_transforms(kind):
    shape, mask = CASES["shifted"]
    maps, x = problem(shape)
    positions, w = mask[:, :, 0].nonzero(), None
    if kind == "one twice":
        positions = torch.cat((positions, positions[:1]))
    elif kind == "no lattice":
        positions = torch.cat((positions, positions[:1] + 1))
    else:
        w = torch.ones(len(positions), requires_grad=True)
    A = mr.Sense(maps, positions=positions, weights=w)
    for op in (A, A.H):
        assert _lattice.stand_in(op, torch.device("cpu")) is op
    F = mr.FFT(maps.shape, axes=(1, 2, 3), centred=True)
    y = F(maps * x)[(slice(None), *positions.T)]
    assert (A(x) - y).norm() < 1e-6 * y.norm()
    back = (F.H(on_the_grid(positions, y, shape)) * maps.conj()).sum(0)
    assert (A.H(y) - back).norm() < 1e-6 * back.norm()


def test_lines_of_a_flat_image_given_as_a_list():
    maps, x = problem((24, 10))
    y = torch.arange(1, 24, 3)[:, None].flip(0)
    A = mr.Sense(maps, positions=y)
    F = mr.FFT(maps.shape, axes=(1, 2), centred=True)
    want = F(maps * x)[:, y[:, 0]]
    assert _lattice.stand_in(A, torch.device("cpu")) is not A
    assert (A(x) - want).norm() < 1e-6 * want.norm()


def test_native_readout_dependency_through_views():
    ext = _lattice.extension()
    left, right = (0, 7, 7, 210, 210), (0, 11, 11, 330, 330)
    reshape = (1, 7, 7, 210, 210)
    local = (2, 11, 7, 330, 210)
    # A rectangular resampling must compare the correct side at each end.
    assert ext.readout_edges((left, reshape, reshape, local, right)) == ((3, 0), (3, 4))
    assert ext.readout_edges((right, local, left)) == ()
    assert ext.readout_edges(((0, 7, 7, 105, 105), local, right)) == ((1, 2),)
    assert ext.readout_edges((local, reshape)) == ()
    for n in (1, 4, 17, 1031, 2**63 - 1):
        for k in (0, 1, n * 3 // 4, n * 3 // 4 + 1, n):
            assert ext.sparse_lines(k, n) == (0 < 4 * k <= 3 * n)
    assert ext.phase_rank(5, (2, 3, 4), (2, 3)) == 2
    assert ext.phase_rank(5, (3, 4), (3,)) == 1
    for axes, pattern in (
        ((2, 3), (2,)),
        ((1, 2, 3, 4), (2,)),
        ((2, 3, 4), (4,)),
        ((2, 3, 4), (1,)),
        ((3, 2, 4), (3,)),
    ):
        assert ext.phase_rank(5, axes, pattern) == 0
