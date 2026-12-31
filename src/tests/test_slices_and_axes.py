"""Slices excited together (``mr.Sense(sets=True, slice_phase=...)``) beside frames,
contrasts and bases, against the sum written out.  Drawn cases:
test_random_encodings."""

import math

import mrlang as mr
import pytest
import torch
from mrlang import _apply, _runtime, _stream
from mrlang._apply import _memref
from mrlang._linop import _product, resolved
from mrlang._shape import Permute, Reshape
from test_frontend import _host_line_kernel

SETS, COILS = 3, 4


@pytest.fixture(autouse=True)
def _same():
    torch.manual_seed(1)


def cplx(*shape):
    return torch.randn(*shape, dtype=torch.complex64)


def there(op):
    """Whether the libraries have a kernel of ``op`` as a whole."""
    return any(_runtime.has_kernel(op, torch.device("cpu")))


def rel(a, b):
    return float((a - b).norm() / b.norm())


def unit(*shape):
    return torch.polar(torch.ones(shape), 6 * torch.rand(shape))


def moving(n, places):
    """Phases along the first of two axes that move slice ``s`` by ``s * places``."""
    y = torch.arange(n, dtype=torch.float64)
    turns = torch.arange(SETS)[:, None] * (places * y / n + 0.05)
    phase = torch.polar(torch.ones_like(turns), -2 * math.pi * turns)
    return phase.to(torch.complex64)[..., None]


AXES = {
    "frames": (None,),
    "coefficients": (2,),
    "frames, coefficients": (None, 2),
    "coefficients, frames": (2, None),
    "coefficients twice": (2, 2),
}


@pytest.mark.parametrize("axes", AXES.values(), ids=AXES)
@pytest.mark.parametrize("phase", ["alike", "each", "moving"])
@pytest.mark.parametrize("kind", ["mask", "positions", "traj"])
@pytest.mark.parametrize("spatial", [(12, 16), (6, 8, 10)])
def test_slices_beside_other_axes(spatial, kind, phase, axes):
    """Every slice, every coefficient a direct sum of what one coil sees."""
    sizes, d = (5, 4)[: len(axes)], len(spatial)
    basis = tuple(
        None if k is None else torch.linalg.qr(cplx(n, n))[0][:k].contiguous()
        for k, n in zip(axes, sizes, strict=True)
    )
    maps, how, close = cplx(SETS, COILS, *spatial), {}, 1e-5
    shots, along = 4, (4,)
    if kind == "mask":
        along = (*spatial[:-1], 1)
        how["mask"] = (torch.rand(*sizes, *along) < 0.6).float()
    elif kind == "positions":
        grid = spatial[:-1]
        some = [
            torch.randperm(math.prod(grid))[:shots] for _ in range(math.prod(sizes))
        ]
        some = torch.stack(torch.unravel_index(torch.stack(some), grid), -1)
        how["positions"] = some.reshape(*sizes, shots, d - 1)
        how["weights"] = torch.rand(*sizes, shots) + 0.5
    else:
        long = torch.tensor(spatial).flip(0)
        how["traj"] = (torch.rand(*sizes, shots, 9, d) - 0.5) * long
        how |= {"tolerance": 1e-5, "upsampling": 2.0}
        how |= {"psf_tolerance": 1e-5, "psf_upsampling": 2.0}
        close = 1e-3
    if phase == "moving":
        if kind != "mask":
            pytest.skip("only the lines of a grid move an image by whole places")
        given = moving(spatial[-2], 3)
    else:
        given = unit(SETS, *(sizes if phase == "each" else ()), *along)
    A = mr.Sense(maps, slice_phase=given, basis=basis, **how)

    behind = max((i for i, B in enumerate(basis) if B is None), default=-1) + 1
    lead = [n if B is None else len(B) for B, n in zip(basis, sizes, strict=True)]
    lead.insert(behind, SETS)
    assert A.ishape == (*lead, *spatial)
    x = cplx(*A.ishape)
    frames = x.movedim(behind, 0)
    for i, B in enumerate(basis):
        if B is not None:
            frames = torch.tensordot(B.T, frames.movedim(i + 1, 0), 1)
            frames = frames.movedim(0, i + 1)
    # One slice of one frame alone, which the other tests know.
    single = {k: v for k, v in how.items() if not isinstance(v, torch.Tensor)}
    ones = given
    if phase != "each":
        ones = given.reshape(SETS, *(1,) * len(sizes), *given.shape[1:])
    ones = ones.expand(SETS, *sizes, *ones.shape[1 + len(sizes) :])
    want = torch.empty(A.oshape, dtype=torch.complex64)
    for at in torch.cartesian_prod(*(torch.arange(n) for n in sizes)).reshape(
        -1, len(sizes)
    ):
        at = tuple(at.tolist())
        own = {k: v[at] for k, v in how.items() if isinstance(v, torch.Tensor)}
        total = 0
        for s in range(SETS):
            y = mr.Sense(maps[s], **own, **single)(frames[(s, *at)])
            p = ones[(s, *at)]
            if kind != "mask":  # over the shots, not from the last axis of the grid
                p = p.reshape(*p.shape, *(1,) * (y.dim() - 1 - p.dim()))
            total = total + p * y
        want[(slice(None), *at)] = total
    assert rel(A(x), want) < 1e-5
    y = cplx(*A.oshape)
    a, b = torch.vdot(y.flatten(), want.flatten()), torch.vdot(
        A.H(y).flatten(), x.flatten()
    )
    assert abs(a - b) < 1e-4 * abs(a)
    assert rel(A.N(x), A.H(want)) < close


def test_phases_that_move_slices_leave_one_transform_a_coil():
    """What is transformed is as many images as there are coils, not coils times slices;
    not where the lines are regular, which has shorter transforms."""
    maps, phase = cplx(SETS, COILS, 24, 16), moving(24, 8)
    lines = (torch.rand(24, 1) < 0.5).float()
    lines[:3] = 1
    A = mr.Sense(maps, mask=lines, slice_phase=phase)
    assert "Roll" in A.N.plan() or "stack" in A.N.plan()
    every = torch.zeros(24, 1)
    every[::4] = 1
    B = mr.Sense(maps, mask=every, slice_phase=phase)
    assert "short transforms" in B.N.plan()
    x = cplx(*A.ishape)
    for E in (A, B):
        assert rel(E.N(x), E.H(E(x))) < 1e-5
    # A phase that is off by a hundredth of a radian is not a move.
    other = phase * torch.polar(torch.ones(24), 0.01 * torch.rand(24))[:, None]
    C = mr.Sense(maps, mask=lines, slice_phase=other)
    one = [mr.Sense(m, mask=lines) for m in maps]
    want = sum(p * E(v) for p, E, v in zip(other, one, x, strict=True))
    assert rel(C(x), want) < 1e-5


def test_phases_over_the_wrong_axes_are_refused():
    maps, B = cplx(SETS, COILS, 12, 16), torch.linalg.qr(torch.randn(5, 5))[0][:2]
    mask = torch.ones(5, 12, 1)
    with pytest.raises(ValueError, match="phase per set"):
        mr.Sense(maps, mask=mask, slice_phase=unit(SETS, 4, 12, 1), basis=B)
    with pytest.raises(ValueError, match="phase per set"):
        mr.Sense(maps, mask=mask, slice_phase=unit(2, 12, 1), basis=B)


@pytest.mark.parametrize("basis", [False, True], ids=["image", "basis"])
@pytest.mark.parametrize("way", ["sum", "psf", "phase", "both"])
@pytest.mark.parametrize("kind", ["mask", "positions"])
@pytest.mark.parametrize("spatial", [(12, 16), (6, 8, 10)])
def test_waves_of_several_slices(spatial, kind, way, basis):
    """Slice by slice, as a wave encodes one alone: ``mr.Wave(sets=True)``."""
    d, readout, frames = len(spatial), 20, 5
    over = (*spatial[:-1], readout)
    maps, lead = cplx(SETS, COILS, *spatial), (frames,) if basis else ()
    B = torch.linalg.qr(cplx(frames, frames))[0][:2].contiguous() if basis else None
    each = (SETS,) if way in ("psf", "both") else ()
    psf = unit(*each, *over)
    if d == 3:  # a factor for each gradient, as the normal's kernels want it
        psf = unit(*each, over[0], 1, over[2]) * unit(*each, 1, *over[1:])
    if kind == "mask":
        along = (*spatial[:-1], 1)
        how = {"mask": (torch.rand(*lead, *along) < 0.6).float()}
    else:
        grid, along = spatial[:-1], (4,)
        some = [torch.randperm(math.prod(grid))[:4] for _ in range(math.prod(lead))]
        some = torch.stack(torch.unravel_index(torch.stack(some), grid), -1)
        how = {"positions": some.reshape(*lead, 4, d - 1)}
        how["weights"] = torch.rand(*lead, 4) + 0.5
    phase = None if way in ("sum", "psf") else unit(SETS, *lead, *along)
    A = mr.Wave(maps, readout, psf, sets=True, slice_phase=phase, basis=B, **how)
    x = cplx(*A.ishape)
    assert A.ishape == (SETS, *((2,) if basis else ()), *spatial)
    want = 0
    for s in range(SETS):
        one = psf[s] if psf.dim() > d else psf
        y = mr.Wave(maps[s], readout, one, basis=B, **how)(x[s])
        if phase is not None:
            p = phase[s]
            y = y * (
                p
                if kind == "mask"
                else p.reshape(*p.shape, *(1,) * (y.dim() - 1 - p.dim()))
            )
        want = want + y
    assert rel(A(x), want) < 1e-5
    y = cplx(*A.oshape)
    a = torch.vdot(y.flatten(), want.flatten())
    b = torch.vdot(A.H(y).flatten(), x.flatten())
    assert abs(a - b) < 1e-4 * abs(a)
    assert rel(A.N(x), A.H(want)) < 1e-5


@pytest.mark.parametrize("basis", [False, True], ids=["image", "basis"])
@pytest.mark.parametrize("spatial", [(12, 16), (6, 8, 10)])
def test_a_wave_keeps_one_weight_a_readout(spatial, basis, monkeypatch):
    """The normal of slices, or of a basis, holds nothing over the longer readout but
    the phase of a slice, or two factors of it in a volume, and runs as one kernel."""
    d, readout, frames = len(spatial), 20, 5
    B = torch.linalg.qr(torch.randn(frames, frames))[0][:2].contiguous()
    psf = unit(*spatial[:-1], readout)
    if d == 3:
        psf = unit(spatial[0], 1, readout) * unit(1, spatial[1], readout)
    mask = (torch.rand(*((frames,) if basis else ()), *spatial[:-1], 1) < 0.6).float()
    how = {"mask": mask, "basis": B if basis else None}
    slices = cplx(SETS, COILS, *spatial), unit(SETS, *spatial[:-1], 1)
    encodings = [mr.Wave(slices[0], readout, psf, slice_phase=slices[1], **how)]
    if basis:
        encodings.append(mr.Wave(slices[0][0], readout, psf, **how))
    for A in encodings:
        with monkeypatch.context() as as_with_all:
            as_with_all.setattr(_runtime, "has_kernel", lambda *a: (True, True))
            N = A.N
        weights = [getattr(f, "op", f) for f in N._factors()]
        weights = [w.weights for w in weights if hasattr(w, "weights")]
        long = [w for w in weights if w.shape[-1] == readout]
        assert max(w.untyped_storage().nbytes() // 8 for w in long) <= (
            psf.numel() if d == 2 else spatial[1] * readout
        )
        whole = [w for w in weights if w.shape[-1] == 1]
        assert whole and all(
            w.untyped_storage().nbytes() // w.element_size() == w.numel() for w in whole
        )
        core = [f for f in N._factors() if type(f) is not Reshape]
        if not there(_product(core)):
            pytest.skip("libraries without this kernel")
        x = cplx(*A.ishape)
        assert rel(N(x), A.H(A(x))) < 1e-5
        assert "1 fused kernel" in N.plan() or "1 kernels" in N.plan()


def test_sets_of_maps_kept_as_kernels():
    """The maps that each set's kernels stand for, for every encoding."""
    core, mask = cplx(SETS, COILS, 5, 5), (torch.rand(12, 1) < 0.6).float()
    maps = torch.stack([mr.kernels_to_maps(k, (12, 16)) for k in core])
    phase, psf = unit(SETS, 12, 1), unit(12, 20)
    how = {"slice_phase": phase, "mask": mask}
    known = {"kernels": True, "image_shape": (12, 16)}
    pairs = [
        (mr.Sense(core, **how, **known), mr.Sense(maps, **how)),
        (mr.Wave(core, 20, psf, **how, **known), mr.Wave(maps, 20, psf, **how)),
    ]
    for A, B in pairs:
        x = cplx(*B.ishape)
        assert rel(A(x), B(x)) < 1e-6
        assert rel(A.N(x), B.N(x)) < 1e-6
    with pytest.raises(ValueError):
        mr.Sense(core, **how, kernels=True, image_shape=(2, 12, 16))


@pytest.mark.parametrize("each", [False, True])
@pytest.mark.parametrize("axes", [None, *AXES.values(), (None, None)])
def test_whole_lines_of_all_items_make_one_kernel(axes, each, monkeypatch):
    """Frames and contrasts beside each other, where a kernel takes them so."""
    from mrlang import _encodings, _layout

    made, found, seen = [], _encodings._slices_in_one_pass, []
    monkeypatch.setattr(_layout, "takes_with_basis", lambda *a: True)
    monkeypatch.setattr(
        _encodings,
        "_slices_in_one_pass",
        lambda *a: made.append(found(*a)) or made[-1],
    )
    sizes, how = (5, 4)[: len(axes or ())], {}
    if axes is not None:
        how["basis"] = tuple(
            None if k is None else torch.linalg.qr(cplx(n, n))[0][:k].contiguous()
            for k, n in zip(axes, sizes, strict=True)
        )
    how["mask"] = (torch.rand(*sizes, 12, 1) < 0.6).float()
    how["slice_phase"] = unit(SETS, *(sizes if each else ()), 12, 1)
    A = mr.Sense(cplx(SETS, COILS, 12, 16), **how)
    x, normal, whole = cplx(*A.ishape), A.N, len(made)
    assert rel(normal(x), A.H(A(x))) < 1e-6
    # On a processor a series goes image by image, each with a normal of its own.
    del made[whole:]
    # Another: without a kernel for shared maps those of the first are written out now.
    A = mr.Sense(cplx(SETS, COILS, 12, 16), **how)
    monkeypatch.setattr(_layout, "_one_pass", lambda D, *a: seen.append(D))
    monkeypatch.setenv("MRLANG_COLUMNS", "1")  # the kernels of the list
    _layout.apart(A.N, torch.device("cpu"))
    # One set of maps for all the items, and for all the coefficients.
    assert [D.weights.shape for D in seen] == [(COILS, SETS, 1, 12, 16)]
    items = axes is None or None in axes
    assert [m is not None for m in made] == [True] * (2 * items)
    # Regular lines take shorter transforms.
    if axes is None:
        lines = (torch.arange(12) % 3 == 1).float()[:, None]
        A = mr.Sense(
            cplx(SETS, COILS, 12, 16), mask=lines, slice_phase=unit(SETS, 12, 1)
        )
        assert rel(A.N(x), A.H(A(x))) < 1e-6 and made[-1] is None


@pytest.mark.parametrize("axes", AXES.values(), ids=AXES)
@pytest.mark.parametrize("sets", [False, True])
@pytest.mark.parametrize("kind", ["mask", "positions"])
@pytest.mark.parametrize("spatial", [(12, 16), (6, 8, 10)])
def test_waves_beside_other_axes(spatial, kind, sets, axes):
    """Every entry of the axes as a wave encodes it alone."""
    sizes, d, readout = (5, 4)[: len(axes)], len(spatial), 20
    lead, over = (SETS,) if sets else (), (*spatial[:-1], readout)
    maps, psf = cplx(*lead, COILS, *spatial), unit(*lead, *over)
    basis = tuple(
        None if k is None else torch.linalg.qr(cplx(n, n))[0][:k].contiguous()
        for k, n in zip(axes, sizes, strict=True)
    )
    if kind == "mask":
        along, given = (*spatial[:-1], 1), {}
        table = {"mask": (torch.rand(*sizes, *along) < 0.6).float()}
    else:
        grid, along = spatial[:-1], (4,)
        some = [torch.randperm(math.prod(grid))[:4] for _ in range(math.prod(sizes))]
        some = torch.stack(torch.unravel_index(torch.stack(some), grid), -1)
        table = {"positions": some.reshape(*sizes, 4, d - 1)}
        table["weights"], given = torch.rand(*sizes, 4) + 0.5, {}
    if sets:
        given = {"sets": True, "slice_phase": unit(SETS, *along)}
    A = mr.Wave(maps, readout, psf, basis=basis, **table, **given)
    x, n = cplx(*A.ishape), len(sizes)
    behind = max((i for i, B in enumerate(basis) if B is None), default=-1) + 1
    v = x.movedim(behind, 0) if sets else x[None]
    for i, B in enumerate(basis):
        if B is not None:
            v = torch.tensordot(B.T, v.movedim(i + 1, 0), 1).movedim(0, i + 1)
    y = A(x)
    for at in torch.cartesian_prod(*map(torch.arange, sizes)).reshape(-1, n).tolist():
        one = {k: w[tuple(at)] for k, w in table.items()}
        each = v[(slice(None), *at)]
        want = mr.Wave(maps, readout, psf, **one, **given)(each if sets else each[0])
        assert rel(y[(slice(None), *at)], want) < 1e-5
    z = cplx(*A.oshape)
    a, b = torch.vdot(z.flatten(), y.flatten()), torch.vdot(
        A.H(z).flatten(), x.flatten()
    )
    assert abs(a - b) < 1e-4 * abs(a)
    assert rel(A.N(x), A.H(y)) < 1e-5


def test_wave_of_frames_with_maps_kept_as_kernels():
    core = cplx(COILS, 4, 5, 5)
    maps, psf = mr.kernels_to_maps(core, (6, 8, 10)), unit(6, 8, 20)
    how = {"mask": (torch.rand(3, 6, 8, 1) < 0.6).float(), "basis": (None,)}
    B = mr.Wave(maps, 20, psf, **how)
    A = mr.Wave(core, 20, psf, kernels=True, image_shape=B.ishape, **how)
    x = cplx(*B.ishape)
    assert rel(A(x), B(x)) < 1e-6 and rel(A.N(x), B.N(x)) < 1e-6


@pytest.mark.parametrize("toeplitz", [True, "sets"])
@pytest.mark.parametrize("basis", [None, torch.float32, torch.complex64])
@pytest.mark.parametrize("on_grid", [0, 1, 2])
def test_several_sets_of_maps_go_into_the_convolution(on_grid, basis, toeplitz):
    """A coil sees the sets of maps added up, coefficient by coefficient, within the
    kernel: no images of all coils are kept, in 2-D (``on_grid`` 2), in 3-D and in
    a stack with one axis on the grid."""
    n = (24, 20) if on_grid == 2 else (12, 16, 20)
    k = (torch.rand(6, 9, 40, len(n)) - 0.5) * torch.tensor(n[::-1])
    if on_grid == 1:
        k[..., -1] = k[..., -1].round()
    B = None if basis is None else torch.linalg.qr(torch.randn(6, 3, dtype=basis))[0].T
    if B is None:
        k = k[0]
    maps = cplx(2, 5, *n)
    A = mr.Sense(maps, traj=k, sets=True, basis=B, toeplitz=toeplitz)
    F, M = A._factors()
    x = cplx(*A.ishape)
    N = A.N
    terms = [t for _, t in N.terms] if hasattr(N, "terms") else [N]
    assert all(torch.equal(t._factors()[-1].weights, M.weights) for t in terms)
    want = M.H(F.N(M(x)))
    assert rel(N(x), want) < 2e-6


@pytest.mark.parametrize("filled", [False, True], ids=["samples", "spokes"])
def test_sets_of_maps_stay_outside_while_their_images_fit(filled, monkeypatch):
    """On a card: the rule alone, with the free memory stood in for."""
    maps, B = cplx(2, 5, 12, 16), torch.linalg.qr(torch.randn(6, 3))[0].T
    if filled:
        how = {"traj": (torch.rand(6, 9, 40, 2) - 0.5) * 16, "toeplitz": True}
    else:
        how = {"mask": (torch.rand(6, 12, 16) < 0.5).float()}
    N = mr.Sense(maps, sets=True, basis=B, **how).N
    images = 2 * 8 * 5 * 3 * 12 * 16
    cuda, factors = torch.device("cuda"), N._factors()
    monkeypatch.setattr(_stream, "available", lambda device: 8 * images)
    parts = _apply._sets_apart(factors, cuda)
    assert [len(p._factors()) for p in parts] == [1, 5 if filled else 3, 1]
    x = cplx(*N.ishape)
    assert rel(parts[2](parts[1](parts[0](x))), N(x)) < 2e-6
    assert _apply._sets_apart(factors, torch.device("cpu")) is None
    monkeypatch.setattr(_stream, "available", lambda device: 8 * images - 1)
    assert _apply._sets_apart(factors, cuda) is None


def test_slices_with_two_bases_stay_in_the_line_kernel(tmp_path):
    """27 coefficients at a sample; a card's blocks hold 16 (``rows_fit``)."""
    maps, phase = cplx(SETS, COILS, 12, 16), unit(SETS, 12, 1)
    bases = [torch.linalg.qr(torch.randn(5, 5))[0][:3].contiguous() for _ in range(2)]
    mask = (torch.rand(5, 5, 12, 16) < 0.5).float()
    A = mr.Sense(maps, mask=mask, slice_phase=phase, basis=bases)
    core = [f for f in A.N._factors() if type(f) not in (Permute, Reshape)]
    made = _host_line_kernel(_product(core), tmp_path, ["MRLANG_LINES_LIBRARY"])
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    x, y = cplx(27, 12, 16), torch.empty(27, 12, 16, dtype=torch.complex64)
    given = [a for v in weights for a in _memref(resolved(v))]
    before = torch.get_num_threads()
    # With more threads than twice the coils it leaves them to the plain kernel.
    torch.set_num_threads(min(before, 2 * COILS))
    try:
        assert fn(*_memref(x), *given, *_memref(y)) == 0
    finally:
        torch.set_num_threads(before)
    want = A.H(A(x.view(A.ishape))).reshape(y.shape)
    assert rel(y, want) < 1e-6
