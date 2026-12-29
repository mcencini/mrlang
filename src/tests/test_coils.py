"""Coil maps kept as k-space kernels (_coils.py)."""

import math

import mrlang as mr
import pytest
import torch


@pytest.mark.parametrize("rank", [1, 4])
def test_a_slab_of_maps_made_from_kernels_is_one_kernel(rank, monkeypatch):
    """The maps of a slab and their adjoint are one operand, so the slab's normal
    has the kernels of the whole operator (as two operands it ran in
    pieces: 174 ms instead of bartorch's 112 on the A40, gridded, 256^3)."""
    from mrlang import _apply

    g = torch.Generator().manual_seed(4)
    n, coils = (8, 10, 12), 3
    maps = torch.randn(coils, *n, dtype=torch.complex64, generator=g)
    image = n if rank == 1 else (rank, *n)
    if rank == 1:
        mask = (torch.rand(n, generator=g) < 0.4).float()
        S = mr.Sampling(mask, (coils, *n))
    else:
        at = [torch.randint(0, k, (20, 30), generator=g) for k in n]
        basis = torch.randn(rank, 20, generator=g)
        S = mr.Sampled(torch.stack(at, -1), (coils, *image), ndim=3, basis=basis)
    d = len(image)
    F = mr.FFT((coils, *image), axes=tuple(range(d - 2, d + 1)))
    N = (S @ F @ mr.CoilKernels(mr.coil_kernels(maps, 6), image)).N
    x = torch.randn(image, dtype=torch.complex64, generator=g)
    want, asked, kernel = N(x), [], _apply.kernel

    def counted(text, *args, **more):
        asked.append(text)
        return kernel(text, *args, **more)

    monkeypatch.setattr(_apply, "kernel", counted)
    with mr.memory(slab=1):
        got = N(x)
    assert (got - want).norm() <= 1e-5 * want.norm()
    assert len(asked) == coils and len(set(asked)) == 1


@pytest.mark.parametrize("coils", [4, 5])
def test_slabs_add_into_one_answer(coils):
    """Where a slab is one kernel of a card, those after the first add into the
    answer, and the answer is where the solver wants it: no volume of a slab's
    own.  The card's kernel is played by the CPU's here."""
    from mrlang import _apply, _stream

    g = torch.Generator().manual_seed(5)
    n = (8, 10, 12)
    maps = torch.randn(coils, *n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(n, generator=g) < 0.4).float()
    N = mr.Sense(maps, mask=mask).N
    x = torch.randn(n, dtype=torch.complex64, generator=g)
    want, taken = N(x), []

    def kernel(op, v, out=None, add=False):
        y = _apply._run(op, v)
        taken.append((tuple(op._factors()[-1].oshape)[0], add, out is not None))
        if out is None:
            return y
        return out.add_(y) if add else out.copy_(y)

    into = torch.full(n, float("nan"), dtype=torch.complex64)
    with mr.memory(slab=2):
        got = _stream.run(N, x, kernel, into)
    assert got is into
    assert (got - want).norm() <= 1e-6 * want.norm()
    short = [(1, True, True)] if coils % 2 else []
    assert taken == [(2, False, True), (2, True, True), *short]
    # The solver's own vector, with whatever kernels this machine has.
    b = mr.cg(N, x, lam=0.1, iters=5, tol=0.0)
    with mr.memory(slab=2):
        c = mr.cg(N, x, lam=0.1, iters=5, tol=0.0)
    assert (b - c).norm() <= 1e-5 * b.norm()


@pytest.mark.parametrize("adds", [True, False])
@pytest.mark.parametrize("coils", [4, 5])
def test_an_answer_in_slabs_is_added_to_what_is_there(coils, adds, monkeypatch):
    """The second unit of a function, or term of a sum, in slabs of the coils: each
    goes into the sum so far, the last and smaller one too, and none has an array
    of its own where its kernel can add."""
    from mrlang import _apply, _stream

    g = torch.Generator().manual_seed(5)
    n = (8, 10, 12)
    maps = torch.randn(coils, *n, dtype=torch.complex64, generator=g)
    traj = (torch.rand(300, 3, generator=g) - 0.5) * 7
    kernels = mr.coil_kernels(maps, 4)
    N = mr.Sense(kernels, n, kernels=True, traj=traj, toeplitz=True).N
    x = torch.randn(n, dtype=torch.complex64, generator=g)
    first = torch.randn(n, dtype=torch.complex64, generator=g)
    into, own, run = first.clone(), [], _stream.run

    def told(op, v, whole, *where):
        def slab(o, w, out=None, add=False):
            y = whole(o, w, out=out, add=add) if adds else whole(o, w)
            own.append(y.data_ptr() != into.data_ptr())
            return y

        return run(op, v, slab, *where)

    with mr.memory(slab=2):
        want = N(x)
        monkeypatch.setattr(_stream, "run", told)
        got = _apply._run(N, x, out=into, add=True)
    assert got is into
    assert (got - first - want).norm() <= 1e-6 * want.norm()
    assert own == [not adds] * ((coils + 1) // 2)


@pytest.mark.parametrize("case", ["mask", "basis", "positions", "traj", "traj basis"])
def test_sense_keeps_its_maps_as_kernels_when_asked(case):
    """``kernels``: the operator of the maps that the kernels stand for."""
    g = torch.Generator().manual_seed(6)
    n, coils, size = (12, 14, 16), 3, 6
    maps = torch.randn(coils, *n, dtype=torch.complex64, generator=g)
    kernels = mr.coil_kernels(maps, size)
    smooth = mr.kernels_to_maps(kernels, n)
    basis = torch.randn(2, 5, generator=g)
    at = [torch.randint(0, k, (5, 40), generator=g) for k in n]
    traj = (torch.rand(5, 60, 3, generator=g) - 0.5) * 11
    given = {
        "mask": {"mask": (torch.rand(n, generator=g) < 0.4).float()},
        "basis": {"mask": (torch.rand(5, *n, generator=g) < 0.4).float()},
        "positions": {"positions": torch.stack(at, -1)},
        "traj": {"traj": traj},
        "traj basis": {"traj": traj},
    }[case]
    if case in ("basis", "positions", "traj basis"):
        given["basis"] = basis
    A = mr.Sense(maps, kernels=size, **given)
    B = mr.Sense(smooth, **given)
    assert "CoilKernels" in repr(A)
    x = torch.randn(A.ishape, dtype=torch.complex64, generator=g)
    y = B(x)
    # The kernels themselves, as NLINV finds them: no full maps anywhere.
    lead = (2,) if "basis" in given else ()
    K = mr.Sense(kernels, (*lead, *n), kernels=True, **given)
    assert (K(x) - y).norm() <= 1e-5 * y.norm()
    for slab in (None, 1):
        with mr.memory(slab=slab):
            assert (A(x) - y).norm() <= 1e-5 * y.norm()
            assert (A.H(y) - B.H(y)).norm() <= 1e-5 * B.H(y).norm()
            assert (A.N(x) - B.N(x)).norm() <= 1e-5 * B.N(x).norm()
    with mr.memory(slab=1):
        assert "kernels=24" not in B.N.plan("cpu")  # there is room for them
    with mr.memory(slab=1, budget=100_000):
        assert "kernels=24" in B.N.plan("cpu")
        assert "kernels=24" not in A.N.plan("cpu")


def _smooth(coils, size, n, seed=3):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(coils, *(size,) * len(n), dtype=torch.complex64, generator=g)
    return k, mr.kernels_to_maps(k, n), g


def _rubbish():
    """Leaves large numbers where the next arrays will lie.  A slab of several
    kernels once had the middle one add into an array nobody had cleared."""
    held = [torch.full((2**k,), 3e33) for k in range(5, 17) for _ in range(3)]
    del held


def _same(A, B, g):
    x = torch.randn(B.ishape, dtype=torch.complex64, generator=g)
    y = B(x)
    assert (A.ishape, A.oshape) == (B.ishape, B.oshape)
    for slab in (None, 1):
        with mr.memory(slab=slab):
            assert (A(x) - y).norm() <= 1e-5 * y.norm()
            assert (A.H(y) - B.H(y)).norm() <= 1e-5 * B.H(y).norm()
            want = B.H(y)
            for normal in (A.N, B.N):
                _rubbish()
                assert (normal(x) - want).norm() <= 1e-2 * want.norm()
            assert (A.N(x) - B.N(x)).norm() <= 2e-5 * B.N(x).norm()


@pytest.mark.parametrize("sampling", ["mask", "traj", "positions"])
@pytest.mark.parametrize("bases", ["items", "basis", "both"])
def test_kernels_over_several_axes(sampling, bases):
    n = (12, 14)
    k, maps, g = _smooth(3, 5, n)
    first, second = 4, 5
    B1 = torch.randn(2, first, generator=g)
    basis = {"items": (None, None), "basis": (B1, None), "both": (B1, B1[:, :1])}[bases]
    if bases == "both":
        second = 1
    given = {
        "mask": lambda: (torch.rand(first, second, *n, generator=g) < 0.5).float(),
        "traj": lambda: (torch.rand(first, second, 50, 2, generator=g) - 0.5) * 11,
        "positions": lambda: torch.randint(0, 12, (first, second, 7, 2), generator=g),
    }[sampling]()
    shape = tuple(
        s if b is None else b.shape[0]
        for s, b in zip((first, second), basis, strict=True)
    )
    A = mr.Sense(k, (*shape, *n), kernels=True, basis=basis, **{sampling: given})
    _same(A, mr.Sense(maps, basis=basis, **{sampling: given}), g)


def test_a_mask_tells_the_size_for_kernels():
    k, maps, g = _smooth(3, 5, (12, 14))
    mask = torch.ones(12, 14)
    assert mr.Sense(k, kernels=True, mask=mask).ishape == (12, 14)
    basis = torch.randn(2, 5, generator=g)
    A = mr.Sense(k, kernels=True, mask=torch.ones(5, 12, 14), basis=basis)
    assert A.ishape == (2, 12, 14)
    with pytest.raises(ValueError, match="image_shape"):
        mr.Sense(k, kernels=True, traj=torch.zeros(5, 2))


@pytest.mark.parametrize("n", [(12, 14), (10, 12, 14)])
def test_kernels_in_a_wave_encoding(n):
    k, maps, g = _smooth(3, 5, n)
    psf = torch.polar(torch.ones(*n[:-1], 28), torch.randn(*n[:-1], 28, generator=g))
    A = mr.Wave(k, 28, psf, image_shape=n, kernels=True)
    _same(A, mr.Wave(maps, 28, psf), g)
    _same(mr.Wave(maps, 28, psf, kernels=5), mr.Wave(maps, 28, psf), g)


@pytest.mark.parametrize("case", ["traj", "mask", "wave"])
@pytest.mark.parametrize("form", ["basis", "chains"])
def test_kernels_with_segments(case, form):
    n = (12, 14)
    k, maps, g = _smooth(3, 5, n)

    def encoding(m, **more):
        if case == "traj":
            return mr.Sense(m, n, traj=traj, **more)
        if case == "mask":
            return mr.Sense(m, n, mask=mask, **more)
        return mr.Wave(m, 28, psf, image_shape=n, **more)

    traj = (torch.rand(9, 20, 2, generator=g) - 0.5) * 11
    mask = (torch.rand(n, generator=g) < 0.5).float()
    psf = torch.polar(torch.ones(12, 28), torch.randn(12, 28, generator=g))
    length = {"traj": 20, "mask": 14, "wave": 28}[case]
    b = torch.randn(2, length, dtype=torch.complex64, generator=g)
    if case == "traj":
        b = b[:, None].expand(2, 9, 20)
    c = torch.randn(2, *n, dtype=torch.complex64, generator=g)
    A = mr.Segmented(encoding(k, kernels=True), b, c, form=form)
    _same(A, mr.Segmented(encoding(maps), b, c, form=form), g)
    assert "CoilKernels" in repr(A)


def test_kernels_on_a_finer_spectrum_and_with_a_scale():
    """``oversampling`` as BART's ``nlinv`` keeps its coils; ``scale`` divides
    by the root sum of squares, as bartorch's ``nlinv_maps`` does."""
    n = (12, 14)
    k, _, g = _smooth(3, 6, n)
    wide = mr.kernels_to_maps(k, (24, 28))
    maps = mr.kernels_to_maps(k, n, oversampling=2.0)
    assert (maps - wide[:, 6:18, 7:21]).norm() <= 1e-6 * maps.norm()
    scale = 1 / maps.abs().square().sum(0).sqrt()
    maps = maps * scale
    C = mr.CoilKernels(k, n, oversampling=2.0, scale=scale)
    assert (C.weights - maps).norm() <= 1e-6 * maps.norm()
    mask = (torch.rand(n, generator=g) < 0.5).float()
    _same(mr.Sense(C, mask=mask), mr.Sense(maps, mask=mask), g)
    traj = (torch.rand(5, 60, 2, generator=g) - 0.5) * 11
    basis = torch.randn(2, 5, generator=g)
    A, B = (mr.Sense(m, traj=traj, basis=basis) for m in (C, maps))
    _same(A, B, g)
    with pytest.raises(ValueError, match="real image"):
        mr.CoilKernels(k, n, scale=maps[0])


def _dense_band(kernels, spatial, oversampling):
    wide = tuple(max(n, round(oversampling * n)) for n in spatial)
    lead = kernels.dim() - len(spatial)
    spectrum = kernels.new_zeros((*kernels.shape[:lead], *wide))
    src, dst = [slice(None)] * lead, [slice(None)] * lead
    for m, n in zip(kernels.shape[lead:], wide, strict=True):
        lo = max(-(m // 2), -(n // 2))
        hi = min(m - m // 2, n - n // 2)
        src.append(slice(lo + m // 2, hi + m // 2))
        dst.append(slice(lo + n // 2, hi + n // 2))
    spectrum[tuple(dst)] = kernels[tuple(src)]
    axes = tuple(range(lead, spectrum.dim()))
    maps = torch.fft.fftshift(
        torch.fft.ifftn(
            torch.fft.ifftshift(spectrum, dim=axes), dim=axes, norm="ortho"
        ),
        dim=axes,
    )
    middle = [slice(None)] * lead
    middle += [
        slice(m // 2 - n // 2, m // 2 - n // 2 + n)
        for m, n in zip(wide, spatial, strict=True)
    ]
    return maps[tuple(middle)]


@pytest.mark.parametrize(
    "spatial, size, over",
    [
        ((1, 5, 6), (9, 8, 3), 1.0),
        ((4, 3, 5), (9, 8, 9), 1.5),
        ((4, 7), (7, 9), 1.0),
        ((2, 5), (7, 6), 2.0),
    ],
)
def test_synthesis_crops_the_unrepresented_band(spatial, size, over, monkeypatch):
    """The general separable contraction and its transpose use the same band as the FFT."""
    from mrlang import _coils

    took, synthesis = [], _coils._synthesis

    def band(m, n, *how):
        took.append(m)
        return synthesis(m, n, *how)

    monkeypatch.setattr(_coils, "_synthesis", band)
    g = torch.Generator().manual_seed(7)
    kernels = torch.randn(3, 2, *size, dtype=torch.complex128, generator=g)
    kernels = kernels.transpose(0, 1).requires_grad_()
    got = mr.kernels_to_maps(kernels, spatial, oversampling=over)
    assert took == [
        min(m, max(n, round(n * over)))
        for m, n in zip(size, spatial, strict=True)
    ]
    want = _dense_band(kernels, spatial, over)
    torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-11)
    cotangent = torch.randn(got.shape, dtype=got.dtype, generator=g)
    DG, DW = [torch.autograd.grad(x, kernels, cotangent)[0] for x in (got, want)]
    torch.testing.assert_close(DG, DW, rtol=1e-10, atol=1e-11)
    out = torch.empty_like(got)
    assert (
        mr.kernels_to_maps(kernels.detach(), spatial, out, oversampling=over) is out
    )
    torch.testing.assert_close(out, want.detach(), rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("over", [1.0, 1.5, 2.0])
def test_a_band_is_cropped_before_a_map_slab_is_made(over):
    from mrlang._coils import maps_at

    g = torch.Generator().manual_seed(9)
    spatial = (3, 6, 5)
    kernels = torch.randn(3, 9, 4, 13, dtype=torch.complex64, generator=g)
    scale = torch.rand(spatial, generator=g)
    C = mr.CoilKernels(kernels, (2, *spatial), over, scale)
    want = (_dense_band(kernels.to(torch.complex128), spatial, over) * scale).to(
        kernels.dtype
    )
    for axis, n in enumerate(spatial):
        shape = (3, n - 1, *(m for a, m in enumerate(spatial) if a != axis))
        out = torch.empty(shape, dtype=kernels.dtype)
        maps_at(C, axis, 1, out)
        torch.testing.assert_close(
            out, want.movedim(axis + 1, 1)[:, 1:], rtol=1e-5, atol=1e-6
        )


def test_a_cpu_takes_a_few_coils_at_a_time(monkeypatch):
    """With room for all of them: as fast, and without every coil's images.
    Not where those are the answer anyway."""
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)  # a coil a thread
    n, coils = (64, 64, 64), 24
    maps = torch.ones(coils, *n, dtype=torch.complex64)
    A = mr.Sense(maps, mask=torch.ones(n))
    assert "3 slab(s) of 8" in A.H.plan("cpu")
    assert "runs whole" in A.plan("cpu")
    # Of a masked series the samples are nearly all there is to hold.
    many = torch.ones(60, 32, 32).expand(60, 32, 32)
    S = mr.Sense(maps[:, 0, :32, :32], (2, 32, 32), mask=many, basis=torch.ones(2, 60))
    assert "runs whole" in S.H.plan("cpu")


@pytest.mark.parametrize("n", [(12, 14), (10, 12, 14)])
@pytest.mark.parametrize("case", ["mask", "basis", "traj", "traj basis", "wave"])
def test_a_kernel_says_whether_it_can_add(case, n):
    """Coil by coil, forward, adjoint and normal, into what the kernels before
    have left: with a line kernel or with a library's."""
    from mrlang import _runtime

    g = torch.Generator().manual_seed(11)
    k, maps, _ = _smooth(5, 6, n)
    d = len(n)
    given = {}
    if case in ("mask", "wave"):
        given["mask"] = (torch.rand(*n[:-1], 1, generator=g) < 0.5).float()
    if case == "basis":
        given["mask"] = (torch.rand(4, *n, generator=g) < 0.5).float()
    if "traj" in case:
        given["traj"] = (torch.rand(4, 60, d, generator=g) - 0.5) * 9
        given["toeplitz"] = True
    if "basis" in case:
        given["basis"] = torch.randn(2, 4, generator=g)
    if case == "wave":
        psf = torch.polar(
            torch.ones(*n[:-1], 28), torch.randn(*n[:-1], 28, generator=g)
        )
        A, B = (
            mr.Wave(m, 28, psf, image_shape=n, kernels=by, **given)
            for m, by in ((k, True), (maps, False))
        )
    else:
        shape = (*((2,) if "basis" in case else ()), *n)
        A = mr.Sense(k, shape, kernels=True, **given)
        B = mr.Sense(maps, shape, **given)
    before = dict(_runtime.LINE_CALLS)
    _same(A, B, g)
    if case == "traj basis" and _runtime.cpu_lines() is not None:
        assert _runtime.LINE_CALLS["fused"] > before["fused"]


def test_many_maps_are_made_a_few_at_a_time(monkeypatch):
    """On the CPU too the maps that kernels stand for are never all there, but
    for images so small that they fit a cache."""
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)  # a coil a thread
    g = torch.Generator().manual_seed(12)
    n, coils = (64, 64, 64), 20
    k = torch.randn(coils, 6, 6, 6, dtype=torch.complex64, generator=g)
    mask = (torch.rand(n, generator=g) < 0.3).float()
    N = mr.Sense(k, n, kernels=True, mask=mask).N
    plan = N.plan("cpu")
    assert "slab(s) of" in plan and "runs whole" not in plan
    x = torch.randn(n, dtype=torch.complex64, generator=g)
    y = N(x)
    assert all(f._bank.made is None for f in N._factors() if hasattr(f, "_bank"))
    want = mr.Sense(mr.kernels_to_maps(k, n), mask=mask).N(x)
    assert (y - want).norm() <= 1e-5 * want.norm()
    small = mr.Sense(k[:, 0], (32, 32), kernels=True, mask=torch.ones(32, 32))
    assert "whole" in small.N.plan("cpu")


@pytest.mark.parametrize("n", [(8, 16, 16), (16, 16)])
@pytest.mark.parametrize("coils", [1, 2])
@pytest.mark.parametrize("kernels", [False, True])
def test_several_images_along_one_trajectory(n, coils, kernels):
    """Volumes too: one function for all of them, stored once."""
    k, maps, g = _smooth(coils, 5, n)
    traj = (torch.rand(40, 32, len(n), generator=g) - 0.5) * 8
    A = mr.Sense(k if kernels else maps, (3, *n), traj=traj, kernels=kernels)
    x = torch.randn(3, *n, dtype=torch.complex64, generator=g)
    want = A.H(A(x))
    for slab in (None, 1):
        with mr.memory(slab=slab):
            assert (A.N(x) - want).norm() <= 2e-3 * want.norm()
    K = next(f for f in A.N._factors() if type(f) is mr.Diagonal)
    assert K.weights.untyped_storage().nbytes() == 4 * math.prod(K.oshape[2:])


def test_samples_on_the_grid_go_a_coil_at_a_time(monkeypatch):
    """On a CPU all threads work on one coil, so more of them at once would
    only hold more."""
    monkeypatch.setattr(mr._stream, "WHOLE_UP_TO", 1 << 20)
    monkeypatch.setattr(mr._stream, "SLAB_TARGET", 1 << 20)
    g = torch.Generator().manual_seed(6)
    n = (32, 64, 64)
    k = torch.randn(6, 5, 5, 5, dtype=torch.complex64, generator=g)
    basis = torch.linalg.qr(torch.randn(24, 4, generator=g))[0].T
    places = torch.randint(0, math.prod(n), (24, 200), generator=g)
    A = mr.Sense(k, (4, *n), places=places, basis=basis, kernels=True)
    assert "6 slab(s) of 1" in A.H.plan()
    x = torch.randn(4, *n, dtype=torch.complex64, generator=g)
    want = A.H(A(x))
    assert (A.N(x) - want).norm() <= 1e-4 * want.norm()


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("axes", ["none", "basis", "items", "both"])
@pytest.mark.parametrize("sets", ["one", "sets", "phase", "phase of each"])
def test_places_as_one_number_go_with_every_encoding(sets, axes, weighted):
    """Samples given as one number each, over any axes, are those given by an index
    along every axis: with several sets of maps, phases of theirs and bases."""
    n, g = (6, 5), torch.Generator().manual_seed(3)
    cplx = lambda *s: torch.randn(s, dtype=torch.complex64, generator=g)  # noqa: E731
    lead = {"none": (), "basis": (4,), "items": (3,), "both": (3, 4)}[axes]
    bases = {"none": None, "basis": torch.randn(2, 4), "items": (None,)}
    basis = bases.get(axes, (None, torch.randn(2, 4)))
    samples = (5, 7)
    places = torch.randint(-1, 30, (*lead, *samples), generator=g)
    at = torch.stack([torch.where(places < 0, -1, places // 5), places % 5], -1)
    at[places < 0] = -1
    many = sets != "one"
    maps, how = cplx(*(2,) * many, 3, *n), {"basis": basis}
    if many:
        how["sets"] = True
    A = {}
    phase = torch.polar(torch.ones(1), 6 * torch.rand(2, *lead, *samples, generator=g))
    weights = torch.rand(*lead, *samples, generator=g)
    for flat in (True, False):
        one = dict(how)
        if weighted:
            one["weights"] = weights if flat else weights.flatten(-2)
        if (
            sets == "phase"
        ):  # one for each of the samples' first axis, alike over the rest
            own = phase[(slice(None), *(0,) * len(lead), slice(None), slice(0, 1))]
            own = own[..., 0] if flat else own.expand(2, *samples).flatten(-2)
            one["slice_phase"] = own
        elif sets == "phase of each":
            one["slice_phase"] = phase if flat else phase.flatten(-2)
        if flat:
            A[flat] = mr.Sense(maps, places=places, **one)
        else:
            A[flat] = mr.Sense(maps, positions=at.flatten(-3, -2), **one)
    assert A[True].oshape == (3, *lead, *samples)
    x, y = cplx(*A[True].ishape), cplx(*A[True].oshape)
    want = A[False](x).reshape(A[True].oshape)
    assert (A[True](x) - want).norm() < 2e-6 * want.norm()
    want = A[False].H(y.reshape(A[False].oshape))
    assert (A[True].H(y) - want).norm() < 2e-6 * want.norm()
    want = A[False].N(x)
    assert (A[True].N(x) - want).norm() < 2e-6 * want.norm()
    assert (A[True].H(A[True](x)) - want).norm() < 2e-5 * want.norm()
