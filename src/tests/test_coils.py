"""Coil maps kept as k-space kernels (_coils.py)."""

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
def test_slabs_add_into_one_answer(coils, monkeypatch):
    """Where a slab is one kernel of a card, those after the first add into the
    answer, and the answer is where the solver wants it: no volume of a slab's
    own.  The card's kernel is played by the CPU's here."""
    from mrlang import _apply, _runtime, _stream

    g = torch.Generator().manual_seed(5)
    n = (8, 10, 12)
    maps = torch.randn(coils, *n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(n, generator=g) < 0.4).float()
    N = mr.Sense(maps, mask=mask).N
    x = torch.randn(n, dtype=torch.complex64, generator=g)
    want, calls = N(x), {"fused": 0, "plain": 0}
    keep, taken = [0], []

    def tuned(**settings):
        keep[0] = settings["keep"]

    def kernel(op, v, out=None):
        calls["fused"] += 1
        y = _apply._run(op, v)
        taken.append((tuple(op._factors()[-1].oshape)[0], keep[0], out is not None))
        if out is None:
            return y
        return out.add_(y) if keep[0] else out.copy_(y)

    monkeypatch.setattr(_stream, "_adds", lambda op, device: True)
    monkeypatch.setattr(_runtime, "tune_lines", tuned)
    monkeypatch.setattr(_runtime, "LINE_CALLS", calls)
    into = torch.full(n, float("nan"), dtype=torch.complex64)
    with mr.memory(slab=2):
        got = _stream.run(N, x, kernel, into)
    assert got is into
    assert (got - want).norm() <= 1e-6 * want.norm()
    short = [(1, 0, False)] if coils % 2 else []
    assert taken == [(2, 0, True), (2, 1, True), *short]
    monkeypatch.undo()
    # The solver's own vector, with whatever kernels this machine has.
    b = mr.cg(N, x, lam=0.1, iters=5, tol=0.0)
    with mr.memory(slab=2):
        c = mr.cg(N, x, lam=0.1, iters=5, tol=0.0)
    assert (b - c).norm() <= 1e-5 * b.norm()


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


def test_sense_says_where_kernels_do_not_go():
    maps = torch.ones(2, 3, 8, 8, dtype=torch.complex64)
    with pytest.raises(ValueError, match="one set of maps"):
        mr.Sense(maps, mask=torch.ones(8, 8), sets=True, kernels=4)


def _smooth(coils, size, n, seed=3):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(coils, *(size,) * len(n), dtype=torch.complex64, generator=g)
    return k, mr.kernels_to_maps(k, n), g


def _same(A, B, g):
    x = torch.randn(B.ishape, dtype=torch.complex64, generator=g)
    y = B(x)
    assert (A.ishape, A.oshape) == (B.ishape, B.oshape)
    for slab in (None, 1):
        with mr.memory(slab=slab):
            assert (A(x) - y).norm() <= 1e-5 * y.norm()
            assert (A.H(y) - B.H(y)).norm() <= 1e-5 * B.H(y).norm()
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


def test_only_kernels_that_can_add_are_asked_to(monkeypatch):
    """The generated kernel of an adjoint alone, and those of a wave encoding,
    clear their output: slabs of theirs add up outside."""
    from mrlang import _apply, _stream

    def fused(*_):
        raise AssertionError

    fused.fused = True
    plan = type("Plan", (), {"steps": [type("Step", (), {"fn": fused})]})
    monkeypatch.setattr(_apply, "_plan", lambda *_: plan)
    card = torch.device("cuda")
    maps = torch.ones(3, 8, 8, dtype=torch.complex64)
    A = mr.Sense(maps, mask=torch.ones(8, 8))
    T = mr.Sense(maps, traj=torch.zeros(5, 2))
    W = mr.Wave(maps, 16, torch.ones(8, 16))
    basis = mr.Sense(maps, mask=torch.ones(4, 8, 8), basis=torch.ones(2, 4))
    can = [_stream._adds(N, card) for N in (A.N, T.N, basis.N)]
    cannot = [_stream._adds(E, card) for E in (A, A.H, W, W.H, W.N, basis.H)]
    assert all(can) and not any(cannot)
    assert not _stream._adds(A.N, torch.device("cpu"))
