"""A normal operator whose pattern is alike along the readout, a few places of it
at a time through all coils (runtime/cuda/lines/columns.cuh)."""

import ctypes
import pathlib

import mrlang as mr
import pytest
import torch
from mrlang import _cost, _layout, _runtime
from mrlang._apply import MissingKernel, _memref
from mrlang._coils import CoilKernels, Made, Served, kernels_to_maps
from mrlang._lattice import Fold
from mrlang._linop import FFT, resolved
from mrlang._wave import _line_normal
from test_frontend import _host_line_kernel

KEEP = 6  # mrlang_lines_tune
SHAPES = [(6, 10, 40), (5, 9, 21), (2, 12, 7)]
LANES = pathlib.Path(__file__).with_name("lanes_on_host.h")
#: What it is compiled for: a processor, or a card, whose blocks are run by one
#: thread, or by as many as a card has, which meet where a card's do.
WAYS = {
    "processor": (["MRLANG_LINES_LIBRARY"], ()),
    "card": ([], ()),
    "a thread a place": ([], ("-include", str(LANES), "-pthread")),
}


def cplx(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.complex64, generator=g)


def lines(shape, seed=3):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(*shape[:2], 1, generator=g) < 0.4).float()


def _rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("storage", [None, torch.bfloat16], ids=["full", "pairs"])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_kernel_is_the_product(shape, storage, way, tmp_path):
    maps, w = cplx(3, *shape), 0.2 + lines(shape)
    C = mr.Coils(maps, shape, storage=storage)
    F = FFT(C.oshape, axes=(1, 2), centred=False)
    A = C.H @ F.H @ _layout._Lines(w, C.oshape) @ F @ C
    made = _host_line_kernel(A, tmp_path, *WAYS[way])
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    given = [a for v in weights for a in _memref(resolved(v))]
    x = cplx(*shape, seed=1)
    if storage is not None:  # as the maps are in half precision
        half = torch.view_as_real(maps).to(storage).to(torch.float32)
        maps = torch.view_as_complex(half)
    k = torch.fft.fft2((maps * x).to(torch.complex128), dim=(1, 2)) * w
    want = (maps.conj() * torch.fft.ifft2(k, dim=(1, 2))).sum(0)

    y = torch.full(shape, 7 + 0j)
    if way != "processor" and shape[0] % 2:  # a length that a card leaves alone
        assert fn(*_memref(x), *given, *_memref(y)) == 1
        assert torch.equal(y, torch.full(shape, 7 + 0j))
        return
    assert fn(*_memref(x), *given, *_memref(y)) == 0
    assert _rel(y, want) < 1e-6
    # Added to what is there, and over its own input.
    there, tune = cplx(*shape, seed=6), fn.library.mrlang_lines_tune
    y = there.clone()
    assert tune(KEEP, 1) == 0
    try:
        assert fn(*_memref(x), *given, *_memref(y)) == 0
    finally:
        assert tune(KEEP, 0) == 1
    assert _rel(y, there + want) < 1e-6
    # Which a card's kernel cannot: it says so and writes nothing.
    kept = x.clone()
    if way != "processor":
        assert fn(*_memref(x), *given, *_memref(x)) == 1 and torch.equal(x, kept)
        return
    assert fn(*_memref(x), *given, *_memref(x)) == 0
    assert _rel(x, want) < 1e-6


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("scaled", [False, True], ids=["alone", "scaled"])
@pytest.mark.parametrize("shape", [(6, 10, 40), (5, 9, 21), (6, 6, 6)])
def test_maps_made_where_they_are_used(shape, scaled, way, tmp_path):
    """Of k-space kernels, a piece at a time: against the maps they stand for."""
    kernels, w = cplx(3, 4, 5, 6), 0.2 + lines(shape)
    scale = lines((*shape[:2], 1), seed=5) + 0.5 * torch.ones(shape) if scaled else None
    C = Made(CoilKernels(kernels, shape, 2.0, scale))
    F = FFT(C.oshape, axes=(1, 2), centred=False)
    A = C.H @ F.H @ _layout._Lines(w, C.oshape) @ F @ C
    if scaled:
        S = mr.Diagonal(scale)
        A = S @ A @ S
    made = _host_line_kernel(A, tmp_path, *WAYS[way])
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    maps, x = kernels_to_maps(kernels, shape, None, 2.0, scale), cplx(*shape, seed=1)
    k = torch.fft.fft2((maps * x).to(torch.complex128), dim=(1, 2)) * w
    want = (maps.conj() * torch.fft.ifft2(k, dim=(1, 2))).sum(0)
    given = [a for v in weights for a in _memref(resolved(v))]
    y = torch.full(shape, 7 + 0j)
    if way != "processor" and shape[0] % 2:  # a length that a card leaves alone
        assert fn(*_memref(x), *given, *_memref(y)) == 1
        return
    assert fn(*_memref(x), *given, *_memref(y)) == 0
    assert _rel(y, want) < 1e-6


PATTERNS = {
    "every 2nd line": lambda z, y: y % 2 == 0,
    "shifted lines": lambda z, y: (y % 2 == 0) & ((z - y // 2) % 2 == 0),
    "partial Fourier": lambda z, y: (y % 4 == 1) & (y >= 6),
    "partitions": lambda z, y: z % 2 == 0,
    "a shot's few lines": lambda z, y: (y % 8 == 1) & (y != 9),
    "shifted, half the partitions": lambda z, y: (
        (y % 2 == 0) & ((z - y // 2) % 2 == 0) & (z >= 4)
    ),
}


#: What the kernel chooses, or one way of made.cuh where it can go it, whether
#: that pays for so small an image or not.
MADE = ["chosen", "maps in full", "folded before the coils", "at the samples"]


@pytest.mark.parametrize("over", [1.0, 2.0], ids=["", "oversampled"])
@pytest.mark.parametrize("scaled", [False, True], ids=["alone", "scaled"])
@pytest.mark.parametrize("way", range(4), ids=MADE)
@pytest.mark.parametrize("name", PATTERNS)
def test_maps_made_for_short_transforms(name, way, scaled, over, tmp_path, monkeypatch):
    shape = (8, 24, 21)
    z, y = torch.meshgrid(*(torch.arange(n) for n in shape[:2]), indexing="ij")
    mask = PATTERNS[name](z, y).float()[:, :, None]
    kernels, x = cplx(3, 4, 5, 6), cplx(*shape, seed=1)
    scale = 0.5 + lines((*shape[:2], 1), seed=5).expand(shape) if scaled else None
    C = CoilKernels(kernels, shape, over, scale)
    F = FFT(C.oshape, axes=(1, 2, 3))
    N = (mr.Sampling(mask, C.oshape) @ F @ C).N
    taken = []

    def line_kernel(op, device):
        taken.append(op)
        return False

    monkeypatch.setattr(_cost, "columned", lambda *a: True)
    monkeypatch.setattr(_cost, "made_inside", lambda *a: True)
    monkeypatch.setattr(_runtime, "line_kernel", line_kernel)
    monkeypatch.setattr(_runtime, "cpu_lines", lambda: True)
    want = N(x)
    short = [op for op in taken if any(type(f) is Fold for f in op._factors())]
    if not short:
        pytest.skip("no short transforms for this")
    monkeypatch.undo()
    define = ["MRLANG_LINES_LIBRARY", f"MRLANG_MADE_WAY={way}"]
    made = _host_line_kernel(short[-1], tmp_path, define=define)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    given = [a for v in weights for a in _memref(resolved(v))]
    y = torch.full(shape, 7 + 0j)
    assert fn(*_memref(x), *given, *_memref(y)) == 0
    assert _rel(y, want) < 1e-6
    # Added to what is there, and over its own input.
    there, tune = cplx(*shape, seed=6), fn.library.mrlang_lines_tune
    out = there.clone()
    assert tune(KEEP, 1) == 0
    try:
        assert fn(*_memref(x), *given, *_memref(out)) == 0
    finally:
        assert tune(KEEP, 0) == 1
    assert _rel(out, there + want) < 1e-6
    assert fn(*_memref(x), *given, *_memref(x)) == 0 and _rel(x, want) < 1e-6


def _taken(N, monkeypatch):
    """What runs in place of ``N``, also beside a library built before its kernel,
    which leaves the operator as it is."""
    cpu = torch.device("cpu")
    made = _layout.columns(N, cpu)
    if made is None:
        monkeypatch.setattr(_runtime, "line_kernel", lambda *a, **k: True)
        monkeypatch.setattr(_runtime, "cpu_lines", lambda: True)
        made = _layout.columns(N, cpu)
    return made


def _matrix(shape, rank, real, seed=5):
    """The upper triangle of a Hermitian matrix across ``rank`` coefficients at
    every frequency of the plane, as ``B^H M B`` gives it."""
    g = torch.Generator().manual_seed(seed)
    kind = torch.float32 if real else torch.complex64
    B = torch.randn(7, rank, dtype=kind, generator=g)
    M = (torch.rand(7, *shape[:2], generator=g) < 0.5).to(kind)
    pairs = [(i, j) for j in range(rank) for i in range(j + 1)]
    return torch.stack(
        [torch.einsum("t,t,tzy->zy", B[:, i].conj(), B[:, j], M) for i, j in pairs]
    )


@pytest.mark.parametrize("rank", [1, 4])
@pytest.mark.parametrize("way", ["card", "a thread a place"])
def test_all_coils_of_a_few_places(way, rank, tmp_path, monkeypatch):
    """strips.cuh, in pieces of 16, 16 and 8 places and of 2 coils and 1, against a
    coil at a time."""
    shape, coils = (6, 10, 40), 3
    C = mr.Coils(cplx(coils, 1, *shape), (rank, *shape))
    F = FFT(C.oshape, axes=(2, 3), centred=False)
    mix = _layout._LineMix(_matrix(shape, rank, True)[..., None], C.oshape)
    A = C.H @ F.H @ mix @ F @ C
    if rank == 1:
        C = mr.Coils(cplx(coils, *shape), shape)
        F = FFT(C.oshape, axes=(1, 2), centred=False)
        A = C.H @ F.H @ _layout._Lines(0.2 + lines(shape), C.oshape) @ F @ C
    define, more = WAYS[way]
    made = _host_line_kernel(A, tmp_path, [*define, "MRLANG_PIECE=16"], more)
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    given = [a for v in weights for a in _memref(resolved(v))]
    x, got = cplx(*A.ishape, seed=1), []
    for keep in (0, 1):
        for strips in "01":
            monkeypatch.setenv("MRLANG_STRIPS", strips)
            y = cplx(*A.ishape, seed=6)
            fn.library.mrlang_lines_tune(KEEP, keep)
            assert fn(*_memref(x), *given, *_memref(y)) == 0
            got.append(y)
    fn.library.mrlang_lines_tune(KEEP, 0)
    assert _rel(got[1], got[0]) < 1e-6 and _rel(got[3], got[2]) < 1e-6
    assert _rel(got[2], got[0]) > 1e-2


@pytest.mark.parametrize("real", [True, False], ids=["real", "complex"])
@pytest.mark.parametrize(
    "storage", [None, torch.bfloat16, "kernels"], ids=["full", "pairs", "kernels"]
)
@pytest.mark.parametrize("shape", SHAPES[:2])
@pytest.mark.parametrize("way", WAYS)
def test_with_a_basis(shape, storage, real, way, tmp_path):
    rank, maps = 3, cplx(3, 1, *shape)
    w = _matrix(shape, rank, real)
    if storage == "kernels":
        kernels, storage = cplx(3, 4, 5, 6), None
        C = Made(CoilKernels(kernels, (rank, *shape), 2.0))
        maps = kernels_to_maps(kernels, shape, None, 2.0, None)[:, None]
    else:
        C = mr.Coils(maps, (rank, *shape), storage=storage)
    F = FFT(C.oshape, axes=(2, 3), centred=False)
    A = C.H @ F.H @ _layout._LineMix(w[..., None], C.oshape) @ F @ C
    made = _host_line_kernel(A, tmp_path, *WAYS[way])
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    given = [a for v in weights for a in _memref(resolved(v))]
    x = cplx(rank, *shape, seed=1)
    if storage is not None:
        half = torch.view_as_real(maps).to(storage).to(torch.float32)
        maps = torch.view_as_complex(half)
    K = torch.empty(rank, rank, *shape[:2], dtype=torch.complex128)
    for j in range(rank):
        for i in range(j + 1):
            K[i, j] = w[i + j * (j + 1) // 2]
            K[j, i] = K[i, j].conj()
    k = torch.fft.fft2((maps * x).to(torch.complex128), dim=(2, 3))
    k = torch.einsum("ijzy,cjzyx->cizyx", K, k)
    want = (maps.conj() * torch.fft.ifft2(k, dim=(2, 3))).sum(0)

    y = torch.full(x.shape, 7 + 0j)
    if way != "processor" and shape[0] % 2:  # a length that a card leaves alone
        assert fn(*_memref(x), *given, *_memref(y)) == 1
        assert torch.equal(y, torch.full(x.shape, 7 + 0j))
        return
    assert fn(*_memref(x), *given, *_memref(y)) == 0
    assert _rel(y, want) < 1e-6
    there, tune = cplx(rank, *shape, seed=6), fn.library.mrlang_lines_tune
    y = there.clone()
    assert tune(KEEP, 1) == 0
    try:
        assert fn(*_memref(x), *given, *_memref(y)) == 0
    finally:
        assert tune(KEEP, 0) == 1
    assert _rel(y, there + want) < 1e-6
    if way != "processor":  # the next coil still reads the image
        assert fn(*_memref(x), *given, *_memref(x)) == 1
        return
    assert fn(*_memref(x), *given, *_memref(x)) == 0
    assert _rel(x, want) < 1e-6


@pytest.mark.parametrize("real", [True, False], ids=["real", "complex"])
def test_a_series_on_a_basis_takes_it_and_agrees(real, monkeypatch):
    shape, rank, frames = (6, 10, 40), 3, 7
    g = torch.Generator().manual_seed(2)
    kind = torch.float32 if real else torch.complex64
    mask = (torch.rand(frames, *shape[:2], 1, generator=g) < 0.4).float()
    mask = mask.expand(frames, *shape).contiguous()
    basis = torch.randn(rank, frames, dtype=kind, generator=g)
    A = mr.Sense(cplx(3, *shape), mask=mask, basis=basis)
    x = cplx(rank, *shape, seed=1)
    want = A.H(A(x))
    monkeypatch.setattr(_cost, "columned", lambda *a: True)
    made = _taken(A.N, monkeypatch)
    assert type(made._factors()[2]) is _layout._LineMix
    try:
        got = made(x)
    except MissingKernel:
        pytest.skip("lines_cpu without this form (tools/build_lines.py)")
    assert _rel(got, want) < 1e-6


@pytest.mark.parametrize("shape", SHAPES[:2])
def test_a_large_volume_takes_it_and_agrees(shape, monkeypatch):
    A = mr.Sense(cplx(3, *shape), mask=lines(shape))
    x, cpu = cplx(*shape, seed=1), torch.device("cpu")
    want = A.H(A(x))
    assert _layout.columns(A.N, cpu) is None  # small: whole transforms
    monkeypatch.setattr(_cost, "columned", lambda *a: True)
    made = _taken(A.N, monkeypatch)
    assert (
        made is not None and [type(f).__name__ for f in made._factors()][2] == "_Lines"
    )
    # Not where the pattern changes along the readout, nor on a card that has no
    # such kernel.
    whole = (torch.rand(shape) < 0.5).float()
    assert _layout.columns(mr.Sense(cplx(3, *shape), mask=whole).N, cpu) is None
    with monkeypatch.context() as without:
        without.setattr(_runtime, "line_kernel", lambda *_: False)
        assert _layout.columns(A.N, torch.device("cuda")) is None
    try:
        got = made(x)
    except MissingKernel:
        pytest.skip("lines_cpu without this form (tools/build_lines.py)")
    assert _rel(got, want) < 1e-6


def test_what_is_worth_it():
    assert _cost.columned(12, (32, 432, 496)) and _cost.columned(8, (192, 192, 192))
    assert not _cost.columned(8, (40, 64, 64)) and not _cost.columned(1, (64, 64, 64))
    # A card takes it for smaller ones, but not for one coil's volume.
    assert _cost.columned(4, (160, 384, 64), True)
    assert not _cost.columned(4, (160, 384, 64))
    assert not _cost.columned(1, (224, 144, 160), True)
    assert _cost.made_inside(8, (16, 216, 248))
    assert not _cost.made_inside(8, (32, 96, 96))


def test_only_a_solve_with_a_prior_rounds_the_maps(monkeypatch):
    """The text of its kernel says so; a product alone, plain conjugate gradients and
    whoever asks for ``storage=torch.complex64`` get the maps as they are."""
    maps, w = cplx(3, *SHAPES[0]), lines(SHAPES[0])
    card, wavelet = torch.device("cuda"), mr.priors.Wavelet((0, 1, 2), 0.1)
    monkeypatch.setattr(_layout._runtime, "line_kernel", lambda op, device: True)
    monkeypatch.setattr(_layout._runtime, "lines", lambda: object())
    monkeypatch.setattr(_layout._runtime, "transforms", lambda n: True)
    monkeypatch.setattr(_layout._cost, "columned", lambda *_: True)

    def rounds(priors, storage=None, device=card):
        N = mr.Sense(maps, SHAPES[0], mask=w, storage=storage).N
        op = _layout.rounded(N, priors, device)
        assert op is _layout.rounded(N, priors, device)
        assert (op is not N) == ("{rounded}" in mr._linop.form(op)[0])
        return op is not N

    monkeypatch.delenv("MRLANG_HALVES", raising=False)
    assert not rounds([wavelet])
    monkeypatch.setenv("MRLANG_HALVES", "1")
    assert rounds([wavelet]) and rounds([mr.priors.NonNegative(), wavelet])
    assert not rounds([]) and not rounds([mr.priors.NonNegative()])
    assert not rounds([mr.priors.Wavelet((0, 1, 2), 0.0)])
    assert not rounds([wavelet], torch.complex64)
    assert not rounds([wavelet], torch.bfloat16)
    assert not rounds([wavelet], device=torch.device("cpu"))
    with pytest.raises(ValueError, match="real weights"):
        mr.Diagonal(w, storage=torch.complex64)


@pytest.mark.parametrize("solver", ["fista", "admm"])
def test_a_solve_that_records_a_gradient_keeps_the_maps(solver, monkeypatch):
    maps, w = cplx(3, *SHAPES[0]), lines(SHAPES[0])
    N, b = mr.Sense(maps, SHAPES[0], mask=w).N, cplx(*SHAPES[0], seed=1)
    asked = []
    monkeypatch.setattr(_layout, "rounded", lambda N, *_: asked.append(1) or N)
    monkeypatch.setattr(_layout, "plan", lambda *_, **more: None)
    monkeypatch.setattr(mr._places, "plan", lambda *_, **more: None)
    prior = mr.priors.Wavelet((0, 1, 2), 0.1)
    solve = getattr(mr, solver)
    x = solve(N, b.clone().requires_grad_(), prior, iters=2)
    x.abs().sum().backward()
    assert not asked
    solve(N, b, prior, iters=2)
    assert asked
    asked.clear()
    mr.cg(N, b, iters=2)
    assert not asked


@pytest.mark.parametrize("own", ["shared", "own", "each"])
@pytest.mark.parametrize(
    ("shape", "count"),
    [((10, 12), 4), ((10, 12), 10), ((6, 10, 8), 4), ((6, 10, 8), 10)],
)
def test_a_wave_with_a_matrix_a_readout(shape, count, own, tmp_path):
    """The last transform there, the matrix and the transform back as one pass
    (middle.cuh), or as three for more coefficients than a block takes."""
    d, over = len(shape), (*shape[:-1], 16)
    sets = {"shared": 1, "own": count, "each": count // 2}[own]
    maps = cplx(2, sets, *shape)
    C = Served(maps, 2) if own == "each" else mr.Coils(maps, (count, *shape))
    lead = () if own == "shared" else (count,)
    psf = torch.exp(1j * cplx(*lead, *over[:-1], 1).real * cplx(16).real)
    if d == 3:
        psf = psf[..., :1, :] * psf[..., :1, :, :]
    half = cplx(count, count, *shape[:-1], 1, seed=2)
    G = torch.stack([half[i, j] for j in range(count) for i in range(j + 1)])
    for i in range(count):
        G[i + i * (i + 1) // 2] = G[i + i * (i + 1) // 2].real + 0j
    made = _host_line_kernel(_line_normal(C, G, psf, False), tmp_path, [])
    if made is None:
        pytest.skip("needs the compiler (build/compiler/mrlang-opt) and c++")
    fn, weights = made
    given = []
    for v in map(resolved, weights):
        given += [ctypes.c_int64(v)] if isinstance(v, int) else _memref(v)
    x, full = cplx(count, *shape, seed=1), (2, count, *over)
    A = (
        FFT(full, axes=range(2, d + 1), centred=False)
        @ mr.Diagonal(psf, full)
        @ FFT(full, axes=d + 1, centred=False)
        @ mr.Resize(full, (2, count, *shape))
    )
    images = maps.repeat_interleave(count // sets, 1) * x
    k, out = A(images), torch.zeros(full, dtype=torch.complex64)
    for j in range(count):
        for i in range(j + 1):
            w = G[i + j * (j + 1) // 2]
            out[:, i] += w * k[:, j]
            if i != j:
                out[:, j] += w.conj() * k[:, i]
    want = (maps.repeat_interleave(count // sets, 1).conj() * A.H(out)).sum(0)
    y = torch.empty(count, *shape, dtype=torch.complex64)
    assert fn(*_memref(x), *given, *_memref(y)) == 0
    assert _rel(y, want) < 1e-6
