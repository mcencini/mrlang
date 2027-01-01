"""Non-uniform transforms by the compiler's own kernels (runtime/cuda/lines/grid.cuh)
around the spreading of nufft_points.cuh, against direct sums."""

import ctypes
import math
import sys

import card_on_host
import mrlang as mr
import numpy as np
import pytest
import torch
from mrlang import _gridded, _linop, _nufft, _runtime
from mrlang._apply import _memref, form
from mrlang._coils import Made
from mrlang._linop import resolved
from mrlang._native import Ends
from test_nufft_on_host import Plan, positions

pytestmark = pytest.mark.skipif(
    card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir(),
    reason="needs g++ and the C++ sources",
)

ROOT = card_on_host.RUNTIME.parent
GATHER = ctypes.CFUNCTYPE(
    ctypes.c_int,
    *[ctypes.c_void_p] * 3,
    ctypes.c_int64,
    *[ctypes.c_void_p] * 2,
    ctypes.c_int,
    ctypes.c_void_p,
)
SPREAD = ctypes.CFUNCTYPE(
    ctypes.c_int,
    *[ctypes.c_void_p] * 3,
    ctypes.c_int64,
    *[ctypes.c_void_p] * 3,
)


@pytest.fixture(scope="module")
def points(tmp_path_factory):
    out = tmp_path_factory.mktemp("points")
    include = f"-I{card_on_host.RUNTIME / 'cuda'}"
    return card_on_host.library("nufft_points.cuh", out, include)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A form's kernel, compiled once."""
    libraries = {}

    def of(op):
        text, weights = form(op, device=torch.device("cuda"), dtype=torch.complex64)
        if text not in libraries:
            folder = tmp_path_factory.mktemp("gridded")
            unit, _ = card_on_host.emitted(op, folder)
            small = ("MRLANG_GRID_LEAST=1",)
            libraries[text] = card_on_host.lines(folder, unit, define=small)
        return libraries[text], weights

    return of


class Scan:
    """Samples of a volume (z, y, x), and the matrix of its transform."""

    def __init__(self, points, spatial, count=360, sigma=1.25, seed=0, touch=False):
        self.rng = np.random.default_rng(seed)
        self.lib, self.spatial, self.count = points, spatial, count
        modes = spatial[::-1]
        k = positions(self.rng, 3, count)
        self.plan = Plan(modes, k, sigma, 1e-4)
        to_grid = torch.tensor(modes) / (2 * math.pi)
        self.traj = (torch.from_numpy(k).T * to_grid).float()
        self.fine = tuple(self.plan.fine[::-1])
        self.matrix = torch.from_numpy(self.plan.exact()).to(torch.complex128)
        self.touched = None
        if touch:
            x, y, z = self.plan.fine
            self.touched = np.zeros((z, y, -(-x // 128)), np.uint32)
            at = ctypes.c_void_p(self.touched.ctypes.data)
            assert points.points_touch(ctypes.byref(self.plan.points), at)
        self.scale = 1 / math.sqrt(math.prod(spatial))
        kernel = [torch.from_numpy(k) for k in self.plan.kernel[::-1]]
        self.correction = _gridded.correction(kernel, spatial, self.fine, self.scale)

    def noise(self, *shape):
        v = self.rng.standard_normal((*shape, 2)).astype(np.float32)
        return torch.view_as_complex(torch.from_numpy(v))

    def operator(self, first, coils, weights=None, rows=None):
        """The forward transform of the images that ``first`` makes for ``coils``."""
        lead = (coils,) if rows is None else (coils, rows.shape[0])
        how = self.spatial, self.fine, self.correction, self.count, weights, rows
        first = [] if first is None else first._factors()
        return _gridded.product([*_gridded.transform(lead, *how), *first])

    def exact(self, images):
        """The samples of images (..., z, y, x)."""
        flat = images.reshape(*images.shape[:-3], -1).to(torch.complex128)
        return flat @ self.matrix.T * self.scale

    def exact_back(self, samples):
        out = samples.to(torch.complex128) @ self.matrix.conj() * self.scale
        return out.reshape(*samples.shape[:-1], *self.spatial)

    def run(
        self,
        built,
        op,
        x,
        threads=32,
        slabs=0,
        add=None,
        ends=None,
        refused=False,
        *,
        scratch=None,
        output=None,
        published=None,
        token=None,
    ):
        """What a kernel makes of ``x``, and the calls of the samples' side."""
        lib, weights = built(op)
        p, calls, streams = self.plan.points, [], []

        def with_row(row, each):
            p.row, p.each = row, each
            return ctypes.byref(p)

        def gather(_, w, row, each, grid, samples, more, stream):
            calls.append("gather")
            streams.append(stream)
            if refused:  # no writes through deliberately overlapping buffers
                return 1
            at = [ctypes.c_void_p(a) for a in (w, grid, samples)]
            return not self.lib.points_gather(with_row(row, each), *at, more, 1)

        def spread(_, w, row, each, samples, grid, stream):
            calls.append("spread")
            streams.append(stream)
            if refused:  # no writes through deliberately overlapping buffers
                return 1
            at = [ctypes.c_void_p(a) for a in (w, samples, grid)]
            return not self.lib.points_spread(with_row(row, each), *at, 1)

        kept = GATHER(gather), SPREAD(spread)
        grid, between = self.noise(math.prod(self.fine)), self.noise(self.count)
        given = _gridded.Samples(
            None,
            *(ctypes.cast(f, ctypes.c_void_p) for f in kept),
            self.count,
            self.fine,
            None if self.touched is None else self.touched.ctypes.data,
            grid.data_ptr(),
            (between if scratch is None else scratch).data_ptr(),
        )
        args = []
        for w in map(resolved, weights):
            args += _memref(w) if torch.is_tensor(w) else [ctypes.c_int64(int(w))]
        y = self.noise(*op.oshape) if add is None else add.clone()
        if output is not None:
            y = output
        if token is not None:
            lib.mrlang_lines_stream(ctypes.c_void_p(token))
        lib.mrlang_lines_samples(ctypes.byref(given))
        if ends is not None:
            lib.mrlang_lines_ends(ctypes.byref(ends))
        for what, value in ((0, threads), (5, slabs), (6, int(add is not None))):
            lib.mrlang_lines_tune(what, value)
        x = x.contiguous()
        if published is not None:
            published()
        assert lib.k(*_memref(x), *args, *_memref(y)) == int(refused)
        if token is not None:
            assert streams == [token] * len(calls)
            lib.mrlang_lines_stream(None)
        lib.mrlang_lines_tune(6, 0)
        return y, calls


def normal(A):
    return _gridded.product([*A.H._factors(), *A._factors()])


def off(y, want):
    return float((y - want).norm() / want.norm())


# In three trips, and with the second axis cut: 8 x 20 and 10 x 24 of 160 and 240.
VOLUMES = [(14, 12, 16), (9, 128, 12), (12, 192, 9)]


@pytest.mark.parametrize(
    "spatial, storage", [(VOLUMES[0], torch.bfloat16), *((n, None) for n in VOLUMES)]
)
def test_coils_there_and_back_and_both(points, built, spatial, storage):
    scan = Scan(points, spatial, touch=spatial[1] == 192)
    maps, w = scan.noise(2, *spatial), scan.noise(scan.count)
    if storage is not None:  # as they are stored
        maps = torch.view_as_complex(torch.view_as_real(maps).to(storage).float())
    A = scan.operator(mr.Coils(maps, spatial, storage), 2, w)
    x, s = scan.noise(*spatial), scan.noise(2, scan.count)
    want = scan.exact(maps * x) * w
    y, calls = scan.run(built, A, x)
    assert off(y, want) < 4e-4 and calls == ["gather"] * 2
    back = (maps.conj() * scan.exact_back(s * w.conj())).sum(0)
    y, calls = scan.run(built, A.H, s)
    assert off(y, back) < 4e-4 and calls == ["spread"] * 2
    both = (maps.conj() * scan.exact_back(want * w.conj())).sum(0)
    y, calls = scan.run(built, normal(A), x)
    assert off(y, both) < 5e-4 and calls == ["gather", "spread"] * 2


@pytest.mark.parametrize("spatial", [(16, 128, 24), (16, 12, 16)])
def test_maps_made_for_eight_voxels_at_once(points, built, spatial):
    """The image in rows of x, and along z on the way back of three trips."""
    scan = Scan(points, spatial)
    C = mr.CoilKernels(scan.noise(2, 8, 6, 16), spatial)
    A = scan.operator(Made(C), 2)
    x, s = scan.noise(*spatial), scan.noise(2, scan.count)
    maps = C.weights
    assert off(scan.run(built, A, x)[0], scan.exact(maps * x)) < 4e-4
    back = (maps.conj() * scan.exact_back(s)).sum(0)
    assert off(scan.run(built, A.H, s)[0], back) < 4e-4


def test_two_trips_are_the_three(points, built):
    scan = Scan(points, (12, 192, 9), touch=True)
    maps = scan.noise(1, *scan.spatial)
    A = scan.operator(mr.Coils(maps, scan.spatial), 1)
    N, x = normal(A), scan.noise(*scan.spatial)
    y, _ = scan.run(built, N, x)
    three, _ = scan.run(built, N, x, slabs=1)
    assert off(y, three) < 1e-5


def test_images_of_their_own_without_weights(points, built):
    scan = Scan(points, (14, 12, 16))
    A = scan.operator(None, 3)
    x, s = scan.noise(3, *scan.spatial), scan.noise(3, scan.count)
    assert off(scan.run(built, A, x)[0], scan.exact(x)) < 4e-4
    assert off(scan.run(built, A.H, s)[0], scan.exact_back(s)) < 4e-4


def test_added_to_what_is_there(points, built):
    scan = Scan(points, (14, 12, 16))
    A = scan.operator(mr.Coils(scan.noise(2, *scan.spatial), scan.spatial), 2)
    x, s = scan.noise(*scan.spatial), scan.noise(2, scan.count)
    for op, given in ((A, x), (A.H, s), (normal(A), x)):
        there = scan.noise(*op.oshape)
        plain, _ = scan.run(built, op, given)
        y, _ = scan.run(built, op, given, add=there)
        assert off(y, there + plain) < 1e-5


@pytest.mark.parametrize("spatial", VOLUMES[:1])
def test_a_basis_and_its_rows(points, built, spatial):
    scan = Scan(points, spatial)
    maps, w = scan.noise(2, 1, *spatial), scan.noise(scan.count)
    basis = scan.noise(3, 12)  # frames of 30 samples each
    A = scan.operator(mr.Coils(maps, (3, *spatial)), 2, w, basis)
    x, s = scan.noise(3, *spatial), scan.noise(2, scan.count)
    rows = basis.repeat_interleave(scan.count // 12, 1) * w
    want = (scan.exact(maps * x) * rows).sum(1)
    assert off(scan.run(built, A, x)[0], want) < 5e-4

    def back(samples):
        images = scan.exact_back(samples[:, None] * rows.conj())
        return (maps.conj() * images).sum(0)

    assert off(scan.run(built, A.H, s)[0], back(s)) < 5e-4
    y, calls = scan.run(built, normal(A), x)
    assert off(y, back(want)) < 8e-4
    assert calls == (["gather"] * 3 + ["spread"] * 3) * 2


@pytest.mark.parametrize("spatial", VOLUMES[1:2])
def test_segments_of_a_field_map(points, built, spatial):
    """One image, a phase for every segment at the voxels and at the samples."""
    scan = Scan(points, spatial)
    maps, w = scan.noise(2, 1, *spatial), scan.noise(scan.count)
    b, c = scan.noise(3, scan.count), scan.noise(3, *spatial)
    first = mr.Coils(maps, (3, *spatial)) @ mr.Multiply(c, spatial)
    A = scan.operator(first, 2, w, b)
    x, s = scan.noise(*spatial), scan.noise(2, scan.count)
    want = (scan.exact(maps * c * x) * b * w).sum(1)
    assert off(scan.run(built, A, x)[0], want) < 5e-4

    def back(samples):
        images = scan.exact_back(samples[:, None] * (b * w).conj())
        return ((maps * c).conj() * images).sum((0, 1))

    assert off(scan.run(built, A.H, s)[0], back(s)) < 5e-4
    assert off(scan.run(built, normal(A), x)[0], back(want)) < 8e-4


@pytest.mark.parametrize("spatial", VOLUMES[1:2])
def test_a_solvers_sum_in_the_last_store(points, built, spatial):
    scan = Scan(points, spatial)
    A = scan.operator(mr.Coils(scan.noise(2, *spatial), spatial), 2)
    x, p = scan.noise(*spatial), scan.noise(*spatial)
    parts = torch.zeros(7, dtype=torch.float64)
    ends = Ends(p.data_ptr(), parts.data_ptr(), 0.5, p.numel(), len(parts), 0)
    want = scan.run(built, normal(A), x)[0] + 0.5 * p
    y, _ = scan.run(built, normal(A), x, ends=ends)
    assert ends.done == 1 and off(y, want) < 1e-5
    dot = (p.conj().to(torch.complex128) * want).real.sum()
    assert abs(parts.sum() / dot - 1) < 1e-5


#: What mr.NUFFT and mr.Sense make of a volume, and the steps of its products.
def _encodings(scan):
    n, k = scan.spatial, scan.traj
    maps, w = scan.noise(2, *n), scan.rng.uniform(0.5, 1, scan.count)
    w, how = torch.from_numpy(w).float(), {"toeplitz": False, "tolerance": 1e-5}
    frames = scan.traj.reshape(12, -1, 3)
    b, c = scan.noise(3, scan.count), scan.noise(3, *n)
    halves = mr.Coils(maps, n, torch.bfloat16)
    yield "images", mr.NUFFT(k, (2, *n), w, **how)
    yield "one image", mr.NUFFT(k, n, **how)
    yield "coils", mr.NUFFT(k, (2, *n), w, **how) @ mr.Coils(maps, n)
    yield "no weights", mr.NUFFT(k, (2, *n), **how) @ mr.Coils(maps, n)
    yield "one coil", mr.NUFFT(k, (1, *n), w, **how) @ mr.Coils(maps[:1], n)
    yield "16 bits", mr.NUFFT(k, (2, *n), w, **how) @ halves
    basis = scan.noise(3, 12)
    F = mr.NUFFT(frames, (2, 3, *n), w.reshape(12, -1), basis=basis, **how)
    yield "a basis", F @ mr.Coils(maps[:, None], (3, *n))
    F = mr.NUFFT(frames, (1, 3, *n), basis=basis.real, **how)
    yield "a basis, one coil", F @ mr.Coils(maps[:1, None], (3, *n))
    F = mr.NUFFT(k, (2, 3, *n), w, basis=b, **how)
    yield "segments", F @ mr.Coils(maps[:, None], (3, *n)) @ mr.Multiply(c, n)
    bank, scale = scan.noise(2, 6, 5, 4), torch.from_numpy(scan.rng.uniform(1, 2, n))
    given = {"oversampling": 2.0, "scale": scale.float()}
    small = mr.CoilKernels(bank, (3, *n))
    yield "made maps, segments", F @ small @ mr.Multiply(c, n)
    F = mr.NUFFT(k, (2, *n), w, **how)
    yield "made maps", F @ mr.CoilKernels(bank, n)
    yield "made maps, scaled", F @ mr.CoilKernels(bank, n, **given)


NAMES = [
    *("images", "one image", "coils", "no weights", "one coil", "16 bits"),
    *("a basis", "a basis, one coil", "segments"),
    *("made maps", "made maps, scaled", "made maps, segments"),
]


@pytest.fixture(scope="module")
def forms():
    """The forms the lines library has a kernel for."""
    tools = str(ROOT / "tools")
    sys.path.insert(0, tools)
    try:
        import build_kernels
    finally:
        sys.path.remove(tools)
    kinds = {"even": True, "device": torch.device("cuda")}
    return {form(op, **kinds)[0] for op in build_kernels.grid_catalog()}


def _at_home(to):
    def moved(t, *args, **kwargs):
        args = [a for a in args if a != torch.device("cuda")]
        return to(t, *args, **kwargs) if args or kwargs else t

    return moved


@pytest.mark.parametrize("name", NAMES)
def test_an_encoding_is_one_step(points, built, forms, monkeypatch, name):
    # The maps made for the last trip are others in two trips than in three.
    scan = Scan(points, (12, 192, 9) if name == "made maps" else (14, 12, 16))
    scan = Scan(points, scan.spatial, touch=name == "made maps")
    A = dict(_encodings(scan))[name]
    x, y = scan.noise(*A.ishape), scan.noise(*A.oshape)
    there, back = A._factors(), A.H._factors()
    cases = (there, x, A(x)), (back, y, A.H(y)), ((A.H @ A)._factors(), x, A.H(A(x)))
    kernel = [torch.from_numpy(k) for k in scan.plan.kernel[::-1]]
    frame = scan.fine, kernel
    monkeypatch.setattr(_nufft._Points, "grid", lambda self: frame)

    def known(op):
        return form(op, even=True, device=torch.device("cuda"))[0] in forms

    monkeypatch.setattr(_runtime, "gridded_kernel", known)
    # Weights stay where they are: there is no card.
    monkeypatch.setattr(torch.Tensor, "to", _at_home(torch.Tensor.to))
    for factors, given, want in cases:
        cuda = torch.device("cuda")
        whole = _gridded.whole(_linop._product(factors), cuda)
        factors = factors if whole is None else whole._factors()
        steps = _gridded.joined(factors[::-1], cuda)
        assert len(steps) == 1, steps
        op = steps[0]._whole()
        got, _ = scan.run(built, op, given.reshape(op.ishape))
        assert steps[0].oshape == want.shape
        assert off(got.reshape(want.shape), want) < 1e-3


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("with_maps", [False, True])
def test_a_derivatives_transforms(points, built, monkeypatch, adjoint, with_maps):
    """With arrays of their own (``_nufft._Points.transform``), two of three coils."""
    scan = Scan(points, (14, 12, 16))

    class Given:
        given, count, device = (None, scan.spatial), scan.count, torch.device("cpu")

        def grid(self):
            return scan.fine, [torch.from_numpy(k) for k in scan.plan.kernel[::-1]]

    def kernel(op, device):
        def run(_, x, out, add):
            x = x.reshape(-1)[: math.prod(op.ishape)].reshape(op.ishape)
            y = out.reshape(-1)[: math.prod(op.oshape)].reshape(op.oshape)
            y.copy_(scan.run(built, op, x, add=y if add else None)[0])

        return run

    monkeypatch.setattr(_gridded, "_Kernel", kernel)
    images, samples = scan.noise(3, *scan.spatial), scan.noise(3, scan.count)
    maps = scan.noise(2, *scan.spatial) if with_maps else None
    w, image = scan.noise(scan.count), images[0] if with_maps else images
    before = image.clone(), samples.clone()
    given, kept = (adjoint, 2, image, samples, maps, w, 0.5, True), {}
    _gridded.once(Given(), *given, kept)
    image.copy_(before[0]), samples.copy_(before[1])
    monkeypatch.setattr(_gridded, "_Kernel", None)  # the one that was kept
    _gridded.once(Given(), *given, kept)
    if adjoint:
        want = scan.exact_back(before[1][:2] * w.conj())
        want = (maps.conj() * want).sum(0) if with_maps else want
        got = image if with_maps else image[:2]
        there = before[0] if with_maps else before[0][:2]
    else:
        want = scan.exact(maps * image if with_maps else image[:2]) * w
        got, there = samples[:2], before[1][:2]
        assert torch.equal(samples[2], before[1][2])
    assert off(got - there, want * 0.5 / scan.scale) < 1e-3


def test_a_gradient_by_the_places_makes_its_kernels_once():
    """One transform a coordinate: on a card their kernel is that of the first."""
    A = mr.NUFFT(torch.rand(20, 3) * 8 - 4, (8, 8, 8))
    plain, given = A._points.transform, []

    class Card:
        kind = "cuda"

        def transform(self, adjoint, batch, image, samples, *, scale, kept):
            plain(adjoint, batch, image, samples, scale=scale)
            given.append((adjoint, kept))

    points, A._points = A._points, Card()
    x = torch.randn(8, 8, 8, dtype=torch.complex64)
    for _ in range(3):
        y = A._plain(x, False)
    A._plain(y, True)
    A._points = points
    (_, first), *others, (back, last) = given
    assert back and all(kept is first for _, kept in others) and last is not first
    assert "_alone" not in A.H.__dict__


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("phase", [False, True])
def test_one_bank_form_for_shared_and_varying_maps(
    points, built, forms, storage, phase
):
    scan = Scan(points, (14, 12, 16), count=60, seed=186, touch=True)
    shape = (3, *scan.spatial)
    w, basis = scan.noise(scan.count), scan.noise(3, 5)
    rows = (basis.repeat_interleave(12, 1) * w).cdouble()
    x = scan.noise(*(scan.spatial if phase else shape))
    s = scan.noise(2, scan.count)
    p = scan.noise(*shape) if phase else None

    def bank(count):
        raw = scan.noise(2, count, *scan.spatial)
        C = mr.Coils(raw, shape, storage)
        first = C if p is None else C @ mr.Multiply(p, scan.spatial)
        A = scan.operator(first, 2, w, basis)
        ops = (A, A.H, normal(A))
        texts = []
        for op in ops:
            text, args = form(op, device="cuda")
            assert text in forms
            assert sum(a is C.weights for a in args) == 1
            texts.append(text)
        assert C._ones == ((1,) if count == 1 else ())
        assert C.weights.shape[1] == count
        if storage:
            raw = torch.view_as_complex(torch.view_as_real(raw).to(storage).float())
        maps = raw.cdouble()
        if p is not None:
            maps = maps * p.cdouble()

        def back(y):
            z = maps.conj() * scan.exact_back(y[:, None] * rows.conj())
            return z.sum((0, 1) if phase else 0)

        want = (scan.exact(maps * x) * rows).sum(1)
        for op, arg, expected in zip(
            ops, (x, s, x), (want, back(s), back(want)), strict=True
        ):
            got, calls = scan.run(built, op, arg)
            assert off(got, expected) < 8e-4
            assert len(calls) == (12 if op is ops[-1] else 6)
        if count == 3:
            # Keep all storage accessible even in a faulty kernel. Only
            # the reported extent is too small for the coefficient loop.
            def truncated(op):
                lib, args = built(op)
                return lib, [a[:, :2] if a is C.weights else a for a in args]

            for op, arg in zip(ops, (x, s, x), strict=True):
                _, calls = scan.run(truncated, op, arg, refused=True)
                assert not calls
        return texts

    assert bank(1) == bank(3)


def test_grid_bank_dispatch_without_new_forms(forms, monkeypatch):
    """The real prospective card plans, with all arrays staying on the CPU."""
    assert len(forms) == 42
    g = torch.Generator().manual_seed(151186)
    cuda = torch.device("cuda")
    frame = ((18, 18, 18), [torch.ones(11)] * 3)
    monkeypatch.setattr(_nufft._Points, "grid", lambda self: frame)
    monkeypatch.setattr(
        _runtime, "gridded_kernel", lambda a: form(a, device=cuda)[0] in forms
    )
    for i in range(12):
        n = (10 + i % 4, 12, 14)
        coils, rank = 1 + i % 3, 2 + i % 5
        b = torch.randn(rank, 4, dtype=torch.cfloat, generator=g)
        k = torch.rand(4, 12, 3, generator=g)
        F = mr.NUFFT(k, (coils, rank, *n), basis=b, toeplitz=False)
        maps = torch.randn(coils, rank, *n, dtype=torch.cfloat, generator=g)
        p = mr.Multiply(torch.randn(rank, *n, dtype=torch.cfloat, generator=g), n)
        for storage in (None, torch.bfloat16):
            C = mr.Coils(maps, (rank, *n), storage)
            for A in (F @ C, F @ C @ p):
                there, back = A._factors(), A.H._factors()
                for parts in (there, back, back + there):
                    steps = _gridded.joined(parts[::-1], cuda)
                    assert len(steps) == 1
                    assert isinstance(steps[0], _gridded.Gridded)


def _sample_cases(scan):
    from test_nufft_on_host import kernel_at

    plan, count, coils = scan.plan, scan.count, 2
    # Dense periodic interpolation by independent one-dimensional kernels.
    p = plan.points
    matrix = np.ones((count, 1))
    for k, n in zip(plan.k, plan.fine, strict=True):
        at = n * (k / (2 * np.pi) + 0.5)
        delta = (np.arange(n) - at[:, None] + n / 2) % n - n / 2
        taps = kernel_at(2 * delta / p.width, p.width, p.sigma, p.beta)
        matrix = (taps[:, :, None] * matrix[:, None, :]).reshape(count, -1)
    matrix = torch.from_numpy(matrix).cdouble()

    def side(rank, parts):
        shape = (coils, rank, *scan.fine) if rank else (coils, *scan.fine)
        rows = scan.noise(rank, parts) if rank else None
        weights = (
            scan.noise(count)
            if rank
            else torch.ones(1, dtype=torch.cfloat).expand(count)
        )
        op = _gridded.Grid(shape, count, weights, rows)
        w = weights.cdouble()
        if rows is not None:
            w = rows.cdouble().repeat_interleave(count // parts, 1) * w
        return op, (w.reshape(-1, count, 1) * matrix).transpose(0, 1).reshape(count, -1)

    A, left = side(2, 5)
    B, right = side(3, 6)
    C, unit = side(0, 1)
    product = _gridded.product([B.H, A])
    return [
        (A, [left]),
        (B.H, [right.H]),
        (product, [left, right.H]),
        (C, [unit]),
        (C.H, [unit.H]),
    ]


def test_standalone_sample_pass(tmp_path):
    """No FFT or padding required. Include different bases on the two sides."""

    source = card_on_host.RUNTIME / "cuda"
    lib = card_on_host.library(
        "nufft_points.cuh", tmp_path, f"-I{source}", "-DMRLANG_SEPARABLE_POINTS"
    )
    scan = Scan(lib, (7, 13, 16), count=60, seed=151186)
    cases, coils = _sample_cases(scan), 2
    A, B, product = cases[0][0], cases[1][0].H, cases[2][0]
    for i, (op, actions) in enumerate(cases):
        folder = tmp_path / str(i)
        folder.mkdir()
        unit_file, weights = card_on_host.emitted(op, folder)
        lines = source / "lines"
        compiled = card_on_host.lines(
            folder, lines / "support.cu", lines / "grid.cu", unit_file, shared=False
        )

        def built(_, compiled=compiled, weights=weights):
            return compiled, weights

        x = scan.noise(*op.ishape)
        ref = x.cdouble().reshape(coils, -1)
        for action in actions:
            ref = ref @ action.T
        for add in (None, scan.noise(*op.oshape)):
            got, calls = scan.run(built, op, x, add=add)
            expected = ref.reshape(op.oshape)
            if add is not None:
                expected = expected + add
            assert off(got, expected) < 3e-4
            if op is product:
                assert calls == (["gather"] * 2 + ["spread"] * 3) * coils

        if op is product:

            def bad_rows(_, compiled=compiled, weights=weights):
                return compiled, [a[:, :4] if a is B.rows else a for a in weights]

            _, calls = scan.run(bad_rows, op, x, refused=True)
            assert not calls

            # Check dimensions before forming a volume, including inputs to
            # the public planning predicate that would overflow signed int64.
            extent = ctypes.c_int64 * 3
            for bad in (-1, 0, 1025, 2**62):
                assert not compiled.mrlang_lines_grid_takes(
                    extent(8, 8, 8), extent(16, 16, bad)
                )

            # Writes must not overlap any live input or the other destination.
            # Even an offset of one element matters. No clear or callback on refusal.
            shared = scan.noise(x.numel() + math.prod(op.oshape))
            saved = shared.clone()
            src = shared[: x.numel()].view_as(x)
            dst = shared[x.numel() :].view(op.oshape)
            overlap = shared[x.numel() - 1 : -1].view(op.oshape)
            for scratch, output in (
                (None, overlap),
                (src.flatten()[1:], dst),
                (dst.flatten()[1:], dst),
                (A.rows, dst),
                (B.weights, dst),
            ):
                _, calls = scan.run(
                    built, op, src, refused=True, scratch=scratch, output=output
                )
                assert not calls and torch.equal(saved, shared)

            # Adjacent views in one allocation are valid. Scale each complete
            # coil independently and check each, including the much smaller one.
            scale = torch.tensor([2.0**30, 2.0**-30])
            src.copy_(x * scale.reshape(coils, 1, 1, 1, 1))
            got, _ = scan.run(built, op, src, output=dst)
            for i_coil in range(coils):
                expected = ref[i_coil].reshape_as(got[i_coil]) * scale[i_coil]
                assert off(got[i_coil], expected) < 3e-4

            # A second producer submits between publication and consumption.
            # Serialize the *host emulator*, which shares block state, and
            # require each launch to see its own samples, stream and add flag.
            from concurrent.futures import ThreadPoolExecutor

            def interrupt(op=op, x=x, ref=ref):
                with ThreadPoolExecutor(1) as pool:
                    y, calls = pool.submit(scan.run, built, op, x, token=17).result()
                    assert calls == (["gather"] * 2 + ["spread"] * 3) * coils
                    assert off(y, ref.reshape_as(y)) < 3e-4

            initial = scan.noise(*op.oshape)
            y, calls = scan.run(
                built, op, x, add=initial, token=19, published=interrupt
            )
            assert calls == (["gather"] * 2 + ["spread"] * 3) * coils
            assert off(y, initial + ref.reshape_as(y)) < 3e-4


def test_reentrant_grid_arguments(monkeypatch):
    """Preparing the next launch cannot overwrite a pending launch's memrefs."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    calls = []
    kernel = object.__new__(_gridded._Kernel)
    kernel.words, kernel.at = [0, 0, 57, 0, 0], 3
    kernel.run = lambda token, *args: calls.append((token, *args)) or True
    outer, inner = (torch.empty(2), torch.empty(2)), (torch.empty(3), torch.empty(3))

    def submitting(_):
        kernel(SimpleNamespace(between=lambda _: (2, [])), *inner)
        return 1, []

    kernel(SimpleNamespace(between=submitting), *outer)
    assert calls == [
        (token, x.data_ptr(), x.data_ptr(), 57, out.data_ptr(), out.data_ptr())
        for token, (x, out) in [(2, inner), (1, outer)]
    ]


def _cuda_samples(tmp_path, nvcc, arch):
    """Emit the same five kernels. Can also be compiled without a driver."""
    import subprocess

    scan = Scan(None, (7, 13, 16), count=60, seed=151186)
    forms = []
    units = []
    for i, (op, actions) in enumerate(_sample_cases(scan)):
        folder = tmp_path / str(i)
        folder.mkdir()
        unit, weights = card_on_host.emitted(op, folder)
        name = f"sample_{i}"
        units.append(
            unit.read_text().replace('extern "C" int k(', f'extern "C" int {name}(')
        )
        forms.append((name, op, actions, weights))
    cuda = card_on_host.RUNTIME / "cuda"
    lines = cuda / "lines"
    driver = card_on_host.HERE / "sampling.cu"
    unit = tmp_path / "forms.cu"
    unit.write_text("\n".join(units))
    library = tmp_path / "samples.so"
    subprocess.run(
        [
            nvcc,
            "-std=c++17",
            f"-arch={arch}",
            "--shared",
            "-Xcompiler=-fPIC",
            "-DMRLANG_SEPARABLE_POINTS",
            f"-I{lines}",
            f"-I{cuda}",
            lines / "support.cu",
            lines / "grid.cu",
            unit,
            driver,
            "-o",
            library,
        ],
        check=True,
    )
    return scan, forms, library


def test_cuda_standalone_sample_pass(tmp_path):
    """Replay the direct matrices on two nondefault streams with private scratch."""
    import shutil

    from test_nufft_on_host import touched

    if not torch.cuda.is_available() or not (nvcc := shutil.which("nvcc")):
        pytest.skip("requires a physical card and nvcc")
    major, minor = torch.cuda.get_device_capability()
    scan, forms, path = _cuda_samples(tmp_path, nvcc, f"sm_{major}{minor}")
    lib = ctypes.CDLL(str(path))
    # Independently emulate the mask. Only this oracle uses host pointers.
    source = card_on_host.RUNTIME / "cuda"
    host = card_on_host.library("nufft_points.cuh", tmp_path, f"-I{source}")
    mask, _ = touched(host, scan.plan)
    pending = []
    for stream in (torch.cuda.Stream(), torch.cuda.Stream()):
        token = ctypes.c_void_p(stream.cuda_stream)
        with torch.cuda.stream(stream):
            plan = scan.plan.points
            device_plan = type(plan).from_buffer_copy(plan)
            held = []
            for name, value in plan.kept.items():
                if isinstance(value, np.ndarray):
                    held.append(torch.from_numpy(value).cuda())
                    setattr(device_plan, name, held[-1].data_ptr())
            scratch = torch.empty(scan.count, dtype=torch.cfloat, device="cuda")
            bits = torch.zeros(mask.shape, dtype=torch.int32, device="cuda")
            samples = _gridded.Samples(
                ctypes.addressof(device_plan),
                None,
                None,
                scan.count,
                scan.fine,
                None,
                None,
                scratch.data_ptr(),
            )
            assert lib.prepare(
                ctypes.byref(samples), token, ctypes.c_void_p(bits.data_ptr())
            )
            lib.mrlang_lines_stream(token)
            results = []
            for name, op, actions, weights in forms:
                kernel = getattr(lib, name)
                args = []
                for tensor in map(resolved, weights):
                    # The zero stride encodes the implicit unit weight.
                    data = (
                        tensor.cuda()
                        if tensor.stride(0)
                        else tensor[:1].cuda().expand_as(tensor)
                    )
                    held.append(data)
                    args.extend(_memref(data))
                x = scan.noise(*op.ishape)
                want = x.cdouble().reshape(2, -1)
                for action in actions:
                    want = want @ action.T
                data = x.cuda()
                for add in (False, True):
                    initial = scan.noise(*op.oshape)
                    y = initial.cuda()
                    lib.mrlang_lines_tune(6, int(add))
                    lib.mrlang_lines_samples(ctypes.byref(samples))
                    assert kernel(*_memref(data), *args, *_memref(y)) == 0
                    results.append(
                        (y, want.reshape_as(initial) + (initial if add else 0))
                    )
            pending.append((stream, bits, results, held, scratch))
    for stream, bits, results, _, _ in pending:
        stream.synchronize()
        assert np.array_equal(bits.cpu().numpy().view(np.uint32), mask)
        for actual, expected in results:
            assert off(actual.cpu(), expected) < 3e-4
