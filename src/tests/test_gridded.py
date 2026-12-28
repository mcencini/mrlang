"""Non-uniform transforms by the compiler's own kernels (runtime/cuda/lines/grid.cuh)
around the spreading of nufft_points.cuh, on the CPU, against direct sums."""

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

    def run(self, built, op, x, threads=32, slabs=0, add=None, ends=None):
        """What a kernel makes of ``x``, and the calls of the samples' side."""
        lib, weights = built(op)
        p, calls = self.plan.points, []

        def with_row(row, each):
            p.row, p.each = row, each
            return ctypes.byref(p)

        def gather(_, w, row, each, grid, samples, more, stream):
            calls.append("gather")
            at = [ctypes.c_void_p(a) for a in (w, grid, samples)]
            return not self.lib.points_gather(with_row(row, each), *at, more, 1)

        def spread(_, w, row, each, samples, grid, stream):
            calls.append("spread")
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
            between.data_ptr(),
        )
        args = []
        for w in map(resolved, weights):
            args += _memref(w) if torch.is_tensor(w) else [ctypes.c_int64(int(w))]
        y = self.noise(*op.oshape) if add is None else add.clone()
        lib.mrlang_lines_samples(ctypes.byref(given))
        if ends is not None:
            lib.mrlang_lines_ends(ctypes.byref(ends))
        for what, value in ((0, threads), (5, slabs), (6, int(add is not None))):
            lib.mrlang_lines_tune(what, value)
        x = x.contiguous()
        assert lib.k(*_memref(x), *args, *_memref(y)) == 0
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


def _coefficient_bank(points, seed, storage, segmented, touch=False):
    rng = np.random.default_rng(seed)
    spatial = tuple(int(k) for k in rng.choice([8, 10, 12], 3))
    coils, rank = (int(k) for k in rng.integers(2, 5, size=2))
    frames, per = (int(k) for k in rng.integers(2, 5, size=2))
    scan = Scan(points, spatial, count=frames * per, seed=seed, touch=touch)
    maps = scan.noise(coils, rank, *spatial)
    # The reference sees exactly the stored pairs, not an unrounded bank.
    if storage is not None:
        maps = torch.view_as_complex(torch.view_as_real(maps).to(storage).float())
    weights, basis = scan.noise(scan.count), scan.noise(rank, frames)
    C = mr.Coils(maps, (rank, *spatial), storage)
    bank = maps.to(torch.complex128)
    if segmented:
        phase = scan.noise(rank, *spatial)
        first = C @ mr.Multiply(phase, spatial)
        x = scan.noise(*spatial)
        bank = bank * phase.to(torch.complex128)
    else:
        first, x = C, scan.noise(rank, *spatial)
    rows = (basis.repeat_interleave(per, 1) * weights).to(torch.complex128)
    want = (scan.exact(bank * x.to(torch.complex128)) * rows).sum(1)
    data = scan.noise(coils, scan.count)
    axes = (0, 1) if segmented else 0
    adjoint = (bank.conj() * scan.exact_back(data[:, None] * rows.conj())).sum(axes)
    both = (bank.conj() * scan.exact_back(want[:, None] * rows.conj())).sum(axes)
    return scan, first, weights, basis, x, data, want, adjoint, both


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("segmented", [False, True])
@pytest.mark.parametrize("trial", range(4))
def test_coefficient_map_banks(points, built, forms, storage, segmented, trial):
    """Four forms, four threaded simulations each; A, A.H and A.H A vs double sums.

    Use a separate, larger set below for actual CPU transforms and planner admission;
    native-thread emulation of every card launch is expensive on a CI host.
    """
    seed = 941300 + 32 * (2 * int(segmented) + int(storage is not None)) + trial
    scan, first, weights, basis, x, data, want, adjoint, both = _coefficient_bank(
        points, seed, storage, segmented, touch=bool(seed % 2)
    )
    coils, rank = data.shape[0], basis.shape[0]
    A = scan.operator(first, coils, weights, basis)
    for op, given, reference, expected_calls in (
        (A, x, want, ["gather"] * (coils * rank)),
        (A.H, data, adjoint, ["spread"] * (coils * rank)),
        (normal(A), x, both, (["gather"] * rank + ["spread"] * rank) * coils),
    ):
        # The actual library's catalogue identity, not merely a kernel that
        # would work if a user compiled it on demand.
        assert form(op, even=True, device=torch.device("cuda"))[0] in forms
        got, calls = scan.run(built, op, given, threads=32)
        assert calls == expected_calls, seed
        assert off(got, reference) < 1e-3, seed


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
@pytest.mark.parametrize("segmented", [False, True])
def test_coefficient_map_bank_planner(forms, storage, segmented):
    """256 independent shapes and direct CPU references, plus actual CUDA planning.

    No CUDA is needed to check the structural choice. The actual generated card
    kernels for these layouts are exercised in test_coefficient_map_banks.
    """
    first_seed = 942000 + 64 * (2 * int(segmented) + int(storage is not None))
    cuda = torch.device("cuda")
    for seed in range(first_seed, first_seed + 64):
        scan, first, weights, basis, x, data, want, adjoint, both = _coefficient_bank(
            None, seed, storage, segmented
        )
        frames = basis.shape[1]
        traj = scan.traj.reshape(frames, -1, 3)
        F = mr.NUFFT(
            traj,
            first.oshape,
            weights.reshape(frames, -1),
            basis=basis,
            toeplitz=False,
            tolerance=1e-5,
        )
        A = F @ first
        given = data.reshape(A.oshape)
        got = A(x)
        assert off(got.reshape(want.shape), want) < 1e-3, seed
        assert off(A.H(given), adjoint) < 1e-3, seed
        assert off(A.H(got), both) < 1e-3, seed
        cases = A._factors(), A.H._factors(), (A.H @ A)._factors()
        with pytest.MonkeyPatch.context() as monkeypatch:
            frame = scan.fine, [torch.from_numpy(k) for k in scan.plan.kernel[::-1]]
            monkeypatch.setattr(_nufft._Points, "grid", lambda self, frame=frame: frame)
            monkeypatch.setattr(
                _runtime,
                "gridded_kernel",
                lambda op: form(op, even=True, device=cuda)[0] in forms,
            )
            monkeypatch.setattr(torch.Tensor, "to", _at_home(torch.Tensor.to))
            for factors in cases:
                steps = _gridded.joined(factors[::-1], cuda)
                assert len(steps) == 1 and isinstance(steps[0], _gridded.Gridded), (
                    seed,
                    steps,
                )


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
    bank_each = scan.noise(2, 3, *n)
    yield "maps a coefficient", F @ mr.Coils(bank_each, (3, *n))
    yield "pairs a coefficient", F @ mr.Coils(bank_each, (3, *n), torch.bfloat16)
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
    "maps a coefficient",
    "pairs a coefficient",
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
