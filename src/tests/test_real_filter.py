"""Filters of real images in k-space (runtime/real_filter.h), against transforms in
double precision, on the processor and with the card's kernels on the host."""

import ctypes

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _lattice, _real, _real_filter, _solvers
from mrlang._linop import RealPairs
from mrlang.priors import L1, NonNegative, TotalVariation

WHERE = ["cpu", "card on host"] + ["cuda"] * torch.cuda.is_available()


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    if card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir():
        pytest.skip("no g++, or no C++ sources")
    lib = card_on_host.library("real_filter", tmp_path_factory.mktemp("real_filter"))
    run, why = lib.mrlang_cuda_real_filter, lib.mrlang_cuda_real_filter_error
    run.argtypes, why.restype = [ctypes.c_void_p] * 5, ctypes.c_char_p

    def call(op, x, out):
        given = ctypes.byref(op._problem), x.data_ptr(), out.data_ptr()
        return why() if run(*given, op.turns(x.device), None) else None

    return call


@pytest.fixture(params=WHERE)
def device(request, monkeypatch):
    if request.param == "card on host":
        run = request.getfixturevalue("card")
        monkeypatch.setattr(_real_filter, "_entry", lambda kind: run)
        return torch.device("cpu")
    return torch.device(request.param)


def numbers(*shape, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=dtype, generator=g)


def spectrum(shape, axes, cplx, centred, seed=0):
    """The transform of a real function: ``h(-k) = conj h(k)``, and real if asked."""
    h = torch.fft.fftn(numbers(*shape, dtype=torch.float64, seed=seed), dim=axes)
    if not cplx:
        h = h * h.conj()
        h = (h / h.abs().mean()).real
    h = torch.fft.fftshift(h, dim=axes) if centred else h
    return h.to(torch.complex64 if cplx else torch.float32)


def plain(h, x, axes, centred):
    h = torch.fft.ifftshift(h, dim=axes) if centred else h
    return torch.fft.ifftn(h * torch.fft.fftn(x, dim=axes), dim=axes)


#: Lengths with factors of every kind of kernel, one of one, and images in front.
SHAPES = [
    ((8, 6, 16), 3),
    ((2, 6, 10, 12), 3),
    ((22, 4, 28), 3),
    ((5, 12, 8), 2),
    ((3, 2, 26, 36), 2),
    ((3, 5, 20), 1),
    ((68,), 1),
]


@pytest.mark.parametrize("cplx", [False, True], ids=["real", "complex"])
@pytest.mark.parametrize("centred", [False, True], ids=["natural", "centred"])
@pytest.mark.parametrize("shape, count", SHAPES)
def test_the_normal_operator_is_that_of_complex_images(
    shape, count, centred, cplx, device
):
    axes = tuple(range(len(shape) - count, len(shape)))
    dims = tuple(range(-count, 0))
    F, R = mr.FFT(shape, axes, centred=centred), mr.RealImage(None, shape)
    h = spectrum(shape[-count:], dims, cplx, centred).to(device)
    each = spectrum(shape, dims, cplx, centred, seed=1).to(device)
    odd = numbers(*shape, dtype=h.dtype, seed=2).to(device)
    w, v = numbers(*shape, seed=3).to(device), numbers(shape[-1], seed=4).to(device)
    H, E = mr.Diagonal(h, shape), mr.Diagonal(each, shape)
    W, V = mr.Diagonal(w), mr.Diagonal(v, shape)
    x = numbers(*shape, seed=5).to(device)
    z = x.double()

    def there(g, u):
        return plain(g, u, dims, centred).real

    def back(g, u):
        return there(g.conj(), u)

    cases = {
        "weights": (W @ F.H @ H @ F, back(h, w**2 * there(h, z))),
        "no way back": (mr.Diagonal(odd) @ F, there(odd.abs() ** 2, z)),
        "two weights": (W @ F.H @ E @ F @ V, v * back(each, w**2 * there(each, v * z))),
        "two filters": (
            F.H @ E @ F @ W @ F.H @ H @ F,
            back(h, w * there(each.abs() ** 2, w * there(h, z))),
        ),
    }
    for name, (A, want) in cases.items():
        N = _real.halved((A @ R).N, device)
        assert isinstance(N, _real_filter.RealFilter), name
        p = torch.view_as_complex(x.clone().view(*shape[:-1], -1, 2))
        before = p.clone()
        y = N(p)
        assert torch.equal(p, before)
        got = torch.view_as_real(y).reshape(shape)
        assert float((got - want).norm() / want.norm()) < 2e-6, name
        N._apply_native(p, p)  # where it lies
        assert torch.equal(p, y)


@pytest.mark.parametrize("shape", [(8, 6, 16), (12, 8)])
def test_an_ordinary_call_takes_the_filter(shape, device):
    """What a solver takes, a product written out on pairs takes as well, also after its
    function of frequency was changed where it lies."""
    F = mr.FFT(shape, tuple(range(len(shape))), centred=False)
    R, dims = RealPairs(shape), tuple(range(len(shape)))
    h = spectrum(shape, dims, False, False).to(device)
    w = numbers(*shape, seed=3).to(device)
    H, W = mr.Diagonal(h, shape), mr.Diagonal(w)
    x = numbers(*shape, seed=5).to(device)
    p = torch.view_as_complex(x.clone().view(*shape[:-1], -1, 2))

    def took(A):
        return isinstance(_lattice.stand_in(A, p.device), _real_filter.RealFilter)

    def error_of(A, want):
        got = torch.view_as_real(A(p)).reshape(shape)
        return float((got - want).norm() / want.norm())

    A = R.H @ F.H @ H @ F @ R
    B = R.H @ W @ F.H @ H @ F @ W @ R
    for _ in range(2):  # first even, then a function that is not
        there = plain(h, x.double(), dims, False).real
        assert took(A) and error_of(A, there) < 2e-6
        there = w * plain(h, w * x.double(), dims, False).real
        assert took(B) and error_of(B, there) < 2e-6
        h.copy_(numbers(*shape, seed=6))
    C = mr.Diagonal(h + 1j * h, shape)
    for other in (R.H @ F.H @ C @ F @ R, R.H @ F.H @ H @ F @ W @ R):
        assert not took(other)  # not their own adjoints


@pytest.mark.parametrize("centred", [False, True])
def test_reused_pairs_leave_and_return_to_two_filters(centred):
    """The first filter can leave an imaginary part needed by the second.
    Changing the spectrum must undo that shortcut, even on a warm call."""
    shape, dims = (8, 12), (0, 1)
    F, R = mr.FFT(shape, dims, centred=centred), RealPairs(shape)
    h = spectrum(shape, dims, False, centred)
    w, x = numbers(*shape, seed=3), numbers(*shape, seed=5)
    H, W = mr.Diagonal(h), mr.Diagonal(w)
    op = R.H @ F.H @ H @ F @ W @ F.H @ H @ F @ R
    pairs = torch.view_as_complex(x.view(shape[0], -1, 2))
    original = h.clone()
    for even, value in [
        (True, original),
        (False, numbers(*shape, seed=6)),
        (True, original),
    ]:
        h.copy_(value)
        middle = w * plain(h, x.double(), dims, centred)
        want = plain(h, middle, dims, centred).real
        for _ in range(2):
            got = torch.view_as_real(op(pairs)).reshape(shape)
            assert (got - want).norm() < 2e-6 * want.norm()
        plan = _lattice.stand_in(op, pairs.device)
        assert isinstance(plan, _real_filter.RealFilter) == even


def test_what_does_not_keep_an_image_real_is_left_alone():
    cpu, shape = torch.device("cpu"), (6, 8, 10)
    F, R = mr.FFT(shape, (0, 1, 2)), mr.RealImage(None, shape)
    even = mr.Diagonal(spectrum(shape, (0, 1, 2), False, True))
    odd, w = mr.Diagonal(numbers(*shape)), mr.Diagonal(numbers(*shape))
    turned = mr.Diagonal(numbers(*shape, dtype=torch.complex64))
    live = mr.Diagonal(numbers(*shape).requires_grad_())

    def taken(A, R=R):
        return isinstance(
            _real.halved((A @ R).N, cpu, filters=True), _real_filter.RealFilter
        )

    assert taken(w @ F.H @ even @ F)
    assert not taken(w @ F.H @ odd @ F)  # the image between is not real
    assert not taken(turned @ F.H @ even @ F @ turned)
    assert not taken(w @ F.H @ live @ F)
    phase = torch.polar(torch.ones(shape), numbers(*shape))
    assert not taken(w @ F.H @ even @ F, mr.RealImage(phase))
    first = mr.FFT(shape, (0, 1))
    assert not taken(w @ first.H @ even @ first)  # not along the last axis
    n = (6, 8, 9)
    F = mr.FFT(n, (0, 1, 2))
    E = mr.Diagonal(spectrum(n, (0, 1, 2), False, True))
    assert not taken(E @ F, mr.RealImage(None, n))


def dipole(shape):
    """Of a susceptibility map, with the main field along the first axis."""
    k = torch.meshgrid(
        *[torch.fft.fftshift(torch.fft.fftfreq(n)) for n in shape], indexing="ij"
    )
    square = sum(a * a for a in k)
    return torch.where(square > 0, 1 / 3 - k[0] ** 2 / square.clamp(min=1e-9), 0.0)


@pytest.fixture(scope="module")
def susceptibility():
    """A map, the field it makes with noise inside a mask, and that encoding."""
    n = (24, 28, 32)
    r = torch.meshgrid(*[torch.linspace(-1, 1, m) for m in n], indexing="ij")
    chi = torch.zeros(n)
    for centre, radius, value in (
        ((0.2, 0.2, 0.1), 0.3, 1.0),
        ((-0.3, 0.1, -0.3), 0.25, -0.8),
        ((0.0, -0.4, 0.2), 0.2, 1.5),
    ):
        far = sum((a - b) ** 2 for a, b in zip(r, centre, strict=True))
        chi[far < radius**2] = value
    mask = (sum(a * a for a in r) < 0.9**2).float()
    F = mr.FFT(n, (0, 1, 2))
    A = mr.Diagonal(mask) @ F.H @ mr.Diagonal(dipole(n)) @ F @ mr.RealImage(None, n)
    y = A(chi + 0j) + 0.01 * mask * numbers(*n)
    return chi, mask, A, y


def error(x, chi, mask):
    """But for a constant, which a field does not show."""

    def even(v):
        return (v - (v * mask).sum() / mask.sum()) * mask

    return float(even(x.real - chi).norm() / even(chi).norm())


@pytest.mark.parametrize("solver", ["cg", "tv", "several"])
def test_solvers_find_what_they_find_for_complex_images(
    solver, susceptibility, monkeypatch
):
    chi, mask, A, y = susceptibility
    b, used = A.H(y), []
    priors = {
        "tv": [TotalVariation((0, 1, 2), 0.004)],
        "several": [TotalVariation((0, 1, 2), 0.004), NonNegative(), L1(0.001)],
    }

    def solve():
        if solver == "cg":
            return mr.cg(A.N, b, lam=0.01, iters=20, tol=0)
        return mr.admm(A.N, b, priors[solver], rho=0.1, iters=20, precond=None)

    run = _real_filter.RealFilter._apply_native

    def seen(self, *a):
        used.append(1)
        return run(self, *a)

    monkeypatch.setenv("MRLANG_HALVES", "0")
    monkeypatch.setattr(_real_filter.RealFilter, "_apply_native", seen)
    got = solve()
    assert used and not got.imag.any()
    monkeypatch.setattr(_solvers, "_halved", lambda *_: None)
    used.clear()
    want = solve()
    assert not used
    assert float((got - want).norm() / want.norm()) < 1e-4
    if solver == "tv":
        assert error(got, chi, mask) < 0.25


def test_a_real_image_without_a_phase():
    R = mr.RealImage(None, (4, 6))
    x = numbers(4, 6, dtype=torch.complex64)
    assert torch.equal(R(x), x.real + 0j) and torch.equal(R.H(x), x.real + 0j)
    with pytest.raises(ValueError, match="shape"):
        mr.RealImage(None)


def test_native_real_domains():
    """Compare every short word to an independent domain and slot count."""
    from itertools import product

    bind = _real_filter.real_filter_library("cpu").mrlang_cpu_real_bind
    for length in range(1, 8):
        vector = ctypes.c_int * length
        for word in product(range(4), repeat=length):
            slots = vector()
            got = bind(vector(*word), length, slots)
            # Split at every inverse. A complete segment must have one
            # forward, real weights before it and arbitrary weights after.
            segments = "".join("wzFI"[v] for v in word).split("I")
            expected = []
            n = 0
            valid = not segments[-1].strip("w")
            for part in segments[:-1]:
                left, _, right = part.partition("F")
                if part.count("F") != 1 or left.strip("w"):
                    valid = False
                    break
                expected.extend([2 * n] * len(left) + [-1])
                expected.extend([2 * n + 1] * len(right) + [-1])
                n += bool(right)
            if not valid or not n:
                assert not got
            else:
                assert got == n
                assert list(slots) == expected + [2 * n] * len(segments[-1])


def test_native_real_filter_extent_overflow():
    lib = _real_filter.real_filter_library("cpu")
    problem = _real_filter._Problem(images=2**59, axes=3, filters=1)
    problem.n[:] = (2, 3, 8)
    assert lib.mrlang_cpu_real_filter(ctypes.byref(problem), None, None, None)
    assert b"overflows" in lib.mrlang_cpu_real_filter_error()
