"""Covariances of whole programs, against matrices written out in double precision,
finite differences, and repeats of the program."""

import ctypes
import json
import math
import threading
import warnings
import weakref

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _parts, _tape, tools, uncertainty
from mrlang._runtime import moments_library
from mrlang._unrolled import _tensors
from mrlang.uncertainty import MERGE, Noisy, covariance, replicas

pytestmark = pytest.mark.skipif(
    moments_library("cpu") is None, reason="the module is not built"
)
WHERE = ["cpu", "card on host"] + ["cuda"] * torch.cuda.is_available()


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    if card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir():
        pytest.skip("no g++, or no C++ sources")
    lib = card_on_host.library("moments", tmp_path_factory.mktemp("moments"))

    def launch(entry, _device, problem, how):
        run = getattr(lib, f"mrlang_cuda_{entry}")
        run.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
        run.restype = ctypes.c_int64
        assert run(ctypes.byref(problem), how, None) == 0

    return launch


@pytest.fixture(params=WHERE)
def device(request, monkeypatch):
    if request.param == "card on host":
        monkeypatch.setattr(uncertainty, "_launch", request.getfixturevalue("card"))
        return torch.device("cpu")
    return torch.device(request.param)


def positive(C, seed=0, real=False):
    """A covariance of coils that are far from alike."""
    g = torch.Generator().manual_seed(seed)
    dtype = torch.float64 if real else torch.complex128
    M = torch.randn(C, C, dtype=dtype, generator=g)
    M = M @ M.mH / C + 0.1 * torch.eye(C, dtype=dtype)
    return M * torch.linspace(0.5, 2, C)[:, None] * torch.linspace(0.5, 2, C)


def scan(C=3, n=(7, 6), seed=1):
    """Encoding, data and noise of an undersampled image, small enough to write out."""
    g = torch.Generator().manual_seed(seed)
    maps = torch.randn(C, *n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(n, generator=g) < 0.7).float()
    image = torch.randn(n, dtype=torch.complex64, generator=g)
    A = mr.Sense(maps, mask=mask)
    return A, A(image)


def matrix(f, like, *others):
    """The derivative in real coordinates, one column a real number, of an ``f`` that
    is linear: its value at ones, less that at zero."""
    flat = torch.view_as_real(like).flatten() if like.is_complex() else like.flatten()
    columns, zero = [], real(f(torch.zeros_like(like)))
    for i in range(flat.numel()):
        e = torch.zeros_like(flat)
        e[i] = 1
        e = torch.view_as_complex(e.reshape(-1, 2)) if like.is_complex() else e
        columns.append(real(f(e.reshape(like.shape))) - zero)
    return torch.stack(columns, 1)


def real(made):
    """Real numbers of what a program returns, in double precision."""
    made = (made,) if isinstance(made, torch.Tensor) else made
    parts = [torch.view_as_real(t) if t.is_complex() else t for t in made]
    return torch.cat([p.flatten() for p in parts]).double()


def written(shape, psi=None, std=None):
    """The covariance of the noise in real coordinates, from its definition."""
    C, rest = shape[0], math.prod(shape[1:])
    psi = (
        torch.eye(C, dtype=torch.complex128)
        if psi is None
        else psi.to(torch.complex128)
    )
    std = torch.ones(()) if std is None else torch.as_tensor(std)
    s = std.double().expand(shape).flatten()
    whole = torch.kron(psi.contiguous(), torch.eye(rest, dtype=torch.complex128))
    whole = s[:, None] * whole * s
    # E[n n^H] = 2 psi, and no part of n n^T: [[Re, -Im], [Im, Re]], pairs side by side.
    blocks = torch.stack(
        [
            torch.stack([whole.real, -whole.imag], -1),
            torch.stack([whole.imag, whole.real], -1),
        ],
        1,
    )
    return blocks.reshape(2 * len(whole), 2 * len(whole))


def off(a, b):
    a, b = a.double().flatten().cpu(), b.double().flatten().cpu()
    return float((a - b).norm() / b.norm())


# --- noise ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [torch.complex64, torch.float32])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_draws_have_the_covariance_asked_for(device, kind, axis):
    """Over many places: of every pair of coils, and of the two parts of a number."""
    psi = positive(4, real=not kind.is_complex)
    shape = [120, 125]
    shape.insert(axis, 4)
    noise = Noisy(torch.zeros(shape, dtype=kind, device=device), 0.3, psi, axis)
    e = noise.draw(3, 0, 0).cpu().movedim(axis, 0).reshape(4, -1)
    parts = torch.cat([e.real, e.imag]) if kind.is_complex else e
    parts = parts.double()
    found = parts @ parts.mT / parts.shape[1]
    want = 0.09 * psi
    if kind.is_complex:
        top = torch.cat([want.real, -want.imag], 1)
        want = torch.cat([top, torch.cat([want.imag, want.real], 1)])
    # An entry's variance is (c_ii c_jj + c_ij^2) / n.
    d = want.diagonal()
    allowed = 5 * ((d[:, None] * d + want**2) / parts.shape[1]).sqrt()
    assert bool(((found - want).abs() < allowed).all())
    assert float(parts.mean(1).abs().max()) < 5 * float(
        (d / parts.shape[1]).max().sqrt()
    )


def test_draws_are_normal(device, request):
    """The fourth moment and the tails, and no two draws alike."""
    many = 1 << (16 if "card on host" in request.node.name else 21)
    noise = Noisy(torch.zeros(many, device=device))
    a, b, c = (noise.draw(s, k, n) for s, k, n in ((0, 0, 0), (0, 0, 1), (0, 1, 0)))
    n = a.numel()
    assert abs(float((a.double() ** 4).mean()) - 3) < 5 * math.sqrt(96 / n)
    for x, share in ((1, 0.317311), (3, 0.0026998), (4.5, 6.795e-6)):
        count = float((a.abs() > x).sum())
        assert abs(count - share * n) < 5 * math.sqrt(share * n)
    for u, v in ((a, b), (a, c), (b, c), (a[1:], a[:-1])):
        assert abs(float((u.double() * v.double()).mean())) < 5 / math.sqrt(n)


def test_draws_never_repeat_silently():
    """The counter keeps 44 bits of a draw's number: 2^44 was draw 0 again."""
    noisy = Noisy(torch.zeros(8), std=1.0)
    first, last = noisy.draw(1, 0, 0), noisy.draw(1, 0, (1 << 44) - 1)
    assert not torch.equal(first, last)
    for number in (-1, 1 << 44, (1 << 64) + 1):
        with pytest.raises(ValueError, match="number: from 0"):
            noisy.draw(1, 0, number)


def test_a_draw_depends_on_nothing_else(device):
    noise = Noisy(
        torch.zeros(5, 3, 7, dtype=torch.complex64, device=device), 1, positive(3), 1
    )
    threads = torch.get_num_threads()
    first = noise.draw(1, 2, 3)
    torch.set_num_threads(1)
    try:
        assert torch.equal(first, noise.draw(1, 2, 3))
    finally:
        torch.set_num_threads(threads)
    for other in ((2, 2, 3), (1, 1, 3), (1, 2, 4)):
        assert not torch.equal(first, noise.draw(*other))


@pytest.mark.parametrize("kind", [torch.complex64, torch.float32])
def test_draw_into_matches_allocated_draw(device, kind):
    noise = Noisy(
        torch.zeros(3, 4, dtype=kind, device=device),
        0.3,
        positive(3, real=not kind.is_complex),
    )
    expected = noise.draw(1, 2, 3)
    storage = torch.full((14,), 17, dtype=kind, device=device)
    into = storage[1:-1].view(3, 4)
    assert noise.draw(1, 2, 3, into) is into
    assert torch.equal(into, expected)
    assert storage[0] == 17 and storage[-1] == 17


@pytest.mark.parametrize("kind", [torch.complex64, torch.float32])
def test_draw_rejects_invalid_into_before_native_launch(monkeypatch, kind):
    noise = Noisy(torch.zeros(3, 4, dtype=kind))

    def fail(*args):
        pytest.fail("invalid destination reached native draws")

    monkeypatch.setattr(uncertainty, "_launch", fail)
    with pytest.raises(ValueError, match="same shape, dtype and device"):
        noise.draw(1, 2, 3, torch.empty(2, 6, dtype=kind))
    with pytest.raises(ValueError, match="same shape, dtype and device"):
        noise.draw(1, 2, 3, torch.empty(3, 4, dtype=torch.float16))
    other = torch.float32 if kind.is_complex else torch.complex64
    with pytest.raises(ValueError, match="same shape, dtype and device"):
        noise.draw(1, 2, 3, torch.empty(3, 4, dtype=other))
    with pytest.raises(ValueError, match="same shape, dtype and device"):
        noise.draw(1, 2, 3, torch.empty(3, 4, dtype=kind, device="meta"))
    with pytest.raises(ValueError, match="contiguous"):
        noise.draw(1, 2, 3, torch.empty(4, 3, dtype=kind).T)
    with pytest.raises(ValueError, match="contiguous"):
        noise.draw(1, 2, 3, torch.empty(1, 4, dtype=kind).expand(3, 4))
    with pytest.raises(ValueError, match="views resolved"):
        noise.draw(1, 2, 3, torch._neg_view(torch.empty(3, 4, dtype=kind)))
    if kind.is_complex:
        with pytest.raises(ValueError, match="views resolved"):
            noise.draw(1, 2, 3, torch.empty(3, 4, dtype=kind).conj())


@pytest.mark.parametrize("kind", [torch.complex64, torch.float32])
def test_draw_into_notifies_saved_tensor_version(device, kind):
    noise = Noisy(torch.zeros(4, dtype=kind, device=device))
    x = torch.arange(1, 5, dtype=torch.float32, device=device).to(kind)
    x.requires_grad_()
    loss = (
        (x.real.square() + x.imag.square()).sum()
        if kind.is_complex
        else x.square().sum()
    )
    into = x.detach()
    version = x._version
    expected = noise.draw(1, 2, 3)
    assert noise.draw(1, 2, 3, into) is into
    assert torch.equal(into, expected)
    assert x._version == version + 1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


@pytest.mark.parametrize("kind", [torch.complex64, torch.float32])
def test_draw_into_inference_mode_and_gradient_guards(device, kind):
    noise = Noisy(torch.zeros(4, dtype=kind, device=device))
    expected = noise.draw(1, 2, 3)
    with torch.inference_mode():
        into = torch.zeros(4, dtype=kind, device=device)
        assert noise.draw(1, 2, 3, into) is into
        assert torch.equal(into, expected)
    with pytest.raises(ValueError, match="outside inference mode"):
        noise.draw(2, 2, 3, into)
    assert torch.equal(into, expected)
    leaf = torch.zeros(4, dtype=kind, device=device, requires_grad=True)
    with pytest.raises(ValueError, match="without gradients"):
        noise.draw(1, 2, 3, leaf)
    assert torch.count_nonzero(leaf).item() == 0


@pytest.mark.parametrize("kind", [torch.complex64, torch.float32])
def test_draw_into_must_not_overlap_scale(device, kind):
    storage = torch.arange(1, 17, dtype=torch.float32, device=device)
    noise = Noisy(torch.zeros(4, dtype=kind, device=device), storage[:4])
    before = storage.clone()
    expected = noise.draw(1, 2, 3)

    def target(offset):
        if kind.is_complex:
            return torch.view_as_complex(storage[offset : offset + 8].view(4, 2))
        return storage[offset : offset + 4]

    for offset in (0, 2):
        with pytest.raises(ValueError, match="overlaps noise scale"):
            noise.draw(1, 2, 3, target(offset))
        assert torch.equal(storage, before)
    # Disjoint regions of the same allocation are fine.
    into = target(4)
    assert noise.draw(1, 2, 3, into) is into
    assert torch.equal(into, expected)
    assert torch.equal(storage[:4], before[:4])


@pytest.mark.parametrize("kind", [torch.complex64, torch.float32])
@pytest.mark.parametrize(
    "mode", [torch.enable_grad, torch.no_grad, torch.inference_mode]
)
def test_draw_into_rejects_forward_tangent(device, kind, mode):
    noise = Noisy(torch.zeros(4, dtype=kind, device=device))
    expected = noise.draw(1, 2, 3)
    fw = torch.autograd.forward_ad
    with fw.dual_level():
        primal = torch.full((4,), 5, dtype=kind, device=device)
        tangent = torch.full_like(primal, 3)
        dual = fw.make_dual(primal, tangent)
        version = primal._version
        with mode():
            with pytest.raises(ValueError, match="forward-mode tangent"):
                noise.draw(1, 2, 3, dual)
            assert torch.all(primal == 5)
            assert primal._version == version
            into = dual.detach()
            assert noise.draw(1, 2, 3, into) is into
            assert torch.equal(into, expected)
        assert torch.equal(fw.unpack_dual(dual).tangent, tangent)


@pytest.mark.parametrize("kind", [torch.complex64, torch.float32])
def test_draw_into_must_not_overlap_covariance_factor(device, kind):
    noise = Noisy(
        torch.zeros(2, 2, dtype=kind, device=device),
        coils=positive(2, real=not kind.is_complex),
    )
    storage = torch.zeros(16, dtype=torch.float32, device=device)
    storage[:8].copy_(noise._factor.flatten())
    noise._factor = storage[:8].view(2, 2, 2)
    before = storage.clone()
    expected = noise.draw(1, 2, 3)

    def target(offset):
        if kind.is_complex:
            return torch.view_as_complex(storage[offset : offset + 8].view(2, 2, 2))
        return storage[offset : offset + 4].view(2, 2)

    for offset in (0, 6):
        with pytest.raises(
            ValueError, match="overlaps noise scale or covariance factor"
        ):
            noise.draw(1, 2, 3, target(offset))
        assert torch.equal(storage, before)
    into = target(8)
    assert noise.draw(1, 2, 3, into) is into
    assert torch.equal(into, expected)
    assert torch.equal(storage[:8], before[:8])


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("scaled", [None, "all", "coils", "places"])
def test_the_factor_and_its_transpose(device, axis, scaled):
    """L written out is a factor of the covariance, and ``_back`` its transpose."""
    shape = (3, 4, 5)
    C = shape[axis]
    g = torch.Generator().manual_seed(2)
    by = {
        None: (),
        "all": shape,
        "coils": tuple(C if i == axis else 1 for i in range(3)),
        "places": tuple(1 if i == axis else n for i, n in enumerate(shape)),
    }[scaled]
    std = 0.2 + torch.rand(by, generator=g)
    noise = Noisy(
        torch.zeros(shape, dtype=torch.complex64, device=device), std, positive(C), axis
    )
    back = matrix(
        lambda v: noise._back(v.to(device)).cpu(),
        torch.zeros(shape, dtype=torch.complex64),
    )
    order = [axis, *(i for i in range(3) if i != axis)]
    want = written(
        [shape[i] for i in order], positive(C), std.expand(shape).permute(order)
    )
    where = torch.arange(120).reshape(*shape, 2).permute(*order, 3).flatten()
    assert off((back.mT @ back)[where][:, where], want) < 1e-6
    # The same L as the draws have: e = L z, so <g, e> = <L^T g, z> for z with L one.
    plain = Noisy(
        torch.zeros(shape, dtype=torch.complex64, device=device),
        1.0,
        torch.eye(C),
        axis,
    )
    e, z = noise.draw(0, 0, 0), plain.draw(0, 0, 0)
    v = torch.randn(shape, dtype=torch.complex64, generator=g).to(device)
    a, b = real(v) @ real(e), real(noise._back(v)) @ real(z)
    assert abs(a - b) < 1e-5 * real(v).norm() * real(e).norm()


# --- sums -----------------------------------------------------------------------------


@pytest.mark.parametrize("joint", [True, False])
def test_sums_of_draws_however_they_are_split(device, joint):
    g = torch.Generator().manual_seed(5)
    draws = [
        (
            100 + torch.randn(2, 11, 13, dtype=torch.complex64, generator=g).to(device),
            torch.randn(11, 13, generator=g).to(device) * 1e-3,
        )
        for _ in range(9)
    ]
    outputs = uncertainty._Outputs(draws[0], 2, joint)

    def summed(some, centred):
        sums = uncertainty._Moments(outputs, device, centred)
        for d in some:
            sums.add(d)
        return sums

    v = torch.stack(
        [torch.stack([outputs.view(d, i) for i in range(5)]) for d in draws]
    )
    v = v.double()
    for centred in (True, False):
        u = v - v.mean(0) if centred else v
        want = torch.stack([(u[:, i] * u[:, j]).sum(0) for i, j in outputs.pairs])
        freedom = 9 - centred
        for cuts in ((9,), (4, 5), (1, 0, 8), (0, 3, 3, 3)):
            at, whole = 0, summed((), centred)
            for n in cuts:
                whole.merge(summed(draws[at : at + n], centred))
                at += n
            assert whole.count == 9
            # Numbers of 100 with a spread of 1, in single precision.
            assert off(whole.maps(), want / freedom) < 1e-4
            if centred:
                assert off(whole.mean, v.mean(0)) < 1e-6


def test_more_outputs_than_one_call_takes(device):
    g = torch.Generator().manual_seed(6)
    draws = [(torch.randn(40, 9, generator=g).to(device),) for _ in range(4)]
    sums = uncertainty._Moments(uncertainty._Outputs(draws[0], 1, False), device, True)
    for d in draws:
        sums.add(d)
    want = torch.stack([d[0] for d in draws]).double().var(0)
    assert off(sums.maps(), want) < 1e-5


# --- linear programs, exactly ---------------------------------------------------------


def test_images_from_correlated_coils(device):
    """Variances and covariances of A^H y, all pairs of its parts, with unlike coils and
    a noise level that changes over k-space."""
    A, y = scan()
    std = 0.1 + torch.rand(7, 6, generator=torch.Generator().manual_seed(2))
    psi = positive(3)
    noise = Noisy(y, std, psi)

    def program(y):
        x = A.H(y)
        return x, 0.5 * x.real - 2 * x.imag

    J = matrix(program, y)
    whole = J @ written(y.shape, psi, std) @ J.mT
    x = whole[:84, :84].reshape(42, 2, 42, 2)
    v = torch.arange(42)
    error = 0.05
    found = covariance(program, noise, joint=True, error=error, seed=4)
    assert found.method == "probes" and found.draws == 200
    names = (0, "re"), (0, "im")
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            want = x[v, i, v, j]
            allowed = ((x[v, i, v, i] * x[v, j, v, j] + want**2) / 200).sqrt()
            z = (found.between(a, b).flatten().double() - want) / allowed
            # The voxels share few independent draws: 0.43 to 1.76 for 150 seeds.
            assert float(z.abs().max()) < 5 and 0.4 < float(z.square().mean()) < 1.9
    third = whole[84:, 84:].diagonal()
    assert off(found.std(1), third.sqrt()) < 0.08
    assert max(found.linearity) < 1e-4
    # Each voxel's block is a covariance: no eigenvalue below zero.
    M = torch.zeros(42, 3, 3)
    for m, (i, j) in zip(found.maps, found.pairs, strict=True):
        M[:, i, j] = M[:, j, i] = m.flatten()
    assert float(torch.linalg.eigvalsh(M).min()) > -1e-5 * float(M.max())


def test_probes_come_closer_as_one_over_the_root(device):
    A, y = scan()
    noise = Noisy(y, 0.3)
    J = matrix(A.H, y)
    want = (0.09 * (J @ J.mT)).diagonal().reshape(-1, 2)[:, 0].sqrt()
    for count in (20, 160):
        errors = [
            off(
                covariance(A.H, noise, probes=count, seed=s, check=False).std(
                    (0, "re")
                ),
                want,
            )
            for s in range(4)
        ]
        expected = 1 / math.sqrt(2 * count)
        assert 0.6 * expected < sum(errors) / 4 < 1.6 * expected


def test_the_mean_of_a_region_needs_its_neighbours(device):
    """One gradient for each number, with what voxels have in common, and against the
    sum of their variances, which leaves that out."""
    # The centre of k-space alone and smooth maps: neighbours have most of it in common.
    maps = (
        torch.linspace(0.5, 1.5, 42).reshape(7, 6)
        * torch.tensor([1, 1j, -0.5])[:, None, None]
    )
    mask = torch.zeros(7, 6)
    mask[2:5, 1:5] = 1
    A = mr.Sense(maps, mask=mask)
    y = A(torch.ones(7, 6, dtype=torch.complex64))
    psi = positive(3)
    noise = Noisy(y, 0.2, psi)
    region = torch.zeros(7, 6)
    region[1:4, 2:5] = 1 / 9

    def program(y):
        x = mr.cg(A.N, A.H(y), lam=0.5, iters=60, tol=1e-7)
        return (region * x.real).sum(), (region * x.imag).sum(), (region * x).sum()

    J = matrix(program, y)
    want = J @ written(y.shape, psi, 0.2) @ J.mT
    found = covariance(program, noise, joint=True)
    assert found.method == "gradients" and found.draws == 0 and found.error == 0
    whole = torch.zeros(4, 4, dtype=torch.float64)
    for m, (i, j) in zip(found.maps, found.pairs, strict=True):
        whole[i, j] = whole[j, i] = float(m)
    assert off(whole, want) < 1e-4
    K = matrix(lambda y: mr.cg(A.N, A.H(y), lam=0.5, iters=60, tol=1e-7), y)
    each = (K @ written(y.shape, psi, 0.2) @ K.mT).diagonal().reshape(-1, 2)[:, 0]
    alone = float((region.flatten() ** 2 * each).sum())
    assert abs(alone / float(want[0, 0]) - 1) > 0.5


def test_cg_against_its_closed_form(device):
    """K^-1 A^H C A K^-1 with K = A^H A + lam."""
    A, y = scan()
    B = matrix(A.H, y)
    N = matrix(A.N, torch.zeros(7, 6, dtype=torch.complex64))
    K = N + 0.5 * torch.eye(84, dtype=torch.float64)
    J = torch.linalg.solve(K, B)
    want = 0.04 * (J @ J.mT)
    found = covariance(
        lambda y: mr.cg(A.N, A.H(y), lam=0.5, iters=60, tol=1e-7).flatten(),
        Noisy(y, 0.2),
        space=1,
        probes=400,
    )
    z = found.maps.flatten().double() / want.diagonal().reshape(-1, 2).mT.flatten() - 1
    assert float(z.abs().max()) < 5 * math.sqrt(2 / 400)


# --- one source or two ----------------------------------------------------------------


def test_what_shares_its_noise_is_counted_together(device):
    """a = 2 s and b = 3 s: 3 a less 2 b has no noise.  With two sources
    of the same size it has, and the variances of a and b alone cannot tell them apart.
    """
    s = Noisy(torch.ones(4, 5), 0.1)

    def shared(s):
        a, b = 2 * s, 3 * s
        return a, b, 3 * a - 2 * b

    for method in ("probes", "gradients"):
        one = covariance(shared, s, joint=True, method=method, probes=50)
        assert off(one.between(0, 1), 1.5 * one.variance(0)) < 1e-5
        assert float(one.std(2).max()) < 1e-6
        assert torch.allclose(one.correlation(0, 1), torch.ones(4, 5), atol=1e-5)

    def apart(s, t):
        a, b = 2 * s, 3 * t
        return a, b, 3 * a - 2 * b

    two = covariance(apart, s, Noisy(torch.ones(4, 5), 0.1), joint=True)
    assert two.method == "gradients"
    assert torch.allclose(two.variance(0), one.variance(0).mean(), rtol=0.5)
    assert torch.allclose(two.between(0, 1), torch.zeros(4, 5), atol=1e-9)
    assert torch.allclose(two.variance(2), torch.full((4, 5), 0.72), rtol=1e-5)


def test_maps_from_the_same_data(device):
    """The image divided by a map made of the same samples, joint and conditional."""
    g = torch.Generator().manual_seed(8)
    y = torch.randn(4, 6, 5, dtype=torch.complex64, generator=g) + 6
    noise = Noisy(y, 0.05)

    def together(y):
        whole = y.abs().square().sum(0).sqrt()
        return ((y / whole).conj() * y).sum(0).real

    kept = (y / y.abs().square().sum(0).sqrt()).conj()

    def fixed(y):
        return (kept * y).sum(0).real

    # The root of the sum of squares has the noise of one coil, fixed weights as well.
    for program in (together, fixed):
        found = covariance(program, noise)
        assert found.method == "gradients"
        assert torch.allclose(found.std(0), torch.full((6, 5), 0.05), rtol=1e-4)
    # With an own source for the maps the two noises no longer cancel in part.
    two = covariance(
        lambda c, y: ((c / c.abs().square().sum(0).sqrt()).conj() * y).sum(0).real,
        noise,
        noise,
    )
    assert torch.allclose(two.std(0), torch.full((6, 5), 0.05), rtol=1e-4)


# --- solvers and fits -----------------------------------------------------------------

TIMES = torch.arange(1, 7) * 0.02


def decays(seed=3, n=(6, 5)):
    g = torch.Generator().manual_seed(seed)
    rate = 1 + 2 * torch.rand(n, generator=g)
    size = (1 + torch.rand(n, generator=g)) * torch.exp(2j * torch.rand(n, generator=g))
    return size * torch.exp(-TIMES[:, None, None] * 10 * rate), rate, size


MODEL = mr.SignalModel(lambda p: torch.exp(-TIMES.to(p.device) * 10 * p[..., :1]))


def fitted(images, start):
    x, a = mr.varpro(MODEL, images, start[..., None], iters=40)
    return x[..., 0], a


def test_a_fit_voxel_by_voxel(device):
    """The information matrix of the fit of a noiseless signal, inverted: there the
    least squares fit has the covariance of the Cramer-Rao bound."""
    images, rate, size = decays()
    found = covariance(lambda y: fitted(y, rate), Noisy(images, 0.01), joint=True)
    assert found.method == "gradients"
    t = TIMES.double()[:, None, None] * 10
    s = torch.exp(-t * rate)
    columns = torch.stack([-t * s * size, s + 0j, 1j * s], -1)  # rate, Re a, Im a
    info = torch.einsum("t...i,t...j->...ij", columns.conj(), columns).real
    want = 1e-4 * torch.linalg.inv(info)
    for m, (i, j) in zip(found.maps, found.pairs, strict=True):
        size_of = (want[..., i, i] * want[..., j, j]).sqrt()
        assert float(((m - want[..., i, j]) / size_of).abs().max()) < 2e-3
    assert max(found.linearity) < 0.1
    again = covariance(
        lambda y: fitted(y, rate),
        Noisy(images, 0.01),
        joint=True,
        method="probes",
        probes=300,
    )
    assert off(again.std(0), found.std(0)) < 0.08


def series_program(A, rate, solve):
    def program(y):
        images = torch.stack([solve(A, v) for v in y])
        rates, size = fitted(images, rate)
        return rates, size.abs()

    return program


def fista(A, y):
    # Made anew, so that its random shifts are the same in every run.
    W = mr.priors.Wavelet((-2, -1), 2e-3)
    return mr.fista(A.N, A.H(y), W, iters=200)


def admm(A, y):
    TV = mr.priors.TotalVariation((-2, -1), 2e-3)
    return mr.admm(A.N, A.H(y), TV, iters=200)


def cg(A, y):
    return mr.cg(A.N, A.H(y), lam=1e-2, iters=80, tol=1e-7)


@pytest.mark.parametrize("solve", [cg, admm, fista])
def test_reconstruction_and_fit(device, solve):
    """The derivative against finite differences, and its covariance against repeats."""
    images, rate, _ = decays(n=(8, 8))
    g = torch.Generator().manual_seed(1)
    maps = torch.randn(4, 8, 8, dtype=torch.complex64, generator=g)
    A = mr.Sense(maps, mask=(torch.rand(8, 8, generator=g) < 0.8).float())
    y = torch.stack([A(v) for v in images])
    psi = positive(4)
    noise = Noisy(y, 0.003, psi, axis=1)
    program = series_program(A, rate, solve)
    found = covariance(program, noise, joint=True, probes=200)
    assert found.method == "probes" and max(found.linearity) < 0.2
    runs = replicas(program, noise, joint=True, count=200)
    # Two estimates of the same, each with its own draws.
    for name in (0, 1):
        ratio = (found.std(name) / runs.std(name)).log()
        assert abs(float(ratio.mean())) < 0.05
        assert float(ratio.std()) < 0.1
    apart = found.correlation(0, 1) - runs.correlation(0, 1)
    assert float(apart.abs().mean()) < 0.1


def test_gauss_newton_on_the_samples(device):
    """Maps straight from k-space, with data that the model explains."""
    images, rate, size = decays()
    g = torch.Generator().manual_seed(1)
    maps = torch.randn(4, 6, 5, dtype=torch.complex64, generator=g)
    whole = mr.Sense(maps, mask=torch.ones(6, 5))
    y = torch.stack([whole(v) for v in images])
    t = TIMES
    F = mr.SignalModel(lambda p: p[..., :1] * torch.exp(-t * 10 * p[..., 1:].real))
    start = torch.stack([size, rate + 0j], -1).to(torch.complex64)

    def program(y):
        x = torch.stack([mr.cg(whole.N, whole.H(v), iters=60, tol=1e-7) for v in y])
        p = mr.gauss_newton(F, x, start, iters=20, cg_iters=30)
        return p[..., 1].real

    found = covariance(program, Noisy(y, 0.003), probes=150)
    runs = replicas(program, Noisy(y, 0.003), count=150)
    assert max(found.linearity) < 0.1
    assert abs(float((found.std(0) / runs.std(0)).log().mean())) < 0.06


def smooth_scan(n=(16, 16)):
    y, x = torch.meshgrid(*(torch.linspace(-1, 1, m) for m in n), indexing="ij")
    corners = [(a, b) for a in (-1, 1) for b in (-1, 1)]
    maps = [torch.exp(-((y - a) ** 2) - (x - b) ** 2 + 1j * a * x) for a, b in corners]
    mask = (torch.rand(n, generator=torch.Generator().manual_seed(0)) < 0.7).float()
    A = mr.Sense(torch.stack(maps).to(torch.complex64), mask=mask)
    # Nowhere zero: where a prior has made an image flat there is no derivative.
    return A, A((1 + 0.5 * x) * torch.exp(1j * y) + 0j)


L1 = mr.priors.L1(2e-3)
TV = mr.priors.TotalVariation((-2, -1), 2e-3)


@pytest.mark.parametrize(
    "solve, most",
    [
        (lambda A, y: mr.cg(A.N, A.H(y), lam=0.01, iters=60), 0.01),
        # Not converged: the derivative is that of the solution, not of five steps.
        (lambda A, y: mr.cg(A.N, A.H(y), lam=0.001, iters=2), 1.0),
        (lambda A, y: mr.fista(A.N, A.H(y), L1, iters=200), 0.02),
        (lambda A, y: mr.admm(A.N, A.H(y), TV, iters=300), 0.1),
        (lambda A, y: mr.admm(A.N, A.H(y), [TV, L1], iters=300), 0.1),
    ],
    ids=["cg", "cg cut short", "fista", "admm", "admm, two priors"],
)
def test_linearity_of_each_solver(solve, most):
    A, y = smooth_scan()
    a, b = covariance(lambda y: solve(A, y), Noisy(y, 1e-4), probes=10).linearity
    if most == 1:
        assert min(a, b) > 0.05
    else:
        assert max(a, b) < most


def small_network():
    torch.manual_seed(0)
    first, last = (torch.nn.Conv2d(2, 2, 3, padding=1) for _ in range(2))
    net = torch.nn.Sequential(first, torch.nn.SiLU(), last)
    return mr.Denoiser(net, patch=16, spatial=2, dtype=None, device="cpu")


P = mr.priors
AXES = (-2, -1)
STEPS = {
    "ist": lambda: mr.ISTBlock(L1),
    "fista": lambda: mr.FISTABlock(L1),
    "clamped": lambda: mr.ISTBlock(P.NonNegative()),
    "wavelet": lambda: mr.ISTBlock(P.Wavelet(AXES, 2e-3)),
    "wavelet, two filters": lambda: mr.ISTBlock(P.Wavelet(AXES, 2e-3, family="cdf44")),
    "low rank": lambda: mr.ISTBlock(P.LocallyLowRank(AXES, 2e-2, block=4)),
    "admm": lambda: mr.ADMMBlock(TV),
    "admm, two priors": lambda: mr.ADMMBlock([TV, L1]),
    "admm, wavelet": lambda: mr.ADMMBlock(P.Wavelet(AXES, 2e-3)),
    "admm, variation": lambda: mr.ADMMBlock(P.TotalGeneralizedVariation(AXES, 2e-3)),
    "primal dual": lambda: mr.PRIDUBlock(TV),
    "network": lambda: mr.ISTBlock(P.ImplicitPrior(small_network())),
    "primal dual, variation": lambda: mr.PRIDUBlock(
        P.TotalGeneralizedVariation(AXES, 2e-3)
    ),
}


def off_transpose(program, y) -> float:
    """How far ``<w, J v>`` is from ``<J^T w, v>``, relative to the two."""
    torch.manual_seed(1)
    s = uncertainty._Sensitivity(program, [Noisy(y)])
    v, w = torch.randn_like(y), torch.randn_like(s.made[0])
    for _ in range(2):  # the second reads what the first has left
        (there,) = s.forth([v])
    (back,) = s.back([w])
    a, b = (
        torch.vdot(p.flatten(), q.flatten()).real for p, q in ((w, there), (back, v))
    )
    return float((a - b).abs() / (w.norm() * there.norm()))


@pytest.mark.parametrize("block", STEPS)
def test_the_derivative_of_steps_is_that_of_their_gradient(block):
    A, y = smooth_scan()

    def program(y):
        return mr.Unrolled([STEPS[block]() for _ in range(4)])(A.N, A.H(y))

    # The solves of ADMM stop early: their gradient is that of the solution.
    assert off_transpose(program, y) < (1e-3 if "admm" in block else 1e-6)


def test_a_step_whose_first_array_nobody_reads():
    A, y = smooth_scan()
    block = mr.ADMMBlock(TV)

    def program(y):
        state = block(block.start(A.N, A.H(y)), A.N)
        return next(t for t in _tensors(state, ["w"]))

    assert off_transpose(program, y) < 1e-3


def test_a_step_that_gives_only_what_the_threshold_took():
    """The shrunk array itself reaches no output."""
    A, _ = smooth_scan()
    torch.manual_seed(0)
    v = torch.randn(16, 16, dtype=torch.complex64)

    def program(v):
        t = _tape.tape(A.N, v, {}, (v,))
        assert isinstance(t, _tape.Native)
        _, dual = t.split(P.L1(0.7), t.sum((2.0, v)), 1.0)
        return t.finish(dual)

    assert off_transpose(program, v) < 1e-6


@pytest.mark.parametrize("anderson", [0, 4])
@pytest.mark.parametrize("block", ["ist", "admm", "primal dual"])
def test_the_derivative_of_a_fixed_point_is_that_of_its_gradient(block, anderson):
    A, y = smooth_scan()

    def program(y):
        how = {"iters": 600, "tol": 1e-6, "anderson": anderson}
        return mr.FixedPoint(STEPS[block](), **how)(A.N, A.H(y))

    assert off_transpose(program, y) < 1e-4


@pytest.mark.parametrize("steps", ["unrolled", "fixed point"])
def test_the_derivative_of_steps_in_parts(steps, monkeypatch):
    """Where a few places of the readout are solved after others."""
    monkeypatch.setenv("MRLANG_PLACES", "0")
    torch.manual_seed(0)
    shape, made = (18, 24, 20), []
    maps = torch.randn(3, *shape, dtype=torch.complex64)
    maps /= torch.linalg.vector_norm(maps, dim=0)
    mask = (torch.rand(shape[1:]) < 0.6).float().expand(shape)
    A = mr.Sense(maps, mask=mask)
    b = A.H(A(torch.randn(shape, dtype=torch.complex64)))

    def program(b):
        block = mr.ISTBlock(P.L1(2e-2))
        if steps == "unrolled":
            return mr.Unrolled([block] * 4)(A.N, b)
        return mr.FixedPoint(block, iters=600, tol=1e-6)(A.N, b)

    monkeypatch.setattr(
        _parts.Parts,
        "push",
        lambda *how, run=_parts.Parts.push: made.append(1) or run(*how),
    )
    whole = uncertainty._Sensitivity(program, [Noisy(b)]).forth([b])[0]
    assert not made
    monkeypatch.setenv("MRLANG_PLACES", "7")
    parts = uncertainty._Sensitivity(program, [Noisy(b)]).forth([b])[0]
    assert made
    torch.testing.assert_close(parts, whole, rtol=1e-3, atol=1e-3)
    assert off_transpose(program, b) < 1e-4


def test_a_learned_step_size_needs_no_derivative_of_its_own():
    """A network in training has numbers that a gradient is asked for, and that the
    noise does not change."""
    A, y = smooth_scan()
    weight = torch.tensor(2e-3, requires_grad=True)

    def program(y):
        blocks = [mr.ISTBlock(P.L1(weight)) for _ in range(4)]
        return mr.Unrolled(blocks)(A.N, A.H(y))

    assert off_transpose(program, y) < 1e-6
    with pytest.raises(NotImplementedError, match="learned"):
        covariance(
            lambda w: mr.Unrolled([mr.ISTBlock(P.L1(w[0, 0]))])(A.N, A.H(y)),
            Noisy(torch.full((1, 1), 2e-3), 1e-4),
            method="probes",
        )


@pytest.mark.parametrize("block", ["unrolled", "fixed point", "primal dual"])
def test_maps_of_steps_agree_with_repeats(block):
    A, y = smooth_scan()

    def program(y):
        if block == "unrolled":
            return mr.Unrolled([mr.ISTBlock(L1) for _ in range(5)])(A.N, A.H(y))
        if block == "fixed point":
            return mr.FixedPoint(mr.ISTBlock(L1))(A.N, A.H(y))
        return mr.pridu(A.N, A.H(y), TV, iters=100)

    found = covariance(program, Noisy(y, 1e-3), probes=300)
    runs = replicas(program, Noisy(y, 1e-3), count=300)
    assert found.method == "probes" and max(found.linearity) < 0.3
    for part in ("re", "im"):
        ratio = found.std((0, part)) / runs.std((0, part))
        assert abs(float(ratio.mean()) - 1) < 0.03
        # Each of the two is off by 1 / sqrt(2 * 300) of itself.
        assert float((ratio - 1).abs().max()) < 6 * math.sqrt(2 / 600)


JOINT = {
    "plain": lambda F, y, x0: mr.gauss_newton(F, y, x0, iters=10, cg_iters=30),
    "regularised": lambda F, y, x0: mr.irgnm(F, y, x0, x0, cg_iters=30, **WEIGHTS),
    "sparse": lambda F, y, x0: mr.irgnm(
        F, y, x0, prior=P.L1(1.0), cg_iters=100, **WEIGHTS
    ),
}
WEIGHTS = {"iters": 10, "alpha_min": 1e-3, "redu": 3.0}


@pytest.mark.parametrize("solve", JOINT)
def test_a_joint_reconstruction_and_fit(solve):
    """Maps of a rate and of the magnetisation straight from the samples of all
    echoes, by one nonlinear solve."""
    n = 12
    y, x = torch.meshgrid(*(torch.linspace(-1, 1, n),) * 2, indexing="ij")
    corners = [(a, b) for a in (-1, 1) for b in (-1, 1)]
    maps = [torch.exp(-((y - a) ** 2) - (x - b) ** 2 + 1j * a * x) for a, b in corners]
    g = torch.Generator().manual_seed(0)
    mask = (torch.rand(8, n, n, generator=g) < 0.7).float()
    E = mr.Sense(torch.stack(maps).to(torch.complex64), (8, n, n), mask=mask)
    TE = torch.linspace(5e-3, 60e-3, 8)
    how = {"field": False, "fat": None, "scale": {"R2": 20.0}}
    M = mr.MultiEcho(TE, (n, n), **how)
    data = (E @ M)(M.initial(R2=25.0 + 8 * x, water=1 + 0.3 * y))
    start = M.initial(R2=20.0, water=0.9)

    def program(y):
        rate, water = JOINT[solve](E @ M, y, start)
        return rate.real, water.real

    noise = Noisy(data, 3e-3)
    found = covariance(program, noise, joint=True, probes=100)
    runs = replicas(program, noise, joint=True, count=100)
    assert max(found.linearity) < 0.1
    for name in (0, 1):
        ratio = (found.std(name) / runs.std(name)).log()
        assert abs(float(ratio.mean())) < 0.05
        assert float(ratio.std()) < 0.15
    # The two are tied by the fit: more signal is a faster decay.
    tied = found.correlation(0, 1).mean(), runs.correlation(0, 1).mean()
    assert min(tied) > 0.3 and abs(float(tied[0] - tied[1])) < 0.05


# --- calibration ----------------------------------------------------------------------

# To the end of the fit, whose derivative is that of its last step.
WHOLE_FIT = {"iters": 32, "alpha_min": 1e-2, "cg_tol": 1e-2}


def calibrated():
    """An image from every second line, with coils found in the middle ones."""
    n, sizes = 32, torch.linspace(-1, 1, 32)
    y, x = torch.meshgrid(sizes, sizes, indexing="ij")
    angles = torch.arange(6)[:, None, None] * math.pi / 3
    maps = torch.exp(-((y - angles.sin()) ** 2) - (x - angles.cos()) ** 2 + 1j * angles)
    maps = (maps / torch.linalg.vector_norm(maps, dim=0)).to(torch.complex64)
    middle, lines = torch.zeros(n, n), torch.zeros(n, n)
    middle[n // 2 - 8 : n // 2 + 8] = lines[::2] = 1
    image = 1 + 0.3 * x + 0j
    scan, first = (mr.Sense(maps, mask=m)(image) for m in (lines, middle))
    torch.manual_seed(0)

    def program(y, calibration):
        fit = tools.nlinv(calibration, (n, n), mask=middle, size=16, **WHOLE_FIT)
        A = mr.Sense(fit.coils(), mask=lines)
        return mr.cg(A.N, A.H(y), lam=1e-3, iters=40, tol=1e-6).abs()

    return program, scan, first + Noisy(first, 0.02).draw(3, 0, 0)


def test_coils_kept_as_kernels_pass_a_gradient_on():
    """As the same maps written out do."""
    program, _, first = calibrated()
    image = torch.randn(32, 32, dtype=torch.complex64)

    def gradient(kept):
        k = first.clone().requires_grad_()
        fit = tools.nlinv(k, (32, 32), size=16, iters=3)
        maps = fit.coils() if kept == "kernels" else fit.maps()
        return torch.autograd.grad(mr.Sense(maps)(image).abs().square().sum(), k)[0]

    kernels, maps = gradient("kernels"), gradient("maps")
    assert maps.abs().max() > 0
    assert float((kernels - maps).norm() / maps.norm()) < 1e-3


def test_the_noise_of_a_calibration_scan():
    """One with ten times the noise of the scan, which then counts.  The derivative of
    a Gauss-Newton step leaves the curvature of the model out: 6 % low here."""
    program, scan, first = calibrated()
    y, k = Noisy(scan, 0.002), Noisy(first, 0.02)
    found = covariance(program, y, k, probes=100)
    runs = replicas(program, y, k, count=100)
    held = covariance(lambda y: program(y, first), y, probes=100)
    assert max(found.linearity) < 0.25

    def size(c):
        return float(c.variance(0).mean().sqrt())

    assert abs(size(found) / size(runs) - 1) < 0.12
    assert size(held) < 0.75 * size(found)


def test_two_scans_share_the_noise_of_their_coils():
    """It goes along in both images, and leaves their ratio."""
    program, scan, first = calibrated()
    sources = Noisy(scan, 0.002), Noisy(0.6 * scan, 0.002), Noisy(first, 0.02)

    def both(one, two, k):
        a, b = program(one, k), program(two, k)
        return a, b, (a / b).log()

    found = covariance(both, *sources, probes=100, joint=True, seed=1)
    runs = replicas(both, *sources, count=40, joint=True, seed=2)
    held = covariance(lambda *y: both(*y, first)[2], *sources[:2], probes=100, seed=1)

    def tied(c):
        return float((c.between(0, 1) / (c.std(0) * c.std(1))).median())

    assert tied(runs) > 0.2
    assert tied(found) == pytest.approx(tied(runs), abs=0.07)
    ratio = found.std(2) / runs.std(2)
    assert float(ratio.median()) == pytest.approx(1, abs=0.08)
    ratio = found.std(2) / held.std(0)
    assert float(ratio.median()) == pytest.approx(1, abs=0.03)


@pytest.mark.parametrize("fit", ["gauss_newton", "irgnm"])
def test_noise_of_a_calibration_that_the_data_share(device, fit):
    """``a x = y`` and ``x = 0`` with a pull of 2 to 1/2, at a = 2 and y = 3 with one
    noise in both: 2/7 of it through the data and -1/7 through ``a``, which turns the
    direction in which a misfit is left.  (Issue 151, the reference by GPT.)"""

    def program(noise):
        a = 2 + noise
        model = mr.SignalModel(lambda x: torch.stack([a * x[..., 0], x[..., 0]], -1))
        y = torch.stack([3 + noise, 0 * noise]).to(torch.complex64)
        start = torch.full((*noise.shape, 1), 0.5, device=device)
        if fit == "gauss_newton":
            return mr.gauss_newton(model, y, start, lam=2.0)
        return mr.irgnm(model, y, start, start, alpha=2.0, alpha_min=2.0)

    noise = Noisy(torch.zeros(4, 4, device=device), 0.01)
    found = covariance(program, noise, probes=200)
    assert float(found.std(0).mean()) == pytest.approx(0.01 / 7, rel=0.05)


# --- the derivative that is used again ------------------------------------------------


def test_one_run_serves_every_probe(device):
    A, y = scan()
    runs = []

    def program(y):
        runs.append(1)
        return mr.cg(A.N, A.H(y), lam=0.1)

    covariance(program, Noisy(y, 0.1), probes=20, check=False)
    assert len(runs) == 1
    covariance(program, Noisy(y, 0.1), probes=20)
    assert len(runs) == 4


@pytest.fixture
def double():
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize("way", ["gradients", "probes", "replicas"])
def test_numbers_with_double_precision_as_pytorchs_default(device, double, way):
    """The data stay in single precision, and so do the sums that C++ makes."""
    a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32, device=device)
    y = Noisy(torch.ones(50, 3, dtype=torch.float32, device=device), 0.1)

    def program(y):
        return a * y, 2 * y

    if way == "replicas":
        found = replicas(program, y, count=100, joint=True, seed=1)
    else:
        found = covariance(program, y, joint=True, method=way, probes=100, seed=1)
        assert max(found.linearity) < 1e-5
    assert found.maps.dtype == torch.float32
    std = found.std(0).mean(0).cpu() / 0.1
    assert std.tolist() == pytest.approx([1, 2, 3], rel=0.05)
    assert found.correlation(0, 1).cpu().numpy() == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize("run", [covariance, replicas])
def test_one_image_in_memory_at_a_time(device, monkeypatch, run):
    A, y = scan()
    seen, add = [], uncertainty._Moments.add

    def watched(self, made):
        assert not any(r() is not None for r in seen)
        seen.extend(weakref.ref(t) for t in made)
        add(self, made)

    monkeypatch.setattr(uncertainty._Moments, "add", watched)
    how = {"probes": 6} if run is covariance else {"count": 6}
    run(A.H, Noisy(y, 0.1), **how)
    assert len(seen) == 6


def most_held(run, path) -> int:
    """Bytes that PyTorch hands out at once during ``run()``, by its own count."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as seen:
        run()
    seen.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    events = [e for e in events if e.get("name") == "[memory]"]
    events.sort(key=lambda e: e["ts"])
    now, first = [e["args"]["Total Allocated"] for e in events], events[0]["args"]
    return max(now) - (first["Total Allocated"] - first["Bytes"])


def test_draws_hold_the_data_once(tmp_path):
    """As much as repeats do, the check at the end included."""
    g = torch.Generator().manual_seed(0)
    maps = torch.randn(8, 1, 128, 128, dtype=torch.complex64, generator=g)
    A = mr.Sense(maps[:, 0], (6, 128, 128), mask=torch.ones(128, 128))
    y = Noisy(A(torch.ones(6, 128, 128, dtype=torch.complex64)), 0.01)

    def program(y):
        return mr.cg(A.N, A.H(y), lam=0.1, iters=5).abs().sum(0)

    program(y.data)  # what an operator keeps
    path = tmp_path / "trace.json"
    repeats = most_held(lambda: replicas(program, y, count=3), path)
    draws = most_held(lambda: covariance(program, y, probes=3, method="probes"), path)
    mean = most_held(lambda: covariance(lambda y: program(y).mean(), y), path)
    size = y.data.nbytes
    assert repeats < 2 * size and draws < 2 * size
    assert mean < 3 * size  # a gradient, and its product with the noise's factor


# --- what it refuses ------------------------------------------------------------------


class Deep(torch.autograd.Function):
    """``x``, with ``count`` backward passes within each other on the way back.  From 60
    on PyTorch runs them in another thread, as it does all that lies on a card."""

    @staticmethod
    def forward(ctx, x, count):
        ctx.count = count
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        if not ctx.count:
            Deep.seen.append((threading.get_ident(), Deep.setting()))
        else:
            with torch.enable_grad():
                x = torch.ones(1, requires_grad=True)
                Deep.apply(x, ctx.count - 1).sum().backward()
        return g, None


def test_settings_reach_backward_passes_in_other_threads():
    """What a program's derivative is recorded with, and the memory it may take."""
    from mrlang._autograd import _TRANSPOSING, transposing
    from mrlang._stream import _SETTINGS

    Deep.seen, Deep.setting = [], lambda: (_TRANSPOSING.get(), _SETTINGS.get().budget)
    before = Deep.setting()
    x = torch.ones(1, requires_grad=True)
    with transposing(), mr.memory(budget="100MiB"):
        Deep.apply(x, 100).sum().backward()
    Deep.apply(x, 100).sum().backward()
    (one, inside), (_, after) = Deep.seen
    assert one != threading.get_ident()
    assert inside == (True, 100 * 2**20) and after == before == Deep.setting()


def test_a_source_without_a_derivative_is_named(device):
    y = Noisy(torch.ones(3, 4))
    with pytest.raises(ValueError, match="source 1"):
        covariance(lambda a, b: a + b.detach(), y, y)
    with pytest.raises(ValueError, match="no output"):
        covariance(lambda a: a.detach(), y)


def test_a_branch_that_was_cut_shows_in_linearity(device):
    y = Noisy(torch.ones(3, 4), 0.1)
    with pytest.warns(UserWarning, match="not that of the program"):
        found = covariance(lambda a: a + a.detach(), y)
    assert max(found.linearity) > 0.5 and max(found.derivative) > 0.5
    found = covariance(lambda a: a + a, y)
    assert max(found.linearity) < 1e-5 and found.derivative is None


@pytest.mark.parametrize("part", [lambda a: a, lambda a: a.view(4, 3), lambda a: a[1:]])
def test_a_program_that_returns_its_data(device, part):
    """The run with the draw taken away writes where the other one's data were."""
    y = Noisy(torch.ones(3, 4, device=device), 0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = covariance(part, y)
    assert max(found.linearity) < 1e-5
    with pytest.raises(ValueError, match="derivative is zero"):
        covariance(lambda a: (a.sum(), part(a).detach()), y, space=0)
    with pytest.warns(UserWarning, match="not that of the program"):
        half = covariance(lambda a: part(a) + part(a).detach(), y, probes=100)
    assert half.linearity[0] == pytest.approx(1, abs=0.6)
    assert half.derivative[0] == pytest.approx(half.linearity[0], rel=1e-3)


def test_a_program_that_bends_the_same_way_on_both_sides(device):
    """The difference of the two runs does not see it."""

    def program(a):
        return a * a, 2 + 0 * a

    y = Noisy(torch.zeros(300, device=device), 0.1)
    with pytest.raises(ValueError, match=r"output \(0,\) changes with the noise"):
        covariance(program, y)
    for at, low, high in ((0.05, 1, 3), (0.5, 0.1, 0.3), (50, 0, 0.01)):
        y = Noisy(torch.full((300,), float(at), device=device), 0.1)
        found = covariance(program, y).linearity
        assert low <= found[0] < high and found[1] == 0


def test_a_solver_that_stops_early_is_told_from_noise_that_is_too_large():
    """Both are far from linear.  Eight times less noise repairs one of them."""
    A, y = smooth_scan()

    def early(y):
        return mr.cg(A.N, A.H(y), lam=0.001, iters=2)

    with pytest.warns(UserWarning, match="stops before its end"):
        found = covariance(early, Noisy(y, 1e-3), probes=10)
    assert min(found.derivative) > 0.8 * min(found.linearity)

    def bent(y):
        return mr.cg(A.N, A.H(y), lam=0.001, iters=60).abs().pow(3)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = covariance(bent, Noisy(y, 0.3), probes=10)
        exact = covariance(bent, Noisy(y, 1e-3), probes=10)
    assert found.linearity[0] > 0.1 and found.derivative[0] < 0.05
    assert exact.linearity[0] < 0.05


@pytest.mark.parametrize("n", [1, 2, 3, 6, 7, 20, 21, 300])
def test_sets_that_tell_every_two_voxels_apart(n):
    sets = list(uncertainty._apart((n,), uncertainty._sets(n), "cpu"))
    has = torch.stack(sets).float()
    first_not_second = has.T @ (1 - has)
    assert bool((first_not_second + torch.eye(n) > 0).all())


@pytest.mark.parametrize("n", [2, 4096])
def test_one_coupling_among_voxels_is_seen(device, n):
    """Whatever the seed: a gradient for all voxels at once would give their variances
    as 1 and 4 where they are 2 and 1."""

    def program(a):
        first, rest = a.split([1, n - 1])
        return torch.cat([first + rest[:1], rest])

    y = Noisy(torch.ones(n), 1.0)
    J = uncertainty._Sensitivity(program, [y])
    outputs = uncertainty._Outputs(J.made, None, False)
    for seed in range(200):
        assert not uncertainty._local(J, [y], outputs, seed, 99)
    apart = uncertainty._Sensitivity(lambda a: a.exp(), [y])
    for seed in range(20):
        assert uncertainty._local(apart, [y], outputs, seed, 99)
    with pytest.raises(ValueError, match="their"):
        covariance(program, y, method="gradients")


@pytest.mark.parametrize("names", [[(0,), (1,)], [(0, "re"), (0, "im")]])
def test_correlation_keeps_undefined_voxels(names):
    finite = [
        (1.0, 4.0, 2.0),
        (1.0, 4.0, -2.0),
        (1.0, 4.0, 0.0),
        (1.0, 4.0, 1.0),
        (0.0, 4.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
    ]
    nonfinite = [math.nan, math.inf, -math.inf]
    invalid = [
        (va, vb, c)
        for va in [0.0, 1.0, *nonfinite]
        for vb in [0.0, 4.0, *nonfinite]
        for c in [0.0, 1.0, *nonfinite]
        if not all(map(math.isfinite, (va, vb, c)))
    ]
    va, vb, cross = torch.tensor(finite + invalid, dtype=torch.float32).T
    found = uncertainty.Covariance(
        (),
        names,
        [(0, 0), (0, 1), (1, 1)],
        torch.stack((va, cross, vb)),
        "replicas",
        20,
        0.1,
    )
    expected = torch.tensor(
        [1.0, -1.0, 0.0, 0.5, 0.0, 0.0, 0.0] + [math.nan] * len(invalid),
        dtype=torch.float32,
    )
    for a, b in [names, names[::-1]]:
        torch.testing.assert_close(found.correlation(a, b), expected, equal_nan=True)


def test_a_run_that_fails_is_said(device):
    """In its voxels alone, and none is left out."""
    y = Noisy(torch.tensor([[1.0, 0.0], [1.0, 1.0]]), 0.1)
    with pytest.warns(UserWarning, match="1 of 4 voxels"):
        found = replicas(lambda a: a.sqrt(), y, count=20)
    assert found.std(0).isfinite().tolist() == [[True, False], [True, True]]
    assert found.correlation(0, 0).isfinite().tolist() == [[True, False], [True, True]]
    with pytest.warns(UserWarning, match="1 of 4 voxels"):
        covariance(lambda a: a.sqrt(), y, check=False)


@pytest.mark.parametrize("way", ["gradients", "probes"])
def test_the_best_atom_of_a_dictionary(way):
    """It has no derivative, alone or beside what has one.  The fit that starts at it
    does, and gives the noise that repeats find."""
    t = torch.linspace(0.01, 0.1, 8)
    rates = torch.arange(5, 60, 5.0)
    atoms = mr.Dictionary(torch.exp(-t * rates[:, None]), rates[:, None])
    rate = torch.linspace(15, 30, 400).reshape(20, 20)
    y = torch.exp(-t[:, None, None] * rate) + 0j
    y = Noisy(y + Noisy(y, 0.01).draw(1, 0, 0), 0.01)
    M = mr.MultiEcho(t, (20, 20), field=False, scale={"R2": 20.0})

    def matched(y):
        return y.abs().sum(0), atoms.match(y).values[0]

    def refined(y):
        found = atoms.match(y)
        start = M.initial(R2=found.values[0], water=found.scale)
        return 20 * mr.gauss_newton(M, y, start, iters=10, lam=0.0)[0].real

    with pytest.raises(ValueError, match="best atom"):
        covariance(matched, y, method=way)
    with pytest.raises(ValueError, match="no output"):
        covariance(lambda y: atoms.match(y).values, y)
    found, runs = covariance(refined, y, method=way, probes=200), replicas(refined, y)
    assert max(found.linearity) < 0.2
    assert abs(float((found.std(0) / runs.std(0)).log().mean())) < 0.05


def test_gradients_only_where_voxels_are_apart(device):
    y = Noisy(torch.randn(6, 5), 0.1)
    assert covariance(lambda a: a * a, y).method == "gradients"
    assert covariance(lambda a: a + a.roll(1, 0), y).method == "probes"
    # Few steps of a solve are enough to tell: they keep apart what the system does.
    weight = torch.linspace(1, 30, 30).reshape(6, 5)
    near = {"lam": 1e-3, "iters": 40, "tol": 1e-7}
    alone = covariance(lambda a: mr.cg(lambda x: weight * x, a, **near), y)
    assert alone.method == "gradients"
    torch.testing.assert_close(alone.std(0), 0.1 / (weight + 1e-3), rtol=1e-3, atol=0)
    tied = covariance(lambda a: mr.cg(lambda x: weight * x + x.mean(), a, **near), y)
    assert tied.method == "probes"
    channels = Noisy(torch.randn(3, 6, 5), 0.1)  # whose gradient is one array for all
    assert covariance(lambda a: a.sum(0), channels).method == "gradients"
    with pytest.raises(ValueError, match="their"):
        covariance(lambda a: a + a.roll(1, 0), y, method="gradients")


def test_no_covariance_is_guessed(device):
    y = Noisy(torch.ones(3, 4))
    found = covariance(lambda a: (a, 2 * a), y)
    with pytest.raises(KeyError, match="joint"):
        found.between(0, 1)
    with pytest.raises(KeyError, match="no output"):
        found.std(2)
    data = torch.ones(2, 3, dtype=torch.complex64)
    for coils in (
        torch.tensor([[1, 2.0], [0, 1]]),
        torch.tensor([[1, 2.0], [2, 1]]),
        torch.eye(3),
    ):
        with pytest.raises(ValueError, match="coils"):
            Noisy(data, coils=coils)
    with pytest.raises(ValueError, match="broadcast"):
        Noisy(data, std=torch.ones(4))
    with pytest.raises(TypeError, match="float64"):
        Noisy(torch.ones(3, dtype=torch.float64))
    assert MERGE == 2


# --- a field map from the same data ---------------------------------------------------


def _off_resonance(sampling):
    """A program that makes a field map from two echoes and corrects a third scan with
    it, and the data of all."""
    n, apart = (16, 16), 2e-3
    y, x = torch.meshgrid(*(torch.linspace(-1, 1, m) for m in n), indexing="ij")
    E, _ = smooth_scan(n)
    maps = E._factors()[-1].weights
    image = (1 + 0.5 * x) * torch.exp(1j * y) + 0j
    field = 40 * x * y + 30 * y
    E = mr.Sense(maps)
    echoes = [E(image * torch.exp(2j * math.pi * field * t)) for t in (0.0, apart)]
    if sampling == "lines":
        lines = (torch.arange(16) % 2 == 0).float()[:, None].expand(n).contiguous()
        S, times = mr.Sense(maps, mask=lines), torch.linspace(0, 2e-2, 16)[:, None]
    else:
        at = torch.linspace(0, 1, 40)
        turn = 2 * math.pi * (3 * at + torch.arange(6)[:, None] / 6)
        traj = 7.5 * at[..., None] * torch.stack([turn.cos(), turn.sin()], -1)
        S, times = mr.Sense(maps, traj=traj), (2e-2 * at).expand(6, 40)

    def program(y, echoes):
        first, second = (mr.cg(E.N, E.H(e), lam=1e-4, iters=30) for e in echoes)
        field = (second * first.conj()).angle() / (2 * math.pi * apart)
        A = mr.FieldCorrected(S, field, times)
        return mr.cg(A.N, A.H(y), lam=1e-2, iters=60, tol=1e-7).abs()

    y = mr.FieldCorrected(S, field, times)(image)
    return program, y, torch.stack(echoes)


@pytest.mark.parametrize(
    "sampling, count, more", [("lines", 150, 1.5), ("spiral", 50, 1.1)]
)
def test_the_noise_of_a_field_map_counts(sampling, count, more):
    """Against repeats, and more than the scan's own."""
    program, y, echoes = _off_resonance(sampling)
    assert off_transpose(lambda e: program(y, e), echoes) < 1e-3
    sources = [
        Noisy(v, 0.01 * float(v.abs().square().mean().sqrt())) for v in (y, echoes)
    ]
    found = covariance(program, *sources, probes=count, seed=1)
    want = uncertainty.replicas(program, *sources, count=count, seed=2)
    ratio = found.std(0) / want.std(0)
    assert float(ratio.median()) == pytest.approx(1, abs=0.07)
    alone = covariance(lambda y: program(y, echoes), sources[0], probes=count, seed=1)
    assert float((found.std(0) / alone.std(0)).median()) > more


def test_two_scans_share_the_noise_of_their_field_map():
    """It goes along in both images, and mostly leaves their ratio."""
    program, y, echoes = _off_resonance("lines")
    std = 0.01 * float(y.abs().square().mean().sqrt())
    sources = Noisy(y, std), Noisy(0.6 * y, std), Noisy(echoes, std)

    def both(one, two, echoes):
        a, b = program(one, echoes), program(two, echoes)
        return a, b, (a / b).log()

    found = covariance(both, *sources, probes=100, joint=True, seed=1)
    want = uncertainty.replicas(both, *sources, count=100, joint=True, seed=2)

    def correlation(c):
        return float((c.between(0, 1) / (c.std(0) * c.std(1))).median())

    assert correlation(found) == pytest.approx(correlation(want), abs=0.05)
    ratio = found.std(2) / want.std(2)
    assert float(ratio.median()) == pytest.approx(1, abs=0.06)
    apart = sum((found.std(i) / found.value[i]).square() for i in (0, 1)).sqrt()
    assert float((found.std(2) / apart).median()) < 0.7


# --- draws made a coil at a time ------------------------------------------------------


def _made_whole(monkeypatch) -> list:
    """Filled with the size of every draw that is made at once after all."""
    from mrlang import _drawn

    whole, values = [], _drawn.Drawn.values_made

    def seen(self):
        if self._made is None:
            whole.append(tuple(self.shape))
        return values(self)

    monkeypatch.setattr(_drawn.Drawn, "values_made", seen)
    return whole


COILS = {
    "one level": {},
    "by place": {"std": torch.rand(7, 6) + 0.1},
    "by coil": {"std": torch.rand(5, 1, 6) + 0.1},
    "mixed coils": {"std": torch.rand(7, 6) + 0.1, "coils": positive(5)},
}


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("name", COILS)
def test_a_draw_in_parts_is_the_draw(name, axis, device):
    how = dict(COILS[name])
    data = torch.zeros(5, 7, 6, dtype=torch.complex64, device=device)
    if axis:  # the parts are not of the coils
        data = data.movedim(0, 1)
        if "std" in how:
            std = torch.broadcast_to(how["std"], (5, 7, 6)).movedim(0, 1)
            how["std"] = std.contiguous()
    noise = Noisy(data, **how, axis=axis)
    want = noise.draw(3, 1, 2)
    drawn = noise._drawn(3, 1, 2)
    assert torch.equal(torch.cat(list(drawn.parts(2))), want)
    assert drawn._made is None
    onto = Noisy(data + 1, **how, axis=axis)._drawn(3, 1, 2, True, -1.0)
    assert off(torch.cat(list(onto.parts(3))), 1 - want) < 1e-6


@pytest.mark.parametrize("way", ["probes", "replicas", "numbers"])
@pytest.mark.parametrize("program", ["cg", "fit", "kernels", "trajectory", "opaque"])
def test_a_budget_makes_draws_a_coil_at_a_time(program, way, monkeypatch):
    """The same numbers, and no whole draw where the encoding reads it."""
    A, y = smooth_scan()
    if program == "kernels":
        A = mr.Sense(A._factors()[-1].weights, mask=torch.ones(16, 16), kernels=5)
        y = A(torch.ones(16, 16, dtype=torch.complex64))
    elif program == "trajectory":
        g = torch.Generator().manual_seed(0)
        traj = (torch.rand(30, 16, 2, generator=g) - 0.5) * 16
        A = mr.Sense(A._factors()[-1].weights, traj=traj)
        y = A(torch.ones(16, 16, dtype=torch.complex64))
    TE = torch.arange(1, 5) * 0.01
    if program == "fit":
        M = mr.MultiEcho(TE, (16, 16), field=False, fat=None, scale={"R2": 20.0})
        A = mr.Sense(A._factors()[-1].weights, (4, 16, 16))
        y = (A @ M)(M.initial(R2=20.0, water=1.0))
        start = M.initial(R2=15.0, water=0.8)

    def run(y):
        if program == "fit":
            found = mr.gauss_newton(A @ M, y, start, iters=6, cg_iters=40, lam=1e-3)
            image = found[0].real
        elif program == "opaque":  # reads the data itself
            image = mr.cg(A.N, A.H(y * (1 + y.abs())), lam=0.1, iters=20).abs()
        else:
            image = mr.cg(A.N, A.H(y), lam=0.1, iters=20).abs()
        return image.mean() if way == "numbers" else image

    def found():
        if way == "replicas":
            return uncertainty.replicas(run, Noisy(y, 1e-3), count=4)
        return covariance(run, Noisy(y, 1e-3), probes=4)

    want = found()
    whole = _made_whole(monkeypatch)
    with mr.memory(budget=y.numel() * 8):
        got = found()
    assert off(got.maps, want.maps) < 1e-3
    if program == "opaque" and way != "numbers":
        assert whole
    elif program != "opaque":
        assert not whole


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PyTorch counts on a card")
def test_going_over_a_budget_is_said():
    device = torch.device("cuda")
    data = torch.zeros(1 << 20, dtype=torch.complex64, device=device)

    def program(y):
        big = torch.zeros(1 << 26, device=device)
        return (y * (1 + big[0])).abs()

    torch.cuda.reset_peak_memory_stats()
    with mr.memory(budget="64MB"), pytest.warns(UserWarning, match="over the"):
        covariance(program, Noisy(data + 1), probes=2, method="probes")


@pytest.mark.parametrize("way", ["gradients", "probes"])
@pytest.mark.parametrize("space", [0, 2])
def test_covariance_of_lazy_conjugate_outputs(device, way, space):
    # Returning a lazy conjugate is mathematically identical to materializing it.
    # The diagnostic and exact gradient paths must read logical components too.
    data = torch.arange(6, device=device, dtype=torch.float32).reshape(2, 3)
    data = torch.complex(data, data + 1) / 10
    noise = Noisy(data, 0.1)

    def program(y):
        return (2 * y).conj()

    how = dict(method=way, probes=4, space=space, seed=7, check=True)
    got = covariance(program, noise, **how)
    want = covariance(lambda y: program(y).resolve_conj(), noise, **how)
    torch.testing.assert_close(got.maps, want.maps)
    torch.testing.assert_close(got.value[0], want.value[0])
    torch.testing.assert_close(
        torch.tensor(got.linearity), torch.tensor(want.linearity)
    )
    if way == "gradients":
        torch.testing.assert_close(got.maps, torch.full_like(got.maps, 0.04))


@pytest.mark.parametrize("kind", [torch.float32, torch.complex64])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_noise_native_range(device, kind, axis):
    data = torch.zeros(2, 2, 2, dtype=kind, device=device)
    for value in (1e40, 1e100):
        for std in (
            torch.tensor(value, dtype=torch.float64, device=device),
            torch.full((2, 1, 2), value, dtype=torch.float64, device=device),
        ):
            with pytest.raises(ValueError, match="finite in float32"):
                Noisy(data, std, axis=axis)
    for value in (1e80, 1e100):
        psi = torch.eye(2, dtype=torch.float64) * value
        with pytest.raises(ValueError, match="factor must be finite"):
            Noisy(data, coils=psi, axis=axis)
    for value in (0.0, 0.125, 1e5):
        std = torch.full((2, 1, 2), value, dtype=torch.float64, device=device)
        psi = torch.eye(2, dtype=torch.float64) * 2
        got = Noisy(data, std, psi, axis).draw(1, 2, 3)
        want = Noisy(data, std.float(), psi.float(), axis).draw(1, 2, 3)
        assert torch.equal(got, want)


@pytest.mark.parametrize("default", [torch.float16, torch.float32, torch.float64])
def test_python_noise_scale_uses_native_precision(default):
    before = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default)
        data = torch.zeros(3, dtype=torch.float32)
        assert Noisy(data, 1e5)._by == 1e5
        with pytest.raises(ValueError, match="finite in float32"):
            Noisy(data, 1e100)
    finally:
        torch.set_default_dtype(before)


@pytest.mark.parametrize("kind", [torch.float32, torch.complex64])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("mixed", [False, True])
def test_noise_logical_scale(device, kind, axis, mixed):
    shape = (2, 3, 4)
    data = torch.zeros(shape, dtype=kind, device=device)
    coils = torch.eye(shape[axis], device=device) if mixed else None
    for sizes in (shape, (1, 3, 4), (2, 1, 1), (1, 1, 4), (3, 4), ()):
        std = torch.arange(
            1, math.prod(sizes) + 1, dtype=torch.float32, device=device
        ).reshape(sizes)
        lazy = torch._neg_view(-std)
        assert lazy.is_neg()
        got = Noisy(data, lazy, coils, axis).draw(1, 2, 3)
        want = Noisy(data, std, coils, axis).draw(1, 2, 3)
        assert torch.equal(got, want)


def test_failed_maps_normalize_nonfinite_entries(device):
    maps = torch.tensor(
        [[1.0, torch.inf, 2.0], [0.2, -torch.inf, torch.nan], [4.0, 9.0, 16.0]],
        device=device,
    )
    expected = torch.tensor(
        [[1.0, torch.nan, 2.0], [0.2, torch.nan, torch.nan], [4.0, 9.0, 16.0]],
        device=device,
    )
    with pytest.warns(UserWarning, match="2 of 3 voxels"):
        uncertainty._failed(maps, "run")
    torch.testing.assert_close(maps, expected, equal_nan=True)


def test_overflowed_gradient_variance_is_undefined(device):
    y = Noisy(torch.zeros(2, dtype=torch.float32, device=device))
    with pytest.warns(UserWarning, match="1 of 1 voxels"):
        found = covariance(
            lambda a: (a[0], a[1] * 1e20),
            y,
            space=0,
            method="gradients",
            check=False,
        )
    torch.testing.assert_close(found.variance(0), y.data.new_tensor(1.0))
    assert torch.isnan(found.variance(1))
    assert torch.isnan(found.std(1))


@pytest.mark.parametrize("centred", [False, True])
@pytest.mark.parametrize("which", [0, 1])
@pytest.mark.parametrize("kind", [torch.float32, torch.complex64])
def test_moments_reject_mixed_output_devices(device, monkeypatch, centred, which, kind):
    made = [torch.ones(2, 3, device=device, dtype=kind) for _ in range(2)]
    outputs = uncertainty._Outputs(made, 2, False)
    sums = uncertainty._Moments(outputs, made[0].device, centred)

    # Never enter a native dispatch with pointers belonging to different devices.
    def forbidden(*args, **kwargs):
        pytest.fail("native moments dispatch with mixed-device outputs")

    monkeypatch.setattr(sums, "_run", forbidden)
    other = "cpu" if made[0].is_cuda else "meta"
    made[which] = torch.ones(2, 3, dtype=kind, device=other)
    with pytest.raises(ValueError, match="same device as the moments"):
        sums.add(outputs.alike(made))
    assert sums.count == 0
    assert torch.count_nonzero(sums.sum) == 0
    if centred:
        assert torch.count_nonzero(sums.mean) == 0


@pytest.mark.parametrize(
    "scale, ratio", [(1e19, 0.25), (1e19, 2.0), (1e-19, 1e-5), (1.0, 0.25)]
)
@pytest.mark.parametrize("mode", ["odd", "even", "both"])
@pytest.mark.parametrize("step", [1.0, 0.125])
def test_linearity_scalar_range(device, monkeypatch, scale, ratio, mode, step):
    nominal = torch.zeros(8, device=device)
    discrepancy = torch.full_like(nominal, scale * ratio)
    maps = torch.full_like(nominal, scale**2)[None]
    outputs = uncertainty._Outputs((nominal,), 1, False)

    def program(by):
        return discrepancy * (
            (by if mode != "even" else 0.0) + (by**2 if mode != "odd" else 0.0)
        )

    def again(_program, _sources, _into, _draw, by):
        return (program(by),)

    monkeypatch.setattr(uncertainty, "_again", again)
    up, down = program(step).cpu().double(), program(-step).cpu().double()
    odd, even = (up - down) / (2 * step), (up + down) / 2
    expected = math.hypot(
        float(torch.linalg.vector_norm(odd)), float(torch.linalg.vector_norm(even))
    ) / math.sqrt(float(maps.cpu().double().sum()))
    found = uncertainty._linearity(
        program, (), outputs, (), (), [nominal], maps, (nominal,), step
    )
    assert found[0] == pytest.approx(expected, rel=3e-5, abs=1e-12)


@pytest.mark.parametrize("scale", [1.0, 2e38, -2e38])
@pytest.mark.parametrize("way", ["gradients", "probes"])
def test_a_large_constant_output_has_no_noise(device, scale, way):
    y = Noisy(torch.zeros(8, device=device), 0.1)
    found = covariance(
        lambda a: (a, torch.full_like(a, scale)), y, method=way, probes=4
    )
    assert found.linearity[1] == 0
    assert torch.count_nonzero(found.variance(1)) == 0


def test_a_large_bend_is_not_discarded(device):
    nominal = torch.full((8,), 3e38, device=device)
    expected = float(torch.linalg.vector_norm(2 * nominal.cpu().double()))
    found = uncertainty._diagnostic_bend(-nominal, -nominal, nominal)
    assert found == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("scale", [1.0, 2e38, -2e38, 3e38, -3e38])
@pytest.mark.parametrize("step", [1.0, 0.125])
@pytest.mark.parametrize("mode", ["cancel", "different", "subtract"])
def test_linearity_odd_range(device, scale, step, mode):
    up = torch.full((8,), scale, device=device)
    down = torch.zeros_like(up) if mode == "subtract" else -up
    at = up if mode == "cancel" else -up if mode == "subtract" else torch.zeros_like(up)
    expected = float(
        torch.linalg.vector_norm(
            (up.cpu().double() - down.cpu().double()) / (2 * step) - at.cpu().double()
        )
    )
    found = uncertainty._diagnostic_odd(up, down, at, step)
    assert found == pytest.approx(expected, rel=3e-6, abs=1e-12)


def test_scalar_gradient_variance_small_products(device):
    y = Noisy(torch.zeros(1024, dtype=torch.float32, device=device))
    weight = y.data.new_tensor(1e-23)
    found = covariance(
        lambda a: (a * weight).sum(), y, space=0, method="gradients", check=False
    )
    expected = (1024 * weight.double().square()).float()
    assert expected > 0
    torch.testing.assert_close(found.variance(0), expected, atol=0, rtol=0)


def test_scalar_gradient_variance_rounds_after_all_sources(device):
    a = Noisy(torch.zeros(1, dtype=torch.float32, device=device))
    b = Noisy(torch.zeros_like(a.data))
    weight = a.data.new_tensor(2e-23)
    found = covariance(
        lambda x, y: ((x + y) * weight).sum(),
        a,
        b,
        space=0,
        method="gradients",
        check=False,
    )
    expected = (2 * weight.double().square()).float()
    assert weight.square() == 0
    assert expected > 0
    torch.testing.assert_close(found.variance(0), expected, atol=0, rtol=0)


def test_scalar_products_cancel_before_rounding(device):
    a = torch.tensor([2e20, 2e20], dtype=torch.float32, device=device)
    b = torch.tensor([2e20, -2e20], dtype=torch.float32, device=device)
    assert uncertainty._total(a, b) == 0.0


def test_voxel_gradient_variance_small_products(device):
    y = Noisy(torch.zeros(1024, 2, dtype=torch.float32, device=device))
    weight = y.data.new_tensor(1e-23)
    found = covariance(
        lambda a: (a * weight).sum(dim=0),
        y,
        space=1,
        method="gradients",
        check=False,
    )
    expected = (1024 * weight.double().square()).float().expand(2)
    assert bool((expected > 0).all())
    torch.testing.assert_close(found.variance(0), expected, atol=0, rtol=0)


def test_voxel_gradient_variance_rounds_after_all_sources(device):
    a = Noisy(torch.zeros(2, dtype=torch.float32, device=device))
    b = Noisy(torch.zeros_like(a.data))
    weight = a.data.new_tensor(2e-23)
    found = covariance(
        lambda x, y: (x + y) * weight,
        a,
        b,
        space=1,
        method="gradients",
        check=False,
    )
    expected = (2 * weight.double().square()).float().expand(2)
    assert bool((expected > 0).all())
    torch.testing.assert_close(found.variance(0), expected, atol=0, rtol=0)


@pytest.mark.parametrize("kind", [torch.float32, torch.complex64])
def test_voxel_products_cancel_before_rounding(device, kind):
    a = torch.full((2, 5), 2e20, dtype=kind, device=device)
    b = a.clone()
    b[1].neg_()
    out = torch.zeros(5, device=device)
    uncertainty._sum_voxel_products(out, [a], [b])
    assert torch.count_nonzero(out) == 0


@pytest.mark.parametrize("kind", [torch.float32, torch.complex64])
def test_voxel_products_row_and_voxel_tile_edges(device, kind):
    a = torch.full((17, (1 << 15) + 1), 1e-23, dtype=kind, device=device)
    out = torch.zeros(a.shape[1], device=device)
    uncertainty._sum_voxel_products(out, [a], [a])
    expected = (17 * a[0, 0].real.double().square()).float().expand_as(out)
    assert bool((expected > 0).all())
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


@pytest.mark.parametrize("units", [(1e-9, 1e3), (1e12, 1e-15), (1e-18, 1e15), (1, 1)])
def test_the_units_of_data_and_outputs_do_not_matter(device, units):
    """Probes against sums in double precision of the same draws, and numbers against
    the covariance itself."""
    data, made = units
    g = torch.Generator().manual_seed(3)
    psi = positive(4) * data**2
    w = torch.randn(2, 4, dtype=torch.complex128, generator=g) * (made / data)
    y = torch.randn(4, 30, dtype=torch.complex128, generator=g) * (10 * data)
    y = Noisy(y.to(torch.complex64).to(device), coils=psi)
    by = w.to(torch.complex64).to(device)

    def program(y):
        return torch.tensordot(by, y, 1)

    found = covariance(program, y, space=1, joint=True, method="probes", probes=20)
    e = torch.stack([y.draw(0, 0, k) for k in range(20)]).cpu().to(w.dtype)
    e = torch.view_as_real(torch.einsum("ab,kbn->kan", w, e))
    e = e.movedim(-1, 2).flatten(1, 2)
    expect = torch.einsum("kin,kjn->ijn", e, e) / 20
    size = expect.diagonal().mean()
    for (i, j), m in zip(found.pairs, found.maps.cpu().double(), strict=True):
        assert float((m - expect[i, j]).abs().max()) < 1e-5 * size
    assert max(found.linearity) < 1e-5

    one = covariance(lambda y: program(y)[:, 0], y, space=0)
    expect = (w @ psi @ w.mH).diagonal().real
    for k in range(2):
        for part in ("re", "im"):
            assert float(one.variance((0, k, part))) == pytest.approx(
                float(expect[k]), rel=1e-5
            )


@pytest.mark.parametrize("recorded", [True, False])
def test_a_program_that_writes_into_its_data(recorded):
    def program(y):
        y *= 2.0
        return y

    data = torch.ones(3, 5, dtype=torch.complex64)
    with torch.set_grad_enabled(recorded):
        with pytest.raises(RuntimeError, match="writes into its data"):
            covariance(program, Noisy(data, 0.1))
        found = replicas(program, Noisy(data, 0.1), count=400)
    assert bool((data == 1).all())
    assert found.maps.mean() == pytest.approx(0.04, rel=0.1)


def test_draw_identity_has_no_unsigned_wrap():
    source = Noisy(torch.zeros(5))
    for value in (-1, 1 << 64, (1 << 64) + 1):
        for args in ((value, 1, 2), (1, value, 2)):
            with pytest.raises(ValueError, match="seed|source"):
                source.draw(*args)
        with pytest.raises(ValueError, match="seed"):
            replicas(lambda x: x, source, count=2, seed=value)
    assert source.draw((1 << 64) - 1, (1 << 64) - 1, 0).isfinite().all()


@pytest.mark.parametrize("sparse", [True, False])
def test_replica_law_survives_forks_and_chunks(device, sparse, monkeypatch):
    """Enumerate both laws in uncertainty-correspondence.md. They have
    equal variance but different fourth moments. Each branch reads one draw."""
    keys = []
    law = [-2, 2] + [0] * 6 if sparse else [-1, 1] * 4

    class Source(Noisy):
        def draw(self, seed, source, number, into=None):
            keys.append((seed, source, number))
            slot = number if source == uncertainty.REPLICAS else number // len(law)
            return into.fill_(law[slot % len(law)])

    data = torch.zeros(3, 5, dtype=torch.complex64, device=device)
    signal = Source(data)
    other = Source(data)

    def program(a, b):
        # Independent source identities, overlapping reads of each draw.
        first = torch.cat((a[:1], a[1:])).real
        return first, first.square(), 2 * a.real.square(), b.real

    monkeypatch.setattr(uncertainty, "in_parts", lambda _: True)
    got = replicas(program, signal, other, joint=True, count=64, seed=7)
    assert keys == [
        (7, uncertainty.REPLICAS + s, k) for k in range(64) for s in range(2)
    ]
    assert math.isnan(got.error) and not data.any()
    for mean, target in zip(got.value, [0, 1, 2, 0], strict=True):
        torch.testing.assert_close(mean, torch.full_like(mean, target))
    for i, j, expected in [
        (0, 0, 1),
        (1, 1, 3 * sparse),
        (1, 2, 6 * sparse),
        (2, 2, 12 * sparse),
        (0, 3, 0),
    ]:
        # Undo Bessel's correction for an exhaustive finite population.
        found = got.between(i, j) * (63 / 64)
        torch.testing.assert_close(found, torch.full_like(found, expected))
    with pytest.raises(ValueError, match="replicas"):
        covariance(lambda x: x, signal, method="probes", probes=2)


@pytest.mark.parametrize("wrong", ["replace", "resize", "alias"])
def test_replica_sampler_owns_no_destination(wrong):
    class Source(Noisy):
        def draw(self, seed, source, number, into=None):
            if wrong == "replace":
                return self.data
            if wrong == "alias":
                return into.set_(self.data)
            return into.resize_(1)

    data = torch.ones(3, 4)
    with pytest.raises(ValueError, match="fill and return"):
        replicas(lambda x: x, Source(data), count=2)
    assert data.eq(1).all()


def test_repeat_acquisitions_with_a_discrete_fit(device):
    """A fixed truth, repeated independent acquisitions and a two-atom
    dictionary. Compare bias, spread and empirical coverage under that law."""
    truth = torch.linspace(-1, 1, 257)
    sigma, n = 0.45, 96

    def fit(y):
        return torch.where(y >= 0, 1.0, -1.0)

    simulated = replicas(fit, Noisy(truth.to(device), sigma), count=n, seed=23)
    mean, std = simulated.value[0].cpu(), simulated.std(0).cpu()
    g = torch.Generator().manual_seed(151)
    repeated = fit(truth + sigma * torch.randn(4 * n, truth.numel(), generator=g))
    bias = (repeated.mean(0) - truth).abs().mean()
    assert abs(float((mean - truth).abs().mean() - bias)) < 0.04
    assert abs(float(std.mean() - repeated.std(0).mean())) < 0.06
    # Compare observed interval frequencies against exact Gaussian sign
    # probabilities. No nominal confidence claim for this discrete output.
    radius = 1.96 * std
    fraction = ((repeated - mean).abs() <= radius).float().mean()
    positive = torch.special.ndtr(truth / sigma)
    exact = positive * ((1 - mean).abs() <= radius)
    exact += (1 - positive) * ((-1 - mean).abs() <= radius)
    assert abs(float(fraction - exact.mean())) < 0.01


@pytest.mark.parametrize("every", [None, 1, 2])
def test_one_finite_sensitivity_serves_forks_and_repeated_directions(
    derivative_device, every
):
    """Use one noise source both for calibration and as RHS. An independent
    two-column Galerkin solution differentiates exactly the finite iterate."""
    g = torch.Generator().manual_seed(151)
    y = torch.randn(5, dtype=torch.complex64, generator=g)
    base = torch.randn(7, 5, dtype=torch.complex64, generator=g) / 3
    shift, calls = 0.6, []
    device = derivative_device

    def observe(x, z):
        return x.abs().square().sum(), (x.conj() * z).imag.sum()

    def program(z):
        calls.append(1)
        w = base.to(device) * (1 + 0.08 * z)
        op = mr.Mix(w, (5,))
        x = mr.cg_steps(op.N, z, lam=shift, iters=2, checkpoint_every=every)
        return observe(x, z)

    def reference(real):
        z = torch.view_as_complex(real)
        w = base.cdouble() * (1 + 0.08 * z)
        A = w.mH @ w + shift * torch.eye(5, dtype=z.dtype)
        basis = torch.stack([z, A @ z], 1)
        x = basis @ torch.linalg.solve(basis.mH @ A @ basis, basis.mH @ z)
        return torch.stack(observe(x, z))

    real = torch.view_as_real(y.cdouble())
    jac = torch.autograd.functional.jacobian(reference, real).reshape(2, -1)
    source = Noisy(y.to(device), 0.01)
    plan = uncertainty._Sensitivity(program, [source])
    for _ in range(3):
        v = torch.randn(5, dtype=torch.complex64, generator=g)
        w = torch.randn(2, generator=g)
        got = torch.stack(plan.forth([v.to(device)]))
        want = jac @ torch.view_as_real(v).double().flatten()
        torch.testing.assert_close(got.cpu().double(), want, rtol=3e-4, atol=2e-5)
        (back,) = plan.back(list(w.to(device).unbind()))
        got = torch.view_as_real(back.cpu().resolve_conj()).double().flatten()
        torch.testing.assert_close(got, w.double() @ jac, rtol=3e-4, atol=2e-5)
    assert len(calls) == 1
    found = covariance(program, source, joint=True, space=0, check=False)
    assert found.method == "gradients" and len(calls) == 2
    exact = 1e-4 * jac @ jac.T
    for i, j in found.pairs:
        torch.testing.assert_close(
            found.between(i, j).cpu().double(), exact[i, j], rtol=3e-4, atol=1e-8
        )

    found = covariance(
        program, source, joint=True, space=0, check=False, method="probes", probes=4
    )
    assert found.method == "probes" and len(calls) == 3
    draws = torch.stack([source.draw(0, 0, k) for k in range(4)]).cpu()
    expected = torch.view_as_real(draws).double().flatten(1) @ jac.T
    exact = expected.T @ expected / 4
    for i, j in found.pairs:
        torch.testing.assert_close(
            found.between(i, j).cpu().double(), exact[i, j], rtol=3e-4, atol=1e-8
        )


def test_a_detached_pullback_cannot_silently_drop_a_source():
    class FirstOrder(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return 2 * x

        @staticmethod
        def backward(ctx, w):
            return 2 * w.detach()

    def program(a, b):
        return a + FirstOrder.apply(b)

    sources = [Noisy(torch.ones(4)) for _ in range(2)]
    plan = uncertainty._Sensitivity(program, sources)
    for _ in range(2):
        with pytest.raises(NotImplementedError, match="source 1.*replicas"):
            plan.record()
    with pytest.raises(NotImplementedError, match="source 1.*replicas"):
        covariance(program, *sources, method="probes", probes=3, check=False)
    found = covariance(program, *sources, method="gradients", space=0, check=False)
    torch.testing.assert_close(found.maps, torch.full_like(found.maps, 5))
