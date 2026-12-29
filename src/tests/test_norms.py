"""The bound on an operator's norm that its weights tell, and the step sizes from it."""

import math
import random

import mrlang as mr
import pytest
import torch
from mrlang import _norms, _parts, _pridu, _solvers
from mrlang._linop import FFT, Coils, Diagonal, Multiply, Pad, RealPart, Sampling

c64 = torch.complex64


def smooth_maps(coils, *shape):
    """Normalized maps of coils around the image."""
    y, x = (torch.linspace(-1, 1, n) for n in shape[-2:])
    turns = 2 * math.pi * torch.arange(coils) / coils
    ahead = (y[None, :, None] - 1.3 * turns.cos()[:, None, None]) ** 2
    beside = (x[None, None] - 1.3 * turns.sin()[:, None, None]) ** 2
    size = 1 / (ahead + beside + 0.15)
    maps = torch.polar(size, turns[:, None, None] + 0.5 * x[None, None])
    maps = maps / maps.abs().square().sum(0).sqrt()
    return maps.view(coils, *(1,) * (len(shape) - 2), *shape[-2:]).repeat(
        1, *shape[:-2], 1, 1
    )


def pattern(*shape, centre=8):
    """A third of the lines, along the first of the last two axes, and the centre."""
    mask = (torch.rand(*shape[:-1], 1) < 0.3).float()
    middle = shape[-2] // 2
    mask[..., middle - centre // 2 : middle + centre // 2, :] = 1
    return mask


def drawn(seed):
    """An operator of factors whose weights tell the bound."""
    r = random.Random(seed)
    torch.manual_seed(seed)
    s = (r.choice([1, 3, 6]), r.choice([7, 12]), r.choice([8, 9]))
    some = tuple(1 if r.random() < 0.4 else n for n in s)
    lead = r.choice([(), (3,), (1,), (2, 3), (1, 3), (2, 1)])
    kind = r.choice([c64, torch.float32])
    A = Multiply(torch.randn(*lead, *(some if lead else s), dtype=kind), s)
    if r.random() < 0.3:
        A = A @ RealPart(s, r.randint(0, s[0]), torch.randn(s[-1], dtype=c64))
    if r.random() < 0.3:
        A = Pad(A.oshape, (*A.oshape[:-1], 16)) @ A
    if r.random() < 0.6:
        A = FFT(A.oshape, r.choice([(-1,), (-2, -1)])) @ A
    if r.random() < 0.6:
        size = tuple(1 if r.random() < 0.3 else n for n in A.oshape[-3:])
        A = Diagonal(torch.randn(size), A.oshape) @ A
    return A


def norm(A):
    """By its matrix over the real numbers: a part of it may be linear over these."""
    n = math.prod(A.ishape)
    units = torch.eye(n, dtype=torch.complex128)
    rows = []
    for unit in torch.cat([units, 1j * units]):
        y = unit.reshape(A.ishape)
        for f in reversed(A._factors()):
            y = written(f, y)
        rows.append(torch.view_as_real(y.reshape(-1)).reshape(-1))
    return float(torch.linalg.matrix_norm(torch.stack(rows), 2))


def written(f, x):
    """A factor in double precision."""
    if isinstance(f, FFT):
        x = torch.fft.ifftshift(x, f.axes)
        x = torch.fft.fftn(x, dim=f.axes, norm="ortho")
        return torch.fft.fftshift(x, f.axes)
    if isinstance(f, Pad):
        out = torch.zeros(f.oshape, dtype=x.dtype)
        at = [slice(n // 2 - k // 2, n // 2 - k // 2 + k) for k, n in ends(f)]
        out[tuple(at)] = x
        return out
    if isinstance(f, RealPart):
        first = f.scale.to(x.dtype) * x[: f.count].real
        return torch.cat([first, x[f.count :]])
    return f.weights.to(torch.complex128) * x


def ends(f):
    return zip(f.ishape, f.oshape, strict=True)


@pytest.mark.parametrize("some", range(4))
def test_nothing_is_longer_than_the_bound(some):
    close = 0
    for seed in range(some, 60, 4):
        A = drawn(seed)
        most, true = _norms.above(A), norm(A)
        assert most >= true * (1 - 1e-5), (seed, A)
        assert _norms.above(A.H) == pytest.approx(most, rel=1e-6)
        close += most < 1.05 * true
    assert close  # as one multiplication alone


def test_what_is_not_told():
    maps = torch.randn(3, 8, 8, dtype=c64)
    basis = torch.linalg.qr(torch.randn(5, 2, dtype=c64))[0].mH
    A = mr.Sense(maps, mask=torch.ones(5, 8, 8), basis=basis)
    assert _norms.above(A.N) == 0
    assert _norms.above(lambda x: x) == 0
    maps[0, 0, 0] = float("nan")
    assert _norms.above(mr.Sense(maps, mask=torch.ones(8, 8)).N) == 0


@pytest.mark.parametrize("storage", [None, torch.bfloat16])
def test_few_products_where_the_centre_was_sampled(storage):
    maps = smooth_maps(4, 32, 32)
    N = mr.Sense(maps, mask=pattern(32, 32), storage=storage).N
    like, asked = torch.zeros(32, 32, dtype=c64), []

    def counted(x):
        asked.append(1)
        return N(x)

    most = _norms.above(N)
    assert most == pytest.approx(1, abs=0.02)
    assert _solvers._top(counted, like, most=most) == most
    assert len(asked) <= 4
    assert _solvers.top(N, like) == most  # the same in C++
    assert mr.max_eig(N, like) <= most
    # Scaled maps move both, and a bound that is far off changes nothing.
    assert _solvers.top(mr.Sense(3 * maps, mask=pattern(32, 32)).N, like) > 8.5
    maps[:, 3, 5] *= 4
    N = mr.Sense(maps, mask=pattern(32, 32)).N
    found, much = _solvers.top(N, like), _norms.above(N)
    assert much > 1.05 * found
    assert found == pytest.approx(mr.max_eig(N, like, iters=60), rel=0.05)


@pytest.mark.parametrize("shape", [(32, 32), (6, 32, 32)])
@pytest.mark.parametrize("which", ["fista", "l1", "point", "block", "tv", "tgv"])
def test_solves_with_the_bound(which, shape, monkeypatch):
    """They go to the same image, by places too, with a step that is not longer."""
    P, axes = mr.priors, (-2, -1)
    prior = {"tv": P.TotalVariation, "tgv": P.TotalGeneralizedVariation}.get(which)
    prior = P.L1(0.02) if which != "fista" and prior is None else prior
    prior = P.Wavelet(axes, 0.02, randshift=False) if prior is None else prior
    prior = prior if isinstance(prior, P.L1 | P.Wavelet) else prior(axes, 0.02)

    def solve(N, b, k):
        if which in ("fista", "l1"):
            return mr.fista(N, b, prior, iters=k)
        if which in ("tv", "tgv"):
            return mr.pridu(N, b, prior, iters=k)
        if which == "point":
            return mr.FixedPoint(mr.ISTBlock(prior, eigen=True), iters=k)(N, b)
        return mr.Unrolled(mr.FISTABlock(prior, eigen=True), k)(N, b)

    torch.manual_seed(3)
    maps, mask = smooth_maps(4, *shape), pattern(32, 32)
    x = torch.zeros(shape, dtype=c64)
    x[..., 8:24, 10:22] = 1 + 0.5j
    made = []
    for told in (True, False):
        if not told:
            for module in (_solvers, _parts, _pridu):
                monkeypatch.setattr(module, "above", lambda op: 0.0)
        A = mr.Sense(maps, mask=mask)
        made.append(solve(A.N, A.H(A(x)), 60).detach())
    assert (made[0] - made[1]).norm() < 0.02 * made[1].norm()


def test_weights_that_change_have_another_bound():
    maps = smooth_maps(4, 24, 24)
    A = mr.Sense(maps, mask=pattern(24, 24))
    before = _norms.above(A.N)
    maps *= 3
    assert _norms.above(A.N) == pytest.approx(9 * before, rel=1e-5)
    assert isinstance(A._factors()[-1], Coils)
    assert isinstance(A._factors()[0], Sampling)
