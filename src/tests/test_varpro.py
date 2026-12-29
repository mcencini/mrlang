"""The voxelwise fit in C++ (runtime/varpro.h) against the same steps in PyTorch, and
as a card runs it."""

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _sequences, _varpro

SHAPE = (9, 37)


class Exponentials(torch.nn.Module):
    """``exp(sum_k rates[t, k] p_k)`` and its derivatives."""

    def __init__(self, rates):
        super().__init__()
        self.rates = rates

    def forward(self, p):
        return torch.exp(p.to(self.rates.dtype) @ self.rates.T)

    def jacobian(self, p):
        return torch.movedim(self(p)[..., None] * self.rates, -1, -2)


def problem(case):
    """The model, noisy images with an empty voxel, the start, and the truth."""
    g = torch.Generator().manual_seed(0)
    if case in ("train", "phase", "basis"):
        T1 = 300 + 2700 * torch.rand(SHAPE, generator=g)
        T2 = 20 + 280 * torch.rand(SHAPE, generator=g)
        more = {}
        if case == "phase":
            more = {"known": {"transmit": torch.polar(1 - 1e-4 * T1, T2 / 100)[None]}}
        if case == "basis":
            basis = torch.randn(40, 12, dtype=torch.complex64, generator=g)
            more = {"basis": torch.linalg.qr(basis)[0].mH}
        train = mr.MRF(60 * torch.rand(40, generator=g), 12.0, TI=20.0)
        bounds = {"T1": (100.0, 4000.0), "T2": (5.0, 500.0)}
        M = train.operator(SHAPE, "T1", "T2", bounds=bounds, **more)
        truth = M.initial(1.0, T1=T1, T2=T2)
        x0 = M.initial(1.0, T1=T1 * 1.3 + 50, T2=T2 * 0.7)
        y = M(truth) * (0.6 + 0.8j)
    else:
        t = torch.linspace(0.0, 1.0, 10)
        rates = torch.stack([-3 * t, 4j * t, -2 * t**2, 2j * t**2, 1j * t**3], 1)
        M = mr.SignalModel(Exponentials(rates[:, : int(case)]))
        truth = torch.rand(*SHAPE, int(case), generator=g)
        x0 = torch.full_like(truth, 0.5)
        y = M(truth) * (30 + 40j)
    size = y.abs().square().mean().sqrt()
    y = y + 1e-2 * size * torch.randn(y.shape, dtype=y.dtype, generator=g)
    y[:, 1, 3] = 0
    return M, y, x0


def matrices(M, x, spatial=SHAPE):
    """The signal and its derivatives, in double precision."""
    if isinstance(M, mr.SignalModel):
        s, J = M._dense(torch.movedim(x.float().reshape(-1, *spatial), 0, -1))
        s, J = s.flatten(1), J.flatten(2)
    else:
        q = torch.cat([x, torch.ones_like(x[:1])]).to(torch.complex64)
        J = M._simulate(q, True)
        s, J = J[:, -1], J[:, :-1]
    return s.to(torch.complex128), J.to(torch.complex128)


def steps(M, y, p0, iters, lam):
    """Levenberg's and Marquardt's steps, all voxels at once."""
    y, p0 = y.to(torch.complex128), p0.double()
    size = torch.linalg.vector_norm(y, dim=0).clamp(min=1e-30)

    def measure(p):
        s, J = matrices(M, p)
        n2 = s.abs().square().sum(0)
        a = (s.conj() * y).sum(0) / size / n2
        r = y / size - a * s
        G = a * (J - s[:, None] * ((s.conj()[:, None] * J).sum(0) / n2))
        g = torch.einsum("rkv,rv->vk", G.conj(), r).real
        H = torch.einsum("rkv,rjv->vkj", G.conj(), G).real
        return a, r.abs().square().sum(0) + lam * (p - p0).square().sum(0), g, H

    x, mu = p0, torch.full_like(size, 1e-3)
    a, cost, g, H = measure(x)
    for _ in range(iters):
        on = torch.diagonal(H, dim1=1, dim2=2) * mu[:, None] + lam + 1e-12
        rhs = g - lam * (x - p0).T
        new = x + torch.linalg.solve(H + torch.diag_embed(on), rhs[..., None])[..., 0].T
        a1, cost1, g1, H1 = measure(new)
        better = cost1 <= cost
        x, a = torch.where(better, new, x), torch.where(better, a1, a)
        cost, g = torch.where(better, cost1, cost), torch.where(better, g1.T, g.T).T
        H = torch.where(better[:, None, None], H1, H)
        mu = torch.where(better, mu * 0.2, mu * 5.0).clamp(1e-7, 1e4)
    return x, a * size


def flat(M, x):
    """Unknowns by voxels."""
    if isinstance(M, mr.SignalModel):
        return torch.movedim(x, -1, 0).flatten(1)
    return x[:-1].real.flatten(1)


def card(monkeypatch, folder):
    """The fit by the card's code."""
    lib = card_on_host.library("solvers", folder)
    for name in ("varpro", "varpro_along"):
        getattr(lib, f"mrlang_cuda_{name}").restype = _varpro._i64

    def run(name, pool, struct, *args):
        fn = getattr(lib, f"mrlang_cuda_{name}")
        assert pool.finish(fn(_varpro.ctypes.byref(struct), *args, None, None)) == 0

    monkeypatch.setattr(_varpro, "_run", run)


CASES = ["train", "phase", "basis", "1", "2", "3", "5"]


@pytest.mark.parametrize("lam", [0.0, 1e-3])
@pytest.mark.parametrize("case", CASES)
def test_the_steps_are_the_ones_in_pytorch(case, lam, monkeypatch):
    monkeypatch.setitem(_sequences.SLAB, "cpu", 1 << 17)
    M, y, x0 = problem(case)
    if lam and case in ("train", "phase", "basis"):  # a part of the voxels at a time
        assert len(_varpro.PerVoxel(M, SHAPE).chunks(flat(M, x0), fit=True)) > 1
    x, a = mr.varpro(M, y, x0, iters=8, lam=lam)
    true, amplitude = steps(M, y.flatten(1), flat(M, x0), 8, lam)
    # A rounding of the images moves the phase by 1.4e-4.
    x, off = flat(M, x), {"5": 1e-3, "phase": 3e-4}.get(case, 1e-4)
    assert (x - true).norm() < off * true.norm()
    assert (a.flatten() - amplitude).norm() < off * amplitude.norm()
    assert torch.equal(x[:, 40], flat(M, x0)[:, 40]) and a[1, 3] == 0  # no signal


def derivatives(M, y, x0, lam):
    """A fit, and its derivatives by the images and the start: backward from ``by``,
    and forward ``along``."""
    given = [v.clone().requires_grad_() for v in (y, x0)]
    out = mr.varpro(M, *given, iters=8, lam=lam)
    g = torch.Generator().manual_seed(5)
    by = [torch.randn(v.shape, dtype=v.dtype, generator=g) for v in out]
    back = torch.autograd.grad(out, given, by)
    along = [0.1 * torch.randn(v.shape, dtype=v.dtype, generator=g) for v in given]
    with torch.autograd.forward_ad.dual_level():
        dual = map(torch.autograd.forward_ad.make_dual, (y, x0), along)
        ahead = mr.varpro(M, *dual, iters=8, lam=lam)
        ahead = [torch.autograd.forward_ad.unpack_dual(v).tangent for v in ahead]
    return [v.detach() for v in out], back, ahead, by, along


@pytest.mark.parametrize("case", CASES)
def test_the_derivatives_are_each_others_transposes(case):
    M, y, x0 = problem(case)
    _, back, ahead, by, along = derivatives(M, y, x0, 1e-3)

    def dot(these, those):
        pairs = zip(these, those, strict=True)
        return sum((a.conj().to(torch.complex128) * b).real.sum() for a, b in pairs)

    size = sum(a.norm() * b.norm() for a, b in zip(ahead, by, strict=True))
    assert abs(dot(ahead, by) - dot(along, back)) < 1e-5 * size


@pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
@pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources")
def test_a_card_runs_the_same(tmp_path, monkeypatch):
    cases = [(problem(c), lam) for c in CASES for lam in (0.0, 1e-3)]

    def everything(given, lam):
        out, back, ahead, *_ = derivatives(*given, lam)
        return [*out, *back, *ahead]

    host = [everything(*case) for case in cases]
    card(monkeypatch, tmp_path)
    for case, those in zip(cases, host, strict=True):
        for a, b in zip(everything(*case), those, strict=True):
            assert (a - b).norm() <= 1e-3 * b.norm()


def test_a_model_that_fails_and_too_many_unknowns():
    M, y, x0 = problem("2")
    M.model.rates = M.model.rates[:, :1]
    with pytest.raises(RuntimeError):
        mr.varpro(M, y, x0)
    with pytest.raises(ValueError, match="17 unknowns"):
        mr.varpro(M, y, torch.zeros(*SHAPE, 17))
