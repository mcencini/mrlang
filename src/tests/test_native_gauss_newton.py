"""Gauss-Newton's loop in C++ against the one in Python (``_model.py``)."""

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _model, _native
from mrlang._runtime import solver_library

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def gen(seed):
    return torch.Generator().manual_seed(seed)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def fit(device="cpu", n=24):
    """Coil data of a fingerprinting scan, in five coefficients."""
    g = gen(0)
    T1 = 300 + 2700 * torch.rand(n, n, generator=g)
    T2 = 20 + 280 * torch.rand(n, n, generator=g)
    s = mr.MRF(60 * torch.rand(200, generator=g), 12.0, TI=20.0)
    basis = torch.randn(200, 5, dtype=torch.complex64, generator=g)
    basis = torch.linalg.qr(basis)[0].mT.contiguous().to(device)
    M = s.operator((n, n), "T1", "T2", basis=basis)
    maps = torch.randn(4, 1, n, n, dtype=torch.complex64, generator=g)
    mask = (torch.rand(5, n, n, generator=g) > 0.5).float()
    C = mr.Coils(maps.to(device), (5, n, n))
    E = mr.Sampling(mask.to(device), C.oshape) @ mr.FFT(C.oshape, axes=(2, 3)) @ C
    true = M.initial(1.0, T1=T1.to(device), T2=T2.to(device))
    x0 = M.initial(1.0, T1=1000.0 + 0 * T1.to(device), T2=80.0 + 0 * T2.to(device))
    return E, M, E(M(true)), x0


def both(solve, monkeypatch):
    calls = []
    native = _native.gauss_newton
    with monkeypatch.context() as m:
        m.setattr(_native, "gauss_newton", lambda *a: calls.append(1) or native(*a))
        got = solve()
        assert calls, "the loop in Python ran"
        m.setattr(_model, "_native_solver", lambda *_: False)
        return got, solve()


@pytest.fixture(autouse=True)
def _built():
    if solver_library("cpu") is None:
        pytest.skip("the solver module is not built")


CASES = {
    "plain": {},
    "regularised": {"lam": 0.05},
    "undamped": {"damping": 0.0, "lam": 1.0},
    "preconditioned": {"precond": True, "lam": 1e-3},
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("encoded", [True, False])
def test_gauss_newton(device, name, encoded, monkeypatch):
    E, M, y, x0 = fit(device)
    how = {"iters": 8, "cg_iters": 8, **CASES[name]}
    if how.pop("precond", False):
        if not encoded:
            pytest.skip("nothing to precondition")
        how["precond"] = mr.Circulant(E)
    F, y = (E @ M, y) if encoded else (M, M(x0 * 1.01))

    def solve():
        seen = []
        x = mr.gauss_newton(F, y, x0, callback=lambda i, v: seen.append((i, v)), **how)
        return x, seen

    (x, seen), (want, wanted) = both(solve, monkeypatch)
    assert rel(x, want) < 1e-4
    assert [i for i, _ in seen] == [i for i, _ in wanted] == list(range(8))
    for (_, a), (_, b) in zip(seen, wanted, strict=True):
        assert rel(a, b) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("real", [True, False])
@pytest.mark.parametrize("lam", [0.0, 0.1])
def test_steps_that_are_refused(device, real, lam, monkeypatch):
    """A function in PyTorch whose first steps overshoot."""
    dtype = torch.float32 if real else torch.complex64
    t = torch.linspace(0, 4, 40, device=device)[:, None]

    def model(x):
        return torch.exp(-t * x[1].abs() ** 2) * x[0] + 0.3 * torch.sin(3 * t * x[1])

    x0 = torch.full((2, 9), 0.2, dtype=dtype, device=device)
    y = model(torch.stack([torch.linspace(1, 2, 9), torch.linspace(1, 2, 9)]).to(x0))
    F = mr.SignalModel(model) if hasattr(mr, "SignalModel") else mr.TorchFunction(model)
    taken = []

    def solve():
        seen = [x0]
        x = mr.gauss_newton(
            *(F, y, x0), iters=12, lam=lam, callback=lambda _, v: seen.append(v)
        )
        taken.append([not torch.equal(a, b) for a, b in zip(seen, seen[1:])])
        return x

    x, want = both(solve, monkeypatch)
    assert x.dtype == want.dtype == dtype
    assert taken[0] == taken[1] and not all(taken[0]) and any(taken[0])
    assert rel(x, want) < 1e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precond", [True, False])
@pytest.mark.parametrize("pulled", [True, False])
def test_irgnm(device, precond, pulled, monkeypatch):
    E, M, y, x0 = fit(device)
    how = {"iters": 7, "cg_iters": 8, "precond": mr.Circulant(E) if precond else None}
    xref = x0 if pulled else None
    x, want = both(lambda: mr.irgnm(E @ M, y, x0, xref, **how), monkeypatch)
    assert rel(x, want) < 1e-4


@pytest.mark.parametrize("solver", [mr.gauss_newton, mr.irgnm])
def test_gradients(solver, monkeypatch):
    E, M, y, x0 = fit()
    how = {"iters": 5, "cg_iters": 8} | (
        {"lam": 0.1} if solver is mr.gauss_newton else {}
    )

    def solve():
        data = y.clone().requires_grad_()
        solver(E @ M, data, x0, **how).abs().square().sum().backward()
        return data.grad

    assert rel(*both(solve, monkeypatch)) < 1e-3


@pytest.mark.parametrize("fails", ["model", "callback"])
def test_an_error_on_the_way_comes_out(fails):
    calls = []

    def model(x):
        calls.append(1)
        if fails == "model" and len(calls) > 3:
            raise KeyError("no more")
        return x * x

    def callback(i, x):
        if fails == "callback" and i == 2:
            raise KeyError("no more")

    x0 = torch.ones(5, dtype=torch.complex64)
    F = mr.SignalModel(model)
    with pytest.raises(KeyError, match="no more"):
        mr.gauss_newton(F, 2 * x0, x0, callback=callback)


def test_the_input_is_left_alone():
    E, M, y, x0 = fit(n=8)
    kept = y.clone(), x0.clone()
    mr.gauss_newton(E @ M, y, x0, iters=3, lam=0.1)
    assert torch.equal(y, kept[0]) and torch.equal(x0, kept[1])


@pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
@pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources")
def test_the_code_for_a_card():
    """Compiled for the host; test_the_card_as_the_host runs it."""
