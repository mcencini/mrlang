"""The gradient of wavelet and low-rank steps as an operation of a layer's list in
C++, against the same layer with every operation in PyTorch."""

import copy
import ctypes
import types

import card_on_host
import mrlang as mr
import pytest
import torch
from mrlang import _native, _tape, priors

SHAPE = (6, 20, 24)


def problem(seed=0):
    torch.manual_seed(seed)
    maps = torch.randn(3, *SHAPE, dtype=torch.complex64) / 2
    A = mr.Sense(maps, mask=torch.rand(SHAPE[1:]) > 0.5)
    return A, A.H(A(torch.randn(SHAPE, dtype=torch.complex64)))


STEPS = {
    "mirror": lambda w: priors.Wavelet((-2, -1), w),
    "steady": lambda w: priors.Wavelet((-2, -1), w, randshift=False),
    "periodic": lambda w: priors.Wavelet((-2, -1), w, edges="periodic", levels=2),
    "cdf44": lambda w: priors.Wavelet((-2, -1), w, family="cdf44", edges="periodic"),
    "volume": lambda w: priors.Wavelet((0, 1, 2), w, levels=1, family="haar"),
    "joint": lambda w: priors.Wavelet((-2, -1), w, joint_axes=0),
    "blocks": lambda w: priors.LocallyLowRank((-2, -1), w, block=4),
    "partial": lambda w: priors.LocallyLowRank((-2, -1), w, block=7),
    "overlap": lambda w: priors.LocallyLowRank((-2, -1), w, block=3, overlapping=True),
}
LOW_RANK = "blocks", "partial", "overlap"
BLOCKS = {
    "ist": lambda p, rho: mr.ISTBlock(p, step=rho),
    "fista": lambda p, rho: mr.FISTABlock(p, step=rho),
    "admm": lambda p, rho: mr.ADMMBlock(p, rho=rho, cg_iters=6, cg_tol=0.0),
}


def weight_for(step, b):
    return float(b.abs().mean()) * (0.03 if step in LOW_RANK else 1.0)


def gradients(block, A, b, count=3):
    b = b.clone().requires_grad_()
    state = block.start(A.N, b)
    for i in range(count):
        state = block(state, A.N, last=i == count - 1)
    aim = torch.randn(SHAPE, dtype=b.dtype, generator=torch.Generator().manual_seed(1))
    ((state.x - aim).abs() ** 2).sum().backward()
    learned = [p.grad for p in block.parameters() if p.requires_grad]
    return state.x.detach(), b.grad, *learned


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("kind", BLOCKS)
@pytest.mark.parametrize("learned", [False, True])
def test_gradients_are_those_of_pytorch(step, kind, learned, monkeypatch):
    A, b = problem()
    w = weight_for(step, b)
    how = {"requires_grad": learned}
    found = []
    monkeypatch.setenv("MRLANG_HALVES", "0")
    ran = []
    old = _tape.Compiled._shuffle

    def seen(self, turns, drawn):
        ran.extend(at for at in self._which if at < 0)
        return old(self, turns, drawn)

    monkeypatch.setattr(_tape.Compiled, "_shuffle", seen)
    for native in (True, False):
        weight = torch.nn.Parameter(torch.tensor(w), **how) if learned else w
        size = torch.nn.Parameter(torch.tensor(0.4), **how) if learned else 0.4
        block = BLOCKS[kind](STEPS[step](weight), size)
        block.native = native
        found.append(gradients(block, A, b))
    assert ran, "the derivative ran in PyTorch"
    assert float(found[0][0].abs().max()) > 0
    for mine, theirs in zip(*found, strict=True):
        assert mine is not None and theirs is not None
        size = theirs.abs().max()
        assert size > 0
        torch.testing.assert_close(mine, theirs, rtol=0, atol=2e-4 * float(size))


@pytest.mark.parametrize("step", ["steady", "blocks"])
@pytest.mark.parametrize("anderson", [0, 4])
def test_the_gradient_of_a_fixed_point_runs_in_one_loop(step, anderson, monkeypatch):
    A, b = problem()
    size = float(b.abs().mean())
    prior = STEPS[step](size if step == "steady" else 0.03 * size)
    prior.randshift = False
    found = []
    for native in (True, False):
        block = mr.ADMMBlock(copy.deepcopy(prior))
        block.native = native
        x0 = b.clone().requires_grad_()
        solve = mr.FixedPoint(block, 60, 1e-6, anderson=anderson)
        with monkeypatch.context() as m:
            if native:  # nothing is left for a loop in Python
                m.delattr("mrlang._fixed_point._anderson")
            x = solve(A.N, x0)
            x.abs().square().sum().backward()
        found.append((x.detach(), x0.grad))
    for mine, theirs in zip(*found, strict=True):
        torch.testing.assert_close(
            mine, theirs, rtol=0, atol=2e-3 * float(theirs.abs().max())
        )


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    """The version for a card, compiled for the CPU."""
    if card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir():
        pytest.skip("no g++, or no C++ sources")
    names = "solvers", "wavelet", "low_rank"
    out = tmp_path_factory.mktemp("card")
    return types.SimpleNamespace(**{n: card_on_host.library(n, out) for n in names})


@pytest.mark.parametrize("step", STEPS)
def test_the_kernels_of_a_card(step, card, monkeypatch):
    A, b = problem()
    w, wanted, calls = weight_for(step, b), None, []
    room = torch.empty(card.solvers.mrlang_cuda_solver_scalars(), dtype=torch.float64)
    fn = card.solvers.mrlang_cuda_layer
    fn.restype, fn.argtypes = ctypes.c_int64, [ctypes.c_void_p] * 3
    init = _native.ProxStep.__init__

    def layer(f, _threads):
        calls.append(1)
        return fn(f, room.data_ptr(), None)

    def pointer(f):
        return ctypes.cast(f, ctypes.c_void_p)

    def made(self, *args, **how):
        init(self, *args, **how)
        if self.c.kind == _native.PROX_WAVELET:
            self.c.function = pointer(card.wavelet.mrlang_cuda_wavelet)
            self.c.levels = pointer(card.wavelet.mrlang_cuda_wavelet_levels)
        elif self.c.kind == _native.PROX_LOW_RANK:
            self.c.function = pointer(card.low_rank.mrlang_cuda_low_rank)
            self.c.derivative = pointer(card.low_rank.mrlang_cuda_low_rank_derivative)

    card_side = types.SimpleNamespace(mrlang_cpu_layer=layer)
    for on_card in (False, True):
        weight = torch.nn.Parameter(torch.tensor(w))
        block = mr.ISTBlock(STEPS[step](weight), step=torch.tensor(0.4))
        if on_card:
            monkeypatch.setattr(_native.ProxStep, "__init__", made)
            monkeypatch.setattr(
                _native, "solver_library", lambda kind, wide=False: card_side
            )
        got = gradients(block, A, b)
        wanted = wanted or got
    assert calls
    for mine, theirs in zip(got, wanted, strict=True):
        size = float(theirs.abs().max())
        torch.testing.assert_close(mine, theirs, rtol=0, atol=2e-5 * size)
