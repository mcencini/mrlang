"""Many steps of a block as one loop in C++ (``_turns.py``): the same numbers as the
steps one after another, and nothing of the caller's is written into."""

import mrlang as mr
import pytest
import torch
from mrlang import _fixed_point, _tape, _turns
from test_blocks import problem

P = mr.priors


def infimal(axes):
    along = (1.0,) * (len(axes) - 1)
    first = P.TotalVariation(axes, 0.03, scales=(*along, 0.3))
    second = P.TotalGeneralizedVariation(axes, 0.02, scales=(0.3, *along))
    return P.InfimalConvolution(first, second)


BLOCKS = {
    "ist": lambda A, ax: mr.ISTBlock(P.L1(0.1)),
    "fista": lambda A, ax: mr.FISTABlock(P.L1(0.1), hogwild=True),
    "positive": lambda A, ax: mr.FISTABlock(P.NonNegative()),
    "admm": lambda A, ax: mr.ADMMBlock(P.TotalVariation(ax, 0.03), cg_iters=3),
    "admm, several rho": lambda A, ax: mr.ADMMBlock(
        [P.TotalVariation(ax, 0.03), P.L1(0.1)], cg_iters=3, rho=[0.5, 1.0, 1.0, 2.0]
    ),
    "admm, preconditioned": lambda A, ax: mr.ADMMBlock(
        P.TotalVariation(ax, 0.03), precond=mr.Circulant(A), rho=[0.5, 0.5, 1.0]
    ),
    "admm, tgv": lambda A, ax: mr.ADMMBlock(
        P.TotalGeneralizedVariation(ax, 0.03), cg_iters=3, cg_tol=0.0
    ),
    "admm, infimal": lambda A, ax: mr.ADMMBlock(infimal(ax), cg_iters=3),
    "pridu": lambda A, ax: mr.PRIDUBlock(
        [P.L1(0.1), P.TotalVariation(ax, 0.03), P.TotalGeneralizedVariation(ax, 0.03)]
    ),
}


class Loops:
    """What went through ``_turns.run``."""

    def __init__(self, patch) -> None:
        self.found, self.on, run = [], True, _turns.run

        def spy(block, state, *args, **how):
            if not self.on:
                return state, 0, False
            made = run(block, state, *args, **how)
            self.found.append(made[1:])
            return made

        patch.setattr(_turns, "run", spy)


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("name", BLOCKS)
def test_steps_in_one_loop(name, warm, monkeypatch):
    monkeypatch.setenv("MRLANG_HALVES", "0")  # the same numbers, and all but the last
    A, b = problem("cpu", (8, 10, 6))
    x0 = 0.1 * b if warm else None
    given = b.clone()
    net = mr.Unrolled(BLOCKS[name](A, (-3, -2, -1)), 9)
    loops = Loops(monkeypatch)
    got = net(A.N, b, x0)
    less = "admm" in name  # which ends with the last solve
    assert loops.found == [(9 - less, False)]
    assert torch.equal(b, given) and (x0 is None or torch.equal(x0, 0.1 * given))
    loops.on = False
    assert torch.equal(got, net(A.N, b, x0))


@pytest.mark.parametrize("name", ["ist", "admm", "admm, infimal", "pridu"])
def test_a_loop_ends_where_nothing_moves(name, monkeypatch):
    A, b = problem("cpu", (8, 10, 6))
    model = mr.FixedPoint(BLOCKS[name](A, (-3, -2, -1)), 200, 1e-3)
    loops = Loops(monkeypatch)
    got, taken = model(A.N, b), model.iterations
    assert loops.found == [(taken, True)] and 5 < taken < 200
    loops.on = False
    assert torch.equal(got, model(A.N, b)) and model.iterations == taken


@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("name", ["ist", "admm", "admm, tgv", "admm, infimal", "pridu"])
def test_the_gradient_of_a_fixed_point_is_one_loop(name, learned, monkeypatch):
    A, b = problem("cpu", (8, 10, 6))
    make = BLOCKS[name] if name != "ist" else lambda A, ax: mr.ISTBlock(P.L1(0.01), eigen=True)  # fmt: skip # noqa: E501
    own, taken = _tape.iterated, []

    def spy(*args):
        found = None if taken else own(*args)
        taken.append(found is not None)
        return found

    monkeypatch.setattr(_fixed_point._tape, "iterated", spy)
    results = []
    for _ in range(2):  # in C++, and then not
        block, image = make(A, (-3, -2, -1)), b.clone().requires_grad_()
        settings = list(block.parameters()) if learned else []
        for p in settings:
            p.requires_grad_()
        model = mr.FixedPoint(block, 40, 1e-3)
        model(A.N, image).abs().square().sum().backward()
        found = [p.grad for p in settings if p.grad is not None]
        results.append([model.backward_iterations, image.grad, *found])
    assert taken == [True, False]
    (count, *got), (want, *all_) = results
    assert count == want > 1 and len(got) == len(all_)
    for g, w in zip(got, all_, strict=True):  # of a setting: a small difference
        assert float((g - w).norm()) <= (1e-2 if w.dim() < 1 else 1e-5) * float(
            w.norm()
        )


@pytest.mark.parametrize("name", ["tv", "l1", "both", "tgv"])
def test_steps_around_an_operator_that_is_learned(name):
    """PyTorch runs the solves: the arrays of the step before stay as they are for
    what the step reads after that."""
    g = torch.Generator().manual_seed(2)
    maps = torch.randn(3, 9, 8, dtype=torch.complex64, generator=g)
    mask = (torch.rand(9, 8, generator=g) < 0.6).float()
    b = torch.randn(9, 8, dtype=torch.complex64, generator=g)
    tv, l1 = P.TotalVariation((0, 1), 0.02), P.L1(0.01)
    tgv = P.TotalGeneralizedVariation((0, 1), 0.02)
    prior = {"tv": tv, "l1": l1, "both": [tv, l1], "tgv": tgv}[name]
    results = []
    for native in (True, False):
        block = mr.ADMMBlock(prior, cg_iters=30)
        block.native = native
        S = maps.clone().requires_grad_()
        x = mr.Unrolled(block, 4)(mr.Sense(S, mask=mask).N, b)
        x.abs().square().sum().backward()
        results.append((x.detach(), S.grad))
    for got, want in zip(*results, strict=True):
        assert float((got - want).norm()) < 2e-5 * float(want.norm())


def test_a_prior_in_python_keeps_its_steps_apart(monkeypatch):
    """And so does a block of one's own, which may look at its arrays."""
    A, b = problem("cpu", (16, 12))

    class Own(mr.ISTBlock):
        def iterate(self, t, s):
            assert isinstance(s.x, torch.Tensor)
            return super().iterate(t, s)

    class Slow(P.L1):
        def prox(self, v, step):
            return super().prox(v, step)

    loops = Loops(monkeypatch)
    for block in (mr.ISTBlock(Slow(0.1)), Own(P.L1(0.1))):
        assert mr.Unrolled(block, 4)(A.N, b).isfinite().all()
    assert loops.found == [(0, False)] * 2


def test_a_learned_setting_is_recorded(monkeypatch):
    A, b = problem("cpu", (16, 12))
    loops = Loops(monkeypatch)
    block = mr.ISTBlock(P.L1(0.1))
    block.step.requires_grad_()
    mr.Unrolled(block, 4)(A.N, b).abs().sum().backward()
    assert block.step.grad and not loops.found
    with torch.no_grad():
        mr.Unrolled(block, 4)(A.N, b)
    assert loops.found == [(4, False)]
