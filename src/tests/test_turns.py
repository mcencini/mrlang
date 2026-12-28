"""Many steps of a block as one loop in C++ (``_turns.py``): the same numbers as the
steps one after another, and nothing of the caller's is written into."""

import math
from functools import partial

import mrlang as mr
import pytest
import torch
from mrlang import _fixed_point, _reading, _tape, _turns
from test_algebra import rel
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
    monkeypatch.setenv("MRLANG_HALVES", "0")  # the same numbers
    A, b = problem("cpu", (8, 10, 6))
    x0 = 0.1 * b if warm else None
    given = b.clone()
    net = mr.Unrolled(BLOCKS[name](A, (-3, -2, -1)), 9)
    loops = Loops(monkeypatch)
    got = net(A.N, b, x0)
    assert loops.found == [(9, False)]
    assert torch.equal(b, given) and (x0 is None or torch.equal(x0, 0.1 * given))
    loops.on = False
    want = net(A.N, b, x0)
    # Where the loop's ADMM forms its residual anew, only rounding differs.
    assert rel(got, want) < 1e-6 if name.startswith("admm") else torch.equal(got, want)


@pytest.mark.parametrize("name", ["ist", "admm", "admm, infimal", "pridu"])
def test_a_loop_ends_where_nothing_moves(name, monkeypatch):
    A, b = problem("cpu", (8, 10, 6))
    model = mr.FixedPoint(BLOCKS[name](A, (-3, -2, -1)), 200, 1e-3)
    loops = Loops(monkeypatch)
    got, taken = model(A.N, b), model.iterations
    assert loops.found == [(taken, True)] and 5 < taken < 200
    loops.on = False
    want = model(A.N, b)
    if name.startswith("admm"):  # the loop forms its residual anew now and then
        assert rel(got, want) < 1e-5 and abs(model.iterations - taken) < 2
    else:
        assert torch.equal(got, want) and model.iterations == taken


def pointed(name, A):
    """A block that comes to a point."""
    if name == "ist":
        return mr.ISTBlock(P.L1(0.01), eigen=True)
    return BLOCKS[name](A, (-3, -2, -1))


@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("name", ["ist", "admm", "admm, tgv", "admm, infimal", "pridu"])
def test_the_gradient_of_a_fixed_point_is_one_loop(name, learned, monkeypatch):
    A, b = problem("cpu", (8, 10, 6))
    own, taken = _tape.iterated, []
    monkeypatch.setattr(_fixed_point._tape, "settled", lambda *args: None)

    def spy(*args):
        found = None if taken else own(*args)
        taken.append(found is not None)
        return found

    monkeypatch.setattr(_fixed_point._tape, "iterated", spy)
    results = []
    for _ in range(2):  # in C++, and then not
        block, image = pointed(name, A), b.clone().requires_grad_()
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


@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("tol", [0.0, 1e-2, 1e-6])
@pytest.mark.parametrize("name", ["ist", "pridu", "admm"])
def test_the_gradient_of_a_fixed_point_holds_no_last_term(
    name, tol, learned, monkeypatch
):
    """The gradient of a point is one state that goes round, but for a step with a
    linear solve: that may stop early only where it is given a small term."""
    A, b = problem("cpu", (8, 10, 6))
    own, on, make, taken, held = _tape.settled, True, _tape._iterating, [], []

    def spy(*args):
        found = own(*args) if on else None
        taken.append(found is not None)
        return found

    def made(*args):
        found = make(*args)
        held.append(sum(math.prod(c) for c in found[1].cells))
        return found

    monkeypatch.setattr(_fixed_point._tape, "settled", spy)
    monkeypatch.setattr(_tape, "_iterating", made)
    results, counts = [], []
    for on in (True, False):  # noqa: B007
        block, image = pointed(name, A), b.clone().requires_grad_()
        settings = list(block.parameters()) if learned else []
        for p in settings:
            p.requires_grad_()
        model = mr.FixedPoint(block, 40 if tol else 12, tol)
        out = model(A.N, image)
        out.abs().square().sum().backward()
        found = [p.grad for p in settings if p.grad is not None]
        results.append([image.grad, *found])
        counts.append(model.backward_iterations)
    once = name != "admm" and tol != 1e-6
    assert taken == [once, False] and counts[0] == counts[1] <= (40 if tol else 12)
    assert tol != 1e-2 or counts[0] < 40
    # Of one array, the gradient from outside is as large as the last term.
    assert not once or held[0] < held[1] + (name == "ist")
    for g, w in zip(*results, strict=True):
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


class Small(torch.nn.Module):
    """A network that is not linear, and fails where it is told to."""

    fails = None

    def __init__(self) -> None:
        super().__init__()
        self.net, self.seen = torch.nn.Conv2d(2, 2, 3, padding=1), 0
        with torch.no_grad():
            self.net.weight.mul_(0.3)

    def forward(self, x):
        self.seen += 1
        if self.seen == self.fails:
            raise ArithmeticError("the network's own")
        return self.net(x).tanh()


def denoised(net):
    how = {"patch": None, "spatial": 2, "scale": None, "dtype": None}
    return P.ImplicitPrior(mr.Denoiser(net, device="cpu", **how))


NETWORKS = {
    "ist": lambda p, ax: mr.ISTBlock(p),
    "fista": lambda p, ax: mr.FISTABlock(p),
    "admm": lambda p, ax: mr.ADMMBlock(p, cg_iters=3),
    "admm, more": lambda p, ax: mr.ADMMBlock(
        [P.TotalVariation(ax, 0.03), p], cg_iters=3, rho=[0.5, 1.0, 1.0, 2.0]
    ),
    "admm, learned": lambda p, ax: mr.ADMMBlock(
        p, cg_iters=3, rho=torch.tensor([0.5, 1.0, 1.0, 2.0])
    ),
    "pridu": lambda p, ax: mr.PRIDUBlock([p, P.TotalVariation(ax, 0.03)]),
}


@pytest.mark.parametrize("name", NETWORKS)
def test_a_network_is_called_from_the_loop(name, monkeypatch):
    """Its numbers are those of the steps one after another, as often as it runs."""
    torch.manual_seed(1)
    A, b = problem("cpu", (6, 16, 12))
    monkeypatch.setattr(_tape._native, "LENT", 0)  # small arrays go as well
    net, loops = Small(), Loops(monkeypatch)
    block = NETWORKS[name](denoised(net), (0, 1, 2))
    with torch.no_grad():
        mr.Unrolled(block, 2)(A.N, b)  # its first call is one more, to measure
        loops.found.clear()
        net.seen = 0
        x = mr.Unrolled(block, 5)(A.N, b)
        count, net.seen, loops.on = net.seen, 0, False
        want = mr.Unrolled(block, 5)(A.N, b)
    assert count == net.seen
    assert all(done >= 4 for done, _ in loops.found) and loops.found
    # Alone, a primal-dual step forms the dual before the network, not where it is read.
    exact = 3e-6 if name == "pridu" else 1e-6
    assert float((x - want).norm()) <= exact * float(want.norm())


@pytest.mark.parametrize("prior, most", [("tv", 6), ("tgv", 17)])
def test_what_primal_dual_steps_hold(prior, most, monkeypatch):
    """In images, with ``b``: four, the factors, a half for each entry of a dual,
    and for the field and what it is extrapolated to three each."""
    A, b = problem("cpu", (16, 16, 12))
    of = P.TotalVariation if prior == "tv" else P.TotalGeneralizedVariation
    held, repeat = [], _tape.Compiled.repeat

    def seen(self, *args, **kwargs):
        sizes = [torch.Size(s).numel() for s in self.cells]
        held.append(sum(sizes) / b.numel())
        return repeat(self, *args, **kwargs)

    monkeypatch.setattr(_tape.Compiled, "repeat", seen)
    got = mr.pridu(A.N, b, of((0, 1, 2), 0.05), iters=20)
    monkeypatch.setenv("MRLANG_HALVES", "0")
    want = mr.pridu(A.N, b, of((0, 1, 2), 0.05), iters=20)
    assert held[0] <= most + 1 and held[0] < held[1]
    assert float((got - want).norm()) < 1e-4 * float(want.norm())


@pytest.mark.parametrize("anderson", [0, 3])
def test_a_fixed_point_of_a_network_is_one_loop(anderson, monkeypatch):
    torch.manual_seed(1)
    A, b = problem("cpu", (6, 16, 12))
    net, loops = Small(), Loops(monkeypatch)
    block, found = mr.ADMMBlock(denoised(net), cg_iters=3), []
    for loops.on in (True, False):
        net.zero_grad()
        x = mr.FixedPoint(block, 8, 0.0, anderson=anderson)(A.N, b)
        x.abs().square().sum().backward()
        found.append((x.detach(), net.net.weight.grad.clone()))
    assert loops.found
    for got, want in zip(*found, strict=True):
        assert float((got - want).norm()) < 1e-4 * float(want.norm())


def test_what_a_network_raises_ends_the_loop():
    A, b = problem("cpu", (6, 16, 12))
    net = Small()
    solve = mr.Unrolled(mr.ADMMBlock(denoised(net)), 5)
    with torch.no_grad():
        want = solve(A.N, b)
        net.seen, net.fails = 0, 3
        with pytest.raises(ArithmeticError, match="own"):
            solve(A.N, b)
        assert net.seen == 3
        net.fails = None
        assert torch.equal(solve(A.N, b), want)


INSIDE = {
    "normal": lambda A, x: A.N(x),
    "forward": lambda A, x: A(x),
    "cg": lambda A, x: mr.cg(A.N, x, lam=0.1, iters=3),
    "fista": lambda A, x: mr.fista(A.N, x, P.L1(0.1), iters=3),
    "admm": lambda A, x: mr.admm(A.N, x, P.TotalVariation((0, 1), 0.1), iters=3),
    "loop": lambda A, x: mr.Unrolled(mr.ADMMBlock(P.L1(0.1), cg_iters=3), 3)(A.N, x),
    "prox": lambda A, x: P.Wavelet((0, 1), 0.1).prox(x + 0, 1.0),
}


@pytest.mark.parametrize("before", [False, True], ids=["first", "after a run"])
@pytest.mark.parametrize("what", INSIDE)
def test_a_network_with_mrlang_inside_is_not_read(what, before):
    """Reading what a network costs hands on arrays without values: no kernel may
    run on them, and nothing of them may stay with the operator."""

    def run(A, x):
        out = INSIDE[what](A, x)
        return out if isinstance(out, torch.Tensor) else out[0]

    for gradient in (False, True):
        A, b = problem("cpu", (16, 12))
        fresh, _ = problem("cpu", (16, 12))
        if before:
            run(A, b)
        given = [b.clone().requires_grad_(gradient)]
        assert _reading.read(partial(run, A), given, [], gradient) is None
        with torch.no_grad():
            assert torch.equal(run(A, b), run(fresh, b))


def test_a_loop_inside_the_loop():
    """A network that solves with the same operator, whose lists are running."""
    A, b = problem("cpu", (16, 12))

    class Inside(torch.nn.Module):
        def forward(self, x):
            z = torch.view_as_complex(x.movedim(1, -1).contiguous())[0]
            z = mr.Unrolled(mr.ADMMBlock(P.L1(0.1), cg_iters=3), 3)(A.N, z)
            return torch.view_as_real(0.1 * z)[None].movedim(-1, 1)

    block = mr.ADMMBlock([denoised(Inside()), P.L1(0.1)], cg_iters=3)
    with torch.no_grad():
        assert mr.Unrolled(block, 4)(A.N, b).isfinite().all()
