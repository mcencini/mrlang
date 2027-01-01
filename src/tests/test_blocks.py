"""Iterations of the proximal solvers as layers (``_blocks.py``, ``_tape.py``): the
lists that C++ runs against the same operations in PyTorch, against bartorch, and
their fixed points against the converged solvers."""

import copy
import dataclasses
import gc
import itertools
import math
import pickle
import sys
import types
import weakref

import card_on_host
import mrlang as mr
import pytest
import torch
import torch.utils.checkpoint
from mrlang import _blocks, _native, _parts, _smooth, _stream, _tape, _turns, _unrolled
from mrlang._runtime import solver_library
from test_algebra import DEVICES, rel
from test_native_solvers import Dense, cplx, problem

P = mr.priors


def low_rank(weight, **options):
    return P.LocallyLowRank((-1,), weight, block=4, randshift=False, **options)


class Damp(torch.nn.Module):
    """A small smooth network."""

    def __init__(self, a=0.3):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor(a))

    def forward(self, v):
        return v * torch.exp(-self.a * v.abs().square())


def number(value, learned, device):
    return torch.nn.Parameter(torch.tensor(value, device=device)) if learned else value


def blocks(A, learned, device):
    def w(value):
        return number(value, learned, device)

    def net():
        return P.ImplicitPrior(Damp().to(device))

    tv, solve = (-2, -1), {"cg_iters": 30, "cg_tol": 0.0}
    several = [P.L1(w(0.1)), P.TotalVariation(tv, w(0.1)), P.L2(w(0.2))]
    several += [net(), P.NonNegative()]
    return {
        "ist": lambda: mr.ISTBlock(P.L1(w(0.3)), step=0.2),
        "ist, joint": lambda: mr.ISTBlock(P.L1(w(0.3), 0), step=0.2),
        "ist, L2": lambda: mr.ISTBlock(P.L2(w(0.3)), step=0.2),
        "ist, no weight": lambda: mr.ISTBlock(P.L1(0.0), step=0.2),
        "ist, positive": lambda: mr.ISTBlock(P.NonNegative(), step=0.2),
        "ist, network": lambda: mr.ISTBlock(net(), step=0.2),
        "fista": lambda: mr.FISTABlock(P.L1(w(0.3)), step=0.2),
        "admm": lambda: mr.ADMMBlock(P.L1(w(0.1)), **solve),
        "admm, tv": lambda: mr.ADMMBlock(P.TotalVariation(tv, w(0.1)), **solve),
        "admm, tgv": lambda: mr.ADMMBlock(
            P.TotalGeneralizedVariation(tv, w(0.1)), **solve
        ),
        "admm, tgv, 1-D": lambda: mr.ADMMBlock(
            [P.TotalGeneralizedVariation(-1, w(0.1)), P.L1(w(0.1))], **solve
        ),
        "admm, tgv, tv": lambda: mr.ADMMBlock(
            [
                P.TotalVariation(tv, w(0.1)),
                P.TotalGeneralizedVariation(tv, w(0.1), alpha=(0.5, 1.0)),
            ],
            rho=[0.5, 0.7, 0.9],
            **solve,
        ),
        "admm, several": lambda: mr.ADMMBlock(several, rho=[0.5, 0.7, 0.9], **solve),
        "ist, low rank": lambda: mr.ISTBlock(low_rank(w(0.05)), step=0.2),
        "admm, low rank": lambda: mr.ADMMBlock(low_rank(w(0.05)), **solve),
        "admm, circulant": lambda: mr.ADMMBlock(
            several[:2], precond=mr.Circulant(A), **solve
        ),
        # Before it has converged, a step that is lost shows.
        "admm, a few steps": lambda: mr.ADMMBlock(
            several[:2], precond=mr.Circulant(A), cg_iters=4, cg_tol=0.0
        ),
        "pridu": lambda: mr.PRIDUBlock(P.TotalVariation(tv, w(0.1))),
        "pridu, several": lambda: mr.PRIDUBlock(several),
        "pridu, tgv": lambda: mr.PRIDUBlock(
            [
                P.L1(w(0.1)),
                P.TotalGeneralizedVariation(tv, w(0.1)),
                P.TotalVariation(tv, w(0.1)),
                P.TotalGeneralizedVariation(-1, w(0.1), alpha=(0.5, 1.0)),
            ]
        ),
        "relaxed": lambda: Relaxed(P.L1(w(0.3)), 0.2, 0.8),
    }


class Relaxed(mr.ProximalBlock):
    """The example in the documentation of ``mr.ProximalBlock``."""

    State = mr.ISTBlock.State

    def __init__(self, prior, step, relax):
        super().__init__([prior])
        self.size, self.relax = self.setting(step), self.setting(relax)

    def start(self, normal, b, x0=None):
        return self.State(torch.zeros_like(b) if x0 is None else x0, b)

    def iterate(self, t, s):
        tau, a = self.value(self.size), self.value(self.relax)
        w = t.sum((1.0, s.x), (-tau, t.normal(s.x)), (tau, s.b))
        z = t.prox(self.prior_at(0, s.k), w, tau)
        return {"x": t.sum((1.0 - a, s.x), (a, z))}


def unrolled(block, A, b, x0=None, steps=3, native=True):
    """The image after some steps, and its gradients."""
    block.native = native
    given = [t.clone().requires_grad_() for t in (b, x0) if t is not None]
    state = block.start(A.N, *given)
    for _ in range(steps):
        state = block(state, A.N)
    out = block.output(state)
    given += [p for p in block.parameters() if p.requires_grad]
    g = cplx(*out.shape, seed=9).to(out)
    return [out.detach(), *torch.autograd.grad(out, given, g, allow_unused=True)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("name", list(blocks(None, False, "cpu")))
def test_a_step_in_cpp_is_the_step_in_pytorch(name, learned, device):
    A, b = problem(device, (16, 12))
    block = blocks(A, learned, device)[name]()
    if learned:
        block.requires_grad_()
    for x0 in (None, cplx(*b.shape, seed=5).to(device)):
        want = unrolled(block, A, b, x0, native=False)
        got = unrolled(block, A, b, x0)
        for a, c in zip(got, want, strict=True):
            assert (a is None) == (c is None)
            if a is not None and float(c.abs().max()) > 0:
                # The gradient of one number is a sum that can cancel: the data
                # moved by its rounding changes one here by 1.2e-5.
                assert rel(a, c) < (2e-5 if c.dim() else 1e-4)
            elif a is not None:
                assert not a.any()


@pytest.mark.parametrize("held", [0.0, 1.0])
def test_a_preconditioner_is_planned_before_it_has_numbers(held, monkeypatch):
    """New memory often holds the same number everywhere, a large array always: that is
    no reason to leave out the transforms around weights still to come."""
    monkeypatch.setattr(
        torch, "empty_like", lambda t, **k: torch.full_like(t, held, **k)
    )
    A, b = problem("cpu", (16, 12))
    block = blocks(A, False, "cpu")["admm, a few steps"]()
    want = unrolled(block, A, b, native=False)[0]
    assert rel(unrolled(block, A, b)[0], want) < 2e-5


@pytest.mark.parametrize("name", ["ist", "fista", "ist, positive"])
def test_a_step_in_double_precision(name):
    A, b = problem("cpu", (16, 12))
    A, b = types.SimpleNamespace(N=Dense(A).N), b.to(torch.complex128)
    block = blocks(None, True, "cpu")[name]().requires_grad_()
    want = unrolled(block, A, b, native=False)
    for a, c in zip(unrolled(block, A, b), want, strict=True):
        assert rel(a, c) < 1e-11


@pytest.mark.parametrize("held", [lambda t: t, lambda t: (t,)], ids=["array", "tuple"])
@pytest.mark.parametrize("name", ["tv", "tgv", "tv by pridu", "network", "fista"])
def test_a_hook_that_holds_what_is_saved_changes_no_gradient(name, held):
    """``saved_tensors_hooks`` keep an array as an object of Python, which PyTorch does
    not count: the next step may still not write into it, nor give its memory away."""
    A, b = well_posed("cpu", (8, 16, 12))
    net = torch.nn.Conv3d(2, 2, 3, padding=1)
    # In full precision and on the processor: in halves, and in a card's convolutions
    # (PyTorch lets them round to 1e-3), the number of patches at a time tells.
    how = {"channels": 0, "randshift": False, "scale": None, "dtype": None}
    how["device"] = "cpu"
    D = mr.Denoiser(net, 8, **how)
    axes = (-3, -2, -1)
    block = {
        "tv": lambda: mr.ADMMBlock(P.TotalVariation(axes, 0.1), cg_iters=4),
        "tgv": lambda: mr.ADMMBlock(P.TotalGeneralizedVariation(axes, 0.1), cg_iters=4),
        "tv by pridu": lambda: mr.PRIDUBlock(
            P.TotalVariation(axes, 0.1), eigen=False, step=0.1
        ),
        "network": lambda: mr.ADMMBlock(P.ImplicitPrior(D), cg_iters=4),
        "fista": lambda: mr.FISTABlock(P.L1(0.1), step=0.3),
    }[name]()
    layers = mr.Unrolled(block, 4)
    given = [b.requires_grad_(), *(v.requires_grad_() for v in layers.parameters())]

    def gradients():
        loss = layers(A.N, b).abs().square().sum()
        return torch.autograd.grad(loss, given)

    def back(t):
        return t[0] if isinstance(t, tuple) else t

    want = gradients()
    with torch.autograd.graph.saved_tensors_hooks(held, back):
        some = gradients()
    assert all(rel(a, c) < 1e-5 for a, c in zip(some, want, strict=True))
    # What users meet them in.
    with torch.autograd.graph.save_on_cpu():
        some = gradients()
    assert all(rel(a, c) < 1e-5 for a, c in zip(some, want, strict=True))
    whole = torch.utils.checkpoint.checkpoint(
        lambda b: layers(A.N, b).abs().square().sum(), b, use_reentrant=False
    )
    some = torch.autograd.grad(whole, given)
    assert all(rel(a, c) < 1e-5 for a, c in zip(some, want, strict=True))


def test_what_a_step_keeps_for_its_gradient():
    A, b = problem("cpu", (16, 12))

    def kept(block):
        found = {}

        def pack(t):
            if t.numel() >= b.numel():
                found[t.untyped_storage().data_ptr()] = t.numel()
            return t

        state = block.start(A.N, b.clone().requires_grad_())
        for _ in range(8):
            state = block(state, A.N)
        found.clear()
        state = block.start(A.N, b.clone().requires_grad_())
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            for _ in range(8):
                state = block(state, A.N)
        return sum(found.values()) / b.numel() / 8

    assert kept(mr.ISTBlock(P.L1(0.1))) <= 1
    assert kept(mr.FISTABlock(P.L1(0.1))) <= 1
    assert kept(mr.ADMMBlock(P.L1(0.1))) <= 1
    assert kept(mr.ADMMBlock(P.TotalVariation((-2, -1), 0.1))) <= 2
    assert kept(mr.ISTBlock(P.L2(0.1))) == 0
    assert kept(mr.ISTBlock(low_rank(0.1))) <= 1
    assert kept(mr.ADMMBlock(low_rank(0.1))) <= 1
    assert kept(mr.ADMMBlock(low_rank(0.1, overlapping=True))) <= 1


class Halved(torch.autograd.Function):
    """A network's place in a step, that keeps nothing itself."""

    @staticmethod
    def forward(ctx, v):
        return 0.5 * v

    @staticmethod
    def backward(ctx, grad):
        return 0.5 * grad


@pytest.mark.parametrize("training", [True, False])
def test_no_image_of_the_last_iteration_stays_beside_a_network(training, monkeypatch):
    """What is left of ADMM's equation has no gradient, and its array is free too."""
    monkeypatch.setattr(_native, "LENT", 0)
    normal, b, alive = mr.Diagonal(torch.rand(9, 8, 7)), cplx(9, 8, 7), []
    run = _smooth._descend
    # Those another library kept from ``torch.func``'s transforms have no memory.
    traced = torch._C._functorch.is_functorch_wrapped_tensor

    def counted(*given):
        size = b.numel() * 8
        there = [t for t in gc.get_objects() if isinstance(t, torch.Tensor) and not t.is_meta and not traced(t) and t.untyped_storage().nbytes() == size]  # fmt: skip # noqa: E501
        alive.append(len({t.data_ptr() for t in there}))
        copies = {t.data_ptr() for t in there if t.shape == b.shape and torch.equal(t, given[1])}  # fmt: skip # noqa: E501
        assert len(copies) == 1  # the step reads the only one
        return run(*given)

    monkeypatch.setattr(_smooth, "_descend", counted)
    net = mr.nets.WCRR.pretrained().requires_grad_()
    prior = mr.priors.SmoothPrior(net, 0.01, sigma=0.05)
    block = mr.ADMMBlock(prior, rho=0.4, cg_iters=5, cg_tol=0.0)
    with torch.set_grad_enabled(training):
        x = mr.Unrolled(block, 5)(normal, b)
    block.native = False
    monkeypatch.setattr(_smooth, "_descend", run)
    assert rel(x, mr.Unrolled(block, 5)(normal, b)) < 1e-5
    # The result of every proximal step stays for the gradient; that array was a third.
    assert alive[3] <= alive[1] + 2 * training


@pytest.mark.parametrize("last", [True, False])
@pytest.mark.parametrize(
    "learned, rho, images",
    [
        ("", 0.4, 0),
        ("rho", 0.4, 1),
        ("alpha", 0.4, 1),
        ("rho alpha", 0.4, 2),
        ("rho alpha", [0.4, 0.5, 0.7, 0.6], None),
    ],
)
def test_a_learned_scalar_of_admm_keeps_one_array(learned, rho, images, last):
    A, b = problem("cpu", (16, 12))
    network = types.SimpleNamespace(
        prox=lambda v, step: Halved.apply(v), transform=lambda shape: None
    )

    def solve(native, iterations=4):
        block = mr.ADMMBlock(network, rho=rho, alpha=1.5, cg_iters=30, cg_tol=1e-7)
        block.native = native
        for name in learned.split():
            getattr(block, name).requires_grad_()
        image = b.clone().requires_grad_()
        state, kept = block.start(A.N, image), {}

        def keep(t):
            kept[t.untyped_storage().data_ptr()] = t
            return t

        with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
            for _ in range(iterations):
                state = block(state, A.N)
        kept = sum(t.shape == b.shape for t in kept.values())
        # With the image alone, the last step has a gradient for one output only.
        out = state.x if last else state.x + 0.3 * state.z[0] - 0.2 * state.u[0]
        out.abs().square().sum().backward()
        scalars = [getattr(block, name).grad for name in learned.split()]
        return kept, [image.grad, *scalars]

    kept, grads = solve(True)
    if images is not None:
        assert kept - solve(True, 2)[0] == 2 * images
    for g, w in zip(grads, solve(False)[1], strict=True):
        assert rel(g, w) < 2e-4


def test_the_operations_of_a_step():
    A, b = problem("cpu", (16, 12))
    ops = {}
    for name in ("ist", "ist, network", "admm, several", "pridu"):
        block = blocks(A, False, "cpu")[name]()
        state = block.start(A.N, b)
        ops[name] = block.operations(state, A.N)
        made = {w for op in ops[name] for w in op.writes}
        given = {r for op in ops[name] for r in op.reads} - made
        names = {f.name for f in dataclasses.fields(state)}
        assert {g.split("[")[0] for g in given} <= names
        assert "x'" in made
    assert [o.kind for o in ops["ist"]] == ["prox", "operator", "combine"]
    assert ops["ist"][1].what is A.N or ops["ist"][1].what.ishape == b.shape
    assert [o.native for o in ops["ist, network"]] == [False, True, True]
    kinds = [o.kind for o in ops["admm, several"]]
    assert kinds.count("solve") == 1 and kinds.count("prox") >= 3
    assert "in PyTorch" in str(ops["ist, network"][0])


def test_blocks_are_ordinary_modules():
    A, b = problem("cpu", (16, 12))
    prior = [P.L1(torch.nn.Parameter(torch.tensor(0.1))), P.ImplicitPrior(Damp())]
    block = mr.ADMMBlock(prior).requires_grad_()
    want = unrolled(block, A, b)
    for other in (copy.deepcopy(block), pickle.loads(pickle.dumps(block))):
        for a, c in zip(unrolled(other, A, b), want, strict=True):
            assert torch.equal(a, c)
        assert not {id(p) for p in other.parameters()} & {
            id(p) for p in block.parameters()
        }
    model = mr.Unrolled(block, 3)
    half = {k: (0.5 * p).detach() for k, p in model.named_parameters()}
    got = torch.func.functional_call(model, half, (A.N, b))
    with torch.no_grad():
        for p in block.parameters():
            p.mul_(0.5)
    assert rel(got, model(A.N, b)) < 1e-6
    assert rel(got, want[0]) > 1e-3
    before = unrolled(block, A, b)
    block.to(torch.float32)
    for a, c in zip(unrolled(block, A, b), before, strict=True):
        assert rel(a, c) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_learned_maps_reach_through_a_step(device):
    _, b = problem(device, (16, 12))
    maps = cplx(3, 16, 12, seed=8).to(device) / 2
    kinds = (
        lambda: mr.ISTBlock(P.L1(0.1), step=0.2),
        lambda: mr.ADMMBlock(P.L1(0.1), cg_iters=30, cg_tol=0.0),
    )
    for make in kinds:
        made = []
        for native in (True, False):
            m = maps.clone().requires_grad_()
            block = make()
            made.append(unrolled(block, mr.Sense(m), b, native=native)[0])
            state = block.start(mr.Sense(m).N, b)
            for _ in range(2):
                state = block(state, mr.Sense(m).N)
            block.output(state).abs().square().sum().backward()
            made.append(m.grad)
        assert rel(made[0], made[2]) < 1e-5
        assert rel(made[1], made[3]) < 1e-4


def test_a_step_on_several_images():
    A, b = problem("cpu", (16, 12))
    many = torch.stack([b, 2 * b.flip(0)]).requires_grad_()
    block = mr.ISTBlock(P.L1(0.1), step=0.2)
    out = block.output(block(block.start(A.N, many), A.N))
    out.abs().square().sum().backward()
    for one, x, g in zip(many.detach(), out.detach(), many.grad, strict=True):
        one = one.clone().requires_grad_()
        want = block.output(block(block.start(A.N, one), A.N))
        want.abs().square().sum().backward()
        assert rel(x, want.detach()) < 1e-6
        assert rel(g, one.grad) < 1e-6


@pytest.mark.parametrize("warm", [False, True])
def test_a_solve_goes_on_from_the_last_residual(warm):
    """One product less per step; the same stopping test as without."""
    A, b = problem("cpu", (16, 12))
    x0 = cplx(*b.shape, seed=5) if warm else None
    counted = []

    def normal(v):
        counted.append(1)
        return A.N(v)

    for tol in (0.0, 0.3):
        block = mr.ADMMBlock([P.L1(0.1), P.L2(0.1)], cg_iters=4, cg_tol=tol)
        images, products = [], []
        for native, resumes in ((False, True), (True, True), (True, False)):
            block.native = native
            with torch.no_grad():
                state = block.start(normal, b, x0)
                if not resumes:
                    state = dataclasses.replace(state, e=None)
                counted.clear()
                for _ in range(4):
                    state = block(state, normal)
            images.append(state.x)
            products.append(len(counted))
        assert rel(images[1], images[0]) < 1e-5
        assert rel(images[2], images[0]) < 1e-5
        assert products[2] - products[1] == 4


# --- fixed points ---------------------------------------------------------------------


def well_posed(device, shape=(16, 12)):
    maps = cplx(4, *shape, seed=1).to(device) / 2
    mask = (cplx(*shape, seed=2).real > -1.0).float().to(device)
    A = mr.Sense(maps, mask=mask)
    return A, A.H(A(cplx(*shape, seed=3).to(device)))


def image_and_gradients(solve, b, device):
    b, w = b.clone().requires_grad_(), number(0.3, True, device)
    x = solve(b, w)
    x.backward(cplx(*x.shape, seed=4).to(device))
    return x.detach(), b.grad, w.grad


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("anderson", [0, 5])
@pytest.mark.parametrize("name", ["L1", "TV"])
def test_the_fixed_point_is_the_solution(device, name, anderson):
    A, b = well_posed(device)
    prior = P.L1 if name == "L1" else lambda w: P.TotalVariation((-2, -1), w)
    how = {"iters": 1000, "cg_iters": 50, "cg_tol": 1e-7}
    want = image_and_gradients(lambda b, w: mr.admm(A.N, b, prior(w), **how), b, device)
    kinds = [mr.ADMMBlock, mr.PRIDUBlock]
    if name == "L1":
        kinds.append(lambda p: mr.ISTBlock(p, eigen=True))
    for kind in kinds:
        models = []

        def solve(b, w, kind=kind, models=models):
            models.append(mr.FixedPoint(kind(prior(w)), 2000, 1e-6, anderson=anderson))
            return models[0](A.N, b)

        for a, c in zip(image_and_gradients(solve, b, device), want, strict=True):
            assert rel(a, c) < 1e-3
        assert models[0].iterations < 1000
        assert models[0].backward_iterations < 1000
    got = image_and_gradients(
        lambda b, w: mr.pridu(A.N, b, prior(w), iters=2000, tol=1e-6), b, device
    )
    for a, c in zip(got, want, strict=True):
        assert rel(a, c) < 1e-3


@pytest.mark.parametrize("kind", ["l1", "tv", "ist", "pridu", "network"])
def test_mixed_steps(kind, monkeypatch):
    """Anderson acceleration: fewer steps, the same numbers whether the loop is in C++
    or the steps in Python, and of ADMM one image and its residual a turn."""
    A, b = well_posed("cpu")
    net = Damp()
    made = {
        "l1": lambda: mr.ADMMBlock(P.L1(0.1), rho=0.5, cg_tol=1e-7),
        "tv": lambda: mr.ADMMBlock(P.TotalVariation((-2, -1), 0.1), cg_tol=1e-7),
        "ist": lambda: mr.ISTBlock(P.L1(0.1), eigen=True),
        "pridu": lambda: mr.PRIDUBlock(P.TotalVariation((-2, -1), 0.1)),
        "network": lambda: mr.ADMMBlock(P.ImplicitPrior(net), rho=0.5, cg_tol=1e-7),
    }[kind]
    rows, held, launched = [], _native.Mixing.__init__, []

    def holds(self, room, like):
        held(self, room, like)
        rows.append([tuple(t.shape) for t in like])

    launch = _native._launch
    monkeypatch.setattr(_native.Mixing, "__init__", holds)
    monkeypatch.setattr(
        _native,
        "_launch",
        lambda name, *a: (launched.append(name), launch(name, *a))[1],
    )

    def solve(anderson, native=True):
        block = made()
        block.native = native
        model = mr.FixedPoint(block, 1000, 1e-5, anderson=anderson)
        x = b.clone().requires_grad_()
        launched.clear()
        out = model(A.N, x)
        out.abs().square().sum().backward()
        return (out.detach(), x.grad), model

    plain, slow = solve(0)
    assert not rows
    want, model = solve(4)
    if kind != "network":
        assert "mix" not in launched  # inside the loop
    assert model.iterations < slow.iterations
    assert model.backward_iterations <= slow.backward_iterations
    if kind in ("l1", "network"):
        assert all(row == [tuple(b.shape)] for row in rows)
    again, steps = solve(4, native=False)
    assert "mix" in launched
    assert abs(steps.iterations - model.iterations) < 3
    for a, c, d in zip(want, plain, again, strict=True):
        assert rel(a, c) < 2e-3
        assert rel(d, c) < 2e-3


def test_the_steps_to_a_fixed_point_use_the_last_ones_arrays(monkeypatch):
    """Of the four that a solve needs beside its input, two are taken over."""
    A, b = well_posed("cpu", (8, 16, 12))
    net = torch.nn.Conv3d(2, 2, 3, padding=1)
    D = mr.Denoiser(net, 8, channels=0, randshift=False, scale=None)
    made, run = [], _tape.Compiled._run

    def noted(self, values, inputs, drawn):
        made.append(self.vectors)
        return run(self, values, inputs, drawn)

    monkeypatch.setattr(_tape.Compiled, "_run", noted)
    # One after another, as where a loop of them has no room.
    monkeypatch.setattr(_turns, "run", lambda _, state, *args, **how: (state, 0, False))
    block = mr.ADMMBlock(P.ImplicitPrior(D), rho=0.5)
    for anderson in (0, 3):
        made.clear()
        x = mr.FixedPoint(block, 4, 0.0, anderson=anderson)(A.N, b)
        assert x.requires_grad
        assert len(made) == 5  # the last is recorded
        assert made[1:] == [2.0] * 4 or _tape._ALONE is None


@pytest.mark.parametrize("anderson", [0, 3])
def test_a_gradient_waits_in_host_memory(anderson, monkeypatch):
    """As on a card: what the solves of a gradient do not need is away meanwhile, the
    numbers are the same, and a gradient that somebody else has stays as it is."""
    A, b = well_posed("cpu")
    net = Damp()

    def solve(keep=None):
        net.zero_grad()
        block = mr.ADMMBlock(P.ImplicitPrior(net), rho=0.5, cg_tol=1e-7)
        x = mr.FixedPoint(block, 200, 1e-5, anderson=anderson)(A.N, b)
        if keep is not None:
            x.register_hook(lambda g: keep.append(g))
        x.abs().square().sum().backward()
        return [x.detach(), *(p.grad.clone() for p in net.parameters())]

    want = solve()
    away, freed, kept = [], [], []
    monkeypatch.setattr(_stream, "aside", lambda t: away.append(1) or t.clone())
    monkeypatch.setattr(_stream, "fetched", lambda t, device: t.clone())
    resize = torch.UntypedStorage.resize_

    def noted(self, size):
        freed.append(sys._getframe(1).f_code.co_name)
        return resize(self, size)

    monkeypatch.setattr(torch.UntypedStorage, "resize_", noted)
    for keep in (None, kept):
        freed.clear()
        for a, c in zip(solve(keep), want, strict=True):
            assert torch.equal(a, c)
        assert ("_summed" in freed) == (keep is None and _tape._ALONE is not None)
    assert away
    assert rel(kept[0], 2 * want[0]) < 1e-6


@pytest.mark.parametrize("room", [2, 3, 6])
def test_what_is_mixed(room, dtype=torch.complex64):
    """The next turn starts from the mean with the weights that make the residuals'
    smallest, of several arrays together."""
    x = [cplx(5, 7, seed=1).to(dtype), cplx(9, seed=2).to(dtype)]
    mixed = _native.Mixing(room, x)
    images, residuals = [], []
    for k in range(5):
        now = [cplx(*t.shape, seed=10 * k + i + 3).to(dtype) for i, t in enumerate(x)]
        kept = [t.clone() for t in now]
        images.append(torch.cat([t.flatten() for t in now]).to(torch.complex128))
        before = torch.cat([t.flatten() for t in x])
        residuals.append(images[-1] - before)
        off = residuals[-1].norm() / images[-1].norm()
        assert not mixed(now, x, 1e-3)
        assert abs(mixed.off - off) < 1e-6
        assert all(map(torch.equal, now, kept))
        R = torch.stack(residuals[-room:])
        w = torch.linalg.solve((R.conj() @ R.T).real, torch.ones(len(R)).double())
        w = (w / w.sum()).to(torch.complex128)
        want = w @ torch.stack(images[-room:])
        assert rel(torch.cat([t.flatten() for t in x]), want) < 1e-5
    assert mixed([t.clone() for t in x], x, 1e-3)


@pytest.mark.parametrize("deep", [True, False])
def test_an_energy_of_a_network_learns(deep):
    """``mr.priors.SmoothPrior`` in a block: its weights are the model's, and the fixed
    point's gradient is that of many steps."""
    A, b = well_posed("cpu", (6, 8, 9))
    net = mr.nets.WCRR.pretrained().requires_grad_(True)
    prior = P.SmoothPrior(net, 0.1, sigma=0.05)
    block = mr.ADMMBlock(prior, rho=0.5, cg_tol=1e-7)
    model = mr.FixedPoint(block, 200, 1e-5) if deep else mr.Unrolled(block, 4)
    ours = {id(p) for p in net.parameters()}
    assert ours <= {id(p) for p in model.parameters()}
    x = model(A.N, b)
    x.abs().square().sum().backward()
    got = [p.grad.clone() for p in net.parameters()]
    assert all(g.norm() > 0 for g in got)
    if deep:
        net.zero_grad()
        y = mr.Unrolled(block, 60)(A.N, b)
        y.abs().square().sum().backward()
        assert rel(x.detach(), y.detach()) < 1e-3
        want = [p.grad.flatten() for p in net.parameters()]
        assert rel(torch.cat([g.flatten() for g in got]), torch.cat(want)) < 1e-2


@pytest.mark.parametrize("kind", ["ist", "admm", "pridu", "own"])
def test_a_network_learns_at_its_fixed_point(kind):
    A, b = well_posed("cpu")
    A, b = Dense(A), b.to(torch.complex128)
    prior = P.ImplicitPrior(Damp(0.05).double())
    make = {
        "ist": lambda: mr.ISTBlock(prior, step=0.2),
        "admm": lambda: mr.ADMMBlock(prior),
        "pridu": lambda: mr.PRIDUBlock([P.L2(0.1), prior]),
        "own": lambda: Relaxed(prior, 0.2, 0.7),
    }
    block = make[kind]().requires_grad_()
    model = mr.FixedPoint(block, 3000, 1e-11)

    def loss():
        return model(A.N, b).abs().square().sum()

    loss().backward()
    for p in prior.denoiser.parameters():
        kept, e = p.detach().clone(), 1e-4
        with torch.no_grad():
            p.copy_(kept + e)
            up = loss()
            p.copy_(kept - e)
            down = loss()
            p.copy_(kept)
        assert abs(float((up - down) / (2 * e)) / float(p.grad) - 1) < 1e-4
    if kind == "admm":  # the point does not depend on how it is reached
        prior.denoiser = P.L1(0.1).prox
        block = mr.ADMMBlock(P.L1(0.1)).requires_grad_()
        mr.FixedPoint(block, 3000, 1e-11)(A.N, b).abs().square().sum().backward()
        assert abs(float(block.rho.grad)) < 1e-6
        assert abs(float(block.alpha.grad)) < 1e-6


def test_a_fixed_point_needs_one_map():
    net = P.ImplicitPrior(Damp(), step=True)
    for block in (
        mr.FISTABlock(P.L1(0.1)),
        mr.ADMMBlock(P.L1(0.1), rho=[0.5, 0.6]),
        mr.ISTBlock(net),
        torch.nn.Linear(2, 2),
    ):
        with pytest.raises(ValueError, match="different maps"):
            mr.FixedPoint(block)
    A, b = well_posed("cpu", (32, 32))
    shifting = P.Wavelet((-2, -1), 0.1)
    model = mr.FixedPoint(mr.ADMMBlock(shifting), 500, 1e-6)
    model(A.N, b)
    assert model.iterations < 500 and shifting.randshift


def test_a_fixed_point_keeps_nothing_afterwards():
    A, b = well_posed("cpu")
    block = mr.ISTBlock(P.L1(number(0.1, True, "cpu")), eigen=True)
    x = mr.FixedPoint(block)(A.N, b)
    x.abs().sum().backward()
    assert x.grad_fn is not None
    assert not mr.FixedPoint(mr.ISTBlock(P.L1(0.1)))(A.N, b).requires_grad


def test_a_fixed_point_for_every_scan_of_a_batch():
    first, b = well_posed("cpu")
    second = mr.Sense(cplx(4, *b.shape, seed=6) / 2)
    c = second.H(second(cplx(*b.shape, seed=7)))
    weight = number(0.1, True, "cpu")
    model = mr.FixedPoint(mr.ISTBlock(P.L1(weight), eigen=True))
    alone, counts = [], []
    for A, v in ((first, b), (second, c)):
        alone.append(model(A.N, v))
        counts.append(model.iterations)
    want = torch.stack(alone)
    (g,) = torch.autograd.grad(want.abs().square().sum(), weight)
    got = model(mr.Batch([first, second]).N, torch.stack([b, c]))
    assert torch.equal(got, want)
    assert model.iterations == max(counts)
    got.abs().square().sum().backward()
    assert rel(weight.grad, g) < 1e-6
    assert model.backward_iterations > 1
    same = model(first.N, torch.stack([b, b]), torch.stack([b, b]))
    assert torch.equal(same[0], model(first.N, b, b))


@pytest.mark.parametrize("kind", ["loop", "fixed point"])
def test_layers_inside_a_compiled_model(kind):
    A, b = well_posed("cpu")

    weight = number(0.1, True, "cpu")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            block = mr.ADMMBlock(P.L1(weight))
            self.block = block if kind == "loop" else mr.FixedPoint(block)

        def forward(self, normal, b):
            if kind != "loop":
                return 2 * self.block(normal, 0.5 * b)
            state = self.block.start(normal, 0.5 * b)
            for _ in range(3):
                state = self.block(state, normal)
            return 2 * self.block.output(state)

    model = Model()
    made = []
    for run in (model, torch.compile(model, backend="eager")):
        weight.grad = None
        x = run(A.N, b)
        x.abs().square().sum().backward()
        made.append((x.detach(), weight.grad))
    assert torch.equal(made[0][0], made[1][0])
    assert torch.equal(made[0][1], made[1][1])


@pytest.mark.parametrize("made", ["tv", "parts", "function"])
def test_a_solution_by_a_weight_that_is_no_parameter(made):
    """A tensor a prior was given, also one inside another prior or a function."""
    g = torch.Generator().manual_seed(0)
    b, c = torch.randn(2, 3, 8, 8, dtype=torch.complex64, generator=g)
    N = mr.Diagonal(torch.rand(3, 8, 8, generator=g) + 0.5).N

    def prior(w):
        if made == "tv":
            return P.TotalVariation((-2, -1), w)
        waves = P.Wavelet((-2, -1), w, randshift=False)
        shrinks = P.ImplicitPrior(lambda v: v / (1 + w))
        return P.Parts((2, waves if made == "parts" else shrinks), (1, None))

    def loss(w):
        x = mr.pridu(N, b, prior(w), iters=300, tol=1e-7)
        return (c.conj() * x).sum().real

    w = torch.tensor(0.2, requires_grad=True)
    loss(w).backward()
    with torch.no_grad():
        want = (loss(w + 3e-3) - loss(w - 3e-3)) / 6e-3
    assert abs(float(w.grad - want)) < 2e-2 * abs(float(want))


def test_pridu_solves_what_admm_does():
    A, b = well_posed("cpu")
    priors = [P.L1(0.1), P.TotalVariation((-2, -1), 0.1)]
    want = mr.admm(A.N, b, priors, iters=300, cg_iters=30, cg_tol=1e-7)
    for order in (priors, priors[::-1]):  # the L1 norm on the image, or by a dual
        assert rel(mr.pridu(A.N, b, order, iters=600), want) < 1e-4
    assert rel(mr.pridu(A.N, b, order, iters=600, ratio=0.3, x0=want), want) < 1e-4
    zero = torch.zeros_like(b)
    assert not mr.pridu(A.N, zero, priors).any()


@pytest.mark.parametrize("name", ["ist", "fista", "admm", "pridu"])
def test_a_step_leaves_nothing_to_the_garbage_collector(name):
    """What a step made is gone with its state, though a cycle would keep it."""
    A, b = problem("cpu", (16, 12))
    block = blocks(A, False, "cpu")[name]()
    state = block(block.start(A.N, b.clone().requires_grad_()), A.N)
    maps = weakref.ref(b := torch.ones(4, dtype=torch.complex64))
    gc.collect()
    gc.disable()
    try:
        moved = mr.Diagonal(b).to("cpu", copy=True)
        del b
        assert maps() is None and moved is not None
        made = block(state, A.N)
        gone = [weakref.ref(v) for v in vars(made).values() if torch.is_tensor(v)]
        kept = [weakref.ref(v) for v in vars(state).values() if torch.is_tensor(v)]
        del made
        alive = [r() for r in gone if r() is not None]
        assert all(any(v is k() for k in kept) for v in alive)
    finally:
        gc.enable()


AXES = (-2, -1)
SPLITS = {
    "tv": ("TotalVariation", {}),
    "tv, each": ("TotalVariation", {"isotropic": False}),
    "tv, scaled": ("TotalVariation", {"scales": (1.0, 0.3)}),
    "tgv": ("TotalGeneralizedVariation", {}),
    "tgv, scaled": ("TotalGeneralizedVariation", {"scales": (1.0, 0.3)}),
}


def two_steps(kind, second, A, b, native):
    """Two steps with another rho, and three that nobody looks into."""
    name, how = SPLITS[kind]
    prior = getattr(mr.priors, name)(AXES, 0.03, **how)
    if second:
        other = getattr(mr.priors, name)(AXES, 0.05)
        prior = mr.priors.InfimalConvolution(prior, other)
    solve = {"cg_iters": 5, "cg_tol": 0.0}
    block = mr.ADMMBlock(prior, rho=[0.5, 0.8, 0.8], **solve)
    block.native = native
    with torch.no_grad():
        state = block.start(A.N, b)
        for _ in range(2):
            state = block(state, A.N)
        whole = mr.Unrolled(block, 3)(A.N, b)
    return [state.x, *state.w, *getattr(state, "fields", ()), whole]


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("kind", SPLITS)
def test_a_shrinkage_formed_where_it_is_read(kind, second, monkeypatch):
    A, b = problem("cpu", (15, 12))
    want = two_steps(kind, second, A, b, False)
    made, init = [], _tape.Compiled.__init__

    def counted(self, *args):
        init(self, *args)
        made.append(self)

    monkeypatch.setattr(_tape.Compiled, "__init__", counted)
    for a, c in zip(two_steps(kind, second, A, b, True), want, strict=True):
        assert rel(a, c) < 1e-5
    # Beside its inputs the loop holds no array of a split's size, but for what
    # a last step may leave.
    sizes = [math.prod(c) for c in made[-1].cells]
    split = want[1].numel()
    assert sum(s == split for s in sizes) <= 1 + second
    assert made[-1].vectors < 7


# --- a card's version -----------------------------------------------------------------


@pytest.mark.skipif(card_on_host.COMPILER is None, reason="no g++")
@pytest.mark.skipif(not card_on_host.RUNTIME.is_dir(), reason="no C++ sources")
@pytest.mark.parametrize("wide", [False, True])
def test_the_steps_of_a_card(wide, tmp_path, monkeypatch):
    real = "double" if wide else "float"
    lib = card_on_host.library("solvers", tmp_path, f"-DMRLANG_REAL={real}")
    same = solver_library("cpu", wide).mrlang_cpu_mix
    mix = lib.mrlang_cuda_mix
    mix.restype, mix.argtypes = same.restype, [
        *same.argtypes[:-1],
        *[card_on_host.ctypes.c_void_p] * 2,
    ]
    same = solver_library("cpu", wide).mrlang_cpu_layer
    fn, calls = lib.mrlang_cuda_layer, []
    fn.restype = same.restype
    fn.argtypes = [*same.argtypes[:-1], *[card_on_host.ctypes.c_void_p] * 2]
    room = torch.empty(lib.mrlang_cuda_solver_scalars(), dtype=torch.float64)

    def layer(it, _threads):
        calls.append(1)
        return fn(it, room.data_ptr(), None)

    lanczos = solver_library("cpu", wide).mrlang_cpu_lanczos
    card = types.SimpleNamespace(mrlang_cpu_layer=layer, mrlang_cpu_lanczos=lanczos)
    card.mrlang_cpu_mix = lambda *a: mix(*a[:-1], room.data_ptr(), None)
    A, b = problem("cpu", (16, 12))
    if wide:
        A, b = types.SimpleNamespace(N=Dense(A).N), b.to(torch.complex128)
    names = ["ist", "ist, joint", "ist, positive", "fista"]
    names += (
        []
        if wide
        else [
            "admm, tgv",
            "admm, tgv, tv",
            "admm",
            "admm, several",
            "pridu, several",
            "pridu, tgv",
        ]
    )
    for name in names:
        block = blocks(None, True, "cpu")[name]().requires_grad_()
        want = unrolled(block, A, b, native=False)
        with monkeypatch.context() as m:
            m.setattr(_native, "solver_library", lambda kind, wide=False: card)
            got = unrolled(block, A, b)
        for a, c in zip(got, want, strict=True):
            assert rel(a, c) < (1e-11 if wide else 2e-5), name
    assert len(calls) > 5 * len(names)
    for kind, second in [] if wide else itertools.product(SPLITS, (False, True)):
        want = two_steps(kind, second, A, b, False)
        with monkeypatch.context() as m:
            m.setattr(_native, "solver_library", lambda kind, wide=False: card)
            got = two_steps(kind, second, A, b, True)
        for a, c in zip(got, want, strict=True):
            assert rel(a, c) < 1e-5, kind
    with monkeypatch.context() as m:
        m.setattr(_native, "solver_library", lambda kind, wide=False: card)
        test_what_is_mixed(3, torch.complex128 if wide else torch.complex64)


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("kind", ["tv", "tgv", "l1", "network"])
def test_blocks_with_a_rho_each(kind, native):
    """A sequence of blocks does what one block with a list of rho does."""
    A, b = problem("cpu", (16, 12))
    P, rhos = mr.priors, [0.4, 0.9, 0.6, 0.6]
    prior = {
        "tv": lambda: P.TotalVariation((-2, -1), 0.03),
        "tgv": lambda: P.TotalGeneralizedVariation((-2, -1), 0.03),
        "l1": lambda: P.L1(0.03),
        "network": lambda: types.SimpleNamespace(
            prox=lambda v, step: Halved.apply(v), transform=lambda shape: None
        ),
    }[kind]
    solve = {"cg_iters": 40, "cg_tol": 1e-7}
    one = mr.ADMMBlock(prior(), rho=rhos, **solve)
    each = [mr.ADMMBlock(prior(), rho=r, **solve) for r in rhos]
    found = []
    for net in (mr.Unrolled(one, 4), mr.Unrolled(each)):
        for block in net.blocks:
            block.native = native
            block.rho.requires_grad_()
        image = b.clone().requires_grad_()
        out = net(A.N, image)
        out.abs().square().sum().backward()
        grads = [block.rho.grad.reshape(-1) for block in net.blocks]
        found.append((out.detach(), image.grad, torch.cat(grads)))
    for got, want in zip(*found, strict=True):
        assert rel(got, want) < 1e-4
    # What is left of the equation goes with the rho of the step.
    state = one.start(A.N, b)
    for k in range(2):
        state = one(state, A.N)
        G, rho = state.linear.G, rhos[k]
        left = b - A.N(state.x)
        for g in G:
            left = left - rho * (state.x if g is None else g.N(state.x))
        assert (state.e - left).norm() < 1e-5 * b.norm()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("each", [False, True])
@pytest.mark.parametrize("prior", ["l1", "tv", "network"])
@pytest.mark.parametrize("name", ["IST", "FISTA", "ADMM"])
def test_a_network_as_one_list_is_its_layers(name, prior, each, device, monkeypatch):
    """The image and all gradients, whether PyTorch sees one node or one a layer."""
    A, b = problem(device, (16, 12))
    P = mr.priors
    made = {
        "l1": lambda: P.L1(torch.nn.Parameter(torch.tensor(0.03))),
        "tv": lambda: P.TotalVariation((-2, -1), 0.03),
        "network": lambda: types.SimpleNamespace(
            prox=lambda v, step: Halved.apply(v), transform=lambda shape: None
        ),
    }[prior]
    if (name == "ADMM") == (prior == "tv"):
        settings = {"ADMM": {"cg_iters": 5}}.get(name, {"step": 0.8})
        blocks = [getattr(mr, name + "Block")(made(), **settings) for _ in range(4)]
    else:
        pytest.skip("another solver's prior")
    net = (mr.Unrolled(blocks) if each else mr.Unrolled(blocks[0], 4)).to(device)
    for p in net.parameters():
        p.requires_grad_()
    whole, joined, found = [], _turns.joined, []

    def watched(*args):
        whole.append(joined(*args))
        return whole[-1]

    for how in (watched, lambda *args: None):
        monkeypatch.setattr(_turns, "joined", how)
        image = b.clone().requires_grad_()
        out = net(A.N, image)
        given = [image, *net.parameters()]
        loss = out.abs().square().sum()
        found.append(
            (out.detach(), *torch.autograd.grad(loss, given, allow_unused=True))
        )
    assert [out is not None for out in whole] == [prior == "l1"]
    for got, want in zip(*found, strict=True):
        assert (got is None) == (want is None)
        assert want is None or (got - want).abs().max() <= 1e-5 * want.abs().max()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("learned", [False, True, None])
@pytest.mark.parametrize(
    "name", ["ist", "fista", "ist, network", "admm, several", "pridu, several"]
)
def test_the_settings_are_read_once(name, learned, device, monkeypatch):
    """What a network does with its settings read before the first step, with all of
    them learned, none, or every second one."""
    A, b = problem(device, (16, 12))
    net = mr.Unrolled([blocks(A, True, device)[name]() for _ in range(4)]).to(device)
    settings = [p for m in net.blocks for p in m.parameters()]
    for k, p in enumerate(settings):
        p.requires_grad_(k % 2 == 0 if learned is None else learned)
    found = []
    for away in (False, True):
        monkeypatch.setattr(_blocks, "_away", lambda p, away=away: away)
        read = _blocks.read_once(net.blocks)
        assert all((x is not y) == away for x, y in zip(read, net.blocks, strict=True))
        image = b.clone().requires_grad_()
        out = net(A.N, image)
        given = [image, *(p for p in settings if p.requires_grad)]
        loss = out.abs().square().sum()
        grads = torch.autograd.grad(loss, given, allow_unused=True)
        found.append((out.detach(), *grads))
    assert all(p.device.type == device for p in settings)
    for got, want in zip(*found, strict=True):
        assert (got is None) == (want is None)
        if want is not None:
            assert got.device == want.device and got.dtype == want.dtype
            assert (got - want).abs().max() <= 1e-5 * want.abs().max()


def test_what_a_step_of_total_generalized_variation_holds():
    """In images: one array of the split between steps, and in a step two more."""
    A, b = problem("cpu", (16, 12, 10))
    prior = mr.priors.TotalGeneralizedVariation((-3, -2, -1), 0.03)
    net = mr.Unrolled(mr.ADMMBlock(prior, cg_iters=5), 4)
    state = net.blocks[0].start(A.N, b)
    assert [w.shape[0] for w in state.w] == [9]
    assert state.z == state.u == ()
    kept = {}

    def keep(t):
        kept[t.untyped_storage().data_ptr()] = t.numel() / b.numel()
        return t

    own, make = [], mr._tape.Compiled.__init__

    def made(self, *args):
        make(self, *args)
        own.append(self.vectors)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mr._tape.Compiled, "__init__", made)
        with torch.autograd.graph.saved_tensors_hooks(keep, lambda t: t):
            out = net(A.N, b.clone().requires_grad_())
        out.abs().square().sum().backward()
    assert sum(kept.values()) <= 9 * 3 + 1  # and the loss's image
    assert max(own) <= 40


@pytest.mark.parametrize("name, images", [("admm", 7), ("pridu", 7)])
def test_the_transpose_of_total_variation_stores_no_differences(
    name, images, monkeypatch
):
    """Who reads those of an image forms them, in the pass over what it adds to them."""
    A, b = problem("cpu", (16, 12, 10))
    prior = mr.priors.TotalVariation((-3, -2, -1), 0.03)
    block = mr.ADMMBlock(prior, cg_iters=5) if name == "admm" else mr.PRIDUBlock(prior)
    held, make = [], mr._tape.Compiled.__init__

    def made(self, *args):
        make(self, *args)
        held.append(self.vectors)

    out = mr.Unrolled(block, 4)(A.N, b.clone().requires_grad_())
    monkeypatch.setattr(mr._tape.Compiled, "__init__", made)
    out.abs().square().sum().backward()
    assert held and max(held) <= images


def test_blocks_with_another_prior_each():
    """The state of one goes into the next, whatever that holds of its own."""
    A, b = problem("cpu", (16, 12))
    P = mr.priors
    network = types.SimpleNamespace(
        prox=lambda v, step: Halved.apply(v), transform=lambda shape: None
    )
    # An L1 norm that C++ does not know, and one it does.
    called = types.SimpleNamespace(prox=P.L1(0.1).prox, transform=lambda shape: None)
    found = []
    for l1 in (P.L1(0.1), called):
        priors = [l1, network, l1, network]
        net = mr.Unrolled([mr.ADMMBlock(p, cg_iters=30, cg_tol=1e-7) for p in priors])
        image = b.clone().requires_grad_()
        out = net(A.N, image)
        out.abs().square().sum().backward()
        found.append((out.detach(), image.grad))
    for got, want in zip(*found, strict=True):
        assert rel(got, want) < 1e-4


@pytest.mark.parametrize("name", ["ist", "fista", "admm, tv", "admm, tgv", "pridu"])
def test_a_network_is_planned_once(name, monkeypatch):
    """The lists are the operator's: another run makes none, whatever its numbers."""
    A, b = problem("cpu", (16, 12))
    made, make = [], mr._tape.Compiled.__init__

    def counted(self, *args):
        made.append(1)
        make(self, *args)

    monkeypatch.setattr(mr._tape.Compiled, "__init__", counted)
    monkeypatch.setattr(mr._tape, "ALONE", {})

    block = blocks(A, False, "cpu")[name]()

    def run(level, native=True):
        for prior in block.priors:
            prior.weight = level
        block.native = native
        x = b.clone().requires_grad_()
        out = mr.Unrolled(block, 3)(A.N, x)
        out.abs().square().sum().backward()
        return out.detach(), x.grad

    run(0.1)
    first = len(made)
    got = run(0.2)
    assert first and len(made) == first
    for g, w in zip(got, run(0.2, False), strict=True):
        assert rel(g, w) < 1e-4
    with mr.memory(budget="1G"):  # what a plan may depend on
        run(0.2)
    assert len(made) > first
    # Large images: the memory that is free decides, each time.
    monkeypatch.setattr(mr._tape, "SMALL", 10)
    planned = len(made)
    run(0.1)
    run(0.1)
    assert len(made) >= planned + 2


def test_a_small_solve_takes_the_plan_there_is(monkeypatch):
    """The steps of a network are solves of one product: the slabs of the operator are
    not planned again for each, but for other settings, and for a large solve."""
    A, b = problem("cpu", (16, 12))
    split = _stream.find_split(A.N)

    def chosen(vectors=3, **how):
        with mr.memory(**how), _stream.reserve(b, vectors):
            return _stream.choose(split, b.device)

    monkeypatch.setattr(_stream, "RECHECK", 60.0)
    first = chosen()
    assert chosen() is first
    assert chosen(vectors=4) is not first
    assert chosen(budget="1G") is not first
    many = 2 * _stream.KEPT_FROM / (b.numel() * b.element_size())
    assert chosen(many) is not chosen(many)
    monkeypatch.setattr(_stream, "RECHECK", 0.0)
    assert chosen() is not first


def test_small_solves_read_the_memory_of_a_card_once_in_a_while(monkeypatch):
    card, asked = torch.device("cuda", 0), []
    monkeypatch.setattr(_stream, "_FOUND", {})
    monkeypatch.setattr(_stream, "free_memory", lambda d: asked.append(d) or 5)
    monkeypatch.setattr(_stream, "_own", lambda d: 3)
    monkeypatch.setattr(_stream, "RECHECK", 60.0)
    assert [_stream._found(card, 100) for _ in range(3)] == 3 * [(5, 3)]
    assert len(asked) == 1
    _stream._found(card, _stream.KEPT_FROM)  # a large one always reads
    assert len(asked) == 2
    monkeypatch.setattr(_stream, "RECHECK", 0.0)
    _stream._found(card, 100)
    assert len(asked) == 3


class Damped(torch.nn.Module):
    """A network that does not expand."""

    def __init__(self) -> None:
        super().__init__()
        self.w = torch.nn.Parameter(torch.tensor(0.7))

    def forward(self, v, *_):
        return self.w * v * torch.sigmoid(v.abs())


@pytest.mark.parametrize("name", ["network", "L1", "TV", "two"])
def test_a_fixed_point_in_the_arrays_of_the_last_step(name):
    """The list that says how far a step went, against states that are compared."""
    A, b = well_posed("cpu")
    given = b.clone()
    x0 = 0.5 * b
    start = x0.clone()
    made = []
    for native in (True, False):
        net = Damped()
        priors = {
            "network": [P.ImplicitPrior(net)],
            "L1": [P.L1(0.05)],
            "TV": [P.TotalVariation((-2, -1), 0.05)],
            "two": [P.ImplicitPrior(net), P.TotalVariation((-2, -1), 0.05)],
        }[name]
        block = mr.ADMMBlock(priors, rho=0.5, cg_iters=50, cg_tol=1e-7)
        block.rho.requires_grad_()
        block.native = native
        model = mr.FixedPoint(block, 2000, 1e-6)
        y = b.requires_grad_()
        x = model(A.N, y, x0)
        x.abs().square().sum().backward()
        made.append((x.detach(), y.grad.clone(), net.w.grad))
        y.grad = None
        assert 1 < model.iterations < 1000 and 1 < model.backward_iterations < 1000
    b.requires_grad_(False)
    assert torch.equal(b, given) and torch.equal(x0, start)
    for a, c in zip(*made, strict=True):
        assert (a is None and c is None) or rel(a, c) < 2e-4


def test_only_the_last_pass_makes_the_gradients_of_weights(monkeypatch):
    from mrlang import _denoiser

    asked = []
    pull = _denoiser._Job.pull

    def counted(self, g, flat, sigma, weights, needs, *more):
        asked.append(len(weights))
        return pull(self, g, flat, sigma, weights, needs, *more)

    monkeypatch.setattr(_denoiser._Job, "pull", counted)
    A, b = well_posed("cpu")
    net = torch.nn.Conv2d(2, 2, 3, padding=1)
    with torch.no_grad():
        for p in net.parameters():
            p.mul_(0.2)
    how = {"spatial": 2, "randshift": False, "scale": None, "dtype": None}
    D = mr.Denoiser(net, 8, **how)
    prior = P.ImplicitPrior(D)
    model = mr.FixedPoint(mr.ADMMBlock(prior, rho=0.5), 200, 1e-5)
    model(A.N, b).abs().square().sum().backward()
    assert len(asked) > 2 and asked[-1] == 2 and not any(asked[:-1])
    assert all(p.grad is not None for p in net.parameters())


def shifted(kind):
    """A prior with random shifts, from their start."""
    wavelet = P.Wavelet((0, 1, 2), 0.02)
    return {
        "wavelet": lambda: wavelet,
        "in planes": lambda: P.Wavelet((1, 2), 0.02),
        "low rank": lambda: P.LocallyLowRank((1, 2), 0.05, block=4),
        "low rank, windows": lambda: P.LocallyLowRank((1, 2), 0.05, block=4, window=2),
        "one after the other": lambda: P.Successive(wavelet, P.L1(0.01)),
    }[kind]()


def places_apart(device, shape=(32, 24, 20)):
    """Samples that are alike along the first axis: a thread takes a few places of
    it through the operator and the passes around it."""
    maps = cplx(3, *shape, seed=1).to(device)
    mask = (cplx(*shape[1:], seed=2).real > -0.3).expand(shape).to(device)
    A = mr.Sense(maps, mask=mask)
    return A, A.H(A(cplx(*shape, seed=3).to(device)))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["ist", "fista", "admm"])
@pytest.mark.parametrize(
    "kind",
    ["wavelet", "in planes", "low rank", "low rank, windows", "one after the other"],
)
def test_priors_with_memory_of_their_own_are_steps_of_the_list(
    kind, name, device, monkeypatch
):
    """Many iterations with a transform on a shifted grid, whose memory is that of
    other arrays in turn."""
    A, b = places_apart(device)
    launches = []
    launch = _native._launch
    monkeypatch.setattr(
        _native, "_launch", lambda *a: (launches.append(a[0]), launch(*a))[1]
    )

    def solve(native):
        prior = shifted(kind)
        block = {
            "ist": lambda: mr.ISTBlock(prior, step=0.2),
            "fista": lambda: mr.FISTABlock(prior, step=0.2),
            "admm": lambda: mr.ADMMBlock(prior, rho=0.5, cg_iters=3),
        }[name]()
        block.native = native
        with torch.no_grad():
            return mr.Unrolled(block, 7)(A.N, b)

    got = solve(True)
    assert launches.count("layer") <= 3  # all iterations are one, but for the last
    assert rel(got, solve(False)) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["wavelet", "in planes"])
def test_fista_that_looks_at_its_residual_does_the_same(kind, device):
    """The gradient, then an array, lies where the coefficients do."""
    A, b = places_apart(device)
    how = {"step": 0.2, "iters": 12}
    want = mr.fista(A.N, b, shifted(kind), **how)
    for check in (1, 5):
        got = mr.fista(A.N, b, shifted(kind), tol=1e-9, check=check, **how)
        assert rel(got, want) < 4e-6  # 12 steps in single precision


def large(shape=(48, 40, 36)):
    """Large enough for the solvers to turn the image or to take it apart."""
    return places_apart("cpu", shape)


@pytest.mark.parametrize("places", ["0", "8"])
@pytest.mark.parametrize(
    "name",
    [
        *("ist", "fista", "admm", "admm, two", "a rho each"),
        *("pridu", "pridu, two", "pridu, tgv"),
    ],
)
def test_an_unrolled_network_runs_as_the_solvers_do(name, places, monkeypatch):
    """A few places of the readout after others, or in the order of the axes that
    suits the products."""
    monkeypatch.setenv("MRLANG_PLACES", places)
    A, b = large()

    def block(native):
        w = 0.02
        prior = P.Wavelet((1, 2), w)
        rho = {"rho": 0.5, "cg_iters": 12}
        made = {
            "ist": lambda: mr.ISTBlock(prior, step=0.9, eigen=True),
            "fista": lambda: mr.FISTABlock(prior, step=0.9, eigen=True),
            "admm": lambda: mr.ADMMBlock(prior, **rho),
            "admm, two": lambda: mr.ADMMBlock(
                [P.TotalVariation((1, 2), w), P.L1(0.01)], **rho
            ),
            "a rho each": lambda: mr.ADMMBlock(prior, rho=[0.5, 0.6, 0.8], cg_iters=12),
            "pridu": lambda: mr.PRIDUBlock(P.TotalVariation((1, 2), w)),
            "pridu, two": lambda: mr.PRIDUBlock(
                [prior, P.TotalVariation((1, 2), w), P.L1(0.01)], ratio=0.5
            ),
            "pridu, tgv": lambda: mr.PRIDUBlock(P.TotalGeneralizedVariation((1, 2), w)),
        }[name]()
        made.native = native
        return made

    with torch.no_grad():
        # On a network of its own: it moves the prior's random shifts on.
        assert mr.Unrolled(block(True), 6)._whole(A.N, b, None) is not None
        for x0 in (None, 0.5 * b):
            got = mr.Unrolled(block(True), 6)(A.N, b, x0)
            assert rel(got, mr.Unrolled(block(False), 6)(A.N, b, x0)) < 3e-4


@pytest.mark.parametrize("memory", [0, "8G"])
@pytest.mark.parametrize(
    "kind", ["wavelet", "tv", "network", "mixed", "a rho each", "pridu"]
)
def test_an_unrolled_network_learns_a_few_places_at_a_time(kind, memory, monkeypatch):
    """The gradients are those of the whole image; the last part shares places with
    the one before.  With memory to spare the parts do not run twice."""
    monkeypatch.setenv("MRLANG_PLACES", "7")
    A, b = large()
    net = torch.nn.Conv2d(2, 2, 3, padding=1)
    torch.nn.init.normal_(net.weight, std=0.1)

    def denoiser():
        how = {"patch": 16, "spatial": 2, "dtype": None, "device": "cpu", "seed": 4}
        return P.ImplicitPrior(mr.Denoiser(net, **how))

    def block():
        exact = {"rho": 0.5, "cg_iters": 60, "cg_tol": 1e-7}
        weight = torch.nn.Parameter(torch.tensor(0.02))
        made = {
            "wavelet": lambda: mr.FISTABlock(P.Wavelet((1, 2), weight), step=0.5),
            "tv": lambda: mr.ADMMBlock(P.TotalVariation((1, 2), weight), **exact),
            "network": lambda: mr.ISTBlock(denoiser(), step=0.5),
            "mixed": lambda: mr.ADMMBlock([denoiser(), P.L1(weight)], **exact),
            "a rho each": lambda: mr.ADMMBlock(
                denoiser(), **exact | {"rho": [0.5, 0.6, 0.8]}
            ),
            "pridu": lambda: mr.PRIDUBlock(
                [denoiser(), P.TotalVariation(2, weight)], step=0.1, eigen=False
            ),
        }[kind]()
        return made.requires_grad_()

    taken = []
    make = _parts.InParts.apply
    monkeypatch.setattr(
        _parts.InParts, "apply", lambda *how: taken.append(1) or make(*how)
    )

    def run(whole):
        one = mr.Unrolled(block(), 4 if "rho" not in kind else 3, memory=memory)
        if whole:
            one._whole = lambda *_: None
        given, start = b.clone().requires_grad_(), (0.5 * b).requires_grad_()
        x = one(A.N, given, start)
        weights = [given, start, *one.parameters()]
        value = (x * x.conj().roll(3, 1)).real.sum()
        found = torch.autograd.grad(value, weights, None, True, allow_unused=True)
        same = torch.autograd.grad(value, weights, allow_unused=True)
        assert all(
            g is None or rel(g, w) < 1e-5 for g, w in zip(found, same, strict=True)
        )
        return x.detach(), found, one.block(0)

    (x, found, one), (y, wanted, other) = run(False), run(True)
    assert len(taken) == 1
    assert rel(x, y) < 1e-4
    for g, w in zip(found, wanted, strict=True):  # of ``start`` ADMM has none
        assert (g is None) == (w is None)
        assert g is None or rel(g, w) < 3e-3
    states = [
        [getattr(getattr(p, "denoiser", p), "_generator", None) for p in made.priors]
        for made in (one, other)
    ]
    for g, w in zip(*states, strict=True):  # the next random shift is the same
        assert g is None or torch.equal(g.get_state(), w.get_state())


def test_a_network_is_on_its_device_before_its_weights_are_recorded(monkeypatch):
    """It moves there in place at its first run, and for weights recorded as a
    processor's no card's gradients are taken: on a card backward() stopped."""
    monkeypatch.setenv("MRLANG_PLACES", "7")
    A, b = large()
    how = {"patch": None, "spatial": 2, "dtype": None, "device": "cpu"}
    learned = mr.Denoiser(torch.nn.Conv2d(2, 2, 3, padding=1), **how)
    seen, make, move = [], _parts.InParts.apply, learned._on_device
    monkeypatch.setattr(
        _parts.InParts, "apply", lambda *how: seen.append("recorded") or make(*how)
    )
    monkeypatch.setattr(
        learned, "_on_device", lambda training: seen.append(training) or move(training)
    )
    mr.Unrolled(mr.ISTBlock(P.ImplicitPrior(learned), step=0.5), 4)(A.N, b)
    assert seen[:2] == [True, "recorded"]


def test_native_training_limits_cover_whole_slabs_and_replay():
    plan = _unrolled._call.extension().training_graphs
    size, steps = 13 * 17 * 8, 5
    for solves, network, card, frames, auto in itertools.product(
        (False, True), repeat=5
    ):
        held = (7 if solves else 4) * size * steps
        threshold = held * (8 if auto else 1)
        for room in (0, threshold - 1, threshold, threshold + 29):
            keep = room >= threshold
            whole = card and not frames and (network or not solves) and keep
            # 13 places at width 5 visit 0, 5 and 8. The middle part
            # commits only three outputs but retains a full graph.
            allowance = -1
            if keep and not auto:
                allowance = (room - held) // 3
            if auto and not keep:
                allowance = size * steps
            budget = (lambda room=room: room) if auto else room
            found = plan(
                size, steps, solves, network, card, frames, budget, False, 13, 5
            )
            assert found == (held, keep, whole, allowance)

    def query():
        raise MemoryError("budget changed")

    for solves, network, card, frames in itertools.product((False, True), repeat=4):
        args = size, steps, solves, network, card, frames, query, True, 1, 1
        if card and not frames and (network or not solves):
            with pytest.raises(MemoryError, match="budget changed"):
                plan(*args)
        else:
            assert plan(*args) is None
    for count, width in ((0, 1), (10, 0), (1, 2)):
        with pytest.raises(RuntimeError, match="slab"):
            plan(size, steps, True, True, True, False, 0, False, count, width)
    with pytest.raises(RuntimeError, match="byte count"):
        plan(1 << 60, steps, True, False, False, False, 1, False, 13, 5)


def test_native_training_rechecks_budget_before_recording(monkeypatch):
    net = mr.Unrolled(mr.ISTBlock(P.L1(0.1), step=0.5), 3)
    image = torch.empty(13, 17, dtype=torch.complex64)
    parts = types.SimpleNamespace(b=image, like=image, count=13, size=5)
    held = 4 * image.nbytes * net.iterations
    room = iter([8 * held, 8 * held - 1])
    monkeypatch.setattr(_stream, "budget", lambda _: next(room))
    assert not net._rather_whole(parts)  # No host memory query in preview.
    assert net._waiting(parts)[:3] == (held, True, False)
    few = copy.copy(net)
    assert not net._keeps(parts, few)
    assert few.memory == image.nbytes * net.iterations
    net.memory = held + 29
    assert net._keeps(parts, few)
    assert few.memory == 9
    monkeypatch.setattr(_unrolled._call, "extension", lambda: None)
    with pytest.raises(RuntimeError, match="rebuild the call extension"):
        net._rather_whole(parts)


def test_when_a_card_takes_a_gradient_of_the_whole_image(monkeypatch):
    """Where nothing is saved by parts whose graphs all wait."""
    from types import SimpleNamespace as Some

    image = torch.empty(64, 64, 64, dtype=torch.complex64, device="meta")
    monkeypatch.setattr(_unrolled._stream, "budget", lambda _: free)
    fista = mr.Unrolled(mr.FISTABlock(P.L1(0.1), step=0.5), 4)
    admm = mr.Unrolled(mr.ADMMBlock(P.L1(0.1), rho=0.5), 4)
    net = P.ImplicitPrior(torch.nn.Conv2d(2, 2, 3, padding=1))
    network = mr.Unrolled(mr.ADMMBlock(net, rho=0.5), 4)
    found = []
    for free in (8 << 30, 64 << 20):  # noqa: B007
        for device in ("cuda", "cpu"):
            parts = Some(b=image, like=Some(device=torch.device(device)))
            found += [m._rather_whole(parts) for m in (fista, network, admm)]
    assert found == [True, True] + 10 * [False]


@pytest.mark.parametrize("anderson", [0, 4])
@pytest.mark.parametrize("kind", ["wavelet", "tv", "network", "pridu"])
def test_a_fixed_point_is_found_a_few_places_at_a_time(kind, anderson, monkeypatch):
    """And its gradient: every part has a fixed point of its own."""
    monkeypatch.setenv("MRLANG_PLACES", "7")
    A, b = large((18, 24, 20))
    torch.manual_seed(0)  # of some networks the steps grow without bound
    net = torch.nn.Conv2d(2, 2, 3, padding=1)
    with torch.no_grad():  # a little less than the image: there is a fixed point
        net.weight.mul_(0.05)[(0, 1), (0, 1), 1, 1] += 0.8
    how = {"patch": 16, "spatial": 2, "dtype": None, "device": "cpu"}
    learned = P.ImplicitPrior(mr.Denoiser(net, **how))

    def block():
        weight = torch.nn.Parameter(torch.tensor(0.02))
        exact = {"rho": 0.5, "cg_iters": 30, "cg_tol": 1e-6}
        made = {
            "wavelet": lambda: mr.ISTBlock(
                P.Wavelet((1, 2), weight), step=0.9, eigen=True
            ),
            "tv": lambda: mr.ADMMBlock(P.TotalVariation((1, 2), weight), **exact),
            "network": lambda: mr.ADMMBlock(learned, **exact),
            "pridu": lambda: mr.PRIDUBlock(P.TotalVariation((1, 2), weight)),
        }[kind]()
        return made.requires_grad_()

    taken, make = [], _parts.InParts.apply
    monkeypatch.setattr(
        _parts.InParts, "apply", lambda *how: taken.append(1) or make(*how)
    )
    found, primal = [], []
    for whole in (False, True):
        model = mr.FixedPoint(block(), 300, 3e-5, anderson=anderson)
        if whole:
            monkeypatch.setattr(_parts, "solved", lambda *_: None)
        given = b.clone().requires_grad_()
        x = model(A.N, given)
        primal.append(x.detach())
        if kind == "wavelet":
            # The derivative is that of the converged point. A small
            # change in state can still change which coefficients survive
            # soft thresholding. Refine the state before differentiating,
            # retaining the original backward tolerance and primal check.
            del x
            model.tol = 3e-6
            x = model(A.N, given)
            assert rel(primal[-1], x.detach()) < 3e-2
        value = (x * x.conj().roll(3, 1)).real.sum()
        # The point does not depend on how far a step goes.
        idle = "block.step", "block.rho", "block.alpha", "block.sigma", "block.tau"
        named = model.named_parameters()
        wanted = [given, *(p for name, p in named if name not in idle)]
        grads = torch.autograd.grad(value, wanted)
        assert model.iterations > 1 and model.backward_iterations
        found.append([x.detach(), *grads])
    assert len(taken) == 1 + (kind == "wavelet")
    assert rel(*primal) < 3e-2
    assert len(found[0]) > 2
    assert max(rel(g, w) for g, w in zip(*found, strict=True)) < 3e-2


@pytest.mark.parametrize("places", ["0", "8"])
def test_a_solve_that_goes_on_stops_at_its_tolerance(places, monkeypatch):
    """A few places at a time too, which begin with the residual that is left."""
    monkeypatch.setenv("MRLANG_PLACES", places)
    A, b = large()
    block = mr.ADMMBlock(P.L1(0.01), rho=0.5, cg_iters=3, cg_tol=0.0)

    def last(tol):
        state = block.start(A.N, b)
        for _ in range(3):
            state = block(state, A.N)
        linear = mr.LinearSolve(state.linear.given, 100, tol)
        return block(dataclasses.replace(state, linear=linear), A.N).x

    with torch.no_grad():
        exact = last(1e-6)
        assert 1e-3 < rel(last(1e-2), exact) < 1e-1


@pytest.mark.parametrize("places", ["0", "8"])
@pytest.mark.parametrize("kind", ["admm", "fista", "unrolled"])
def test_a_network_over_planes_leaves_the_places_apart(kind, places, monkeypatch):
    """Along the readout, which is an axis of a stack for it: a few planes go
    through all iterations before the next ones."""
    A, b = large()
    monkeypatch.setenv("MRLANG_PLACES", places)
    net = torch.nn.Conv2d(2, 2, 3, padding=1)
    torch.nn.init.normal_(net.weight, std=0.1)
    denoiser = mr.Denoiser(net, patch=16, spatial=2, dtype=None, device="cpu", seed=4)
    prior = P.ImplicitPrior(denoiser)
    how = {"rho": 0.5, "cg_iters": 25}
    solve = {
        "admm": lambda: mr.admm(A.N, b, prior, iters=3, **how),
        "fista": lambda: mr.fista(A.N, b, prior, step=0.5, iters=4),
        "unrolled": lambda: mr.Unrolled(mr.ADMMBlock(prior, **how), 3)(A.N, b),
    }[kind]
    with torch.no_grad():
        got = solve()
        monkeypatch.setattr(mr.Denoiser, "_looks", lambda _, rank: range(rank))
        denoiser._generator.manual_seed(4)
        assert rel(got, solve()) < 3e-4


@pytest.mark.parametrize("solves", [True, False])
def test_a_solver_in_parts_estimates_its_step_on_the_parts(monkeypatch, solves):
    """A network does so on the whole image: its steps may not depend on the memory."""
    from mrlang import _pridu

    seen, largest = [], _pridu._largest
    monkeypatch.setenv("MRLANG_PLACES", "6")
    monkeypatch.setattr(
        _pridu, "_largest", lambda N, G, b: seen.append(b.shape[0]) or largest(N, G, b)
    )
    maps = torch.randn(3, 24, 20, 16, dtype=torch.complex64)
    A = mr.Sense(maps, mask=(torch.rand(1, 20, 16) < 0.6).float())
    b = A.N(torch.randn(24, 20, 16, dtype=torch.complex64))
    prior = P.TotalGeneralizedVariation((-2, -1), 0.05 * float(b.abs().mean()))
    if solves:
        got = mr.pridu(A.N, b, prior, iters=400)
        assert seen == [6] * 4
        monkeypatch.setenv("MRLANG_PLACES", "0")
        assert rel(got, mr.pridu(A.N, b, prior, iters=400)) < 1e-3
    else:
        mr.Unrolled(mr.PRIDUBlock(prior), 4)(A.N, b)
        assert seen == [24]


TV = mr.priors.TotalVariation((-2, -1), 0.01)
TAKES_A_NORMAL = {
    "cg": lambda N, b: mr.cg(N, b, iters=2),
    "fista": lambda N, b: mr.fista(N, b, mr.priors.L1(0.01), iters=2),
    "admm": lambda N, b: mr.admm(N, b, TV, iters=2),
    "pridu": lambda N, b: mr.pridu(N, b, TV, iters=2),
    "network": lambda N, b: mr.Unrolled(mr.ADMMBlock(TV), iterations=2)(N, b),
    "eigenvalue": lambda N, b: mr.max_eig(N, b),
}


@pytest.mark.parametrize("solve", TAKES_A_NORMAL.values(), ids=TAKES_A_NORMAL)
def test_an_encoding_is_no_normal_operator(solve):
    """Its samples would be written past the arrays of the image."""
    maps = torch.randn(4, 8, 9, dtype=torch.complex64)
    A = mr.Sense(maps, mask=torch.ones(8, 9))
    y = A(torch.randn(8, 9, dtype=torch.complex64))
    with pytest.raises(ValueError, match="A.N with A.H"):
        solve(A, y)
    with pytest.raises(ValueError, match=r"images of|not \(5, 9\)"):
        solve(A.N, A.H(y)[:5])
    solve(A.N, A.H(y))


def test_the_last_transposed_step_makes_only_what_is_read(monkeypatch):
    """After the loop over the transpose one step gives the gradient of what the solve
    was given.  Nobody reads those of its duals, nine images for TGV.  In the loop
    sums of the same arrays are made together, or they need three images more."""
    A, b = problem("cpu", (16, 12, 10))
    prior = mr.priors.TotalGeneralizedVariation((-3, -2, -1), 0.03)
    at = b.clone().requires_grad_()
    out = mr.pridu(A.N, at, prior, iters=20)
    held, make = [], mr._tape.Compiled.__init__

    def made(self, *args):
        make(self, *args)
        held.append(self.vectors)

    monkeypatch.setattr(mr._tape.Compiled, "__init__", made)
    out.abs().square().sum().backward()
    turn, last = held
    assert turn <= 6 and last <= 1
