"""Random steps of a solver.  The list in C++ gives arrays the memory of others that
are not needed any more; here its numbers are those of each operation done by itself in
PyTorch, every array in memory of its own.  Nothing of the caller's is written into.

``MRLANG_STEPS=1000:2000`` takes other steps than the fixed ones."""

import dataclasses
import os
import random

import mrlang as mr
import pytest
import torch
from mrlang import _stream, _tape, _turns, uncertainty
from test_blocks import Damp

P = mr.priors
FIRST, LAST = map(int, os.environ.get("MRLANG_STEPS", "0:240").split(":"))
PARTS = 8

#: What an operation makes of an image "i", its differences "g", those with the
#: strain of a field "s"; twice where the prior's dual is asked for too.
MADE = {
    **dict.fromkeys(("normal", "pull", "l1", "l2", "clamp", "wavelet", "net"), "ii"),
    **{
        "grad": "ig",
        "div": "gi",
        "tv": "gg",
        "tgv": "ss",
        "image": "si",
        "field": "sg",
    },
    **{"l1, dual": "iii", "tv, dual": "ggg", "tgv, dual": "sss"},
}
KINDS = ("sum",) * 4 + ("solve", "lift", "lift", *MADE)


@dataclasses.dataclass
class State:
    x: tuple
    g: tuple
    b: torch.Tensor
    #: What the linear solve goes on from: its solution, and what that leaves of b
    r: tuple = ()
    k: int = 0
    plans: dict = dataclasses.field(default_factory=dict)


def drawn(r: random.Random, images: int, fields: int) -> tuple[list, list]:
    """Operations on numbered arrays, the state's and the data first, and which of those
    they make are the next state."""
    kinds = r.choices(KINDS, k=r.randint(2, 11))
    solves = r.choice([None, "solve", "resume"]) if "solve" in kinds else None
    space = ["i"] * (images + 1) + ["g"] * fields + ["i"] * (solves == "resume")
    given, ops = len(space), []
    nets = r.random() < 0.15

    def pick(kind):
        found = [i for i, s in enumerate(space) if s == kind]
        last = r.random() < 0.5 and len(space) > given
        return found[-1] if last else r.choice(found)

    for kind in kinds:
        if kind == "sum":
            s = r.choice(space)
            by = [1.0, 1.0, -1.0, 0.0, "a", "b", "-a", round(r.uniform(-0.9, 0.9), 2)]
            terms = [(r.choice(by), pick(s)) for _ in range(r.randint(1, 4))]
            ops.append((kind, terms))
            space.append(s)
        elif kind == "solve":
            if solves == "solve":  # a list has one at most
                ops.append((kind, pick("i"), r.choice([None, pick("i")])))
                space.append("i")
            elif solves == "resume":
                by = [1.0, -1.0, "a", "b", round(r.uniform(-0.9, 0.9), 2)]
                terms = [(r.choice(by), pick("i")) for _ in range(r.randint(0, 3))]
                ops.append((solves, terms))
                space.append("i")
            solves = None
        elif kind == "lift":
            x = pick("i") if "g" not in space or r.random() < 0.8 else None
            field = "g" in space and (x is None or r.random() < 0.7)
            ops.append((kind, x, pick("g") if field else None))
            space.append("s")
        elif MADE[kind][0] in space and (kind != "net" or nets):
            ops.append((kind, pick(MADE[kind][0])))
            space += MADE[kind][1:]
    made = [pick("i") for _ in range(images)], [pick("g") for _ in range(fields)]
    # What a step is given may be written into, so a copy is handed on.
    for out in made:
        for n, i in enumerate(out):
            if i < given:
                ops.append(("sum", [(1.0, i)]))
                out[n] = len(space)
                space.append(space[i])
    return ops, made


class Steps(mr.ProximalBlock):
    """The same random step again and again, from random arrays."""

    _lasting = ("b",)

    def __init__(self, seed, shape):
        r = random.Random(seed)
        axes = tuple(sorted(r.sample((-3, -2, -1), r.randint(1, 3))))
        priors = {
            "l1": P.L1(0.05),
            "tv": P.TotalVariation(axes, 0.05),
            "tgv": P.TotalGeneralizedVariation(axes, 0.05),
            "l2": P.L2(0.3),
            "clamp": P.NonNegative(),
            "wavelet": P.Wavelet((-2, -1), 0.05, levels=1, randshift=False),
            "net": P.ImplicitPrior(Damp()),
        }
        super().__init__(priors.values())
        self.names, self.shape = list(priors), shape
        self.lifted = priors["tgv"].transform(shape)
        self.G = self.lifted.gradient
        self.images, self.fields = r.randint(1, 3), r.randint(0, 2)
        self.ops, self.made = drawn(r, self.images, self.fields)
        self.resumes = any(kind == "resume" for kind, *_ in self.ops)
        self.a, self.b = (self.setting(r.uniform(0.1, 0.9)) for _ in range(2))
        system = r.choice([(None,), (self.G,), (None, self.G)])
        self.linear = _tape.LinearSolve(system, 25, 1e-12)
        self.shares, self.halves = r.choice(["", "", "b", "x"]), r.random() < 0.5
        self.moved = 0.0  # what the start is off by, relative to it
        self.largest = 0.0  # of all numbers there were

    def _spends(self):
        return True

    def start(self, normal, b, x0=None):
        g = torch.Generator().manual_seed(7)

        def cplx(*shape):
            return torch.randn(shape, dtype=b.dtype, generator=g)

        x = [cplx(*self.shape) for _ in range(self.images)]
        u = [cplx(*self.G.oshape) for _ in range(self.fields)]
        if self.shares:  # one array in two places
            x[-1] = b if self.shares == "b" else x[0]
        if self.moved:
            b, *x = (v * (1 + self.moved * cplx(*v.shape).real) for v in (b, *x))
            u = [v * (1 + self.moved * cplx(*v.shape).real) for v in u]
        return State(tuple(x), tuple(u), b, self.known(normal, b))

    def known(self, normal, b):
        if not self.resumes:
            return ()
        x = b.detach().roll(1, -1)  # any image
        rho = float(self.a.detach())
        return x, _tape.Plain(normal).left(b.detach(), x, rho, self.linear)

    def output(self, state):
        return state.x[0]

    def iterate(self, t, state):
        a, b = self.value(self.a), self.value(self.b)
        by = {"a": a, "b": b, "-a": (-1.0, a)}
        v, r = [*state.x, state.b, *state.g, *state.r[:1]], state.r
        for kind, at, *more in self.ops:
            if kind == "sum":
                v.append(t.sum(*((by.get(c, c), v[i]) for c, i in at)))
            elif kind == "solve":
                near = None if more[0] is None else v[more[0]]
                v.append(t.solve(v[at], a, self.linear, near))
            elif kind == "resume":
                terms = [(by.get(c, c), v[i]) for c, i in at]
                r = t.resume(state.b, terms, a, self.linear, *state.r)
                v.append(r[0])
            elif kind == "lift":
                v.append(
                    t.lift(
                        self.lifted, *(i if i is None else v[i] for i in (at, *more))
                    )
                )
            elif kind == "normal":
                v.append(t.normal(v[at]))
            elif kind == "pull":
                v.append(t.pull(self.G, v[at]))
            elif kind in ("grad", "div"):
                v.append(t.apply(self.G if kind == "grad" else self.G.H, v[at]))
            elif kind in ("image", "field"):
                v.append(t.drop(self.lifted, v[at], kind == "field"))
            else:
                name, *dual = kind.split(", ")
                prior = self.priors[self.names.index(name)]
                v += t.split(prior, v[at], b) if dual else [t.prox(prior, v[at], b)]
        if not self.native:
            some = [float(i.detach().abs().max()) for i in v]
            self.largest = max(self.largest, *some)
        x, g = ([v[i] for i in some] for some in self.made)
        x = [t.sum((0.5, i)) for i in x] if self.halves else x
        return {"x": tuple(x), "g": tuple(g), "r": r}


def arrays(state):
    return [*state.x, *state.g, *state.r[:1]]


class Case:
    """A step, its operator and data, and how often it is done."""

    def __init__(self, seed):
        r, g = random.Random(seed), torch.Generator().manual_seed(seed)
        self.seed, self.count = seed, r.randint(1, 4)
        shape = r.choice([4, 6, 8]), r.choice([8, 12]), r.choice([8, 16])
        maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g) / 3
        A = mr.Sense(maps, mask=torch.rand(shape[1:], generator=g) > 0.5)
        x = torch.randn(shape, dtype=torch.complex64, generator=g)
        self.normal, self.b, self.shape = A.N, A.H(A(x)), shape

    def block(self, native, moved=0.0, learned=False):
        block = Steps(self.seed, self.shape)
        block.native, block.moved = native, moved
        return block.requires_grad_(learned)

    def steps(self, native, theirs=False):
        block = self.block(native)
        state = block.start(self.normal, self.b)
        kept = state.b, state.x[0]
        for _ in range(self.count):
            state = block._advance(state, self.normal, False, kept if theirs else None)
        self.largest = block.largest
        return state

    def turns(self):
        block = self.block(True)
        state = block.start(self.normal, self.b)
        kept = state.x[0], state.x[0].clone()
        how = {"theirs": kept[:1]}
        state, done, _ = _turns.run(
            lambda _: block, state, self.normal, self.count, **how
        )
        assert torch.equal(*kept)
        return state if done == self.count else None

    def gradients(self, native, moved=0.0, theirs=False):
        block, b = self.block(native, moved, True), self.b.clone().requires_grad_()
        state = block.start(self.normal, b)
        for _ in range(self.count):
            state = block._advance(state, self.normal, False, (b,) if theirs else None)
        g, loss = torch.Generator().manual_seed(3), torch.zeros(())
        r = random.Random(self.seed + 1)
        for v in arrays(state):
            if r.random() < 0.3:  # nobody reads it
                continue
            aim = torch.randn(v.shape, dtype=v.dtype, generator=g)
            loss = loss + (v * aim.conj()).real.sum()
        of = [b, block.a, block.b]
        found = [None] * len(of)
        if loss.requires_grad:
            found = torch.autograd.grad(loss, of, allow_unused=True)
        pairs = zip(found, of, strict=True)
        return [torch.zeros_like(p) if v is None else v for v, p in pairs]

    def outputs(self, native, given):
        """The arrays the steps end with, for the data and those they start from."""
        block, (b, *start) = self.block(native), given
        x, g = start[: block.images], start[block.images :]
        state = State(tuple(x), tuple(g), b, block.known(self.normal, b))
        for _ in range(self.count):
            state = block._advance(state, self.normal, False)
        self.largest = block.largest
        return tuple(arrays(state))


def off(got, want):
    """The largest error in each of the arrays, and the largest number."""
    pairs = zip(got, want, strict=True)
    return [(float((g - w).abs().max()), float(w.abs().max())) for g, w in pairs]


def check(seed):
    """Every way the steps are run, against the operations by themselves."""
    case = Case(seed)
    with torch.no_grad():
        want, given = arrays(case.steps(False)), case.b.clone()
        largest = case.largest
        if not largest < 1e5:
            return
        found = [case.steps(True)]
        try:  # each step in the memory of the one before
            found.append(case.steps(True, theirs=True))
        except RuntimeError as e:
            # A network ended the list, and an array it had was read behind it.
            assert "after its end" in str(e)
        if case.count > 1:
            found.append(case.turns())
        for state in found:
            if state is not None:
                # What is left of large numbers has their rounding.
                for error, size in off(arrays(state), want):
                    assert error < 1e-3 * size + 3e-6 * largest
        assert torch.equal(case.b, given)
    nets = any(kind == "net" for kind, *_ in case.block(True).ops)
    got = case.gradients(True, theirs=seed % 2 == 0 and not nets)
    want, moved = case.gradients(False), case.gradients(False, 1e-7)
    rounding = off(moved, want)
    # That of a number is a sum over an image, whose terms may cancel.
    sums = [3e-6 * largest, *[1e-7 * largest * given.numel()] * 2]
    pairs = zip(off(got, want), rounding, sums, strict=True)
    for (error, size), (by, _), least in pairs:
        assert error < 1e-2 * size + 30 * by + least


@pytest.mark.parametrize("part", range(PARTS))
def test_arrays_that_share_memory_change_no_number(part, monkeypatch):
    for seed in range(FIRST + part, LAST, PARTS):
        monkeypatch.setenv("MRLANG_HALVES", str(seed // PARTS % 2))
        try:
            check(seed)
        except AssertionError as e:
            raise AssertionError(f"seed {seed}: {Case(seed).block(True).ops}") from e


@pytest.mark.parametrize("part", range(PARTS))
def test_arrays_that_wait_in_host_memory_change_no_number(part, monkeypatch):
    """What a linear solve does not need leaves a card for its time, where memory is
    short.  Here it leaves a processor's memory: what the list still had the address
    of is freed.  ``MALLOC_PERTURB_=170`` fills that with nonsense."""
    r, waited = random.Random(part), []

    def apart(like, vectors, device, parts, need=-1):
        waited.append(r.randint(1, len(parts)))
        return waited[-1]

    monkeypatch.setattr(_stream, "apart", apart)
    for seed in range(FIRST + part, LAST, PARTS):
        monkeypatch.setenv("MRLANG_HALVES", str(seed // PARTS % 2))
        try:
            check(seed)
        except AssertionError as e:
            raise AssertionError(f"seed {seed}: {Case(seed).block(True).ops}") from e
    assert len(waited) >= (LAST - FIRST) // PARTS // 2


def inner(p, q):
    pairs = zip(p, q, strict=True)
    return sum(float(torch.vdot(a.flatten(), b.flatten()).real) for a, b in pairs)


def check_changes(seed):
    """The derivative ``J v`` that maps of uncertainty take, along changes ``v`` of the
    data and the start: ``<w, J v>`` is ``<J^T w, v>``, where ``J^T w`` is the gradient
    of the operations by themselves."""
    case, g = Case(seed), torch.Generator().manual_seed(seed)

    def noise(like):
        return torch.randn(like.shape, dtype=like.dtype, generator=g)

    def plain(given):
        given = [v.detach().clone().requires_grad_() for v in given]
        return given, case.outputs(False, given)

    start = case.block(False).start(case.normal, case.b)
    given = [start.b, *start.x, *start.g]
    # Beside it, to see how much rounding there is
    runs = plain(given), plain([v * (1 + 1e-6 * noise(v).real) for v in given])
    largest = case.largest
    if not largest < 1e5:
        return
    weights = [noise(v) for v in runs[0][1]]

    def pulled(run, k):
        if not run[1][k].requires_grad:
            return [torch.zeros_like(v) for v in given]
        how = {"allow_unused": True, "retain_graph": True, "materialize_grads": True}
        return torch.autograd.grad(run[1][k], run[0], weights[k], **how)

    want, near = ([pulled(run, k) for k in range(len(weights))] for run in runs)
    # What no output depends on is refused.
    some = [i for i in range(len(given)) if any(w[i].any() for w in want)]
    if not some:
        return

    def program(*moving):
        for i, v in zip(some, moving, strict=True):
            given[i] = v
        return case.outputs(True, given)

    J = uncertainty._Sensitivity(program, [uncertainty.Noisy(given[i]) for i in some])
    for turn in range(3):
        v = [noise(given[i].detach()) for i in some]
        if turn == 1:  # one of them alone
            v = [t * (n == seed % len(v)) for n, t in enumerate(v)]
        for w, made, exact, moved in zip(weights, J.forth(v), want, near, strict=True):
            a = inner([w], [made])
            b, c = (inner([p[i] for i in some], v) for p in (exact, moved))
            size = float(w.norm() * made.norm()) / w.numel() ** 0.5
            size = max(size, abs(b))
            assert abs(a - b) <= 1e-2 * size + 30 * abs(b - c) + 1e-6 * largest


@pytest.mark.parametrize("part", range(PARTS))
def test_the_derivative_of_steps_is_that_of_their_operations(part):
    for seed in range(FIRST + part, LAST, PARTS):
        try:
            check_changes(seed)
        except AssertionError as e:
            raise AssertionError(f"seed {seed}: {Case(seed).block(True).ops}") from e


class Shared(mr.ProximalBlock):
    """One learned number in two sums, of which one goes into the other."""

    def __init__(self):
        super().__init__([])
        self.a = self.setting(0.4)

    def start(self, normal, b, x0=None):
        return State((2 * b, b.roll(1)), (), b)

    def output(self, state):
        return state.x[0]

    def iterate(self, t, state):
        a, (x, z) = self.value(self.a), state.x
        v = t.sum((a, x), (a, z))
        return {"x": (t.sum((1.0, v), (a, state.b)), v)}


@pytest.mark.parametrize("read", [(0,), (1,), (0, 1)])
def test_a_learned_number_where_some_outputs_have_no_gradient(read):
    """The two sums share a gradient only where nobody reads ``v``."""
    b, found = torch.randn(4, 8, 8, dtype=torch.complex64), []
    A = mr.Sense(torch.randn(2, 4, 8, 8, dtype=torch.complex64))
    for native in (True, False):
        block = Shared().requires_grad_()
        block.native = native
        x = block._advance(block.start(A.N, b), A.N, False).x
        loss = sum((x[i].abs() ** 2).sum() for i in read)
        found += torch.autograd.grad(loss, block.a)
    assert torch.allclose(*found, rtol=1e-5)
