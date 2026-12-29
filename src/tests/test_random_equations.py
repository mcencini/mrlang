"""Random signal equations with sums over large matrices or the best of their rows, and
their derivatives, against PyTorch in double precision.  ``test_formula.py`` has
equations as people write them.

A few run here, ``MRLANG_EQUATIONS=1000:2000`` takes fresh ones."""

import math
import os
import random
import warnings

import pytest
import torch
from equations_on_host import card  # noqa: F401
from mrlang import _equation, _formula
from test_formula import exact, rel

FIRST, LAST = map(int, os.environ.get("MRLANG_EQUATIONS", "0:24").split(":"))
ROWS = (31, 32, 33, 48, 63, 64, 65, 100, 129, 257, 1000)
SUMS = (1, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 40, 64, 70)
#: More numbers of a voxel than this in one array would only make it slow.
MOST = 80


class Draw:
    """An equation from one seed, a step after another.  ``steps``: functions of the
    arrays made so far, and ``wide`` how many numbers of a voxel each of these has."""

    def __init__(self, seed: int) -> None:
        self.r = r = random.Random(seed)
        self.g = torch.Generator().manual_seed(seed)
        self.unknowns = r.choice([1, 2, 3, 4, 5, 7, 8, 12])
        self.wide, self.steps = [self.unknowns], []
        for _ in range(r.choice([0, 0, 1, 2])):
            self.plain()
        for _ in range(r.choice([1, 1, 1, 2, 2, 3])):
            self.sums()
            for _ in range(r.choice([0, 0, 1, 2])):
                self.plain()
        self.last = self.output()

    def __call__(self, p: torch.Tensor) -> torch.Tensor:
        made = [p]
        for step in self.steps:
            made.append(step(made))
        return self.last(made)

    def keep(self, step, wide: int) -> None:
        self.steps.append(step)
        self.wide.append(wide)

    def table(self, rows: int, columns: int, size: float = 1.0) -> torch.Tensor:
        t = torch.randn(rows, columns, dtype=torch.float64, generator=self.g)
        if self.r.random() < 0.1:  # some are nothing
            t *= torch.rand(rows, 1, dtype=torch.float64, generator=self.g) < 0.6
        return size * t

    def any(self) -> int:
        """One of the arrays, mostly a late one."""
        n = len(self.wide)
        return self.r.choice([n - 1, self.r.randrange(n)])

    def sums(self) -> None:
        """``shape(x @ turns.T + shift) @ weight``, in some of the ways to write it."""
        r, i = self.r, self.any()
        n, rows, out = self.wide[i], r.choice(ROWS), r.choice(SUMS)
        rows = rows if rows * max(n, out) <= 12_000 else r.choice(ROWS[:7])
        shape = r.choice(["cos", "sin", "tanh", "exp", "relu", "sigmoid"])
        size = {"cos": 2.0, "sin": 2.0, "exp": 0.4}.get(shape, 0.8) / n**0.5
        turns, weight = self.table(rows, n, size), self.table(rows, out, rows**-0.5)
        before, behind = r.choice([None, 0.7, "each"]), r.choice([None, -1.3, "each"])
        before, behind = (
            self.table(1, rows, 0.3)[0] + 1 if by == "each" else by
            for by in (before, behind)
        )
        shift = r.choice([None, 0.3, "each", "each", "voxel", "less", "from"])
        each, j = self.table(1, rows, 0.5)[0], self.any()
        again = self.table(rows, r.choice([1, 2, 5]), rows**-0.5)
        again = again if r.random() < 0.25 else None
        way = r.choice(["matrix", "matrix", "linear", "turned"])
        f = torch.sigmoid if shape == "sigmoid" else getattr(torch, shape)

        def step(made):
            x, like = made[i], lambda t: t.to(p.device, p.dtype)
            p = made[0]
            if way == "linear":
                bias = (
                    like(each) if isinstance(shift, str) and shift == "each" else None
                )
                z = torch.nn.functional.linear(x, like(turns), bias)
            else:
                z = x @ (like(turns).mT if way == "matrix" else like(turns.mT))
                z = z + like(each) if shift == "each" else z
            if before is not None:
                z = z * (like(before) if torch.is_tensor(before) else before)
            one = 0.5 * _one(made[j])
            if shift == "voxel":
                z = z + one
            elif shift == "less":
                z = z - one
            elif shift == "from":
                z = one - z
            elif isinstance(shift, float):
                z = z - shift
            z = f(z)
            if behind is not None:
                z = like(behind) * z if torch.is_tensor(behind) else z / behind
            y = z @ like(weight)
            return y if again is None else torch.cat([y, z @ like(again)], -1)

        self.keep(step, out + (0 if again is None else again.shape[1]))

    def plain(self) -> None:
        """Arithmetic of a few numbers."""
        r, i, j = self.r, self.any(), self.any()
        n, m = self.wide[i], self.wide[j]
        kind = r.choice("times join some bounded decay either squares".split())
        if kind == "join" and n + m <= MOST:
            self.keep(lambda made: torch.cat([made[i], made[j]], -1), n + m)
        elif kind == "some":
            order = torch.randperm(n, generator=self.g)[: r.randint(1, n)]
            self.keep(lambda made: made[i][..., order], len(order))
        elif kind == "bounded":
            self.keep(lambda made: torch.tanh(made[i]) + 0.1 * made[i], n)
        elif kind == "decay":
            t = torch.linspace(0.1, 2, r.randint(1, 6), dtype=torch.float64)
            self.keep(
                lambda made: torch.exp(-t.to(made[0]) * _one(made[i]).abs()), len(t)
            )
        elif kind == "either":
            self.keep(
                lambda made: torch.where(_one(made[j]) > 0.1, made[i], -made[i]), n
            )
        elif kind == "squares":
            self.keep(lambda made: made[i] ** 2 / (1 + made[i] ** 2), n)
        else:
            k = min(n, m)
            self.keep(lambda made: made[i][..., :k] * made[j][..., :k], k)

    def output(self):
        """The last arrays, some with a factor, or as real and imaginary parts."""
        r, last = self.r, len(self.wide) - 1
        i, of = self.any(), r.random()
        n = min(self.wide[i], self.wide[last])
        if of < 0.4:
            return lambda made: made[last]
        if of < 0.6:
            return lambda made: torch.cat([made[last], made[i]], -1)
        if of < 0.8:
            return lambda made: torch.complex(made[last][..., :n], made[i][..., :n])
        return lambda made: _one(made[0]) * made[last]


class Best(Draw):
    """Also the best row of a matrix for what a voxel has, and rows by a number.  Where
    two rows are nearly as good, or a number is nearly whole, single precision may take
    another one: ``unsure`` has these voxels, as double precision sees them."""

    def __init__(self, seed: int) -> None:
        self.unsure = []
        super().__init__(seed)
        self.whole = self.r.choice([0, 1, -1, -1])

    def sums(self) -> None:
        r = self.r
        if r.random() < 0.3:
            return super().sums()
        return self.row() if r.random() < 0.8 else self.numbered()

    def note(self, near: torch.Tensor) -> None:
        if near.shape and type(near) is torch.Tensor:
            self.unsure.append(near)

    def rows(self, rows: int, n: int) -> torch.Tensor:
        """Anywhere, or on a surface as signals are, of all sizes, some twice."""
        if self.r.random() < 0.5:
            t = self.table(rows, n)
            t[t.norm(dim=1) == 0] = 1.0
        else:
            rate = 0.05 + torch.rand(rows, 2, dtype=torch.float64, generator=self.g)
            at = torch.arange(1, n + 1, dtype=torch.float64) * 4 / n
            t = torch.exp(-rate[:, :1] * at) - 1.5 * torch.exp(-3 * rate[:, 1:] * at)
            t = t * (0.1 + rate[:, :1])
        if self.r.random() < 0.6:  # as most dictionaries are
            t = t / t.norm(dim=1, keepdim=True)
        return t

    def values(self, rows: int) -> torch.Tensor:
        r = self.r
        t = self.table(rows, r.choice([1, 2, 3, 4, 5, 9]))
        if r.random() < 0.2:
            t = torch.complex(t, self.table(*t.shape))
        return t[:, 0] if r.random() < 0.2 else t

    def use(self, at, made, values, how: str) -> torch.Tensor:
        """Numbers of the row, by themselves or with others of the voxel."""
        p = made[0]
        v = values.to(
            p.device, p.dtype.to_complex() if values.is_complex() else p.dtype
        )
        v = v[at]
        v = v[..., None] if values.dim() == 1 else v
        v = torch.cat([v.real, v.imag], -1) if v.is_complex() else v
        if how == "number":
            return torch.cat([v, 1e-3 * at[..., None].to(p.dtype)], -1)
        return v * _one(p) if how == "times" else v

    def output(self):
        last = super().output()  # the row alone has no derivative
        return lambda made: last(made) + 0.1 * _one(made[0])

    def row(self) -> None:
        r, i = self.r, self.any()
        n = self.wide[i]
        paired = n > 1 and r.random() < 0.6
        n = n // 2 if paired else n
        rows = r.choice([5, 31, 32, 40, 64, 100, 255, 1000, 3000])
        rows = rows if rows * n <= 20_000 else 100
        of = self.rows(rows, n)
        if paired and r.random() < 0.5:
            of = torch.complex(of, self.rows(rows, n))
        again = r.choice([0, 0, 0, 7, 150])  # equal rows, of which the first counts
        values, how = self.values(rows + again), r.choice(["", "number", "times"])
        scale, none = r.random() < 0.5, r.random() < 0.15
        wide = values.shape[1] if values.dim() == 2 else 1
        wide = wide * (1 + values.is_complex()) + (how == "number")

        def step(made):
            p, x = made[0], made[i]
            x = x * torch.where(_one(p) > 0.6, 0.0, 1.0) if none else x
            x = torch.complex(x[..., :n], x[..., n : 2 * n]) if paired else x
            d = torch.cat([of, -of[torch.arange(again) % min(rows, 9)]])
            d = d.to(p.device, x.dtype if d.is_complex() else p.dtype)
            size = (x @ (d.to(x.dtype) if type(x) is torch.Tensor else d).mH).abs()
            if type(x) is torch.Tensor:
                two = size[..., :rows].topk(2, -1).values
                self.note(two[..., 0] - two[..., 1] < 1e-4 * two[..., 0])
            at = size.argmax(-1)
            y = self.use(at, made, values, how)
            if scale:
                by = (d[at].conj() * x).sum(-1, keepdim=True)
                y = torch.cat([y, by.real, by.imag] if paired else [y, by], -1)
            return y

        self.keep(step, wide + (1 + paired if scale else 0))

    def numbered(self) -> None:
        r, i = self.r, self.any()
        rows, item = r.choice([1, 2, 7, 33, 1000]), r.randrange(self.wide[i])
        values, how = self.values(rows), r.choice(["", "number", "times"])
        wide = values.shape[1] if values.dim() == 2 else 1

        def step(made):
            t = rows * torch.sigmoid(made[i][..., item])
            t = t.clamp(max=rows - 0.5)
            if type(t) is torch.Tensor:
                self.note((t - t.round()).abs() < 1e-5 * rows)
            return self.use(t.long(), made, values, how)

        self.keep(step, wide * (1 + values.is_complex()) + (how == "number"))


def _one(x: torch.Tensor) -> torch.Tensor:
    return x[..., -1:] if x.shape[-1] > 1 else x


def _laid(r, t: torch.Tensor) -> torch.Tensor:
    """The same, with its axes in another order in memory and gaps between them."""
    if r.random() < 0.4:
        return t
    order = list(range(t.dim()))
    r.shuffle(order)
    back = [order.index(i) for i in range(t.dim())]
    t = t.permute(order)
    gaps = [r.choice([1, 1, 1, 2]) for _ in order]
    wide = t.new_full(
        [n * by + r.choice([0, 0, 3]) for n, by in zip(t.shape, gaps, strict=True)], 7.0
    )
    into = wide[
        tuple(slice(0, n * by, by) for n, by in zip(t.shape, gaps, strict=True))
    ]
    into.copy_(t)
    return into.permute(back)


def _voxels(r) -> tuple[int, ...]:
    return r.choice(
        [
            (1,),
            (3, 5, 17),
            (67,),
            (2, 2, 3, 5),
            (300,),
            (4, 33),
            (256, 1),
            (1, 9, 1, 7),
            (3, 1, 40),
        ]
    )


def _far(got, want, single, sure, size) -> float:
    """How far off, in parts of 30 times what single precision in PyTorch is."""
    got, want, single = (torch.where(sure, t.cpu(), 0) for t in (got, want, single))
    most = want.abs().max().clamp(min=size)
    off, usual = ((t - want).abs().max() / most for t in (got, single))
    return float(off / max(5e-6, 30 * float(usual)))


def _checked(seed: int, equation, on="cpu", most=lambda tables: math.inf):
    """None, or why the equation is not run: read, run and compared."""
    r, g = random.Random(~seed), torch.Generator().manual_seed(seed)
    voxels, n = _voxels(r), equation.unknowns
    x = 0.1 + 1.1 * torch.rand(*voxels, n, generator=g)
    d = torch.randn(*voxels, n, generator=g)
    x, d = (_laid(r, t.to(on)) for t in (x, d))
    try:
        f = _formula._read(equation, x)
    except _equation.Unreadable as why:  # PyTorch runs it
        return str(why)
    whats = _formula.SIGNAL, _formula.PRODUCT, _formula.ADJOINT, _formula.NORMAL
    most = most(len(f.tables))
    if max(f.program(w, 0, f.contrasts).sizes[2] for w in whats) > most:
        return "more registers than a card's kernel has"
    v = torch.randn(f.contrasts, *voxels, dtype=torch.complex64, generator=g)
    if (noted := getattr(equation, "unsure", None)) is not None:
        noted.clear()
    (y, Jd), Jv = exact(equation, x, d, v)
    sure = torch.ones(voxels, dtype=torch.bool)
    for near in noted or ():
        sure &= ~near.cpu()
    each = sure[..., None]
    x1 = x.cpu().requires_grad_()
    y1 = equation(x1)
    w = v.movedim(0, -1).to(y1.dtype)
    (Jv1,) = torch.autograd.grad(y1, x1, w, retain_graph=True)
    seen = torch.zeros_like(y1, requires_grad=True)
    (back,) = torch.autograd.grad(equation(x1), x1, seen, create_graph=True)
    (Jd1,) = torch.autograd.grad(back, seen, d.cpu())
    y1, Jd1 = (t.detach().movedim(-1, 0) for t in (y1, Jd1))
    v = _laid(r, v.to(on))
    # Where terms cancel, a gradient has the error of the larger ones.
    size = max(1e-20, *(float(t.abs().max()) for t in (Jd, Jv)))
    off = {
        "signal": _far(f.signal(x), y, y1, sure, size),
        "product": _far(f.product(x, d), Jd, Jd1, sure, size),
        "adjoint": _far(f.adjoint(x, v), Jv, Jv1, each, size),
    }
    # Some contrasts, and what is added up from two parts.
    k = r.randrange(f.contrasts)
    few = r.randint(1, f.contrasts - k)
    off["some"] = _far(f.signal(x, k, few), y[k : k + few], y1[k : k + few], sure, size)
    if f.contrasts > 1:
        half = r.randrange(1, f.contrasts)
        first = f.adjoint(x, v[:half])
        off["parts"] = _far(
            f.adjoint(x, v[half:], half, add_to=first), Jv, Jv1, each, size
        )
    longest = f.program(_formula.MATRIX, 0, f.contrasts).sizes[2]
    if f.contrasts * n < 300 and longest <= most:
        J = f.matrix(x)
        off["matrix"] = _far((J * d.movedim(-1, 0)).sum(1), Jd, Jd1, sure, size)
    both = _formula.ADJOINT | _formula.SIGNAL
    if f.program(both, 0, f.contrasts).sizes[2] <= most:
        s = _laid(r, torch.zeros(f.contrasts, *voxels, dtype=v.dtype, device=on))
        to = _laid(r, torch.zeros(*x.shape, device=on))
        f._run(both, 0, f.contrasts, voxels, x=x, v=v, y=s, g=to)
        off["both, signal"], off["both"] = (
            _far(s, y, y1, sure, size),
            _far(to, Jv, Jv1, each, size),
        )
    N = _formula.Normal(_formula.Derivative(f, x, None), None)
    apart = f.adjoint(x, f.product(x, d))
    off["normal"] = rel(each.to(on) * N(d), each.to(on) * apart) / 1e-4
    assert max(off.values()) < 1, (seed, off)
    return None


@pytest.fixture(params=["cpu", "card on host"])
def most(request, monkeypatch):
    """The registers that a program may have, by the number of its tables."""
    if request.param == "cpu":
        return lambda tables: math.inf
    run = request.getfixturevalue("card")
    monkeypatch.setattr(_formula, "_start", lambda kind: run)
    monkeypatch.setattr(_formula, "_by_input", lambda device: True)
    return run.most


@pytest.mark.parametrize("some", range(4))
@pytest.mark.parametrize("kind", [Draw, Best])
def test_random_equations_with_tables(kind, some, most, monkeypatch):
    ran = 0
    for seed in range(FIRST + some, LAST, 4):
        equation = kind(seed)
        whole = getattr(equation, "whole", 0)
        monkeypatch.setattr(_equation.Nearest, "whole", whole)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ran += _checked(seed, equation, most=most) is None
    assert ran
