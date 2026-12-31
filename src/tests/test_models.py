"""Nonlinear operators and the compiled signal models.

The reference is a textbook extended phase graph written out below in complex
double precision, differentiated by PyTorch, and BlochSim where installed."""

import cmath
import ctypes
import dataclasses
import math
import os
import random
import re

import mrlang as mr
import pytest
import torch
from mrlang import _epg, _pools, _transition

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
BOUNDS = {"T1": (100.0, 4000.0), "T2": (5.0, 500.0), "B1": (0.3, 2.0)}


def rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def gen(seed):
    return torch.Generator().manual_seed(seed)


def textbook(train, T1, T2, B1, states, receiver=1.0, B0=None, eff=None, D=None):
    """Weigel's EPG: F+, F-, Z of every order, event after event.  ``D`` is
    the rate the first order is damped at, in 1/s."""
    c = torch.complex128
    r1, r2, B1 = 1e3 / T1.double(), 1e3 / T2.double(), B1.double()
    zero = torch.zeros((len(T1), states), dtype=c)
    fp, fm, z = zero, zero, zero.clone()
    z[:, 0] = 1.0
    out = []
    order = torch.arange(states, dtype=torch.float64)
    for e in train.events:
        if e[0] == "wait":
            e1, e2 = torch.exp(-e[1] * r1)[:, None], torch.exp(-e[1] * r2)[:, None]
            if B0 is not None:
                turn = torch.exp(-2j * math.pi * B0.double() * e[1])[:, None]
                fp, fm = fp * turn, fm * turn.conj()
            fp, fm, z = fp * e2, fm * e2, z * e1
            z = torch.cat([z[:, :1] + 1 - e1, z[:, 1:]], 1)
            if D is not None:
                b = (D.double() * e[1])[:, None]
                across = torch.exp(-b * (order**2 + order + 1 / 3))
                fp, fm, z = fp * across, fm * across, z * torch.exp(-b * order**2)
        elif e[0] == "dephase":
            for _ in range(e[1]):
                fm = torch.cat([fm[:, 1:], zero[:, :1]], 1)
                fp = torch.cat([fm[:, :1].conj(), fp[:, :-1]], 1)
        elif e[0] == "spoil":
            fp, fm = zero, zero
        elif e[0] == "invert":
            z = -e[1] * z * (1.0 if eff is None else eff.double()[:, None])
        elif e[0] == "pulse":
            a, p = (e[1] * B1)[:, None], torch.tensor(e[2], dtype=torch.float64)
            u, v, s = torch.cos(a / 2) ** 2, torch.sin(a / 2) ** 2, torch.sin(a)
            w = torch.polar(torch.ones_like(p), p)
            fp, fm, z = (
                u * fp + w**2 * v * fm - 1j * w * s * z,
                w.conj() ** 2 * v * fp + u * fm + 1j * w.conj() * s * z,
                -0.5j * w.conj() * s * fp + 0.5j * w * s * fm + torch.cos(a) * z,
            )
        else:
            out.append(receiver * fp[:, 0] * complex(math.cos(e[1]), -math.sin(e[1])))
    return torch.stack(out)


def textbook_of_pools(events, m, states, receiver=1.0, winding=0.0, damping=0.0):
    """The EPG of spins that exchange between pools, diffuse and move, event by event.
    ``m`` are the maps by name, ``winding`` the first order's in rad/m, ``damping`` its
    rate for a diffusion of one.  The same spins stay in the voxel."""
    c, real = torch.complex128, torch.float64
    one = torch.ones(len(m["T1"]), dtype=real)

    def get(name, other=0.0):
        return m.get(name, other * one)

    names = [f"pool{x}" for x in "BCDE" if f"pool{x}_fraction" in m]
    bound = ["bound"] if "bound_fraction" in m else []
    n = 1 + len(names)  # pools with transverse magnetization
    shares = [get(f"{x}_fraction") for x in names + bound]
    rest = torch.stack([one - sum(shares), *shares], -1)
    r1 = [1e3 / get(k) for k in ["T1", *(f"{x}_T1" for x in names + bound)]]
    r2 = [1e3 / get(k) for k in ["T2", *(f"{x}_T2" for x in names)]]
    r1, r2 = torch.stack(r1, -1), torch.stack(r2, -1)
    field = [get("B0") + get(f"{x}_shift") for x in names]
    turn = torch.complex(r2, 2 * math.pi * torch.stack([get("B0"), *field], -1))

    def exchange(count):
        """Free water gives k f of itself to a pool and takes k (its own share) back."""
        rows = [[0 * one] * count for _ in range(count)]
        for i, x in enumerate((names + bound)[: count - 1], 1):
            out, back = (
                get(f"{x}_exchange") * rest[:, i],
                get(f"{x}_exchange") * rest[:, 0],
            )
            rows[0][0], rows[0][i] = rows[0][0] - out, back
            rows[i][0], rows[i][i] = out, -back
        return torch.stack([torch.stack(row, -1) for row in rows], -2)

    along = exchange(n + len(bound)) - torch.diag_embed(r1)
    across = exchange(n).to(c) - torch.diag_embed(turn)
    b, order = get("D") * damping, torch.arange(states, dtype=real)
    fp = torch.zeros((len(one), n, states), dtype=c)
    fm, none, start = fp, fp[..., :1], torch.zeros(states, dtype=c)
    start[0] = 1.0
    z, out = rest[..., None] * start, []
    for e in events:
        if e[0] == "wait":
            t, kept = e[1], torch.linalg.matrix_exp(along * e[1])
            f = torch.linalg.matrix_exp(across * t)
            moved = torch.exp(1j * order * winding * get("velocity")[:, None] * t)[
                :, None
            ]
            rate = (b * t)[:, None, None]
            damped = torch.exp(-rate * (order**2 + order + 1 / 3)) * moved
            fp, fm = (f @ fp) * damped, (f.conj() @ fm) * damped
            grown = (rest - (kept @ rest[..., None])[..., 0])[..., None] * start
            z = (kept.to(c) @ z) * torch.exp(-rate * order**2) * moved + grown
        elif e[0] == "dephase":
            for _ in range(e[1]):
                fm = torch.cat([fm[..., 1:], none], -1)
                fp = torch.cat([fm[..., :1].conj(), fp[..., :-1]], -1)
        elif e[0] == "spoil":
            fp, fm = 0 * fp, 0 * fm
        elif e[0] == "invert":  # an ideal one does nothing to bound spins
            kept = -e[1] * get("inv_efficiency", 1.0)[:, None, None]
            z = torch.cat([kept * z[:, :n], z[:, n:]], 1)
        elif e[0] == "pulse":
            a, w = (e[1] * get("B1", 1.0))[:, None, None], cmath.exp(1j * e[2])
            u, v, s, free = (a / 2).cos() ** 2, (a / 2).sin() ** 2, a.sin(), z[:, :n]
            v2, w2 = w**2 * v, w.conjugate() ** 2 * v
            fp, fm, free = (
                u * fp + v2 * fm - 1j * w * s * free,
                w2 * fp + u * fm + 1j * w.conjugate() * s * free,
                0.5j * s * (w * fm - w.conjugate() * fp) + a.cos() * free,
            )
            line = _pools.absorption(get("B0"), _pools.BOUND_T2)[0].double()
            power = 2 * math.pi**2 if e[3] is None else e[3].deposit
            lost = torch.exp(-power * a**2 * line[:, None, None])
            z = torch.cat([free, lost * z[:, n:]], 1)
        else:
            out.append(receiver * fp[:, :, 0].sum(1) * cmath.exp(-1j * e[1]))
    return torch.stack(out)


def odd_train():
    """A bit of everything: more dephasing than one table row takes, samples
    before the first pulse, between gradients and after spoiling."""
    t = mr.Train().sample()
    t.pulse(1.0, 0.3).wait(4e-3).sample(0.2).dephase(3).sample().wait(3e-3)
    t.pulse(2.0, 0.3 + math.pi).dephase(2).wait(4e-3).sample().dephase()
    t.pulse(2.5, 0.3).dephase().sample().dephase(4).wait(2e-3).invert(0.8)
    t.wait(20e-3).pulse(0.7, 0.3).dephase(2).sample(1.0).spoil().sample()
    return (
        t.wait(5e-3)
        .pulse(1.2, 0.3)
        .sample()
        .dephase(5)
        .pulse(2.8, 0.3)
        .dephase(5)
        .sample()
    )


def sequences():
    g = gen(0)
    flips = 100 + 80 * torch.rand(14, generator=g)
    angles, TR = 60 * torch.rand(60, generator=g), 9 + 4 * torch.rand(60, generator=g)
    spoiled = (torch.arange(60.0) ** 2 * 58.5) % 360
    odd = mr.EPGSequence(odd_train(), states=9)
    phased = odd_train().wait(1e-3).pulse(1.0, 1.1).sample()
    return {
        "fse": mr.FSE(flips, 8.0, TR=2000.0),
        "fse-cpmg-off": mr.FSE(
            flips,
            8.0,
            TR=900.0,
            exc_flip=75.0,
            phases=torch.arange(14) * 11.0,
            states=5,
        ),
        "mrf": mr.MRF(angles, TR, TI=20.0),
        "mrf-rf-spoiled": mr.MRF(
            angles, 10.0, phases=spoiled, states=24, inv_efficiency=0.9, repetitions=2
        ),
        "one-order": mr.MRF(angles, 10.0, states=1),
        "odd": odd,
        "odd-phased": mr.EPGSequence(phased, states=12),
    }


SEQUENCES = sequences()


def tissue(n, device="cpu"):
    """n = 37 leaves a partial vector at the end on every CPU level."""
    return (
        torch.linspace(300, 3000, n).to(device),
        torch.linspace(200, 20, n).to(device),
        (torch.linspace(0.7, 1.25, n)).to(device),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", SEQUENCES)
def test_signal_is_the_textbook_one(device, name):
    s = SEQUENCES[name]
    T1, T2, B1 = tissue(37, device)
    want = textbook(s.played(), T1.cpu(), T2.cpu(), B1.cpu(), s.states, s.receiver)
    assert rel(s(T1, T2, B1).cpu(), want) < 3e-6
    want = textbook(
        s.played(), T1.cpu(), T2.cpu(), torch.ones(37), s.states, s.receiver
    )
    assert rel(s(T1, T2).cpu(), want) < 3e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", SEQUENCES)
@pytest.mark.parametrize(
    "unknown", [("T1", "T2"), ("T2",), ("T1",), ("T2", "B1"), ("B1", "T1", "T2")]
)
def test_derivatives_are_those_of_the_textbook_signal(device, name, unknown):
    s = SEQUENCES[name]
    n = 21
    maps = dict(zip(("T1", "T2", "B1"), tissue(n, device), strict=True))
    rho = torch.randn(n, dtype=torch.complex64, generator=gen(3)).to(device)
    M = s.operator(
        (n,),
        *unknown,
        known={k: v for k, v in maps.items() if k not in unknown},
        bounds={k: BOUNDS[k] for k in unknown},
    )
    x = M.initial(rho, **{k: maps[k] for k in unknown})
    y, J = M._evaluate_and_linearize(x)
    order = ("T1", "T2", "B1")
    p = tuple(maps[k].cpu().double() for k in order)

    def signal(*p):
        return textbook(s.played(), *p, s.states, s.receiver)

    assert rel(y.cpu(), rho.cpu() * signal(*p)) < 3e-6
    assert rel(M(x).cpu(), y.cpu()) < 1e-6
    # Voxels do not mix: one direction gives every voxel's derivative.
    for k, name_ in enumerate(unknown):
        at = order.index(name_)
        low, high = BOUNDS[name_]
        chain = (p[at] - low) * (high - p[at]) / (high - low)
        along = tuple(chain if i == at else torch.zeros_like(chain) for i in range(3))
        expected = rho.cpu() * torch.func.jvp(signal, p, along)[1]
        d = torch.zeros(x.shape, dtype=torch.complex64, device=device)
        d[k] = 1.0
        assert rel(J(d).cpu(), expected) < 3e-5


# --- field and diffusion ---------------------------------------------------------

GEOMETRY = dict(crusher_dephasing_rad=4 * math.pi, voxel_size_m=1e-3)


def field_sequences():
    """Some where orders and time grow together, some where they do not."""
    flips = 100 + 80 * torch.rand(12, generator=gen(1))
    angles = 60 * torch.rand(40, generator=gen(2))
    lengths = 9 + 4 * torch.rand(40, generator=gen(3))
    # The echo is 4 ms after the refocusing pulse; samples 1 ms before and after.
    off_echo = mr.Train().pulse(1.5, math.pi / 2).wait(4e-3).dephase().pulse(2.6)
    off_echo.dephase().wait(3e-3).sample().wait(2e-3).sample(0.4)
    return {
        "fse": mr.FSE(flips, 8.0, TR=900.0, **GEOMETRY),
        "mrf": mr.MRF(angles, 10.0, TI=20.0, **GEOMETRY),
        "mrf-lengths": mr.MRF(angles, lengths, TI=20.0, **GEOMETRY),
        "mrf-phases": mr.MRF(
            angles, 10.0, phases=torch.arange(40) ** 2 * 58.5 % 360, **GEOMETRY
        ),
        "off-echo": mr.EPGSequence(off_echo, **GEOMETRY),
    }


FIELD_SEQUENCES = field_sequences()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", FIELD_SEQUENCES)
@pytest.mark.parametrize("diffusing", [False, True])
def test_field_and_diffusion_are_the_textbook_ones(device, name, diffusing):
    s, n = FIELD_SEQUENCES[name], 21
    T1, T2, B1 = tissue(n, device)
    maps = {
        "T1": T1,
        "T2": T2,
        "B1": B1,
        "B0": torch.linspace(-90, 130, n).to(device),
        "inv_efficiency": torch.linspace(0.7, 1.0, n).to(device),
    }
    if diffusing:
        maps["D"] = torch.linspace(0.3, 3.0, n).to(device)
    scale = s.damping_scale

    def signal(T1, T2, B1, B0, eff, D=None):
        rate = None if D is None else D * scale
        return textbook(s.played(), T1, T2, B1, s.states, s.receiver, B0, eff, rate)

    p = tuple(v.cpu().double() for v in maps.values())
    M = s.operator((n,), *maps)
    x = M.initial(1.0, **maps)
    J = M._simulate(x, True).cpu()
    assert rel(J[:, -1], signal(*p)) < 5e-6
    assert rel(M(x).cpu(), J[:, -1]) < 1e-6
    for k in range(len(p)):
        along = tuple(
            torch.ones(n) if i == k else torch.zeros(n) for i in range(len(p))
        )
        along = tuple(a.double() for a in along)
        want = torch.func.jvp(signal, p, along)[1]
        # A derivative that vanishes is measured against the signal's time scale.
        size = max(float(want.norm()), 1e-3 * float(J[:, -1].norm()))
        assert float((J[:, k] - want).norm()) < 3e-5 * size


def random_train(r):
    """Pulses about one axis or any, and between them waits, gradients that may take no
    time, samples, spoilers and inversions in any order."""
    t, axis, phased = mr.Train(), r.uniform(0, 6.3), r.random() < 0.5

    def between():
        for _ in range(r.randint(0, 3)):
            k = r.random()
            if k < 0.35:
                t.wait(r.choice([1e-3, 2e-3, r.uniform(1e-4, 3e-2)]))
            elif k < 0.65:
                t.dephase(r.choice([1, 1, 1, 2, 3, 5]))
            elif k < 0.9:
                t.sample(r.choice([0.0, r.uniform(-3, 3)]))
            elif k < 0.95:
                t.spoil()
            else:
                t.invert(r.uniform(0.5, 1))

    between()
    for _ in range(r.randint(1, 14)):
        flip = r.choice([0.0, math.pi / 2, math.pi, r.uniform(0, 3.1)])
        t.pulse(flip, axis + (r.uniform(-3, 3) if phased else r.choice([0, math.pi])))
        between()
    return t.sample()


#: The sets of unknowns, so that a run does not need a kernel for every subset.
UNKNOWN = ("T1", "T2"), ("T1", "T2", "B1", "B0"), ("B0", "inv_efficiency", "D", "T1")


def random_simulation(seed):
    """What a random train does to random tissue: a sequence, the maps, the unknowns,
    and the textbook's signal of the maps in their order."""
    r, g = random.Random(seed), gen(seed)
    t, n = random_train(r), r.choice([1, 7, 21])
    reached = sum(e[1] for e in t.events if e[0] == "dephase")
    s = mr.EPGSequence(t, states=min(reached + 1, r.choice([2, 4, 9, 16])), **GEOMETRY)
    ranges = {"T1": (200, 3500), "T2": (10, 400), "B1": (0.6, 1.4), "B0": (-90, 130)}
    ranges |= {"inv_efficiency": (0.6, 1), "D": (0.3, 3)}
    unknown = r.choice(UNKNOWN)
    names = [k for k in ranges if k in ("T1", "T2", *unknown) or r.random() < 0.6]
    maps = {}
    for k in names:
        a, b = ranges[k]
        maps[k] = a + (b - a) * torch.rand(n, generator=g)

    def signal(*p):
        m = dict(zip(names, p, strict=True))
        rate = m["D"] * s.damping_scale if "D" in m else None
        more = m.get("B0"), m.get("inv_efficiency"), rate
        B1 = m.get("B1", torch.ones(n))
        return textbook(s.played(), m["T1"], m["T2"], B1, s.states, s.receiver, *more)

    return s, maps, unknown, signal


#: Pools, and whether they diffuse and move, together with what is unknown.
MIXED = (
    ((), ("D", "velocity"), ("velocity", "T2")),
    (("poolB",), ("velocity",), ("poolB_fraction", "poolB_exchange", "velocity")),
    (("bound",), (), ("bound_fraction", "T1", "B1")),
    (("poolB", "bound"), ("D",), ("bound_exchange", "poolB_T2", "B0")),
    (("poolB", "poolC"), ("D", "velocity"), ("poolC_shift", "inv_efficiency", "D")),
    (("poolB", "poolC", "poolD", "poolE", "bound"), (), ("poolE_fraction", "T2")),
)


def random_mixture(seed):
    """`random_simulation` with pools, motion and pulses that have a shape."""
    r, g = random.Random(seed), gen(seed)
    t, n, (pools, moves, unknown) = (
        random_train(r),
        r.choice([1, 7, 21]),
        r.choice(MIXED),
    )
    if r.random() < 0.5:
        for i, e in enumerate(t.events):
            if e[0] == "pulse" and r.random() < 0.7:
                t.events[i] = (*e[:3], HANN, *e[4:])
    reached = sum(e[1] for e in t.events if e[0] == "dephase")
    states = min(reached + 1, r.choice([2, 4, 9, 16]))
    s = mr.EPGSequence(t, states=states, inflow=False, **GEOMETRY)
    ranges = {"T1": (200, 3500), "T2": (20, 400), "B1": (0.6, 1.4), "B0": (-90, 130)}
    ranges |= {"inv_efficiency": (0.6, 1), "D": (0.3, 3), "velocity": (-0.05, 0.05)}
    ranges = {
        k: v for k, v in ranges.items() if k not in ("D", "velocity") or k in moves
    }
    for x in pools:
        ranges |= {f"{x}_fraction": (0.02, 0.18), f"{x}_exchange": (2, 20)}
        ranges |= {f"{x}_T1": (200, 900)}
        if x != "bound":
            ranges |= {f"{x}_T2": (8, 60), f"{x}_shift": (-20, 30)}
    maps = {k: a + (b - a) * torch.rand(n, generator=g) for k, (a, b) in ranges.items()}

    def signal(*p):
        m, events = dict(zip(maps, p, strict=True)), s.played().events
        scales = s.dephasing_per_m, s.damping_scale
        return textbook_of_pools(events, m, s.states, s.receiver, *scales)

    return s, maps, unknown, signal


def off_the_textbook(seed, device="cpu", simulation=random_simulation):
    """The errors of the signal and of its derivatives.  A full signal is one: smaller
    ones than a hundredth, which are left where others cancel, are held to that."""
    s, maps, unknown, signal = simulation(seed)
    on = {k: v.to(device) for k, v in maps.items()}
    n = len(maps["T1"])
    known = {k: v for k, v in on.items() if k not in unknown}
    M = s.operator((n,), *unknown, known=known)
    J = M._simulate(M.initial(1.0, **{k: on[k] for k in unknown}), True).cpu()
    p = tuple(v.double() for v in maps.values())
    want = signal(*p)
    size = max(float(want.norm()), 1e-2 * want.numel() ** 0.5)
    errors = {"signal": float((J[:, -1] - want).norm()) / size}
    for k, name in enumerate(unknown):
        along = tuple(
            torch.full_like(v, name == at) for at, v in zip(maps, p, strict=True)
        )
        slope = torch.func.jvp(signal, p, along)[1]
        typical = float(maps[name].abs().mean())
        smallest = {"B0": 30.0, "velocity": 0.03, "poolC_shift": 30.0}.get(name, 0.0)
        least = 0.1 * size / max(typical, smallest)
        by = max(float(slope.norm()), least)
        errors[name] = float((J[:, k] - slope).norm()) / by
    return errors


FIRST, LAST = map(int, os.environ.get("MRLANG_TRAINS", "0:80").split(":"))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("simulation", [random_simulation, random_mixture])
def test_random_trains_are_the_textbook_ones(device, simulation):
    """``MRLANG_TRAINS=first:last`` takes others."""
    wrong = []
    for seed in range(FIRST, LAST):
        errors = off_the_textbook(seed, device, simulation)
        if not all(e < (3e-5 if k == "signal" else 5e-4) for k, e in errors.items()):
            wrong.append((seed, errors))
    assert not wrong, wrong[:5]


def test_a_gradient_without_time_is_no_even_winding():
    """The field may not be read off the samples where only some gradients take time."""
    t = mr.Train().pulse(1.5, 0.3).wait(1e-3).dephase(2).pulse(1.1, 0.3)
    t.dephase(2).pulse(1.3, 0.3).dephase().wait(1e-3).sample()
    s = mr.EPGSequence(t, states=8, **GEOMETRY)
    assert not s.tables.analytic
    T1, T2, B1 = tissue(9)
    B0 = torch.linspace(-90, 130, 9)
    want = textbook(s.played(), T1, T2, B1, s.states, s.receiver, B0)
    assert rel(s(T1, T2, B1, B0=B0), want) < 3e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["fse", "mrf", "mrf-rf-spoiled"])
def test_air_gives_finite_signals_and_derivatives(device, name):
    T1 = torch.tensor([1000.0, 0.0, 1000.0, 0.0], device=device)
    T2 = torch.tensor([80.0, 80.0, 0.0, 0.0], device=device)
    M = SEQUENCES[name].operator((4,), "T1", "T2")
    J = M._simulate(M.initial(1.0, T1=T1, T2=T2), True)
    assert torch.isfinite(torch.view_as_real(J)).all()
    alone = SEQUENCES[name].operator((1,), "T1", "T2")
    want = alone._simulate(alone.initial(1.0, T1=T1[:1], T2=T2[:1]), True)
    assert rel(J[..., :1], want) < 1e-6
    assert J[:, 0, [1, 3]].abs().max() == 0 and J[:, 1, 2:].abs().max() == 0


@pytest.mark.parametrize("device", DEVICES)
def test_a_spread_of_the_field_damps_by_the_unrefocused_time(device):
    s, n = FIELD_SEQUENCES["off-echo"], 9
    assert s.tables.analytic
    T1, T2, _ = tissue(n, device)
    Tp = torch.linspace(10, 200, n).to(device)
    M = s.operator((n,), "T2prime", known={"T1": T1, "T2": T2})
    J = M._simulate(M.initial(1.0, T2prime=Tp), True)
    lapse = torch.tensor([[-1e-3], [1e-3]], device=device)  # before, after the echo
    want = s(T1, T2) * torch.exp(-1e3 * lapse.abs() / Tp)
    assert rel(J[:, 1], want) < 1e-6
    assert rel(J[:, 0], want * 1e3 * lapse.abs() / Tp**2) < 1e-6
    with pytest.raises(ValueError, match="do not grow together"):
        FIELD_SEQUENCES["mrf-lengths"].operator((n,), "T1", "T2", "T2prime")
    with pytest.raises(ValueError, match="crusher_dephasing_rad"):
        SEQUENCES["mrf"].operator((n,), "T1", "T2", known={"D": 1.0})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("coefficients", [3, 7, 11])
@pytest.mark.parametrize("name", ["fse", "mrf", "mrf-rf-spoiled"])
def test_projection_during_the_simulation(device, coefficients, name):
    s = SEQUENCES[name]
    n = 19
    T1, T2, _ = tissue(n, device)
    B = torch.randn(s.tables.samples, coefficients, dtype=torch.complex64)
    B = torch.linalg.qr(B)[0].to(device)
    full, small = (
        s.operator(
            (n,), "T1", "T2", bounds={k: BOUNDS[k] for k in ("T1", "T2")}, basis=b
        )
        for b in (None, B.mT)
    )
    x = full.initial(1 - 0.5j, T1=T1, T2=T2)
    want = torch.einsum("tr,tkv->rkv", B.conj(), full._simulate(x, True))
    assert rel(small._simulate(x, True), want) < 2e-6
    assert rel(small(x), B.conj().T @ full(x)) < 2e-6


def test_shipped_cuda_code_keeps_to_what_every_card_has():
    """LLVM writes max.NaN for sm_60 too, and calls functions that no library
    here provides (__nv_fabsf): only the driver refuses either."""
    from mrlang import _runtime

    for path in _runtime.card_libraries():
        code = path.read_bytes()
        assert b"max.NaN" not in code and b"min.NaN" not in code, path.name
        assert not re.search(rb"\.extern\s+\.func", code), path.name


def test_a_basis_changed_in_place_is_noticed():
    s = SEQUENCES["fse"]
    B = torch.eye(s.tables.samples, dtype=torch.complex64)[:3].clone()
    M = s.operator((5,), "T2", known={"T1": 900.0}, basis=B)
    x = M.initial(1.0, T2=80.0)
    before = M(x)
    B *= 2
    assert rel(M(x), 2 * before) < 1e-6


def test_every_instruction_level_agrees():
    import os
    import subprocess
    import sys

    code = (
        "import torch, mrlang as mr;"
        "s = mr.MRF([10., 40., 60., 20.], 10., TI=15.);"
        "T = torch.linspace(50, 300, 33);"
        "M = s.operator((33,), 'T1', 'T2');"
        "J = M._simulate(M.initial(1+1j, T1=8*T, T2=T), True);"
        "print(' '.join(f'{v:.5e}' for v in torch.view_as_real(J).flatten().tolist()))"
    )
    have = {"AVX512": 3, "AVX2": 2}.get(torch.backends.cpu.get_cpu_capability(), 1)
    out = []
    from mrlang._compile import CPU_LEVELS  # this platform's; one on ARM

    for level in CPU_LEVELS[:have]:
        env = {**os.environ, "MRLANG_CPU_LEVEL": level}
        r = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True
        )
        assert r.returncode == 0, r.stderr
        out.append(torch.tensor([float(v) for v in r.stdout.split()]))
    for o in out[1:]:
        assert rel(o, out[0]) < 1e-5


# --- against BlochSim -----------------------------------------------------------


def on(device, **maps):
    """Tissue where our side of a comparison runs; BlochSim's stays on the CPU."""
    return {k: v.to(device) for k, v in maps.items()}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("which", ["fse", "mrf", "mrf-lengths"])
def test_blochsim_gives_the_same_field_and_diffusion(which, device):
    pytest.importorskip("blochsim")
    models = pytest.importorskip("blochsim.models")
    n, flips = 25, 60 * torch.rand(40, generator=gen(5))
    maps = {
        "B0": torch.linspace(-90, 130, n),
        "D": torch.linspace(0.3, 3.0, n),
        "B1": torch.linspace(0.7, 1.2, n),
    }
    if which == "fse":
        args = dict(flip=flips + 110, ESP=8.0, TR=900.0)
        ours, theirs = mr.FSE(**args, **GEOMETRY), models.FSEModel(**args, **GEOMETRY)
    else:
        TR = 12.0 if which == "mrf" else 9 + 4 * torch.rand(40, generator=gen(3))
        args = dict(flip=flips, TR=TR, TI=20.0)
        ours, theirs = mr.MRF(**args, **GEOMETRY), models.MRFModel(**args, **GEOMETRY)
        maps["inv_efficiency"] = torch.linspace(0.7, 1.0, n)
        if which == "mrf":
            maps["T2prime"] = torch.linspace(20, 200, n)
    T1, T2, _ = tissue(n)
    want = theirs(T1=T1, T2=T2, **maps).T
    assert rel(ours(**on(device, T1=T1, T2=T2, **maps)).cpu(), want) < 5e-6
    names = ("T1", "T2", "D", "B1")
    J = theirs.jacobian(*names, T1=T1, T2=T2, **maps).permute(2, 1, 0)
    known = on(device, **{k: v for k, v in maps.items() if k not in names})
    M = ours.operator((n,), *names, known=known)
    x = M.initial(1.0, **on(device, T1=T1, T2=T2, D=maps["D"], B1=maps["B1"]))
    got = M._simulate(x, True).cpu()
    for k in range(len(names)):
        assert rel(got[:, k], J[:, k]) < 3e-5


def lopsided(samples=80):
    """A slice-selective envelope with nothing symmetric about it."""
    t = torch.linspace(-1, 1, samples, dtype=torch.float64)
    shape = torch.sinc(2 * t) * (1 + 0.4 * t) * torch.exp(1j * (0.5 * t + 0.8 * t**2))
    return mr.PulseShape(shape, 2e-5, 2500.0)


def test_a_short_block_is_a_hard_pulse():
    T1, T2, B1 = tissue(9)
    B0 = torch.linspace(-90, 130, 9)
    phases = torch.arange(30) ** 2 * 58.5 % 360
    flips = torch.linspace(5, 70, 30)
    block = mr.PulseShape(torch.ones(4), 1e-6)
    for TR in (12.0, torch.linspace(9, 14, 30)):
        plain, shaped = (
            mr.MRF(flips, TR, TI=20.0, phases=phases, shape=s, **GEOMETRY)
            for s in (None, block)
        )
        moving = {"velocity": torch.linspace(-0.004, 0.006, 9)}
        damped = {"D": torch.linspace(0.5, 3.0, 9)}
        for more in ({}, {"B0": B0}, moving, damped, {"B0": B0, **moving, **damped}):
            assert rel(shaped(T1, T2, B1, **more), plain(T1, T2, B1, **more)) < 2e-6


def test_a_slice_is_the_mean_of_its_places():
    T1, T2, B1 = tissue(9)
    args = dict(flip=[30.0, 60.0, 45.0], TR=12.0, shape=mr.PulseShape.sinc(2.0))
    whole = mr.MRF(**args, slice_samples=3, slice_extent=1.2)
    parts = []
    for p in (-0.6, 0.0, 0.6):
        t = whole.train().tables(10, 1j, positions=torch.tensor([p]))
        y = torch.empty((3, 9), dtype=torch.complex64)
        mr._epg.simulate(t, {"T1": T1, "T2": T2, "B1": B1}, y)
        parts.append(y)
    assert rel(whole(T1, T2, B1), sum(parts) / 3) < 1e-6
    assert rel(whole(T1, T2, B1), parts[1]) > 0.05


def test_shaped_pulses_are_checked():
    with pytest.raises(ValueError, match="integrates to nothing"):
        shape = mr.PulseShape(torch.tensor([1.0, -1.0]), 1e-5)
        mr.MRF([10.0], 10.0, shape=shape).tables  # noqa: B018
    with pytest.raises(ValueError, match="full turn"):
        mr.Train().pulse(60.0, 0.0, lopsided())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("which", ["fse", "mrf", "mrf-lengths"])
@pytest.mark.parametrize("places", [1, 7])
def test_blochsim_gives_the_same_slice(which, places, device):
    pytest.importorskip("blochsim")
    models = pytest.importorskip("blochsim.models")
    operators = pytest.importorskip("blochsim.operators")
    shape = lopsided()
    rf = dict(
        waveform=shape.waveform, dwell_s=shape.dwell_s, bandwidth_hz=shape.bandwidth_hz
    )

    class Excitation(operators.Excitation):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **rf, slice_samples=places, **kwargs)

    class Refocusing(operators.CrushedRefocusing):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **rf, **kwargs)

    n, flips = 11, 60 * torch.rand(30, generator=gen(5))
    maps = {"B0": torch.linspace(-60, 90, n), "B1": torch.linspace(0.7, 1.2, n)}
    if which == "fse":
        base, more = models.FSEModel, dict(excitation=Excitation, refocusing=Refocusing)
        args = dict(flip=flips[:12] + 100, ESP=8.0, TR=900.0)
        ours = mr.FSE(**args, shape=shape, exc_shape=shape, slice_samples=places)
    else:
        base, more = models.MRFModel, dict(excitation=Excitation)
        TR = 12.0 if which == "mrf" else 9 + 4 * torch.rand(30, generator=gen(3))
        args = dict(flip=flips, TR=TR, TI=20.0)
        ours = mr.MRF(**args, shape=shape, slice_samples=places)

    class Theirs(base):
        handlers = dataclasses.replace(base.handlers, **more)

    theirs = Theirs(**args)
    T1, T2, _ = tissue(n)
    maps |= {"T1": T1, "T2": T2}
    here = on(device, **maps)
    assert rel(ours(**here).cpu(), theirs(**maps).T) < 5e-6
    names = ("T1", "T2", "B1", "B0")
    J = theirs.jacobian(*names, **maps).permute(2, 1, 0)
    M = ours.operator((n,), *names)
    got = M._simulate(M.initial(1.0, **here), True).cpu()
    for k in range(len(names)):
        assert rel(got[:, k], J[:, k]) < 3e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("which", ["fse", "mrf"])
def test_blochsim_gives_the_same_images_and_jacobian(which, device):
    blochsim = pytest.importorskip("blochsim")
    models = pytest.importorskip("blochsim.models")
    if not hasattr(blochsim, "ModelOperator") or not hasattr(models, "FSEModel"):
        pytest.skip("this blochsim has no ModelOperator or no FSEModel")
    flips = 60 * torch.rand(40, generator=gen(5))
    if which == "fse":
        ours = mr.FSE(flips + 110, 8.0, TR=2000.0)
        theirs = models.FSEModel(flip=flips + 110, ESP=8.0, TR=2000.0)
    else:
        ours = mr.MRF(flips, 12.0, TI=20.0)
        theirs = models.MRFModel(flip=flips, TR=12.0, TI=20.0)
    T1, T2, _ = tissue(25)
    rho = torch.randn(25, dtype=torch.complex64, generator=gen(6))
    bounds = {k: BOUNDS[k] for k in ("T1", "T2")}
    M = ours.operator((25,), "T1", "T2", bounds=bounds)
    O = blochsim.ModelOperator(theirs, "T1", "T2", bounds=bounds)  # noqa: E741
    x, xo = (m.initial(amplitude=rho, T1=T1, T2=T2) for m in (_Shaped(M), _Shaped(O)))
    # The variables themselves are the same.
    assert rel(x[:2].real, xo[:, :2].T) < 1e-5
    x = x.to(device)
    assert rel(M(x).cpu(), O(xo).T) < 5e-6
    J = M.linearize(x).factors[0].weights.cpu()
    want = O.jacobian(xo).permute(2, 1, 0)[:, :3]
    assert rel(J, want) < 1e-5


class _Shaped:
    """Both packages' ``initial``, with the one difference in how they are called."""

    def __init__(self, m):
        self.m = m

    def initial(self, **kw):
        if isinstance(self.m, mr.NonlinearOperator):
            return self.m.initial(**kw)
        return self.m.initial((25,), **kw)


# --- the operator interface --------------------------------------------------------


def encoded(device, coefficients=4, frames=60, shape=(12, 10), coils=3):
    """MRF through a basis, coil maps, FFT and a mask per frame."""
    g = gen(11)
    s = SEQUENCES["mrf"]
    grid = torch.meshgrid(
        torch.linspace(200, 3000, 15), torch.linspace(20, 300, 15), indexing="ij"
    )
    curves = s(*[v.flatten() for v in grid])
    B = torch.linalg.svd(curves, full_matrices=False)[0][:, :coefficients].to(device)
    M = s.operator(
        shape, "T1", "T2", bounds={k: BOUNDS[k] for k in ("T1", "T2")}, basis=B.mT
    )
    maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g)
    maps = (maps / maps.abs().square().sum(0).sqrt()).to(device)
    C = mr.Coils(maps, (coefficients, *shape))
    F = mr.FFT(C.oshape, axes=(2, 3))
    T = mr.Mix(B, C.oshape, axis=1)
    mask = (torch.rand(frames, *shape, generator=g) < 0.4).float().to(device)
    E = mr.Sampling(mask, T.oshape) @ T @ F @ C
    truth = M.initial(
        (1 + 0.3 * torch.randn(shape, dtype=torch.complex64, generator=g)).to(device),
        T1=(800 + 600 * torch.rand(shape, generator=g)).to(device),
        T2=(60 + 60 * torch.rand(shape, generator=g)).to(device),
    )
    return M, E, truth


@pytest.mark.parametrize("device", DEVICES)
def test_derivative_of_an_encoded_model(device):
    M, E, x = encoded(device)
    A = E @ M
    assert isinstance(A, mr.NonlinearOperator)
    assert A.ishape == M.ishape and A.oshape == E.oshape
    y, J = A(x), A.linearize(x)
    assert rel(y, E(M(x))) < 1e-6
    g = gen(12)
    d = torch.randn(x.shape, dtype=torch.complex64, generator=g).to(device)
    d[:2] = d[:2].real.to(d.dtype)
    v = torch.randn(y.shape, dtype=torch.complex64, generator=g).to(device)
    h = 3e-3
    assert rel((A(x + h * d) - A(x - h * d)) / (2 * h), J(d)) < 3e-3
    lhs = torch.vdot(v.flatten(), J(d).flatten()).real
    rhs = torch.vdot(J.H(v).flatten(), d.flatten()).real
    assert abs(lhs - rhs) < 1e-4 * v.norm() * J(d).norm()
    assert J.H(v)[:2].imag.abs().max() == 0
    # A Gauss-Newton iteration is one kernel, simulation excluded.
    D = M.linearize(x)
    N = D.H @ E.N @ D
    assert "1 fused kernel" in N.plan(device)
    assert rel(N(d), J.H(J(d))) < 1e-5
    # Gradients through PyTorch.
    leaf = x.clone().requires_grad_(True)
    (A(leaf) - 0.9 * y).abs().square().sum().backward()
    assert rel(leaf.grad, 2 * J.H(0.1 * y)) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_the_jacobian_is_simulated_per_application_when_it_does_not_fit(device):
    M, E, x = encoded(device)
    d = torch.randn(x.shape, dtype=torch.complex64, generator=gen(13)).to(device)
    v = torch.randn(M.oshape, dtype=torch.complex64, generator=gen(14)).to(device)
    J = M.linearize(x)
    assert "kept" in M.plan(device)
    with mr.memory(budget=4000):
        assert "simulated per application" in M.plan(device)
        K = M.linearize(x)
        assert "chunk" in repr(K)
        assert rel(K(d), J(d)) < 1e-6
        assert rel(K.H(v), J.H(v)) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_gauss_newton_recovers_the_maps_through_the_encoding(device):
    M, E, truth = encoded(device)
    y = (E @ M)(truth)
    start, _ = mr.varpro(
        M, mr.cg(E.N, E.H(y), iters=10), M.initial(1.0, T1=1000.0, T2=100.0).to(device)
    )
    costs = []
    fit = mr.gauss_newton(
        E @ M,
        y,
        start,
        iters=8,
        cg_iters=25,
        callback=lambda i, x: costs.append(float((E(M(x)) - y).norm() / y.norm())),
    )
    assert costs[-1] < 1e-3 and all(
        b <= a + 1e-5 for a, b in zip(costs, costs[1:], strict=False)
    )
    got, want = M.split(fit), M.split(truth)
    assert rel(got["T1"], want["T1"]) < 0.02 and rel(got["T2"], want["T2"]) < 0.02
    assert rel(got["amplitude"], want["amplitude"]) < 0.02


@pytest.mark.parametrize("device", DEVICES)
def test_variable_projection_with_a_compiled_model(device):
    M, _, truth = encoded(device)
    images = M(truth)
    start = M.initial(1.0, T1=1000.0, T2=100.0).to(device)
    fit, a = mr.varpro(M, images, start, iters=15)
    assert rel(M(fit), images) < 1e-4 and rel(a, truth[-1]) < 1e-3
    with mr.memory(budget=4000):  # voxels in chunks
        again, _ = mr.varpro(M, images, start, iters=15)
    assert rel(again, fit) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_functions_written_in_pytorch_join_the_algebra(device):
    g = gen(21)
    shape = (8, 6)
    A = mr.Sampling((torch.rand(shape, generator=g) < 0.6).float().to(device)) @ mr.FFT(
        shape, axes=(0, 1)
    )
    square = mr.TorchFunction(lambda v: v * v.abs(), shape, shape, name="Square")
    x, d, v = (
        torch.randn(shape, dtype=torch.complex64, generator=g).to(device)
        for _ in range(3)
    )

    def ref(v):
        w = A(v)
        return A.H(w * w.abs()) - 2 * (v * v.abs()) + A.N(v)

    F = A.H @ square @ A - 2 * square + A.N
    assert rel(F(x), ref(x)) < 1e-5
    J = F.linearize(x)
    h = 1e-2
    assert rel(J(d), (ref(x + h * d) - ref(x - h * d)) / (2 * h)) < 2e-3
    lhs, rhs = (
        torch.vdot(p.flatten(), q.flatten()).real for p, q in ((v, J(d)), (J.H(v), d))
    )
    assert abs(lhs - rhs) < 1e-4 * v.norm() * d.norm()
    leaf, other = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    F(leaf).abs().square().sum().backward()
    ref(other).abs().square().sum().backward()
    assert rel(leaf.grad, other.grad) < 1e-4
    with pytest.raises(ValueError, match="cannot compose"):
        square @ mr.FFT((4, 4), axes=0)
    with pytest.raises(TypeError):
        square @ 3


@pytest.mark.parametrize("device", DEVICES)
def test_a_model_written_in_pytorch_fuses_with_the_encoding(device):
    g = gen(31)
    te, shape = torch.tensor([10.0, 30.0, 60.0, 100.0], device=device), (10, 8)

    def decay(p):  # (..., [T2, re, im]) -> (..., echoes)
        return torch.complex(p[..., 1], p[..., 2])[..., None] * torch.exp(
            -te / (50 * p[..., :1])
        )

    M = mr.SignalModel(decay)
    maps = torch.randn(3, *shape, dtype=torch.complex64, generator=g).to(device)
    C = mr.Coils(maps, (4, *shape))
    F = mr.FFT(C.oshape, axes=(2, 3))
    P = mr.Sampling(
        (torch.rand(4, *shape, generator=g) < 0.7).float().to(device), C.oshape
    )
    E = P @ F @ C
    x = (1 + 0.3 * torch.rand(*shape, 3, generator=g)).to(device)
    J = M.linearize(x)
    N = J.H @ E.N @ J
    assert "3 kernels in sequence" in N.plan(device)  # channels first, all else, back
    d = torch.randn(*shape, 3, generator=g).to(device)
    h = 1e-2
    want = (E(M(x + h * d)) - E(M(x - h * d))) / (2 * h)
    assert rel((E @ M).linearize(x)(d), want) < 2e-3
    assert rel(N(d), J.H(E.N(J(d)))) < 1e-5 and not N(d).is_complex()


def test_models_refuse_what_they_cannot_do():
    s = SEQUENCES["fse"]
    with pytest.raises(ValueError, match="neither unknown nor given"):
        s.operator((4,), "T2")
    with pytest.raises(ValueError, match="not a property"):
        s.operator((4,), "T1", "T2", "T3")
    with pytest.raises(ValueError, match="basis of shape"):
        s.operator((4,), "T1", "T2", basis=torch.ones(3, 2))
    M = s.operator((4,), "T2", known={"T1": 1000.0}, bounds={"T2": (10, 300)})
    with pytest.raises(ValueError, match="outside its bounds"):
        M.initial(T2=400.0)
    with pytest.raises(ValueError, match="overlap"):
        mr.FSE([180.0] * 8, 10.0, TR=50.0).tables  # noqa: B018


# --- several pools ------------------------------------------------------------------


def pools_of_tissue(which, n):
    """``which`` names the exchanging pools by letters, and "bound"."""
    out = {}
    for i, x in enumerate("CDE", 1):
        if x in which:
            out |= {
                f"pool{x}_fraction": torch.linspace(0.08, 0.02, n) / i,
                f"pool{x}_exchange": torch.linspace(20.0, 5.0, n) * i,
                f"pool{x}_T1": torch.linspace(900, 700, n),
                f"pool{x}_T2": torch.linspace(30, 60, n),
                f"pool{x}_shift": torch.linspace(-30, 15, n) * i,
            }
    if "B" in which:
        out |= {
            "poolB_fraction": torch.linspace(0.05, 0.25, n),
            "poolB_exchange": torch.linspace(4.0, 12.0, n),
            "poolB_T1": torch.linspace(300, 500, n),
            "poolB_T2": torch.linspace(10, 25, n),
            "poolB_shift": torch.linspace(-10, 20, n),
        }
    if "bound" in which:
        out |= {
            "bound_fraction": torch.linspace(0.05, 0.2, n),
            "bound_exchange": torch.linspace(2.0, 6.0, n),
            "bound_T1": torch.linspace(600, 900, n),
        }
    if "dipolar" in which:
        out |= {"bound_T1D": torch.linspace(1.0, 12.0, n)}
    return out


@pytest.fixture(autouse=True)
def compiled_until_it_is_shipped(request, monkeypatch):
    if "dipolar" in request.node.name:
        monkeypatch.setenv("MRLANG_JIT", "1")


HANN = mr.PulseShape(torch.hann_window(100, periodic=False)[1:-1], 1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "which", ["B", "bound", "B and bound", "B, C", "B, C and bound", "B, C, D, E"]
)
@pytest.mark.parametrize("sequence", ["fse", "mrf"])
def test_blochsim_gives_the_same_pools(which, sequence, device):
    models = pytest.importorskip("blochsim.models")
    operators = pytest.importorskip("blochsim.operators")

    class Excitation(operators.Excitation):
        def __init__(self, *args, **kwargs):
            rf = dict(waveform=HANN.waveform, dwell_s=HANN.dwell_s)
            super().__init__(*args, **rf, **kwargs)

    class Theirs(models.MRFModel):
        handlers = dataclasses.replace(models.MRFModel.handlers, excitation=Excitation)

    n = 21
    if sequence == "fse":
        args = dict(flip=[150.0] * 8, ESP=8.0, TR=900.0)
        ours, theirs = mr.FSE(**args), models.FSEModel(**args)
    else:
        args = dict(flip=torch.linspace(5, 60, 30), TR=12.0, TI=20.0)
        ours, theirs = mr.MRF(**args, shape=HANN), Theirs(**args)
    T1, T2, B1 = tissue(n)
    maps = {"T1": T1, "T2": T2 + 20, "B1": B1, "B0": torch.linspace(-40, 60, n)}
    maps |= pools_of_tissue(which, n)
    here = on(device, **maps)
    assert rel(ours(**here).cpu(), theirs(**maps).T) < 5e-6
    # Samples on the pulse do not see B0.
    names = [k for k in maps if k != "B0" or sequence == "fse"]
    J = theirs.jacobian(*names, **maps).permute(2, 1, 0)
    M = ours.operator((n,), *names, known={k: here[k] for k in maps if k not in names})
    got = M._simulate(M.initial(1.0, **{k: here[k] for k in names}), True).cpu()
    for k, name in enumerate(names):
        assert rel(got[:, k], J[:, k]) < 1e-4, name


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("effect", ["diffusion", "inflow"])
@pytest.mark.parametrize(
    "which", ["B", "bound", "B and bound", "B, C and bound", "B, C, D and bound"]
)
def test_blochsim_gives_the_same_moving_pools(which, effect, device):
    """Inflow without winding: see test_blochsim_gives_the_same_inflow."""
    models = pytest.importorskip("blochsim.models")
    n, args = 17, dict(flip=60 * torch.rand(40, generator=gen(5)), TR=12.0)
    args |= dict(crusher_dephasing_rad=1e-6, voxel_size_m=2e-3)
    T1, T2, B1 = tissue(n)
    maps = {"T1": T1, "T2": T2, "B1": B1} | pools_of_tissue(which, n)
    if effect == "inflow":
        name, value = "v", torch.linspace(-0.03, 0.02, n)
    else:
        name, value = "D", torch.linspace(0.5, 3.0, n)
        args |= dict(crusher_dephasing_rad=40.0, voxel_size_m=1e-3)
    theirs, by = models.MRFModel(**args), "T1 poolB_fraction bound_exchange".split()
    names = [k for k in by if k in maps] + [name]
    J = theirs.jacobian(*names, **maps, **{name: value}).permute(2, 1, 0)
    ours = "velocity" if name == "v" else name
    here = on(device, **maps, **{ours: value})
    got = mr.MRF(**args).derivatives(*names[:-1], ours, **here)
    got = [v.cpu() for v in got]
    assert rel(got[0], theirs(**maps, **{name: value}).T) < 1e-5
    for k, one in enumerate(names):
        assert rel(got[1 + k], J[:, k]) < 1e-4, one


def saturated(offset, flip=3.5):
    """A pulse off resonance before every excitation."""
    pulse, t = HANN.off_resonance(offset), mr.Train()
    for _ in range(6):
        t.pulse(flip, 0.3, pulse).spoil().wait(2e-3)
        t.pulse(math.radians(15), 0.0, HANN).sample().wait(8e-3).spoil()
    return mr.EPGSequence(t)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("which", ["", "bound", "B and bound"])
@pytest.mark.parametrize("offset", [400.0, -1500.0])
def test_blochsim_gives_the_same_saturation_off_resonance(which, offset, device):
    blochsim = pytest.importorskip("blochsim")
    operators = pytest.importorskip("blochsim.operators")
    if not hasattr(operators, "OffResonancePulse"):
        pytest.skip("this blochsim has no OffResonancePulse")
    rf = dict(waveform=HANN.waveform, dwell_s=HANN.dwell_s)

    class Theirs(blochsim.EPGModel):
        states = 8

        def layout(self):
            for _ in range(6):
                yield operators.OffResonancePulse(
                    3.5, offset_hz=offset, phase_rad=0.3, **rf
                )
                yield operators.SpoilTransverse()
                yield operators.Wait(2e-3)
                yield operators.Excitation(math.radians(15), **rf)
                yield operators.Sample()
                yield operators.Wait(8e-3)
                yield operators.SpoilTransverse()

    n = 21
    T1, T2, B1 = tissue(n)
    maps = {"T1": T1, "T2": T2 + 20, "B1": B1, "B0": torch.linspace(-40, 60, n)}
    maps |= pools_of_tissue(which, n)
    want = Theirs()(**maps).reshape(n, -1).T
    assert rel(saturated(offset)(**on(device, **maps)).cpu(), want) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_derivatives_by_the_field_where_a_pool_is_saturated_off_resonance(device):
    n = 19
    T1, T2, _ = tissue(n)
    maps = {"T1": T1, "T2": T2, "B0": torch.linspace(-300, 500, n)}
    maps |= pools_of_tissue("bound", n)
    maps = {k: v.to(device) for k, v in maps.items()}
    s = saturated(1500.0)
    M = s.operator((n,), *maps)
    J = M._simulate(M.initial(1.0, **maps), True)
    up, down = (s(**{**maps, "B0": maps["B0"] + d}) for d in (20.0, -20.0))
    assert rel(J[:, list(maps).index("B0")], (up - down) / 40) < 1e-2


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("names", [(), ("B0", "bound_fraction")])
@pytest.mark.parametrize("which", ["bound", "B and bound"])
def test_gradients_where_a_pool_is_saturated_off_resonance(which, names, device):
    n = 9
    T1, T2, B1 = tissue(n)
    maps = {"T1": T1, "T2": T2, "B1": B1, "B0": torch.linspace(-300, 500, n)}
    maps |= pools_of_tissue(which, n)
    maps = {k: v.to(device) for k, v in maps.items()}
    v = torch.randn((3, 6, n), dtype=torch.complex64, generator=gen(3))
    v = (v * torch.tensor([1.0, 1e3, 1.0])[:, None, None]).to(device)

    def loss(flip, b0):
        y = saturated(1500.0, flip).derivatives(*names, **{**maps, "B0": b0})
        return (y * v[: 1 + len(names)].conj()).real.double().sum()

    flip = torch.tensor(3.5, dtype=torch.float64, requires_grad=True)
    b0 = maps["B0"].clone().requires_grad_()
    by_flip, by_field = torch.autograd.grad(loss(flip, b0), (flip, b0))

    def slope(f, h):
        return (8 * (f(h) - f(-h)) - f(2 * h) + f(-2 * h)) / (12 * h)

    want = slope(lambda s: float(loss(3.5 + s, maps["B0"])), 0.05)
    assert float(by_flip) == pytest.approx(want, rel=3e-3)
    way = torch.randn(n, generator=gen(5)).to(device)
    want = slope(lambda s: float(loss(3.5, maps["B0"] + s * way)), 20.0)
    assert float((by_field * way).sum()) == pytest.approx(want, rel=1e-2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("flip", [90.0, 300.0])
def test_a_rectangle_off_resonance_follows_rabi(device, flip):
    offsets, seconds = (0.0, 300.0, -300.0, 4e3), 2e-3
    shape = mr.PulseShape(torch.ones(2000), seconds / 2000)
    nutation = math.radians(flip) / seconds
    for f in offsets:
        t = mr.Train().pulse(math.radians(flip), 0.0, shape.off_resonance(f))
        t.spoil().pulse(math.pi / 2, 0.0).sample()  # reads what is left along z
        left = mr.EPGSequence(t)(torch.tensor([1e9], device=device), 1e9)
        turned = math.hypot(nutation, 2 * math.pi * f)
        want = 1 - 2 * (nutation / turned * math.sin(turned * seconds / 2)) ** 2
        assert float(left.abs()) == pytest.approx(abs(want), abs=2e-4)


def test_a_selective_pulse_off_resonance_selects_another_slice():
    shape = mr.PulseShape.sinc(2.0, 6.0)
    beside = shape.off_resonance(1.5 * shape.bandwidth_hz)
    assert beside is shape.off_resonance(1.5 * shape.bandwidth_hz)
    assert shape.off_resonance(0.0) is shape
    x = torch.linspace(-1, 1, 21, dtype=torch.float64)
    here = _transition.transition_table(shape, x)
    there = _transition.transition_table(beside, x - 1.5)
    # Up to the phase that the slice gradient leaves, which goes with x.
    for part in (0, 2, 4, 6):
        a, b = (
            torch.view_as_complex(t[..., part : part + 2].contiguous())
            for t in (here, there)
        )
        assert rel(b.abs(), a.abs()) < 1e-2  # turns come between samples


@pytest.mark.parametrize("device", DEVICES)
def test_a_pool_like_the_water_changes_nothing(device):
    n = 21
    T1, T2, B1 = (t.to(device) for t in tissue(n))
    B0 = torch.linspace(-40, 60, n, device=device)
    same = {"poolB_T1": T1, "poolB_T2": T2, "poolB_exchange": 7.0}
    for s in (SEQUENCES["fse"], SEQUENCES["mrf"]):
        want = s(T1, T2, B1, B0=B0)
        assert rel(s(T1, T2, B1, B0=B0, poolB_fraction=0.3, **same), want) < 1e-5
        empty = {"bound_fraction": 0.0, "bound_exchange": 3.0, "bound_T1": 700.0}
        assert rel(s(T1, T2, B1, B0=B0, **empty), want) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_derivatives_by_pools_match_differences(device):
    n = 19
    T1, T2, B1 = (t.to(device) for t in tissue(n))
    maps = {"T1": T1, "T2": T2 + 20, "B1": B1}
    maps |= {k: v.to(device) for k, v in pools_of_tissue("B and bound", n).items()}
    # Two pools' sum over a basis, whose amplitude is complex.
    B = torch.randn(3, 8, dtype=torch.complex64, generator=gen(3)).to(device)
    s = mr.FSE([150.0] * 8, 8.0, TR=900.0, shape=HANN)
    M = s.operator((n,), *maps, basis=B)
    x = M.initial(1 - 0.5j, **maps)
    J = M._simulate(x, True)
    for k, (name, v) in enumerate(maps.items()):
        # The shift changes the signal so little that a small step is lost in
        # the rounding of single precision.
        e = (6e-2 if name == "poolB_shift" else 1e-2) * v.abs().amax()
        up, down = (M(M.initial(1 - 0.5j, **{**maps, name: v + d})) for d in (e, -e))
        assert rel(J[:, k], (up - down) / (2 * e)) < 1e-2, name


def test_pools_are_checked():
    s = mr.MRF([10.0, 20.0], 10.0)
    with pytest.raises(ValueError, match="needs poolB_exchange"):
        s(1000.0, 80.0, poolB_fraction=0.1)
    with pytest.raises(ValueError, match="without the fraction"):
        s(1000.0, 80.0, bound_exchange=3.0)
    bound = {"bound_fraction": 0.1, "bound_exchange": 3.0, "bound_T1": 900.0}
    with pytest.raises(ValueError, match="one value"):
        T1 = torch.tensor([900.0, 1000.0])
        s(T1, 80.0, **bound, bound_T2=torch.tensor([0.012, 0.01]))


# --- the steady state ----------------------------------------------------------------


def spoiled(repetitions):
    train = mr.Train().pulse(0.3).sample().wait(8e-3).spoil().pulse(0.5).sample()
    return mr.EPGSequence(train.wait(12e-3).spoil(), states=1, repetitions=repetitions)


def balanced(repetitions):
    train = mr.Train()
    for phase in (0.0, math.pi):
        train.pulse(0.7, phase).wait(2.5e-3).sample().wait(2.5e-3)
    return mr.EPGSequence(train, states=1, repetitions=repetitions)


STEADY = {
    "fse": lambda r: mr.FSE([150.0] * 8, 8.0, TR=900.0, repetitions=r),
    "mrf": lambda r: mr.MRF(torch.linspace(5, 60, 50), 12.0, TI=20.0, repetitions=r),
    "slice": lambda r: mr.MRF(
        torch.linspace(5, 60, 50),
        12.0,
        TI=20.0,
        repetitions=r,
        shape=mr.PulseShape.sinc(2.0),
        slice_samples=3,
    ),
    "spoiled": spoiled,
    "balanced": balanced,
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("which", STEADY)
def test_the_steady_state_is_that_of_many_playings(which, device):
    n = 40
    T1, T2 = (torch.linspace(*r, n, device=device) for r in ((300, 1500), (30, 200)))
    more = {"B1": torch.linspace(0.8, 1.2, n, device=device)}
    if which == "balanced":
        more["B0"] = torch.linspace(-60, 60, n, device=device)
    names = ("T1", "T2") if which != "spoiled" else ("T1", "B1")
    given = {"T1": T1, "T2": T2, **more}
    J = []
    for r in ("auto", {"balanced": 2500, "spoiled": 800}.get(which, 60)):
        known = {k: v for k, v in given.items() if k not in names}
        M = STEADY[which](r).operator((n,), *names, known=known)
        x = M.initial(1 - 0.5j, **{k: given[k] for k in names})
        J.append(M._simulate(x, True))
        assert rel(M._simulate(x, False)[:, 0], J[-1][:, -1]) < 2e-5
    for k in range(3):
        assert rel(J[0][:, k], J[1][:, k]) < 1e-4, k


def test_an_exhausted_transform_is_not_taken_for_settled():
    """Terms that have arrived make later columns repeat a poor one."""
    g = gen(0)
    rate = 0.95 * torch.rand(20000, generator=g, dtype=torch.float64)
    slope = 0.1 * torch.randn(20000, generator=g, dtype=torch.float64)
    a, end, da, dend = torch.randn(4, 3, 20000, generator=g, dtype=torch.complex128)
    n = torch.arange(1.0, 14.0, dtype=torch.float64)[:, None, None]
    s = (end + a * rate**n).to(torch.complex64)
    d = (dend + da * rate**n + a * n * rate ** (n - 1) * slope).to(torch.complex64)
    got, dgot, _ = mr._settling.limit(s, d[:, :, None])
    assert float(((got - end).abs().amax(0) / end.abs().amax(0)).max()) < 1e-2
    assert float(((dgot[:, 0] - dend).abs().amax(0) / dend.abs().amax(0)).max()) < 2e-2


def test_the_steady_state_on_a_basis_is_its_projection():
    s = STEADY["mrf"]("auto")
    B = torch.linalg.qr(torch.randn(50, 4, dtype=torch.complex64, generator=gen(1)))[0]
    T1, T2, _ = tissue(9)
    full, small = (s.operator((9,), "T1", "T2", basis=b) for b in (None, B.mT))
    x = full.initial(1 - 0.5j, T1=T1, T2=T2)
    want = torch.einsum("tr,tkv->rkv", B.conj(), full._simulate(x, True))
    assert rel(small._simulate(x, True), want) < 2e-5
    assert rel(small._simulate(x, False), small._simulate(x, True)[:, -1:]) < 2e-5


@pytest.mark.parametrize("device", DEVICES)
def test_blochsim_gives_the_same_steady_state(device):
    models = pytest.importorskip("blochsim.models")
    T1, T2, B1 = tissue(9)
    args = dict(flip=torch.linspace(5, 60, 50), TR=12.0, TI=20.0, repetitions="auto")
    want = models.MRFModel(**args)(T1=T1, T2=T2, B1=B1).T
    got = mr.MRF(**args)(**on(device, T1=T1, T2=T2, B1=B1)).cpu()
    assert rel(got, want) < 2e-4  # which it is off by


def test_the_number_of_orders_can_follow_from_the_train():
    flips = [150.0] * 8
    everything = mr.FSE(flips, 8.0, states="auto", repetitions=1)
    assert everything.states == 17
    T1, T2, B1 = tissue(9)
    more = mr.FSE(flips, 8.0, states=40, repetitions=1)
    assert rel(everything(T1, T2, B1), more(T1, T2, B1)) < 1e-6
    assert mr.MRF([10.0] * 200, 10.0, states="auto").states == 64
    with pytest.raises(ValueError, match="auto"):
        mr.MRF([10.0], 10.0, repetitions=0)


# --- PyTorch's gradients of evaluations and solutions ------------------------------


def _both_modes(solve, args, i, v):
    """Along one direction: the change of <v, solution> by differences, by the
    backward pass and by the forward one."""
    g = gen(11 + i)
    d = torch.randn(args[i].shape, dtype=args[i].dtype, generator=g)
    leaf = [a.clone().requires_grad_(k == i) for k, a in enumerate(args)]
    (solve(*leaf).conj() * v).real.sum().backward()
    back = (leaf[i].grad.conj() * d).real.sum()
    with torch.autograd.forward_ad.dual_level():
        dual = list(args)
        dual[i] = torch.autograd.forward_ad.make_dual(args[i], d)
        out = torch.autograd.forward_ad.unpack_dual(solve(*dual)).tangent
    # Steps so large that rounding does not count, extrapolated to none.
    change = 0.0
    for e, share in ((1e-2, 4 / 3), (2e-2, -1 / 3)):
        up, down = list(args), list(args)
        up[i], down[i] = args[i] + e * d, args[i] - e * d
        change = change + share * (solve(*up) - solve(*down)) / (2 * e)
    return [float(t) for t in ((change.conj() * v).real.sum(), back)] + [
        float((out.conj() * v).real.sum())
    ]


@pytest.mark.parametrize("solver", ["evaluate", "gauss_newton", "varpro"])
def test_solutions_are_differentiable_in_both_modes(solver):
    n = 6
    s = mr.MRF(60 * torch.rand(40, generator=gen(1)), 12.0, TI=20.0)
    bounds = {"T1": (100, 5000), "T2": (5, 500)}
    M = s.operator((n,), "T1", "T2", bounds=bounds)
    T1, T2, _ = tissue(n)
    true = M.initial(1 + 0.5j, T1=T1, T2=T2)
    y = M(true)
    # Close, so that the solution leaves little misfit, whose part in the
    # derivative is left out.
    x0 = true + 0.01 * torch.randn(true.shape, generator=gen(2))
    v = torch.randn(M.ishape, dtype=torch.complex64, generator=gen(3))
    if solver == "evaluate":
        w = torch.randn(M.oshape, dtype=torch.complex64, generator=gen(3))
        cases = [(M, (true,), 0, w)]
    elif solver == "gauss_newton":

        def solve(y, x0, lam):
            return mr.gauss_newton(M, y, x0, iters=30, cg_iters=60, lam=lam)

        cases = [(solve, (y, x0, torch.tensor(1e-2)), i, v) for i in (0, 1)]
    else:

        def solve(y, x0):
            return mr.varpro(M, y, x0, iters=30, lam=1e-3)[0]

        cases = [(solve, (y, x0), i, v) for i in (0, 1)]
    for f, args, i, w in cases:
        change, back, ahead = _both_modes(f, args, i, w)
        assert back == pytest.approx(ahead, rel=1e-3)
        assert back == pytest.approx(change, rel=1e-2)


@pytest.mark.parametrize("inner", [None, lambda N, b: mr.cg(N, b, iters=60)])
def test_irgnm_steps_can_be_unrolled(inner):
    n = 6
    s = mr.MRF(60 * torch.rand(40, generator=gen(1)), 12.0, TI=20.0)
    M = s.operator((n,), "T1", "T2", bounds={"T1": (100, 5000), "T2": (5, 500)})
    T1, T2, _ = tissue(n)
    true = M.initial(1 + 0.5j, T1=T1, T2=T2)
    y, x0 = M(true), true + 0.05 * torch.randn(true.shape, generator=gen(2))
    settings = dict(alpha=0.02, redu=4.0, cg_iters=60, inner=inner)
    assert rel(mr.irgnm(M, y, x0, x0, iters=12, **settings), true) < 2e-3
    block = mr.IRGNMBlock(**settings)

    def last(y, xref):
        """The step from the solution, whose misfit is small."""
        state = block.start(M, y, true, xref)
        for _ in range(2):
            state = block(state)
        return state.x

    v = torch.randn(M.ishape, dtype=torch.complex64, generator=gen(3))
    near = true + 0.01 * torch.randn(true.shape, generator=gen(4))
    for i in (0, 1):
        change, back, ahead = _both_modes(last, (y, near), i, v)
        assert back == pytest.approx(ahead, rel=1e-3)
        assert back == pytest.approx(change, rel=2e-2)
    if inner is None:  # the weight is learned
        block.alpha.requires_grad_()
        (last(y, near).conj() * v).real.sum().backward()
        got, e = float(block.alpha.grad), 1e-3
        block.alpha.requires_grad_(False)
        ends = []
        for change in (e, -2 * e):
            block.alpha += change
            ends.append(float((last(y, near).conj() * v).real.sum()))
        assert got == pytest.approx((ends[0] - ends[1]) / (2 * e), rel=5e-2)


# --- derivatives by the sequence ----------------------------------------------------


def double(*values):
    return [torch.as_tensor(v, dtype=torch.float64) for v in values]


class TakingTurns(mr.MRF):
    """The pulses take turns with two shims and none."""

    def train(self):
        t, i = super().train(), 0
        t.shims = [torch.tensor([0.5, 0.6j]), torch.tensor([0.9, -0.3 + 0.1j])]
        for at, e in enumerate(t.events):
            if e[0] == "pulse":
                t.events[at] = (*e[:6], (0, 1, None)[i % 3])
                i += 1
        return t


def design(name):
    """A sequence as a function of its numbers, and the numbers."""
    flips = 5 + 55 * torch.rand(40, generator=gen(1), dtype=torch.float64)
    phases = 360 * torch.rand(40, generator=gen(2), dtype=torch.float64)
    if name == "fse":

        def make(flip, phases, ESP, TR, exc_flip):
            more = dict(TR=TR, exc_flip=exc_flip, **GEOMETRY)
            return mr.FSE(flip, ESP, phases, **more)

        return make, double(90 + flips[:12], phases[:12], 8.0, 900.0, 85.0)

    def make(flip, phases, TR, TI, efficiency):
        return mr.MRF(flip, TR, TI, phases, inv_efficiency=efficiency, **GEOMETRY)

    if name == "shaped":

        def make(flip, phases, TR, TI, efficiency):
            slices = dict(shape=lopsided(), slice_samples=3, slice_extent=1.2)
            slices |= GEOMETRY
            return mr.MRF(flip, TR, TI, phases, inv_efficiency=efficiency, **slices)

    if name == "shims":

        def make(flip, phases, TR, TI, efficiency):  # noqa: F811
            return TakingTurns(
                flip, TR, TI, phases, inv_efficiency=efficiency, **GEOMETRY
            )

    if name == "one axis":
        phases = 180.0 * (torch.arange(40) % 2)
    lengths = 10 + 3 * torch.rand(40, generator=gen(3), dtype=torch.float64)
    return make, double(flips, phases, lengths, 20.0, 0.95)


def tissue_with(what, n):
    T1, T2, B1 = tissue(n)
    maps = {"T1": T1, "T2": T2 + 20, "B1": B1}
    if what == "field":
        maps |= {"B0": torch.linspace(-9, 14, n)}
        maps |= {"inv_efficiency": torch.linspace(0.8, 1.0, n)}
    if "diffusion" in what:
        maps |= {"D": torch.linspace(0.5, 3.0, n)}
    if "flow" in what:
        maps |= {"B0": torch.linspace(-9, 14, n)}
        maps |= {"velocity": torch.linspace(-0.004, 0.006, n)}
    if "pool" in what:
        maps |= {"B0": torch.linspace(-9, 14, n)}
        maps |= {"inv_efficiency": torch.linspace(0.8, 1.0, n)}
        maps |= pools_of_tissue(POOLED[what], n)
    return maps


POOLED = {
    "pool B": "B",
    "bound pool": "bound",
    "both pools": "B bound",
    "three pools": "B C",
    "pool B, diffusion": "B",
    "both pools, flow and diffusion": "B bound",
    "all pools, flow": "B C D E bound",
    "dipolar pool": "bound dipolar",
    "dipolar pools, flow and diffusion": "B bound dipolar",
}

#: Steps of the differences by each number of `design`.
STEPS = {"fse": (1.0, 1.0, 0.05, 2.0, 1.0), "mrf": (1.0, 1.0, 0.1, 2.0, 0.02)}


WHATS = ("", "field", "diffusion", "flow", "flow and diffusion", *POOLED)


def fenced(table):
    """The same table with numbers around it that no result survives."""
    n, room = table.numel(), 1024
    fill = float("nan") if table.is_floating_point() else 1 << 24
    held = table.new_full((n + 2 * room,), fill)
    inside = held[room : room + n].view(table.shape)
    return inside.copy_(table)


@pytest.mark.parametrize("what", WHATS)
@pytest.mark.parametrize("name", ["fse", "mrf", "one axis", "shaped", "shims"])
@pytest.mark.parametrize("device", DEVICES)
def test_kernels_stay_inside_their_tables(device, name, what, monkeypatch):
    make, numbers = design(name)
    maps = {k: v.to(device) for k, v in tissue_with(what, 21).items()}
    wrt = ("T1", "T2", "B1")

    def everything():
        leaves = [x.clone().requires_grad_(name != "one axis") for x in numbers]
        y = make(*leaves)(**maps)
        yield y.detach()
        yield make(*numbers).derivatives(*wrt, **maps)
        if name != "one axis":
            yield from torch.autograd.grad(y.abs().square().sum(), leaves)

    want = list(everything())
    on, across = _epg.Tables.on, _epg.Tables.profile_on
    monkeypatch.setattr(_epg.Tables, "on", lambda *a: tuple(fenced(t) for t in on(*a)))
    monkeypatch.setattr(_epg.Tables, "profile_on", lambda *a: fenced(across(*a)))
    # Several positions across the slice add up on a card as they get there.
    adds = device in _epg.AVERAGING and name == "shaped"
    for got, was in zip(everything(), want, strict=True):
        if adds:  # one number read outside would make all of a voxel NaN
            room = 1e-5 * float(was.abs().max())
            torch.testing.assert_close(got, was, rtol=0, atol=room)
        else:
            assert torch.equal(got, was)


@pytest.mark.parametrize("order", ["signal", "derivatives"])
@pytest.mark.parametrize("what", WHATS)
@pytest.mark.parametrize("name", ["fse", "mrf", "one axis", "shaped", "shims"])
@pytest.mark.parametrize("device", DEVICES)
def test_gradients_by_the_sequence(device, name, what, order):
    make, numbers = design(name)
    n = 21
    maps = {k: v.to(device) for k, v in tissue_with(what, n).items()}
    wrt, scale = ("T1", "T2", "B1"), [1.0, 1e3, 1e2, 1.0]
    if "pool" in what:
        more = "poolB_exchange" if "B" in POOLED[what] else "bound_exchange"
        wrt, scale = (*wrt, "B0", more), [*scale, 10.0, 10.0]
    if "diffusion" in what:
        wrt, scale = (*wrt, "D"), [*scale, 10.0]
    if "flow" in what:
        wrt, scale = (*wrt, "velocity"), [*scale, 0.02]
    scale = torch.tensor(scale, device=device)[:, None, None]

    def run(numbers, maps):
        if order == "signal":
            return make(*numbers)(**maps)
        return make(*numbers).derivatives(*wrt, **maps) * scale

    def loss(numbers, maps, over=None):
        y = run(numbers, maps)
        g = torch.Generator().manual_seed(4)
        v = torch.randn(y.shape, dtype=torch.complex128, generator=g).to(device)
        part = (y.to(torch.complex128) * v.conj()).real
        return part.sum() if over is None else part.sum(over)

    # Phases of one axis stay constants, as only then the states are real.
    moved = [i for i in range(5) if name != "one axis" or i != 1]
    leaves = [x.clone().requires_grad_(i in moved) for i, x in enumerate(numbers)]
    held = {k: v.clone().requires_grad_() for k, v in maps.items()}
    loss(leaves, held).backward()

    def slope(f, h):
        return (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h)

    size = max(
        float(leaves[i].grad.norm()) * STEPS.get(name, STEPS["mrf"])[i] for i in moved
    )
    for i in moved:
        g = torch.Generator().manual_seed(5)
        d = torch.randn(numbers[i].shape, dtype=torch.float64, generator=g)
        h = STEPS.get(name, STEPS["mrf"])[i]

        def along(s, i=i, d=d):
            return float(
                loss([x + s * d if j == i else x for j, x in enumerate(numbers)], maps)
            )

        want = slope(along, h)
        assert float((leaves[i].grad * d).sum()) == pytest.approx(
            want, rel=5e-3, abs=2e-3 * size / h
        ), i
    if order == "signal":  # against the derivatives computed forwards
        J = make(*numbers).derivatives(*maps, **maps)
        g = torch.Generator().manual_seed(4)
        v = torch.randn(J[0].shape, dtype=torch.complex128, generator=g).to(device)
        for i, k in enumerate(maps):
            want = (J[1 + i] * v.conj()).real.sum(0)
            if float(J[1 + i].abs().max()) > 1e-7:
                # An echo hardly sees B0.
                assert rel(held[k].grad, want) < (2e-4 if k == "B0" else 1e-4), k


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("states", [10, 30])
def test_long_trains_are_replayed_in_stretches(device, states, monkeypatch):
    flips = (60 * torch.rand(130, generator=gen(1))).requires_grad_()
    T1, T2, _ = (t.to(device) for t in tissue(300))
    grads = []
    from mrlang import _adjoint

    for bytes_ in (1 << 30, 0):
        monkeypatch.setattr(_adjoint, "IN_CACHE", bytes_)
        monkeypatch.setattr(_adjoint, "AT_ONCE", bytes_)  # 128 voxels at a time
        y = mr.MRF(flips, 12.0, TI=20.0, states=states)(T1, T2 + 20)
        grads.append(torch.autograd.grad(y.real.sum(), flips)[0])
    assert rel(grads[0], grads[1]) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pools", ["", "B"])
def test_blochsim_gives_the_same_gradient_by_the_sequence(pools, device):
    models = pytest.importorskip("blochsim.models")
    T1, T2, B1 = tissue(21)
    more = pools_of_tissue(pools, 21)
    grads = []
    for Model in (mr.MRF, models.MRFModel):
        flips = (60 * torch.rand(80, generator=gen(1))).requires_grad_()
        maps = on(
            device if Model is mr.MRF else "cpu", T1=T1, T2=T2 + 20, B1=B1, **more
        )
        y = Model(flip=flips, TR=12.0, TI=20.0)(**maps).cpu()
        y = y if Model is mr.MRF else y.T
        v = torch.randn(y.shape, dtype=torch.complex64, generator=gen(2))
        (y * v.conj()).real.sum().backward()
        grads.append(flips.grad)
    assert rel(*grads) < 2e-5


def off_echo(flips, half, early, repetitions, **how):
    """Spin echoes read ``early`` before and after they form, in seconds."""
    t = mr.Train().pulse(flips[0], 0.0)
    t.wait(half)
    for flip in flips[1:]:
        t.dephase().pulse(flip, math.pi / 2).dephase()
        t.wait(half - early).sample(math.pi / 2)
        t.wait(2 * early).sample(math.pi / 2).wait(half - early)
    t.spoil().wait(0.3)
    return mr.EPGSequence(t, repetitions=repetitions, **how)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("repetitions", [1, 3, "auto"])
@pytest.mark.parametrize("moves", [False, True])
def test_gradients_with_a_spread_of_the_field(device, repetitions, moves):
    n = 9
    T1, T2, _ = tissue(n, device)
    still = {"T1": T1, "T2": T2}
    if moves:
        still["velocity"] = torch.linspace(-0.004, 0.006, n, device=device)
        still["D"] = torch.linspace(0.5, 3.0, n, device=device)
    maps = {**still, "T2prime": torch.linspace(10, 200, n).to(device)}
    flips = [
        torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (1.5, 2.8)
    ]
    timings = [
        torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (8e-3, 1e-3)
    ]
    leaves = flips + timings
    names = ("T2prime", "T2")

    def sequence(flip0, flip1, half, early):
        how = GEOMETRY if moves else {}
        return off_echo([flip0, flip1, flip1], half, early, repetitions, **how)

    y = sequence(*leaves)(**maps)
    with torch.no_grad():
        assert rel(y, sequence(*map(float, leaves))(**maps)) < 1e-5
        # All samples are 1 ms off their echo.
        damped = sequence(*leaves)(**still) * torch.exp(-1.0 / maps["T2prime"])
        assert rel(y, damped) < 1e-5
    # The derivatives are those of the model as an operator.
    J = sequence(*leaves).derivatives(*names, **maps)
    M = sequence(*map(float, leaves)).operator(
        (n,), *names, known={k: v for k, v in maps.items() if k not in names}
    )
    want = M._simulate(M.initial(1.0, **{k: maps[k] for k in names}), True)
    for got, k in ((J[0], 2), (J[1], 0), (J[2], 1)):
        assert rel(got, want[:, k]) < 1e-4
    # And the gradients by the sequence those of differences.
    v = torch.randn(J.shape, dtype=torch.complex64, generator=gen(3)).to(device)
    v = v * torch.tensor([1.0, 1e2, 1e2], device=device)[:, None, None]

    def loss(*given):
        out = sequence(*given).derivatives(*names, **maps)
        return (out * v.conj()).real.double().sum()

    grads = torch.autograd.grad(loss(*leaves), leaves)
    for i, h in enumerate((0.02, 0.02, 1e-4, 1e-4)):
        given = [float(x) for x in leaves]
        ends = []
        for step in (h, -h, 2 * h, -2 * h):
            given[i] = float(leaves[i]) + step
            ends.append(float(loss(*given)))
        slope = (8 * (ends[0] - ends[1]) - (ends[2] - ends[3])) / (12 * h)
        assert float(grads[i]) == pytest.approx(slope, rel=2e-3)


def test_a_spread_of_the_field_needs_orders_that_tell_the_time():
    flips = torch.full((5,), 20.0, requires_grad=True)
    with pytest.raises(ValueError, match="do not grow together"):
        mr.MRF(flips, [10.0, 11, 12, 13, 14])(torch.tensor([1e3]), 80.0, T2prime=50.0)


def one_tr(repetitions, x):
    """A gradient echo of 5 ms: 13 in a row say nothing of a T1 of seconds."""
    t = mr.Train().pulse(0.35 + x[0]).wait(2e-3 + x[1]).sample().wait(3e-3 + x[2])
    return mr.EPGSequence(t.dephase(), states=20, repetitions=repetitions)


def settling_mrf(repetitions, x, **more):
    flips = torch.linspace(5, 60, 30, dtype=torch.float64) + x[2:]
    return mr.MRF(flips, 12.0 + x[0], TI=20.0 + x[1], repetitions=repetitions, **more)


def settling_moving(repetitions, x):
    return settling_mrf(repetitions, x, **GEOMETRY)


def settling_slice(repetitions, x):
    more = dict(shape=mr.PulseShape.sinc(2.0), slice_samples=3)
    return settling_mrf(repetitions, x, **more)


def settling_balanced(repetitions, x):
    train = mr.Train()
    for i, phase in enumerate((0.0, math.pi)):
        train.pulse(0.7 + x[i], phase + x[2 + i]).wait(2.5e-3 + x[4])
        train.sample().wait(2.5e-3 + x[5])
    return mr.EPGSequence(train, states=1, repetitions=repetitions)


SETTLING = {
    "one TR": (one_tr, 3, 3000),
    "mrf": (settling_mrf, 32, 60),
    "slice": (settling_slice, 32, 60),
    "balanced": (settling_balanced, 6, 2500),
    "pools": (settling_mrf, 32, 60),
    "moving pools": (settling_moving, 32, 60),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("wrt", [(), ("T1", "T2")], ids=["signal", "derivatives"])
@pytest.mark.parametrize("which", SETTLING)
def test_gradients_at_the_steady_state_are_those_of_many_playings(which, wrt, device):
    make, count, many = SETTLING[which]
    n = 40
    maps = {
        "T1": torch.linspace(300, 1500, n, device=device),
        "T2": torch.linspace(30, 200, n, device=device),
        "B1": torch.linspace(0.8, 1.2, n, device=device),
    }
    if which == "balanced":
        maps["B0"] = torch.linspace(-60, 60, n, device=device)
    if which == "pools":
        maps |= {k: v.to(device) for k, v in pools_of_tissue("B bound", n).items()}
    if which == "moving pools":
        maps |= {k: v.to(device) for k, v in pools_of_tissue("B C", n).items()}
        maps["velocity"] = torch.linspace(-0.004, 0.006, n, device=device)
        maps["D"] = torch.linspace(0.5, 3.0, n, device=device)
    scale = torch.tensor([1.0, 1e3, 1e2])[: 1 + len(wrt), None, None].to(device)
    got = []
    for r in ("auto", many):
        x = torch.zeros(count, dtype=torch.float64, requires_grad=True)
        held = {k: v.clone().requires_grad_() for k, v in maps.items()}
        y = make(r, x).derivatives(*wrt, **held) * scale
        v = torch.randn(y.shape, dtype=y.dtype, generator=gen(3)).to(device)
        (y * v.conj()).real.sum().backward()
        got.append([y.detach(), x.grad, *(m.grad for m in held.values())])
    assert rel(got[0][0], got[1][0]) < 2e-5
    for a, b in zip(*got, strict=True):
        assert rel(a, b) < 1e-3


def test_gradients_at_the_steady_state_do_not_divide_by_round_off(monkeypatch):
    """Playings that have settled differ by round-off, which depends on the
    processor: on some, a gradient was wrong a hundredfold."""
    from mrlang import _adjoint

    go_back, (T1, T2, B1) = _adjoint.differentiable, tissue(9)

    def gradient(seed, size=0.0):
        g = gen(seed)

        def noisy(tables, took, receiver, run, names):
            def rounded(t):
                y = run(t)
                return y * (1 + size * torch.randn(y.shape, generator=g))

            return go_back(tables, took, receiver, rounded if seed else run, names)

        monkeypatch.setattr(_adjoint, "differentiable", noisy)
        shims = [w.clone().requires_grad_() for w in SHIMS]
        maps = dict(T1=T1, T2=T2, B1=B1, transmit=array_of(9))
        y = shimmed(shims, "auto").derivatives("T1", **maps)
        v = torch.randn(y.shape, dtype=torch.complex64, generator=gen(4))
        v[1:] *= 1e3
        (y * v.conj()).real.sum().backward()
        return torch.cat([w.grad for w in shims])

    want = gradient(0)
    for size in (3e-7, 3e-6):
        for seed in range(1, 13):
            assert rel(gradient(seed, size), want) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_voxels_settle_the_same_some_at_a_time(device, monkeypatch):
    from mrlang import _adjoint

    T1 = torch.linspace(300, 1500, 600, device=device)
    grads = []
    for room in (1 << 28, 1):
        monkeypatch.setattr(_adjoint, "_room", lambda device, room=room: room)
        x = torch.zeros(32, dtype=torch.float64, requires_grad=True)
        settling_mrf("auto", x)(T1, 80.0).real.sum().backward()
        grads.append(x.grad)
    assert rel(*grads) < 1e-3


def test_long_relaxation_is_waited_for():
    """Fluid: neither 5 nor 13 playings in a row are enough."""
    T1, T2 = torch.tensor([4000.0]), torch.tensor([1000.0])
    for s in (
        lambda r: one_tr(r, torch.zeros(3)),
        lambda r: mr.MRF(torch.linspace(5, 60, 50), 12.0, TI=20.0, repetitions=r),
    ):
        many = int(80 / s(1).duration)
        assert rel(s("auto")(T1, T2), s(many)(T1, T2)) < 1e-4


# --- flow -------------------------------------------------------------------------

WINDING = 2000.0  # rad/m of one order


def moving_spins(events, T1, T2, B0, velocity, count=1024):
    """The signal of ``count`` spins that move along the gradient, each
    followed through the pulses and the gradients' samples."""
    x = torch.arange(count, dtype=torch.float64) / count * 2 * math.pi / WINDING
    m = torch.zeros(count, dtype=torch.complex128)
    z, out = torch.ones(count, dtype=torch.float64), []
    for kind, *e in events:
        if kind == "sample":
            out.append(m.mean())
        elif kind == "pulse":
            flip, axis = e[0], complex(math.cos(e[1]), math.sin(e[1]))
            u = m * axis.conjugate()
            c, s = math.cos(flip), math.sin(flip)
            m = torch.complex(u.real, c * u.imag - s * z) * axis
            z = c * z + s * u.imag
        else:
            dt = e[0] / len(e[1])
            for g in e[1]:  # rad/m/s; turns with the field
                angle = g * dt * (x + velocity * dt / 2) + 2 * math.pi * B0 * dt
                m = m * torch.exp(-1j * angle) * math.exp(-1e3 * dt / T2)
                z = 1 + (z - 1) * math.exp(-1e3 * dt / T1)
                x = x + velocity * dt
    return torch.stack(out)


def flowing_train(pulses, orders=(1, 0, 2)):
    """Random pulses between gradients of different shapes; the same events
    for ``moving_spins``."""
    g = torch.Generator().manual_seed(3)
    shapes = torch.zeros((4, 20), dtype=torch.float64)
    shapes[0, 2:6], shapes[1, 12:18], shapes[2] = 1.0, 1.0, 1.0
    shapes[3, 1:5], shapes[3, 8:16] = -1.0, 1.0
    bipolar = torch.zeros(20, dtype=torch.float64)
    bipolar[2:6], bipolar[12:16] = 5e4, -5e4
    train, events = mr.Train(), []

    def play(n, seconds, shape):
        dt = seconds / 20
        shape = shape / shape.sum() * n * WINDING / dt if n else bipolar
        at = (torch.arange(20) + 0.5) * dt
        train.dephase(n, (float((shape * at).sum() * dt), seconds))
        events.append(("wait", seconds, shape.tolist()))

    for i in range(pulses):
        flip, phase = torch.rand(2, generator=g).tolist()
        train.pulse(0.3 + 2 * flip, 6 * phase)
        events.append(("pulse", 0.3 + 2 * flip, 6 * phase))
        play(1, 4e-3, shapes[i % 4])
        train.sample()
        events.append(("sample",))
        play(orders[i % 3], 6e-3, shapes[(i + 2) % 4])
        train.wait(1e-3)
        events.append(("wait", 1e-3, [0.0]))
    return train, events


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pulses, states", [(12, 40), (4, 12)])
def test_flow_is_that_of_moving_spins(pulses, states, device):
    train, events = flowing_train(pulses)  # 12 orders fit a card's registers
    sequence = mr.EPGSequence(
        train,
        states=states,
        crusher_dephasing_rad=2.0,
        voxel_size_m=1e-3,
        inflow=False,  # the same spins all the way
    )
    maps = {
        "T1": torch.full((4,), 800.0),
        "T2": torch.full((4,), 80.0),
        "B0": torch.tensor([0.0, 20.0, -30.0, 5.0]),
        "velocity": torch.tensor([0.0, 0.05, -0.3, 0.8]),
    }
    maps = {k: v.to(device) for k, v in maps.items()}
    names = ("T1", "T2", "velocity")
    M = sequence.operator((4,), *names, known={"B0": maps["B0"]})
    x = M.initial(1.0, **{k: maps[k] for k in names})
    got = M._simulate(x, True).cpu()

    def moving(velocity):
        each = zip(maps["B0"].tolist(), velocity.tolist(), strict=True)
        spins = [moving_spins(events, 800.0, 80.0, f, v) for f, v in each]
        return torch.stack(spins, 1)

    v, step = maps["velocity"].double().cpu(), 1e-5
    assert rel(got[:, -1], moving(v).to(torch.complex64)) < 2e-5
    slope = (moving(v + step) - moving(v - step)) / (2 * step)
    assert rel(got[:, 2], slope.to(torch.complex64)) < 1e-4


@pytest.mark.filterwarnings("error")
def test_a_train_takes_tensors_without_a_warning():
    x = torch.tensor(0.5, requires_grad=True)
    train = mr.Train().invert(x).wait(x).pulse(x, x).dephase(1, (x, x)).sample(x)
    assert all(leaf is x for leaf in train.leaves)
    assert [e[1] for e in train.events] == [0.5, 0.5, 0.5, 1, 0.5, 0.5]


@pytest.mark.parametrize("device", DEVICES)
def test_gradients_by_how_a_gradient_is_played(device):
    """By first moments and durations, also of balanced gradients."""
    g = torch.Generator().manual_seed(6)
    n = 9
    maps = {k: v.to(device) for k, v in tissue_with("flow", n).items()}
    maps["velocity"] = 5 * maps["velocity"]  # or the differences are rounding
    first = 2.0 * torch.rand(16, generator=g, dtype=torch.float64)
    seconds = 2e-3 + 3e-3 * torch.rand(16, generator=g, dtype=torch.float64)

    def signal(first, seconds):
        train = mr.Train()
        for i in range(8):
            train.pulse(0.2 + 0.2 * i, 0.4 * i * i)
            train.wait(1e-3).dephase(1, (first[2 * i], seconds[2 * i])).sample()
            train.dephase(i % 2, (first[2 * i + 1], seconds[2 * i + 1]))
        geometry = dict(crusher_dephasing_rad=2.0, voxel_size_m=1e-3)
        return mr.EPGSequence(train, **geometry)(**maps)

    def loss(first, seconds):
        y = signal(first, seconds).to(torch.complex128)
        g = torch.Generator().manual_seed(4)
        v = torch.randn(y.shape, dtype=torch.complex128, generator=g).to(device)
        return (y * v.conj()).real.sum()

    leaves = [first.clone().requires_grad_(), seconds.clone().requires_grad_()]
    loss(*leaves).backward()
    for i, h in enumerate((0.3, 3e-4)):
        d = torch.randn(16, generator=g, dtype=torch.float64)

        def along(s, i=i, d=d):
            moved = [first, seconds]
            moved[i] = moved[i] + s * d
            return float(loss(*moved))

        want = (8 * (along(h) - along(-h)) - along(2 * h) + along(-2 * h)) / (12 * h)
        assert float((leaves[i].grad * d).sum()) == pytest.approx(want, rel=2e-3)


def damped_orders(pulses, T1, T2, B0, D, velocity, wait, orders=24, voxel=math.inf):
    """The signal after each pulse and, a gradient later, at the end of its
    interval, from complex states: F+, F- (conjugate) and Z of every order.
    What leaves a ``voxel`` is replaced by spins at rest."""
    stays = 1 - min(abs(velocity) * wait / voxel, 1)
    k = torch.arange(orders, dtype=torch.float64)
    square, turn = WINDING**2 * D * 1e-9 * wait, velocity * k * WINDING * wait
    F = torch.zeros((3, orders), dtype=torch.complex128)
    F[2, 0] = 1
    e1, e2 = (stays * math.exp(-1e3 * wait / T) for T in (T1, T2))
    longitudinal = torch.exp(-square * k**2 + 1j * turn) * e1
    transverse = torch.exp(-square * (k**2 + k + 1 / 3)) * e2
    field = 2 * math.pi * B0 * wait
    out = []
    for flip, phase in pulses:
        c, s = math.cos(flip / 2) ** 2, math.sin(flip / 2) ** 2
        half, axis = math.sin(flip), complex(math.cos(phase), math.sin(phase))
        R = torch.tensor(
            [
                [c, axis**2 * s, -1j * axis * half],
                [axis.conjugate() ** 2 * s, c, 1j * axis.conjugate() * half],
                [-0.5j * axis.conjugate() * half, 0.5j * axis * half, math.cos(flip)],
            ],
            dtype=torch.complex128,
        )
        F = R @ F
        out.append(F[0, 0])
        up = transverse * torch.exp(1j * turn)
        F = torch.stack(
            [
                F[0] * up * complex(math.cos(field), -math.sin(field)),
                F[1] * up * complex(math.cos(field), math.sin(field)),
                F[2] * longitudinal,
            ]
        )
        F[2, 0] += 1 - e1
        plus, minus = F[0].clone(), F[1].clone()
        F[0, 1:], F[0, 0] = plus[:-1], minus[1].conj()
        F[1, :-1], F[1, -1] = minus[1:], 0
    return torch.stack(out)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("inflow", [True, False])
@pytest.mark.parametrize("states", [24, 40])
def test_flow_with_diffusion(states, inflow, device):
    g = torch.Generator().manual_seed(8)
    pulses = (torch.rand((20, 2), generator=g) * torch.tensor([2.5, 6.0])).tolist()
    train = mr.Train()
    for flip, phase in pulses:
        train.pulse(flip, phase).sample().wait(8e-3).dephase(1)
    geometry = dict(crusher_dephasing_rad=2.0, voxel_size_m=1e-3)
    sequence = mr.EPGSequence(train, states=states, inflow=inflow, **geometry)
    voxel = 1e-3 if inflow else math.inf
    maps = {
        "T1": torch.full((3,), 800.0),
        "T2": torch.full((3,), 80.0),
        "B0": torch.tensor([0.0, 20.0, -30.0]),
        "D": torch.tensor([3.0, 0.5, 2.0]),
        "velocity": torch.tensor([0.02, 0.0, -0.05]),
    }
    names = ("T1", "T2", "D", "velocity")
    on = {k: v.to(device) for k, v in maps.items()}
    M = sequence.operator((3,), *names, known={"B0": on["B0"]})
    got = M._simulate(M.initial(1.0, **{k: on[k] for k in names}), True).cpu()

    def reference(**moved):
        each = zip(*({**maps, **moved}[k].tolist() for k in maps), strict=True)
        out = [damped_orders(pulses, *v, 8e-3, states, voxel) for v in each]
        return torch.stack(out, 1)

    assert rel(got[:, -1], reference().to(torch.complex64)) < 2e-5
    for i, name in ((2, "D"), (3, "velocity")):
        # Speed has a corner at rest, which leaves an error of the order of h.
        h, x = 1e-6, maps[name].double()
        slope = (reference(**{name: x + h}) - reference(**{name: x - h})) / (2 * h)
        assert rel(got[:, i], slope.to(torch.complex64)) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fastest", [0.1, 0.4])  # of 2 mm in 12 ms: all leave
def test_blochsim_gives_the_same_inflow(fastest, device):
    """Without winding, as BlochSim lets a gradient play over the whole wait."""
    models = pytest.importorskip("blochsim.models")
    n, args = 9, dict(flip=60 * torch.rand(40, generator=gen(5)), TR=12.0)
    args |= dict(crusher_dephasing_rad=1e-6, voxel_size_m=2e-3)
    T1, T2, _ = tissue(n)
    maps = {"T1": T1, "T2": T2, "velocity": fastest * torch.linspace(-1, 0.8, n)}
    names, theirs = tuple(maps), models.MRFModel(**args)
    v = {"T1": T1, "T2": T2, "v": maps["velocity"]}
    M = mr.MRF(**args).operator((n,), *names)
    x = M.initial(1.0, **{k: x.to(device) for k, x in maps.items()})
    got = M._simulate(x, True).cpu()
    assert rel(got[:, -1], theirs(**v).T) < 5e-6
    J = theirs.jacobian(*v, **v).permute(2, 1, 0)
    for i, name in enumerate(names):
        assert rel(got[:, i], J[:, i]) < 3e-5, name


@pytest.mark.parametrize("device", DEVICES)
def test_a_voxel_at_rest_has_no_slope_by_inflow(device):
    """Speed has a corner there; the middle of its two slopes is zero."""
    at = {k: torch.full((1,), x, device=device) for k, x in (("T1", 8e2), ("T2", 80.0))}
    v = torch.zeros(1, device=device, requires_grad=True)
    geometry = dict(crusher_dephasing_rad=1e-6, voxel_size_m=2e-3)
    flips = torch.full((8,), 40.0, requires_grad=True)
    out = mr.MRF(flips, 12.0, **geometry)(**at, velocity=v)
    out.real.sum().backward()
    assert abs(float(v.grad)) < 1e-3


# --- transmit arrays --------------------------------------------------------------


def array_of(n, channels=3, seed=7):
    """The complex fields of a transmit array over ``n`` voxels."""
    g = gen(seed)
    size = 0.3 + 0.5 * torch.rand((channels, n), generator=g)
    return torch.polar(size, 6.0 * torch.rand((channels, n), generator=g))


SHIMS = (
    torch.tensor([0.9, 0.5j, -0.4 + 0.3j]),
    torch.tensor([0.2 - 0.6j, 0.8, 0.5]),
)


def shimmed(shims, repetitions=1, shape=None, pulses=12, **how):
    """Pulses that take turns with the shims."""
    t = mr.Train().invert(0.9).wait(15e-3)
    for i in range(pulses):
        flip, phase = 0.2 + 0.07 * i, 0.4 * i * i
        t.pulse(flip, phase, shape, shims[i % len(shims)]).sample(phase)
        t.wait(9e-3).dephase(1)
    return mr.EPGSequence(t, repetitions=repetitions, **how)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [None, HANN])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("pools", ["", "B, C and bound"])
def test_blochsim_gives_the_same_transmit_array(count, shape, device, pools):
    blochsim = pytest.importorskip("blochsim")
    operators = pytest.importorskip("blochsim.operators")
    rf = {} if shape is None else dict(waveform=shape.waveform, dwell_s=shape.dwell_s)

    class Theirs(blochsim.EPGModel):
        states = 10

        def layout(self):
            for i in range(12):
                flip, phase = 0.2 + 0.07 * i, 0.4 * i * i
                yield operators.Excitation(flip, phase, shim=SHIMS[i % count], **rf)
                yield operators.Sample(phase)
                yield operators.Wait(9e-3)
                yield operators.ShiftOrder()

    n = 21
    T1, T2, _ = tissue(n)
    maps = {"T1": T1, "T2": T2, "B0": torch.linspace(-40, 60, n)}
    maps |= pools_of_tissue(pools, n)
    fields = array_of(n)
    want = Theirs()(**maps, B1=fields.abs(), B1phase=fields.angle())
    t = mr.Train()
    for i in range(12):
        flip, phase = 0.2 + 0.07 * i, 0.4 * i * i
        t.pulse(flip, phase, shape, SHIMS[i % count]).sample(phase)
        t.wait(9e-3).dephase(1)
    on = {k: v.to(device) for k, v in maps.items()}
    got = mr.EPGSequence(t)(**on, transmit=fields.to(device)).cpu()
    assert rel(got, want.reshape(n, -1).T) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("more", [(), ("D", "velocity"), ("T2prime",)])
def test_each_voxel_of_a_shimmed_train_is_a_train_of_its_own(more, device):
    """What the shims do to a voxel, written into flips and phases."""
    n, fields = 5, array_of(5)
    T1, T2, B1 = tissue(n)
    maps = {"T1": T1, "T2": T2, "B1": B1, "B0": torch.linspace(-40, 60, n)}
    if "D" in more:
        maps |= {
            "D": torch.linspace(0.5, 3, n),
            "velocity": torch.linspace(-0.1, 0.2, n),
        }
    if "T2prime" in more:
        maps["T2prime"] = torch.linspace(20, 80, n)
    how = dict(crusher_dephasing_rad=4.0, voxel_size_m=2e-3)
    drives = torch.stack(SHIMS) @ fields  # (shims, voxels)
    want = []
    for v in range(n):
        t = mr.Train().invert(0.9).wait(15e-3)
        for i in range(12):
            d, phase = drives[i % 2, v], 0.4 * i * i
            flip = float((0.2 + 0.07 * i) * d.abs())
            t.pulse(flip, phase + float(d.angle())).sample(phase)
            t.wait(9e-3).dephase(1)
        want.append(
            mr.EPGSequence(t, **how)(**{k: x[v : v + 1] for k, x in maps.items()})
        )
    on = {k: x.to(device) for k, x in maps.items()}
    got = shimmed(SHIMS, **how)(**on, transmit=fields.to(device)).cpu()
    assert rel(got, torch.cat(want, 1)) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("repetitions", [1, "auto"])
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("pools", ["", "B and bound"])
def test_gradients_by_shims_and_fields(count, repetitions, device, pools):
    n = 9
    T1, T2, B1 = (x.to(device) for x in tissue(n))
    more = {k: v.to(device) for k, v in pools_of_tissue(pools, n).items()}
    fields = array_of(n).to(device).to(torch.complex128)
    shims = [s.to(torch.complex128) for s in SHIMS[:count]]
    ways = [torch.randn(3, dtype=torch.complex128, generator=gen(i)) for i in range(2)]
    shape = HANN if pools else None  # which a semisolid pool absorbs
    around = torch.randn((3, n), dtype=torch.complex128, generator=gen(5)).to(device)

    def loss(shims, fields, names=("T1",)):
        sequence = shimmed(shims, repetitions, shape)
        maps = dict(T1=T1, T2=T2, B1=B1, transmit=fields, **more)
        y = sequence.derivatives(*names, **maps)
        v = torch.randn(y.shape, dtype=torch.complex128, generator=gen(4)).to(device)
        v[1:] *= 1e3
        return (y.to(torch.complex128) * v.conj()).real.sum()

    leaves = [s.clone().requires_grad_() for s in shims]
    held = fields.clone().requires_grad_()
    loss(leaves, held).backward()
    h = 1e-2

    def slope(f):
        return (8 * (f(h) - f(-h)) - f(2 * h) + f(-2 * h)) / (12 * h)

    pairs = list(zip(shims, ways, strict=False))
    want = slope(lambda s: float(loss([x + s * d for x, d in pairs], fields)))
    got = sum(
        float((x.grad.conj() * d).sum().real)
        for x, (_, d) in zip(leaves, pairs, strict=True)
    )
    assert got == pytest.approx(want, rel=3e-3)
    want = slope(lambda s: float(loss(shims, fields + s * around)))
    assert float((held.grad.conj() * around).sum().real) == pytest.approx(
        want, rel=3e-3
    )


def test_an_operator_with_a_transmit_array():
    """Its derivative by B1 is by what multiplies the array's field."""
    n, fields = 9, array_of(9)
    T1, T2, B1 = tissue(n)
    for shims in (SHIMS, SHIMS[:1]):
        sequence = shimmed(shims)
        whole = sequence(T1, T2, B1=B1, transmit=fields)
        M = sequence.operator((n,), "T1", "T2", known={"B1": B1, "transmit": fields})
        assert rel(M(M.initial(1.0, T1=T1, T2=T2)), whole) < 1e-6
        M = sequence.operator(
            (n,), "B1", known={"T1": T1, "T2": T2, "transmit": fields}
        )
        J, h = M._simulate(M.initial(1.0, B1=B1), True), 1e-2
        assert rel(J[:, -1], whole) < 2e-6

        def at(x, sequence=sequence):
            return sequence(T1, T2, B1=B1 + x, transmit=fields)

        want = (8 * (at(h) - at(-h)) - at(2 * h) + at(-2 * h)) / (12 * h)
        assert rel(J[:, 0], want) < 1e-3
        same = sequence.derivatives("B1", T1=T1, T2=T2, B1=B1, transmit=fields)
        assert rel(same[1], J[:, 0]) < 1e-5


def test_transmit_arrays_that_do_not_fit():
    T1, T2, _ = tissue(4)
    with pytest.raises(ValueError, match="channel"):
        shimmed(SHIMS)(T1, T2, transmit=array_of(4, channels=2))
    with pytest.raises(ValueError, match="channel"):
        mr.MRF([10.0], 12.0)(T1, T2, transmit=array_of(4))


@pytest.mark.parametrize("device", DEVICES)
def test_the_derivative_a_solver_keeps(device):
    """Real, in half precision, the amplitude apart: a quarter of the bytes and
    the same operator but for the rounding, in the arrays it was given."""
    shape = (30, 20)
    s = mr.MRF(60 * torch.rand(40, generator=gen(3)), 12.0, TI=20.0)
    M = s.operator(shape, "T1", "T2", bounds={k: BOUNDS[k] for k in ("T1", "T2")})
    T1, T2, amplitude = (v.reshape(shape) for v in tissue(600, device))
    x = M.initial(amplitude * (1 + 1j), T1=T1, T2=T2)
    y, J = M._approximate(M.initial(1.0, T1=900.0, T2=90.0).to(device), None)
    w = J._factors()[0].weights
    y, again = M._approximate(x, J)
    want, exact = M._evaluate_and_linearize(x)
    assert again is J and w.dtype == torch.bfloat16
    assert w.numel() * 2 * 4 == exact._factors()[0].weights.numel() * 8
    assert rel(y, want) < 1e-6
    d = torch.randn(x.shape, dtype=torch.complex64, generator=gen(4)).to(device)
    v = torch.randn(y.shape, dtype=torch.complex64, generator=gen(5)).to(device)
    assert rel(J(d), exact(d)) < 3e-3 and rel(J.H(v), exact.H(v)) < 3e-3
    assert rel(J.N(d), exact.N(d)) < 5e-3
    # A signal that is not real is kept as it was.
    turns = torch.polar(torch.ones(2, 40), torch.arange(80.0).reshape(2, 40))
    turned = s.operator(shape, "T1", "T2", bounds=M.bounds, basis=turns / 40**0.5)
    kept = turned._approximate(x, None)[1]._factors()[0].weights
    assert kept.dtype == torch.complex64


def test_what_does_not_go_with_flow():
    one = torch.ones(1)
    with pytest.raises(ValueError, match="crusher_dephasing_rad"):
        mr.MRF([10.0], 12.0)(800 * one, 80 * one, velocity=one)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("splits", [0, 1, 2, 3])
@pytest.mark.parametrize("basis", ["real", "complex"])
@pytest.mark.parametrize("coils", [1, 3])
@pytest.mark.parametrize("rounded", [False, True])
def test_a_model_inside_the_toeplitz_normal(device, splits, basis, coils, rounded):
    """``J^H E^H E J`` is one kernel (or one for each unit of the function)
    that has no coefficient images, and equals its parts one by one."""
    g, shape = gen(12), (10, 12, 8)
    n = math.prod(shape)
    B = torch.linalg.qr(torch.randn(40, 4, dtype=torch.complex64, generator=g))[0]
    B = (B if basis == "complex" else B.real).mT.contiguous().to(device)
    s = mr.MRF(60 * torch.rand(40, generator=g), 12.0, TI=20.0)
    bounds = {k: BOUNDS[k] for k in ("T1", "T2")}
    wide = B.to(torch.complex64)
    M = s.operator(shape, "T1", "T2", bounds=bounds, basis=wide)
    T1, T2, _ = (v.reshape(shape) for v in tissue(n, device))
    at = M.initial(1 - 0.5j, T1=T1, T2=T2)
    J = M._approximate(at, None)[1] if rounded else M.linearize(at)
    small = rounded and basis == "real"
    kept = torch.bfloat16 if small else torch.complex64
    assert J._factors()[0].weights.dtype == kept
    maps = torch.randn(coils, *shape, dtype=torch.complex64, generator=g).to(device)
    traj = (torch.rand(40, 50, 3, generator=g) - 0.5) * torch.tensor(shape)
    E = mr.Sense(maps, traj=traj.to(device), basis=B, toeplitz="lines")
    next(f for f in E._factors() if isinstance(f, mr.NUFFT))._splits = splits
    N = (E @ J).N
    x = torch.randn(J.ishape, dtype=torch.complex64, generator=g).to(device)
    assert rel(N(x), J.H(E.N(J(x)))) < 2e-5
    if not splits:
        assert "1 fused kernel" in N.plan()
    else:
        assert "_SetWalk" in type(N).__name__


@pytest.mark.parametrize("device", DEVICES)
def test_a_pulse_played_in_parts_relaxes_while_it_plays(device):
    """Against the Bloch equations through the pulse at the slice's centre,
    and against the whole pulse where nothing relaxes."""
    shape, seconds, flip = mr.PulseShape.sinc(2.0, 4.0, samples=240), 2e-3, 1.2
    b1 = shape.waveform / shape.waveform.sum() * flip
    b1 = b1.to(torch.float32) / (2 * math.pi * 42.577478518e6 * shape.dwell_s)
    T1, T2 = torch.tensor([50.0, 800.0]), torch.tensor([1.0, 5.0])
    want = mr.play_pulse(
        *(b1.to(torch.complex64), shape.dwell_s),
        positions=torch.zeros(2, 3),
        gradient=torch.zeros(240, 3),
        T1=T1,
        T2=T2,
    )
    want = want[:, 0] + 1j * want[:, 1]

    def signal(parts, T1, T2, spins=1):
        train = mr.Train()
        if parts == 1:
            train.wait(seconds / 2).pulse(flip, 0.0, shape).wait(seconds / 2)
        else:
            train.pulse(flip, 0.0, shape, parts=parts)
        assert train.duration == pytest.approx(seconds)
        s = mr.EPGSequence(train.sample(), states=1, slice_samples=spins)
        return s(T1.to(device), T2.to(device))[0].cpu()

    off = [rel(signal(n, T1, T2).abs(), want.abs()) for n in (1, 6, 24)]
    assert off[2] < 2e-4 and off[2] < 0.2 * off[1] < 0.1 * off[0]
    slow = torch.tensor([1e9])
    assert rel(signal(6, slow, slow, 11), signal(1, slow, slow, 11)) < 1e-4
    with pytest.raises(ValueError, match="with a shape"):
        mr.Train().pulse(flip, parts=2)


def _balanced(pulses, flip=lambda i: 0.6, parts=3, more=None):
    """Inversion and balanced pulses of alternating sign, played in parts."""
    shape, train = mr.PulseShape.sinc(1.0, 4.0), mr.Train().invert().wait(5e-3)
    for i in range(pulses):
        train.pulse(flip(i), math.pi * (i % 2), shape, parts=parts).wait(1e-3)
        train.sample(math.pi * (i % 2)).wait(2e-3)
    if more is not None:
        more(train)
    return mr.EPGSequence(train, states=1, slice_samples=5)


def _in_parts(monkeypatch, run):
    """What ``run`` gives with no period looked for."""
    import mrlang._epg as epg

    with monkeypatch.context() as patch:
        patch.setattr(epg, "simulated", lambda *a, **k: False)
        patch.setattr(epg, "REPEATED", False)
        return run()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("basis", [None, 3, 10])
@pytest.mark.parametrize("unknown", [("T1", "T2"), ("T2",), ("T1",)])
@pytest.mark.parametrize("spoiled", [False, True])
def test_pulses_that_repeat_are_one_matrix(
    device, basis, unknown, spoiled, monkeypatch
):
    from mrlang._runtime import repeats_library

    if repeats_library(device) is None:
        pytest.skip("runtime/repeats.h is not built here")
    # An odd number of pulses leaves a part of a period at the end.
    end = (lambda t: t.spoil().wait(3e-3).pulse(0.3).sample()) if spoiled else None
    sequence = _balanced(61, more=end)
    if basis is not None:
        torch.manual_seed(0)
        rows = torch.randn(basis, 61 + spoiled, dtype=torch.complex64)
        basis = (rows / 8).to(device)
    torch.manual_seed(1)
    maps = {"T1": 200 + 2000 * torch.rand(5, 7), "T2": 10 + 150 * torch.rand(5, 7)}
    maps["T1"][0, 0] = maps["T2"][0, 1] = 0.0  # air
    maps = {name: value.to(device) for name, value in maps.items()}
    known = {name: maps.pop(name) for name in {"T1", "T2"} - set(unknown)}
    M = sequence.operator((5, 7), *unknown, basis=basis, known=known)
    amplitude = torch.randn(5, 7, dtype=torch.complex64).to(device)
    x = M.initial(amplitude, **maps)
    signal, slopes = M(x), M._simulate(x, True)
    assert sequence.tables.__dict__["_repeats"]["period"] is not None
    want, wanted = _in_parts(monkeypatch, lambda: (M(x), M._simulate(x, True)))
    # Each is about 1e-5 from the train in double precision.
    assert rel(signal, want) < 1e-5
    for i in range(slopes.shape[1]):
        assert rel(slopes[:, i], wanted[:, i]) < 2e-5


def _means(samples, of):
    """The basis of the means of ``of`` samples in a row, the rest left out."""
    images = samples // of
    basis = torch.zeros(images, samples, dtype=torch.complex64)
    for i in range(images):
        basis[i, i * of : (i + 1) * of] = 1 / of
    return basis


@pytest.mark.parametrize("device", DEVICES)
def test_means_of_consecutive_samples(device):
    # The spokes of 7 pulses make an image, as BART's av-spokes.
    maps = {k: v.to(device) for k, v in _anywhere((5, 7)).items() if k in ("T1", "T2")}
    sequence, basis = _balanced(61), _means(61, 7).to(device)
    each = sequence.operator((5, 7), "T1", "T2")
    mean = sequence.operator((5, 7), "T1", "T2", basis=basis)
    x = each.initial(1.0 + 0.5j, **maps)
    slopes = each._simulate(x, True)
    want = torch.einsum("cs,skv->ckv", basis, slopes)
    assert rel(mean._simulate(x, True), want) < 1e-5


def test_a_smooth_flip_angle_in_front_of_a_model():
    """``M @ SmoothUnknown``: the unknown around its value, the derivative
    against differences, and the form that solvers keep."""
    M = _balanced(31).operator(
        *((12, 10), "B1", "T1"),
        known={"T2": 80.0},
        rates=("T1",),
        scale={"B1": 0.1},
        around={"B1": 1.0},
    )
    S = mr.SmoothUnknown(M.ishape, 0, 44.0, 22.0)
    G = M @ S
    x = M.initial(0.7 + 0.2j, B1=1.0, T1=900.0)
    assert x[0].abs().max() == 0
    assert rel(M.split(S(x))["B1"], torch.ones(12, 10)) == 0
    x[0, 5:8, 4:7] = 3 * torch.randn(3, 3, generator=gen(0))  # about the centre
    b1 = M.split(S(x))["B1"]
    assert 1e-3 < (b1 - 1).abs().max() < 1
    d = torch.randn(x.shape, dtype=x.dtype, generator=gen(1))
    d[1].imag = 0
    y, J = G._approximate(x, None)
    assert rel(y, G(x)) < 1e-6
    # Real but for the amplitude, in half precision, as without the smooth map.
    assert any(getattr(f, "weights", None) is not None for f in J._factors())
    exact = G.linearize(x)
    step = 1e-2
    want = (G(x + step * d) - G(x - step * d)) / (2 * step)
    assert rel(exact(d), want) < 1e-3
    assert rel(J(d), exact(d)) < 5e-3
    v = torch.randn(y.shape, dtype=y.dtype, generator=gen(2))
    left, right = torch.vdot(v.flatten(), J(d).flatten()), J.H(v) * d.conj()
    assert abs(left.real - right.sum().real) < 1e-4 * abs(left)
    with pytest.raises(ValueError, match="around"):
        M.sequence.operator((3,), "T1", known={"T2": 80.0}, around={"B1": 1.0})


def test_a_rate_at_its_bound_can_leave_it():
    """A rate that a prior holds at BART's bound of 1e-3 has a derivative (it
    had none, and such voxels stayed there for the rest of a fit)."""
    M = _balanced(31).operator((1,), "T1", known={"T2": 80.0}, rates=("T1",))
    x = torch.tensor([[1e-3], [1.0]], dtype=torch.complex64)
    d = torch.tensor([[1.0], [0.0]], dtype=torch.complex64)
    step = 0.05
    want = (M(x + step * d) - M(x)) / step
    assert rel(M.linearize(x)(d), want) < 0.05
    assert M.linearize(-x)(d).abs().max() == 0


def _anywhere(shape):
    """Maps of what a train that repeats can be asked for."""
    torch.manual_seed(2)
    of = {"T1": (200, 2000), "T2": (10, 150), "B1": (0.7, 0.6), "B0": (-80, 160)}
    of["inv_efficiency"] = (0.8, 0.2)
    return {k: low + wide * torch.rand(shape) for k, (low, wide) in of.items()}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rf_spoiled", [False, True])
@pytest.mark.parametrize(
    "unknown",
    [
        ("T1", "T2", "B1"),
        ("T1", "B1"),
        ("T2", "B0"),
        ("B0", "inv_efficiency", "T1"),
        ("T1", "T2", "B1", "B0", "inv_efficiency"),
    ],
)
def test_fields_act_through_one_matrix(device, unknown, rf_spoiled, monkeypatch):
    from mrlang._runtime import repeats_library

    if repeats_library(device) is None:
        pytest.skip("runtime/repeats.h is not built here")
    shape, train = mr.PulseShape.sinc(1.0, 4.0), mr.Train().invert().wait(5e-3)
    for i in range(61):  # FLASH, or balanced
        turn = 0.0 if rf_spoiled else math.pi * (i % 2)
        train.pulse(0.6, turn, shape, parts=3).wait(1e-3).sample(turn).wait(2e-3)
        if rf_spoiled:
            train.spoil()
    sequence = mr.EPGSequence(train, states=1, slice_samples=5)
    maps = {k: v.to(device) for k, v in _anywhere((5, 7)).items()}
    for name in ("B1", "B0", "inv_efficiency"):  # also with fewer maps
        if name not in unknown and rf_spoiled:
            del maps[name]
    known = {k: maps.pop(k) for k in list(maps) if k not in unknown}
    M = sequence.operator((5, 7), *unknown, known=known)
    x = M.initial(torch.randn(5, 7, dtype=torch.complex64).to(device), **maps)
    slopes = M._simulate(x, True)
    kept = [
        t for t in (sequence.__dict__.get("_tables_for") or {"": M.tables}).values()
    ]
    assert any(t.__dict__.get("_repeats", {}).get("period") for t in kept)
    wanted = _in_parts(monkeypatch, lambda: M._simulate(x, True))
    for i in range(slopes.shape[1]):
        assert rel(slopes[:, i], wanted[:, i]) < 5e-5


@pytest.mark.parametrize(
    "coefficients, unknown",
    [
        (None, ("T1", "T2")),
        (3, ("T1", "T2")),
        ("means", ("T1", "T2")),
        (None, ("T1", "B1", "B0")),
    ],
)
def test_the_card_s_matrix_on_the_host(coefficients, unknown, monkeypatch, tmp_path):
    """runtime/cuda/repeats.cu, compiled for the CPU, against every part."""
    import types

    import card_on_host
    from mrlang import _repeats

    if card_on_host.COMPILER is None or not card_on_host.RUNTIME.is_dir():
        pytest.skip("the sources and a compiler are needed")
    run = card_on_host.build("repeats", tmp_path)
    run.argtypes, run.restype = [ctypes.c_void_p] * 2, ctypes.c_int64
    ran = []

    def card(problem):
        ran.append(run(problem, None))
        return ran[-1]

    host = types.SimpleNamespace(mrlang_cpu_repeats=card, profile_check=None)
    monkeypatch.setattr(_repeats, "repeats_library", lambda kind: host)
    torch.manual_seed(0)
    if coefficients == "means":
        basis = _means(31, 4)
    else:
        basis = coefficients and torch.randn(coefficients, 31, dtype=torch.complex64)
    maps = _anywhere((2, 5))
    known = {k: maps.pop(k) for k in list(maps) if k not in unknown}
    known = {k: v for k, v in known.items() if k in ("T1", "T2")}
    M = _balanced(31).operator((2, 5), *unknown, basis=basis, known=known)
    x = M.initial(torch.randn(2, 5, dtype=torch.complex64), **maps)
    slopes = M._simulate(x, True)
    assert ran == [0]
    assert rel(slopes, _in_parts(monkeypatch, lambda: M._simulate(x, True))) < 2e-5


def test_what_repeats_in_a_train_is_found():
    from mrlang._repeats import _period

    # Two pulses of three parts; the wait before the first is another one.
    assert _period(_balanced(60).tables) == (2, 6, 29, 2)
    assert _period(_balanced(60, parts=6).tables)[1:] == (12, 29, 2)
    # Half of the train at another angle, or every pulse at its own.
    half = _period(_balanced(200, flip=lambda i: 0.2 if i < 40 else 0.6).tables)
    assert half[1:] in ((6, 79, 2), (6, 80, 2)) and 120 <= half[0] <= 122
    assert _period(_balanced(60, flip=lambda i: 0.2 + 0.01 * i).tables) is None
    assert _period(_balanced(8).tables) is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", ["T2", "B1", "transmit", "basis", "flips"])
def test_gradients_by_what_an_operator_was_given(name, device):
    """Known maps, a transmit field, the basis and the sequence, against
    differences; and the signal is the one without a gradient."""
    voxels, g = 3, gen(4)
    given = {
        "T2": torch.tensor([60.0, 90.0, 120.0]),
        "B1": torch.tensor([0.8, 1.0, 1.1]),
        "transmit": 1
        + 0.2 * torch.randn(1, voxels, dtype=torch.complex64, generator=g),
        "basis": torch.randn(4, 20, dtype=torch.complex64, generator=g),
        "flips": torch.linspace(10, 60, 20),
    }
    given = {k: v.to(device) for k, v in given.items()}
    x = torch.tensor([[800.0] * voxels, [1.0 + 0.5j] * voxels], device=device)
    v = torch.randn(4, voxels, dtype=torch.complex64, generator=gen(5)).to(device)

    def loss(**changed):
        now = given | changed
        known = {"T2": now["T2"], "B1": now["B1"]}
        if name == "transmit":
            known["transmit"] = now["transmit"]
        M = mr.MRF(now["flips"], 12.0, TI=20.0).operator(
            (voxels,), "T1", known=known, basis=now["basis"]
        )
        return (v.conj() * M(x)).sum().real

    leaf = given[name].clone().requires_grad_()
    out = loss(**{name: leaf})
    assert rel(out.detach(), loss()) < 1e-5
    (grad,) = torch.autograd.grad(out, leaf)
    d = torch.randn_like(leaf) * (given[name].abs().mean() if name != "basis" else 1)
    h = 1e-2
    want = loss(**{name: given[name] + h * d}) - loss(**{name: given[name] - h * d})
    got = (grad.conj() * d).sum().real
    assert float(abs(got - want / (2 * h))) < 2e-2 * float(grad.norm() * d.norm())


def _close_to_differences(loss, value, h=1e-2, off=2e-2, along=False):
    """In a random direction; ``along``: mostly in that of the gradient, where the
    difference is not a small one of large numbers."""
    leaf = value.clone().requires_grad_()
    out = loss(leaf)
    (grad,) = torch.autograd.grad(out, leaf)
    d = torch.randn(
        value.shape, dtype=value.dtype, generator=gen(8), device=value.device
    ) * float(value.abs().mean())
    if along:
        d = 0.2 * d + grad * (d.norm() / grad.norm())
    with torch.no_grad():
        want = (loss(value + h * d) - loss(value - h * d)) / (2 * h)
    got = (grad.conj() * d).sum().real
    assert float(want.abs()) > 0
    assert float(abs(got - want)) < off * float(want.abs())


def test_gradients_by_what_is_inside_a_chain():
    """Coils, encodings, sums, echoes and functions of one's own."""
    x = torch.randn(5, 8, 8, dtype=torch.complex64, generator=gen(1))
    TE = 1e-3 * torch.arange(1, 5)
    fat = mr.fat_signal(TE, 3.0)
    weights = torch.rand(4, 8, 8, generator=gen(2)) + 0.5

    def of(v, F):
        w = torch.randn(F.oshape, dtype=torch.complex64, generator=gen(3))
        return (w.conj() * F(v)).sum().real

    M = mr.MultiEcho(TE, (8, 8), fat=fat, scale={"R2": 30.0, "field": 30.0})
    first = x[: M.ishape[0]]
    _close_to_differences(
        lambda f: of(first, mr.MultiEcho(TE, (8, 8), fat=f, scale={"field": 30.0})), fat
    )
    joint = torch.randn(6, 8, 8, dtype=torch.complex64, generator=gen(4))

    def coils(f):
        G = mr.JointCoils(mr.MultiEcho(TE, (8, 8), fat=f), 2)
        return of(joint[: G.ishape[0]], G)

    _close_to_differences(coils, fat)
    _close_to_differences(lambda w: of(first, mr.Diagonal(w) @ M), weights)
    _close_to_differences(lambda w: of(first, 2.0 * (mr.Diagonal(w) @ M) + M), weights)
    _close_to_differences(
        lambda w: of(
            first[:4], mr.TorchFunction(lambda x: w * x.abs() ** 2, *[(4, 8, 8)] * 2)
        ),
        weights,
    )
    net = torch.nn.Conv2d(4, 4, 3, padding=1)
    F = mr.TorchFunction(lambda x: net(x.real), (4, 8, 8), (4, 8, 8))
    F(first[:4]).square().sum().backward()
    assert net.weight.grad is not None


@pytest.mark.parametrize("solver", ["gauss_newton", "irgnm", "varpro"])
def test_a_fit_is_differentiable_by_known_maps(solver):
    voxels = 6
    true = torch.linspace(600, 1400, voxels)
    b1 = torch.linspace(0.8, 1.1, voxels)
    seq = mr.MRF(torch.linspace(10, 60, 30), 12.0, TI=20.0)

    def model(b1):
        known = {"T2": 80.0, "B1": b1}
        return seq.operator((voxels,), "T1", known=known, scale={"T1": 1000.0})

    M = model(b1)
    y = M(M.initial(1.0, T1=true)).detach()
    x0 = M.initial(0.9, T1=0.9 * true)

    def loss(b1):
        F = model(b1)
        if solver == "varpro":
            x = mr.varpro(F, y, x0, iters=30)[0]
        elif solver == "irgnm":
            x = mr.irgnm(F, y, x0, x0, iters=20, alpha=1e-3, redu=3.0, cg_iters=30)
        else:
            x = mr.gauss_newton(F, y, x0, iters=30, cg_iters=30)
        return (torch.arange(1.0, voxels + 1) * x[0].real).sum()

    _close_to_differences(loss, b1, off=5e-2)


@pytest.mark.parametrize("prior", [None, "L1", "parts", "own"])
def test_a_regularized_fit_is_differentiable_by_all_it_is_made_of(prior):
    """The data, the encoding's weights, counted once, a known field and the
    weight of the prior."""
    TE = torch.linspace(5e-3, 60e-3, 8)
    fat = mr.fat_signal(TE, 3.0)
    how = {"field": False, "fat": None, "scale": {"R2": 20.0}}
    M = mr.MultiEcho(TE, (4, 4), **how)
    true = M.initial(R2=25.0, water=1.0)
    true[0, 1:3, 1:3], true[1, 1:3, 1:3] = 2.0, 0.7
    y, x0 = M(true), M.initial(R2=20.0, water=0.9)
    c = torch.randn(true.shape, dtype=torch.complex64, generator=gen(1))
    P = mr.priors
    made = {
        "L1": lambda w: P.L1(w),
        "parts": lambda w: P.Parts((1, None), (1, P.Successive(P.L1(w)))),
        "own": lambda w: lambda v, step: v / (1 + step * w),
    }

    def loss(y=y, on=None, w=5.0, model=M):
        F = model if on is None else mr.Diagonal(on) @ model
        how = {"iters": 16, "alpha": 1.0, "alpha_min": 2e-4, "redu": 3.0}
        how |= {"cg_iters": 60} if prior is None else {"prior": made[prior](w)}
        how |= {"cg_iters": 300, "step": 0.95} if prior else {}
        return (c.conj() * mr.irgnm(F, y, x0, **how)).sum().real

    _close_to_differences(lambda y: loss(y=y), y, along=True)
    ones = torch.ones(M.oshape)
    _close_to_differences(lambda on: loss(on=on), ones, 5e-3, 5e-2, along=True)
    if prior:
        # Where the model is not linear, its curvature is left out.
        J = M.linearize(true)
        data = J(true)
        weight = torch.tensor(100.0)
        _close_to_differences(lambda w: loss(data, None, w, J), weight, 5e-2, 5e-2)

    def with_fat(fat):
        other = mr.MultiEcho(TE, (4, 4), **(how | {"fat": fat}))
        start = other.initial(R2=20.0, water=0.9, fat=0.1)
        data = other(other.initial(R2=25.0, water=1.0, fat=0.3)).detach()
        x = mr.irgnm(
            *(other, data, start),
            prior=made[prior](1.0) if prior in ("L1", "own") else None,
            **{"iters": 14, "alpha_min": 1e-4, "redu": 3.0, "cg_iters": 300},
        )
        return (c[0].conj() * x).sum().real

    leaf = fat.clone().requires_grad_()
    (grad,) = torch.autograd.grad(with_fat(leaf), leaf)
    assert grad.isfinite().all() and grad.abs().sum() > 0


def test_a_step_with_a_prior_says_what_it_does_not_learn():
    M = mr.MultiEcho([5e-3, 10e-3], (4, 4), field=False)
    x0 = M.initial(R2=20.0, water=1.0)
    block = mr.IRGNMBlock(prior=mr.priors.L1(1e-3))
    block.alpha.requires_grad_()
    with pytest.raises(NotImplementedError, match="alpha and redu"):
        block(block.start(M, M(x0), x0))


def array_waveforms(channels=3, samples=60, seed=11):
    """Waveforms in tesla whose sum turns by about a radian in 0.6 ms."""
    b1 = torch.randn((channels, samples), dtype=torch.complex64, generator=gen(seed))
    return b1 * 6e-6 + 3e-6


def of_an_array(pulses, count=12, dt=1e-5, gradient=None, shims=None, **how):
    """``count`` pulses that take turns, phase cycled, one shimmed among them."""
    t = mr.Train().invert(0.9).wait(15e-3)
    for i in range(count):
        t.array_pulse(pulses[i % len(pulses)], dt, 0.4 * i * i, gradient=gradient)
        t.sample(0.4 * i * i).wait(9e-3).dephase(1)
        if shims is not None:
            t.pulse(0.3, 0.1 * i, shim=shims[i % len(shims)]).sample()
            t.wait(4e-3).dephase(1)
    return mr.EPGSequence(t, **how)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pools", ["", "B and bound"])
def test_an_array_that_plays_one_waveform_is_a_shim(device, pools):
    """In phase all along, a waveform per channel turns as a shimmed hard pulse."""
    n, samples, dt = 9, 50, 1e-5
    T1, T2, B1 = tissue(n)
    maps = {"T1": T1, "T2": T2, "B1": B1, **pools_of_tissue(pools, n)}
    maps = {k: v.to(device) for k, v in maps.items()}
    fields = array_of(n).to(device)
    flip = 0.7
    level = flip / (2 * math.pi * mr.design.GAMMA * samples * dt)
    shape = mr.PulseShape(torch.ones(2000), samples * dt / 2000) if pools else None
    ours, theirs = mr.Train(), mr.Train()
    for i in range(12):
        shim, phase = SHIMS[i % 2], 0.4 * i * i
        b1 = level * shim[:, None].expand(-1, samples)
        ours.array_pulse(b1, dt, phase).sample(phase).wait(9e-3).dephase(1)
        theirs.pulse(flip, phase, shape, shim).sample(phase).wait(9e-3).dephase(1)
    got = mr.EPGSequence(ours)(**maps, transmit=fields)
    want = mr.EPGSequence(theirs)(**maps, transmit=fields)
    assert rel(got, want) < (1e-3 if pools else 1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_off_resonance_goes_on_during_an_array_pulse(device):
    """As in the waits between many small pulses, whose sense is the train's."""
    n, samples, dt = 9, 50, 2e-5
    T1, T2 = torch.full((2, n), 1e7, device=device)
    maps = {"T1": T1, "T2": T2, "B0": torch.linspace(-200, 150, n, device=device)}
    fields, small = array_of(n).to(device), 0.9 / samples
    level = small / (2 * math.pi * mr.design.GAMMA * dt)
    whole, apart = mr.Train(), mr.Train()
    for i in range(3):
        shim, half = SHIMS[i % 2], samples * dt / 2
        b1 = level * shim[:, None].expand(-1, samples)
        whole.wait(half).array_pulse(b1, dt, 0.5 * i).wait(half)
        for _ in range(samples):
            apart.wait(dt / 2).pulse(small, 0.5 * i, shim=shim).wait(dt / 2)
        for t in (whole, apart):
            t.sample().wait(2e-3).dephase(1)
    got = mr.EPGSequence(whole)(**maps, transmit=fields)
    assert rel(got, mr.EPGSequence(apart)(**maps, transmit=fields)) < 1e-4


def test_blochsim_gives_the_same_waveforms_per_channel():
    """The rotations of its ``dynamic_pair``, which has the field's own turn in."""
    pytest.importorskip("blochsim")
    from blochsim.sequence._description import RfDefinition, RfShape
    from blochsim.sequence._transition import dynamic_pair

    n, dt = 11, 1e-5
    T1, T2, _ = tissue(n)
    fields, b0 = array_of(n), torch.linspace(-90, 120, n)
    b1 = array_waveforms()
    # Their pulses are a flip times a shape of unit area: a constant one, and weights.
    samples = b1.shape[1]
    flat = RfDefinition(
        id=0,
        bandwidth_hz=0.0,
        num_bands=1,
        band_frequency_offsets_hz=(0.0,),
        band_bandwidth_hz=0.0,
        total_b1sq_power=1.0,
        magnitude=RfShape(
            num_uncompressed=samples, samples=torch.ones(samples).numpy()
        ),
    )
    flip = 2 * math.pi * mr.design.GAMMA * samples * dt * 1e-6
    a, b = dynamic_pair(
        flat,
        fields.mT,
        weights=b1 * 1e6,
        flip=flip,
        off_resonance_hz=b0,
        rf_raster_time_s=dt,
    )
    t = mr.Train().array_pulse(b1, dt, 0.3)
    s = mr.EPGSequence(t.sample())
    pair = s._rotations({"B0": -b0}, fields, None, ())["rotations"]
    got_a, got_b = (torch.complex(pair[:, i], pair[:, i + 1]) for i in (0, 2))
    turned = torch.polar(torch.ones(n), math.pi * b0 * samples * dt)
    assert rel(got_a, a.to(torch.complex64) * turned) < 1e-5
    assert rel(got_b, b.to(torch.complex64)) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_waveforms_per_channel_against_every_spin(device):
    """The first sample of a train, and an echo, from the magnetization of spins."""
    n, dt = 7, 1e-5
    fields, b0 = array_of(n), torch.linspace(-60, 80, n)
    b1, samples = array_waveforms(), 60
    where = torch.randn((3, n), generator=gen(3)) * 0.05
    G = torch.randn((samples, 3), generator=gen(4)) * 2e-3
    G -= G.mean(0)
    t = mr.Train().array_pulse(b1, dt, 0.7, gradient=G)
    t.wait(samples * dt / 2).sample()
    long = torch.full((n,), 1e7)
    on = [x.to(device) for x in (long, long)]
    y = mr.EPGSequence(t)(
        *on,
        B0=b0.to(device),
        transmit=fields.to(device),
        positions=where.to(device),
    )
    turned = b1 * complex(math.cos(0.7), math.sin(0.7))
    M = mr.play_pulse(
        *(turned, dt), gradient=G, positions=where.mT, off_resonance=-b0, maps=fields
    )
    assert rel(y[0].cpu(), torch.complex(M[:, 0], M[:, 1])) < 1e-4


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("repetitions", [1, "auto"])
@pytest.mark.parametrize("pools", ["", "B and bound"])
def test_gradients_by_waveforms_fields_and_shims(repetitions, device, pools):
    n = 9
    T1, T2, B1 = (x.to(device) for x in tissue(n))
    more = {k: v.to(device) for k, v in pools_of_tissue(pools, n).items()}
    more["B0"] = torch.linspace(-20, 30, n, device=device)
    b1s = [array_waveforms(seed=s) for s in (1, 2)]
    where = (torch.randn((3, n), generator=gen(3)) * 0.05).to(device)
    given = {
        "waveforms": torch.stack(b1s),
        "gradient": torch.randn((60, 3), generator=gen(4)) * 2e-3,
        "shims": torch.stack(SHIMS),
        "fields": array_of(n).to(device),
        "B0": more["B0"],
        "B1": B1,
        "T1": T1,
    }
    # B0 needs a larger step: the single-precision signal loses the change at
    # the smaller step, especially for one repetition. Keep the same tolerance.
    size = {"waveforms": 1e-6, "gradient": 1e-3, "B0": 40.0, "T1": 100.0}

    def loss(**new):
        v = given | new
        sequence = of_an_array(
            list(v["waveforms"]),
            gradient=v["gradient"],
            shims=list(v["shims"]),
            repetitions=repetitions,
        )
        maps = dict(more, T1=v["T1"], T2=T2, B1=v["B1"], B0=v["B0"])
        y = sequence.derivatives("T1", **maps, transmit=v["fields"], positions=where)
        c = torch.randn(y.shape, dtype=torch.complex128, generator=gen(4)).to(device)
        c[1:] *= 1e3
        return (y.to(torch.complex128) * c.conj()).real.sum()

    leaves = {k: v.clone().requires_grad_() for k, v in given.items()}
    loss(**leaves).backward()
    for i, (name, v) in enumerate(given.items()):
        # Along the gradient's signs, or single precision is lost in the sum.
        g = leaves[name].grad
        d = torch.rand(v.shape, generator=gen(20 + i)).to(v.device) * g.sgn()
        d = d * size.get(name, 1.0)
        h = 2e-2

        def at(s, name=name, v=v, d=d):
            return float(loss(**{name: v + s * d}))

        want = (8 * (at(h) - at(-h)) - at(2 * h) + at(-2 * h)) / (12 * h)
        got = float((g.conj() * d).sum().real)
        assert got == pytest.approx(want, rel=1e-2), name


def test_an_operator_of_waveforms_per_channel():
    n, fields = 9, array_of(9)
    T1, T2, B1 = tissue(n)
    s = of_an_array([array_waveforms(seed=s) for s in (1, 2)])
    whole = s(T1, T2, B1=B1, transmit=fields)
    M = s.operator((n,), "T1", "T2", known={"B1": B1, "transmit": fields})
    x = M.initial(1.0, T1=T1, T2=T2)
    assert rel(M(x), whole) < 1e-6
    J, h = M._simulate(x, True), 5.0
    want = (
        s(T1 + h, T2, B1=B1, transmit=fields) - s(T1 - h, T2, B1=B1, transmit=fields)
    ) / (2 * h)
    assert rel(J[:, 0], want) < 1e-2
    with pytest.raises(NotImplementedError, match="B1"):
        s.operator((n,), "B1", known={"T1": T1, "T2": T2, "transmit": fields})
    with pytest.raises(ValueError, match="channels"):
        s(T1, T2, transmit=array_of(n, channels=2))
    with pytest.raises(ValueError, match="positions"):
        of_an_array([array_waveforms()], gradient=torch.zeros(60, 3))(
            T1, T2, transmit=fields
        )
