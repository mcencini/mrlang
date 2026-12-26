"""The steady state of a train that is played over and over.

Ported from BlochSim, ``sequence/_settling.py`` and ``sequence/_fixed_point.py``.
A train maps the states it starts from affinely, ``x(n) = T x(n-1) + b``, so a
sample is ``s(n) = s + sum_j a_j lambda_j^n`` over its playings, whose limit is
determined by finitely many of them: Wynn's epsilon algorithm reads it off 5
playings, or 13.  When these span too little of the recovery to tell the
``lambda_j`` apart, as 13 repetitions of a few ms do, every 4th playing is read
instead, or every 16th and so on, until the algorithm's own estimate of its
error is small.  (BlochSim stops at 13 playings in a row.)  A train without
gradients has a state of three numbers, and its steady state is solved for.

Derivatives follow the same arithmetic.  Here they are carried next to the
values instead of being recorded, and each place across a slice is settled on
its own: only then is there one ``T``.
"""

from __future__ import annotations

import math

import torch

from ._epg import Tables, Train, simulate

ROUND = 3e-7  # of a playing, relative to the largest sample
SETTLED = 1e-5  # what single precision leaves after the transform
PLAYINGS = (5, 13)

MOST = 20.0  # recoveries after which nothing is left of the start

#: Equilibrium and three turns of it, which span the states of one order.
STARTS = (
    (0.0, 0.0),
    (0.5 * math.pi, 0.0),
    (0.5 * math.pi, 0.5 * math.pi),
    (math.pi, 0.0),
)


def carries_one_order(train: Train) -> bool:
    """Whether no gradient ever moves a state off order zero."""
    return all(e[0] != "dephase" for e in train.events)


def _rungs(duration: float, tissue: dict[str, torch.Tensor]):
    """What to simulate until it has settled: ``(playings, every)``, of which
    ``playings`` are recorded, each the last of ``every``.  ``duration`` of the
    train is in seconds."""
    times = [t.max() for k, t in tissue.items() if k.endswith("T1") and t.numel()]
    longest = 1e-3 * min(float(torch.stack(times).max()), 1e4) if times else 1.0
    few, many = PLAYINGS
    if few * duration >= 2 * longest:
        yield few, 1
    every = 1
    while 4 * every * many * duration <= 2 * longest:
        every *= 4
    yield many, every
    while duration > 0 and every * many * duration < MOST * longest:
        every *= 4
        yield many, every


def limit(s: torch.Tensor, d: torch.Tensor):
    """The limit of ``s (playings, rows, V)``, its derivatives from ``d
    (playings, rows, parameters, V)``, and how far the last two orders of
    the transform are apart, relative to the largest sample.

    The transform divides by differences that end up as round-off, so its
    order is the one that moves the answer least.  BlochSim chooses it for all
    voxels together; here every voxel and derivative has its own, which is
    more accurate.

    Beside every number goes a bound of the round-off in it.  The way back
    goes through the same divisions, so where they amplify round-off beyond
    what an order corrects, its gradients would be noise."""
    value, slope = _Best(s), _Best(d)
    if value.residual < SETTLED and slope.residual < SETTLED:  # arrived by itself
        return value.best, slope.best, value.residual
    before, now = torch.zeros_like(s), s
    dbefore, dnow = torch.zeros_like(d), d
    off = (ROUND * value.scale).expand(s.shape)
    doff = (ROUND * slope.scale).expand(d.shape)
    offbefore, doffbefore = torch.zeros_like(off), torch.zeros_like(doff)
    for column in range(1, s.shape[0]):
        step = now[1:] - now[:-1]
        # A term that has arrived already carries through unchanged.
        moving = step.abs() > 0
        inverse = torch.where(moving, step, 1.0).reciprocal()
        turned = torch.where(moving, -inverse.square(), 0.0)
        dstep = dnow[1:] - dnow[:-1]
        n = now.shape[0]
        now, before = before[1:n] + inverse, now
        dnow, dbefore = dbefore[1:n] + turned[:, :, None] * dstep, dnow
        with torch.no_grad():
            steep = turned.abs()
            more, dmore = off[1:] + off[:-1], doff[1:] + doff[:-1]
            bend = 2 * (steep * inverse.abs() * more)[:, :, None] * dstep.abs()
            off, offbefore = offbefore[1:n] + steep * more, off
            doff, doffbefore = doffbefore[1:n] + steep[:, :, None] * dmore + bend, doff
        if column % 2 == 0:
            value.offer(now[-1], off[-1])
            slope.offer(dnow[-1], doff[-1])
    return value.best, slope.best, max(value.residual, slope.residual)


class _Best:
    """The estimate that differed least from the one before it."""

    def __init__(self, playings: torch.Tensor) -> None:
        self.best = self.reached = playings[-1]
        tiny = torch.finfo(torch.float32).tiny
        self.scale = playings[-1].abs().amax(0).clamp_(min=tiny)
        self.moved = self._distance(playings[-2])
        self.blur = torch.full_like(self.scale, ROUND)
        # A mode that shrinks by 1 - e per playing has 1 / e of its last step
        # to go: an estimate further out than this is round-off.
        self.last, self.near = playings[-1], 1e3 * self.moved

    @torch.no_grad()  # it only decides
    def _distance(self, other: torch.Tensor, one=None) -> torch.Tensor:
        away = ((self.reached if one is None else one) - other).abs().amax(
            0
        ) / self.scale
        return torch.where(torch.isfinite(away), away, math.inf)

    def offer(self, estimate: torch.Tensor, off: torch.Tensor) -> None:
        moved = self._distance(estimate)
        # The same number twice says that the terms ran out, not that it is right.
        better = (moved < self.moved) & (moved > 0)
        # Of two that agree within their round-off, the first has less of it.
        blur = off.amax(0) / self.scale
        ahead = blur <= moved
        chosen = torch.where(ahead, estimate, self.reached)
        corrects = self._distance(chosen, self.last)
        better &= corrects <= self.near
        better &= corrects > torch.where(ahead, blur, self.blur)
        self.best = torch.where(better, chosen, self.best)
        self.moved = torch.where(better, moved, self.moved)
        says = blur < 1  # otherwise it is all round-off
        self.reached = torch.where(says, estimate, self.reached)
        self.blur = torch.where(says, blur, self.blur)

    @property
    def residual(self) -> float:
        if not self.moved.numel():
            return 0.0
        # Where next to nothing is left of a signal, that is round-off.
        floor = 1e-4 * self.scale.amax(-1, keepdim=True)
        left = self.moved * self.scale / self.scale.maximum(floor)
        return float(left.detach().max())


def _solve(A, B, dA, dB):
    """``A^-1 B`` and its derivatives, one for each entry of ``dA``.  Written
    out, since PyTorch's older versions do not differentiate a forward
    derivative of ``solve`` correctly."""
    X = torch.linalg.solve(A, B)
    return X, torch.linalg.solve(A, dB - dA @ X)


def _fixed(before, after, dbefore, dafter):
    """What a train records in its steady state, from the four starts'
    ``(4, 2, V)`` probes before it and ``(4, samples + 2, V)`` with it, and its
    derivatives from those of the probes, ``(4, ..., parameters, V)``."""

    def state(probes):
        flat, tipped = probes[:, -2], probes[:, -1]
        return torch.stack([flat.real, flat.imag, tipped.imag], -1)

    # ([parameters,] V, starts, ...): [x 1] @ map = [leaving | recorded].
    def front(x):
        return x.to(torch.complex128).movedim(0, -2)

    def answers(after):
        recorded = after[:, :-2].movedim(1, -1)
        return torch.cat([front(state(after)), front(recorded)], -1)

    entering, moved = front(state(before)), front(state(dbefore))
    rows = torch.cat([entering, torch.ones_like(entering[..., :1])], -1)
    drows = torch.cat([moved, torch.zeros_like(moved[..., :1])], -1)
    map_, dmap = _solve(rows, answers(after), drows, answers(dafter))
    turn, offset = map_[..., :3, :3], map_[..., 3:, :3]
    dturn, doffset = dmap[..., :3, :3], dmap[..., 3:, :3]
    away = torch.eye(3, dtype=turn.dtype, device=turn.device) - turn
    fixed, dfixed = _solve(away.mT, offset.mT, -dturn.mT, doffset.mT)
    read, dread = map_[..., :3, 3:], dmap[..., :3, 3:]
    out = fixed.mT @ read + map_[..., 3:, 3:]
    dout = dfixed.mT @ read + fixed.mT @ dread + dmap[..., 3:, 3:]
    return (
        out[..., 0, :].movedim(-1, 0).to(torch.complex64),
        dout[..., 0, :].movedim(-1, 0).to(torch.complex64),
    )


def probes(train: Train) -> list[tuple[Train, Train]]:
    """For each start: the state it is, and the train played from it."""
    out = []
    for flip, phase in STARTS:
        pair = []
        for body in ([], train.events):
            t = Train()
            t.leaves, t.shims, t.arrays = train.leaves, train.shims, train.arrays
            if flip:
                t.pulse(flip, phase)
            t.events += body
            pair.append(t.sample().pulse(0.5 * math.pi).sample())
        out.append(tuple(pair))
    return out


def steady(
    tables,
    duration: float,
    receiver: complex,
    tissue: dict[str, torch.Tensor],
    signal: torch.Tensor,
    *,
    room: int,
    basis: torch.Tensor | None = None,
    wrt: tuple[str, ...] = (),
    amplitude: torch.Tensor | None = None,
    chain: torch.Tensor | None = None,
    jacobian: torch.Tensor | None = None,
) -> tuple[int, int]:
    """``simulate``, of the last of infinitely many playings.  Returns what it
    took, as ``_rungs`` has it.

    ``tables(n, every)`` are those of ``n`` recorded playings, each the last of
    ``every``; ``duration`` is that of one, in seconds.  ``tables(0)`` is the
    list of probes of a train that carries one order, or None.
    """
    probed = tables(0)
    one = tables(1)
    places = 1 if one.profile is None else one.profile.shape[0]
    rows = PLAYINGS[-1] * one.samples if probed is None else 4 * (one.samples + 4)
    voxels = signal.shape[-1]
    if basis is not None and probed is None:  # the kernel projects each playing
        rows = PLAYINGS[-1] * basis.shape[1]
    # Room for each playing and for what the transform holds of it; whole
    # vectors for every thread.
    held = 8 * rows * (len(wrt) + 1) * (4 if probed is None else 1)
    whole = 16 * (torch.get_num_threads() if signal.device.type == "cpu" else 1)
    step = max(whole, room // held // whole * whole)
    took = PLAYINGS[0], 1
    for v in range(0, voxels, step):
        c = slice(v, min(v + step, voxels))
        some = {k: t[c] for k, t in tissue.items() if t is not None}

        def run(t: Tables, place: int, basis=None, some=some, c=c):
            if t.profile is not None:
                t = t.across_slice()[place]
            count = t.samples if basis is None else t.parts * basis.shape[1]
            shape = (count, some["T1"].shape[0])
            s = torch.empty(shape, dtype=signal.dtype, device=signal.device)
            d = torch.empty(
                (shape[0], len(wrt), shape[1]), dtype=s.dtype, device=s.device
            )
            if wrt:
                more = dict(wrt=wrt, chain=chain[:, c], jacobian=d)
                simulate(t, some, s, basis=basis, amplitude=amplitude[c], **more)
            else:
                simulate(t, some, s, basis=basis)
            return s, d

        total = dtotal = 0.0
        for place in range(places):
            if probed is None:
                rungs = _rungs(duration, some)
                s, d, rung = _extrapolated(tables, rungs, run, place, basis)
                took = max(took, rung, key=math.prod)
            else:
                s, d = _solved(probed, run, place, wrt, amplitude, c)
                s, d = _project(s * receiver, d * receiver, basis)
            total, dtotal = total + s, dtotal + d
        signal[:, c] = total / places
        if wrt:
            jacobian[..., c] = dtotal / places
    return took


def differentiable(
    tables, took: tuple[int, int], receiver: complex, run, names: int
) -> torch.Tensor:
    """What ``steady`` gives, ``(samples, 1 + names, V)``, as something PyTorch
    can go back through, from what that ``took``.  ``run`` simulates tables the
    same way.

    The way back through the transform is a cotangent for every playing, and
    one sweep back through all of them does the rest: as BlochSim, whose
    ``settled`` is differentiated so."""

    def split(t: Tables, place: int):
        # Double: the way back has the cubes of the differences' inverses.
        y = run(t if t.profile is None else t.across_slice()[place])
        y = y.to(torch.complex128)
        return y[:, 0], y[:, 1:]

    probed, one = tables(0), tables(1)
    places = 1 if one.profile is None else one.profile.shape[0]
    total = 0.0
    for place in range(places):
        if probed is None:
            s, d, _ = _extrapolated(tables, [took], split, place, None)
        else:
            unit = torch.ones((), dtype=torch.complex128)
            s, d = _solved(probed, split, place, range(names), unit, ...)
            s, d = s * receiver, d * receiver
        total = total + torch.cat([s[:, None], d], 1)
    return (total / places).to(torch.complex64)


def _project(s, d, basis):
    if basis is None:
        return s, d
    B = basis.to(s).conj()
    return torch.einsum("sr,...sv->...rv", B, s), torch.einsum(
        "sr,...skv->...rkv", B, d
    )


def _extrapolated(tables, rungs, run, place, basis):
    for playings, every in rungs:
        if basis is None:
            s, d = run(tables(playings, every), place)
            s = s.reshape(playings, -1, s.shape[-1])
            d = d.reshape(*s.shape[:2], *d.shape[1:])
        else:
            s, d = run(tables(playings, every), place, basis)
            shape = (basis.shape[1], playings)
            s = s.reshape(*shape, *s.shape[1:]).transpose(0, 1)
            d = d.reshape(*shape, *d.shape[1:]).transpose(0, 1)
        s, d, residual = limit(s, d)
        if residual < SETTLED:
            break
    return s, d, (playings, every)


def _solved(probed, run, place, wrt, amplitude, c):
    both = [[run(t, place) for t in pair] for pair in probed]
    before, after = (torch.stack([p[i][0] for p in both]) for i in (0, 1))
    dbefore, dafter = (torch.stack([p[i][1] for p in both]) for i in (0, 1))
    # The probes are of a unit amplitude; the derivatives carry their own,
    # which has to stay out of the solution (it takes real and imaginary parts).
    a = amplitude[c] if wrt else torch.ones((), dtype=before.dtype)
    some = a.abs() > 0
    back = torch.where(some, torch.where(some, a, 1.0).reciprocal(), 0.0)
    s, d = _fixed(before, after, dbefore * back, dafter * back)
    return s, d * a
