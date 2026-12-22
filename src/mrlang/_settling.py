"""The steady state of a train that is played over and over.

Ported from BlochSim, ``sequence/_settling.py`` and ``sequence/_fixed_point.py``.
A train maps the states it starts from affinely, ``x(n) = T x(n-1) + b``, so a
sample is ``s(n) = s + sum_j a_j lambda_j^n`` over its playings, whose limit is
determined by finitely many of them: Wynn's epsilon algorithm reads it off 5
playings, or 13.  A train without gradients has a state of three numbers, and
its steady state is solved for.

Derivatives follow the same arithmetic.  Here they are carried next to the
values instead of being recorded, and each place across a slice is settled on
its own: only then is there one ``T``.
"""

from __future__ import annotations

import math

import torch

from ._epg import Tables, Train, simulate

SETTLED = 1e-5  # what single precision leaves after the transform
PLAYINGS = (5, 13)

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


def limit(s: torch.Tensor, d: torch.Tensor):
    """The limit of ``s (playings, rows, V)``, its derivatives from ``d
    (playings, rows, parameters, V)``, and how far the last two orders of
    the transform are apart, relative to the largest sample.

    The transform divides by differences that end up as round-off, so its
    order is the one that moves the answer least.  BlochSim chooses it for all
    voxels together; here every voxel and derivative has its own, which is
    more accurate."""
    value, slope = _Best(s), _Best(d)
    if value.residual < SETTLED and slope.residual < SETTLED:  # arrived by itself
        return value.best, slope.best, value.residual
    before, now = torch.zeros_like(s), s
    dbefore, dnow = torch.zeros_like(d), d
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
        if column % 2 == 0:
            value.offer(now[-1])
            slope.offer(dnow[-1])
    return value.best, slope.best, max(value.residual, slope.residual)


class _Best:
    """The estimate that differed least from the one before it."""

    def __init__(self, playings: torch.Tensor) -> None:
        self.best = self.reached = playings[-1]
        tiny = torch.finfo(torch.float32).tiny
        self.scale = playings[-1].abs().amax(0).clamp_(min=tiny)
        self.moved = self._distance(playings[-2])
        # A mode that shrinks by 1 - e per playing has 1 / e of its last step
        # to go: an estimate further out than this is round-off.
        self.last, self.near = playings[-1], 1e3 * self.moved

    def _distance(self, other: torch.Tensor, one=None) -> torch.Tensor:
        away = ((self.reached if one is None else one) - other).abs().amax(
            0
        ) / self.scale
        return torch.where(torch.isfinite(away), away, math.inf)

    def offer(self, estimate: torch.Tensor) -> None:
        moved = self._distance(estimate)
        # The same number twice says that the terms ran out, not that it is right.
        better = (moved < self.moved) & (moved > 0)
        better &= self._distance(estimate, self.last) <= self.near
        self.best = torch.where(better, estimate, self.best)
        self.moved = torch.where(better, moved, self.moved)
        self.reached = estimate

    @property
    def residual(self) -> float:
        return float(self.moved.max()) if self.moved.numel() else 0.0


def _fixed(before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
    """What a train records in its steady state, from the four starts'
    ``(4, 2, V)`` probes before it and ``(4, samples + 2, V)`` with it."""

    def state(probes):
        flat, tipped = probes[:, -2], probes[:, -1]
        return torch.stack([flat.real, flat.imag, tipped.imag], -1)

    # (V, starts, ...): [x 1] @ map = [leaving | recorded].
    entering = state(before.to(torch.complex128)).movedim(1, 0)
    after = after.to(torch.complex128)
    leaving, recorded = state(after).movedim(1, 0), after[:, :-2].movedim(2, 0)
    rows = torch.cat([entering, torch.ones_like(entering[..., :1])], -1)
    answers = torch.cat([leaving.to(recorded.dtype), recorded], -1)
    resolved = torch.linalg.solve(rows.to(answers.dtype), answers)
    turn, offset = resolved[:, :3, :3], resolved[:, 3:, :3]
    away = torch.eye(3, dtype=turn.dtype, device=turn.device) - turn
    fixed = torch.linalg.solve(away.mT, offset.mT).mT
    out = fixed @ resolved[:, :3, 3:] + resolved[:, 3:, 3:]
    return out[:, 0].T.to(torch.complex64)


def probes(train: Train) -> list[tuple[Train, Train]]:
    """For each start: the state it is, and the train played from it."""
    out = []
    for flip, phase in STARTS:
        pair = []
        for body in ([], train.events):
            t = Train()
            if flip:
                t.pulse(flip, phase)
            t.events += body
            pair.append(t.sample().pulse(0.5 * math.pi).sample())
        out.append(tuple(pair))
    return out


def steady(
    tables,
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
) -> None:
    """``simulate``, of the last of infinitely many playings.

    ``tables(n)`` are those of ``n`` playings, all recorded; ``tables(0)`` is
    the list of probes of a train that carries one order, or None.
    """
    probed = tables(0)
    one = tables(1)
    places = 1 if one.profile is None else one.profile.shape[0]
    rows = PLAYINGS[-1] * one.samples if probed is None else 4 * (one.samples + 4)
    voxels = signal.shape[-1]
    # Room for each playing and, unless it is projected first, for what the
    # transform holds of it; whole vectors for every thread.
    held = 8 * rows * (len(wrt) + 1) * (4 if basis is None else 1)
    whole = 16 * (torch.get_num_threads() if signal.device.type == "cpu" else 1)
    step = max(whole, room // held // whole * whole)
    for v in range(0, voxels, step):
        c = slice(v, min(v + step, voxels))
        some = {k: t[c] for k, t in tissue.items() if t is not None}

        def run(t: Tables, place: int, some=some, c=c):
            if t.profile is not None:
                t = t.across_slice()[place]
            shape = (t.samples, some["T1"].shape[0])
            s = torch.empty(shape, dtype=signal.dtype, device=signal.device)
            d = torch.empty(
                (shape[0], len(wrt), shape[1]), dtype=s.dtype, device=s.device
            )
            if wrt:
                more = dict(wrt=wrt, chain=chain[:, c], jacobian=d)
                simulate(t, some, s, amplitude=amplitude[c], **more)
            else:
                simulate(t, some, s)
            return s, d

        total = dtotal = 0.0
        for place in range(places):
            if probed is None:
                s, d = _extrapolated(tables, run, place, basis)
            else:
                s, d = _solved(probed, run, place, wrt, amplitude, c)
                s, d = _project(s * receiver, d * receiver, basis)
            total, dtotal = total + s, dtotal + d
        signal[:, c] = total / places
        if wrt:
            jacobian[..., c] = dtotal / places


def _project(s, d, basis):
    if basis is None:
        return s, d
    B = basis.to(s).conj()
    return torch.einsum("sr,...sv->...rv", B, s), torch.einsum(
        "sr,...skv->...rkv", B, d
    )


def _extrapolated(tables, run, place, basis):
    for playings in PLAYINGS:
        s, d = run(tables(playings), place)
        s = s.reshape(playings, -1, s.shape[-1])
        d = d.reshape(*s.shape[:2], *d.shape[1:])
        s, d, residual = limit(*_project(s, d, basis))
        if residual < SETTLED:
            break
    return s, d


def _solved(probed, run, place, wrt, amplitude, c):
    both = [[run(t, place) for t in pair] for pair in probed]
    before, after = (torch.stack([p[i][0] for p in both]) for i in (0, 1))
    dbefore, dafter = (torch.stack([p[i][1] for p in both]) for i in (0, 1))
    if not wrt:
        return _fixed(before, after), after.new_zeros(after.shape[1] - 2, 0, 1)
    # The probes are of a unit amplitude; the derivatives carry their own,
    # which has to stay out of the solution (it takes real and imaginary parts).
    a = amplitude[c]
    some = a.abs() > 0
    back = torch.where(some, torch.where(some, a, 1.0).reciprocal(), 0.0)
    columns = []
    for k in range(len(wrt)):
        s, d = torch.func.jvp(
            _fixed, (before, after), (dbefore[:, :, k] * back, dafter[:, :, k] * back)
        )
        columns.append(d * a)
    return s, torch.stack(columns, 1)
