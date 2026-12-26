"""Tuning the numbers of a sequence block against a simulation of it.

A block (a flip angle, an echo time, a spoiler's moment, a whole train of
refocusing angles) is tuned inside the sequence it belongs to: the caller's
``score`` simulates the sequence, usually in the steady state of a TR that
repeats forever (``mr.EPGSequence(train, repetitions="auto")``), and returns
what to raise.  The descent is the shared optimizer, ``mr.adam``; this file
only gives it the loss: the score, the limits as barriers, and the unknowns
as fractions of their ranges so that an angle in radians and a time in
seconds take steps of one size.  Unknowns that are whole numbers (how many
echoes) are searched by ``mr.compass``, with one descent over the others at
every point it tries.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import torch


class Tuned(NamedTuple):
    """What :func:`tune` returns."""

    #: The tuned numbers, by name, each of the shape it was given in.
    values: dict[str, torch.Tensor]
    #: The score at them, and at the start.
    score: float
    before: float
    #: Whether they score higher than the start.  If not, they are the start.
    improved: bool
    #: Whether they are within every limit.  False only if the start was not
    #: and no iterate was.
    feasible: bool
    #: Each limit at them, as the caller's fraction: 1 is the limit.
    limits: dict[str, float]
    #: Steps of the descent that were run, over all starts.
    steps: int
    #: Which start led to them: 0 is the one given.
    start: int = 0
    #: How many settings of the whole numbers were tried.
    tried: int = 1


def tune(
    score: Callable,
    start: Mapping[str, object],
    bounds: Mapping[str, tuple],
    *,
    limits: Mapping[str, Callable] | None = None,
    iters: int = 200,
    step: float = 0.02,
    barrier: float = 0.02,
    limit_weight: float = 0.1,
    loosen: float = 1e-3,
    starts: int = 1,
    patience: int = 0,
    tol: float = 1e-5,
    whole: Sequence[str] = (),
    tries: int = 64,
) -> Tuned:
    """Raise ``score`` by the numbers in ``start``, within ``bounds`` and
    ``limits``.

    Parameters
    ----------
    score : function of a dict of tensors, returning one real number
        What to raise, differentiable by PyTorch: a signal, a contrast, a
        signal per square root of time.  It is called with the numbers by
        name, as double-precision tensors of the shapes given in ``start``.
    start : dict
        The numbers to tune and where to start: floats or tensors.
    bounds : dict of ``(low, high)``
        The range of each, as numbers or tensors that broadcast over it.
        Every tuned number needs one; the result never leaves it.
    limits : dict of functions of the same dict
        What must stay at or under 1, as a fraction of its limit: a pulse's
        power over what the scanner allows, a minimum time over the time
        given.  Each returns a number or a tensor of them.
    iters, step
        Steps of the descent (Adam), and the size of one as a fraction of
        each number's range.
    barrier, limit_weight
        The limits enter the loss as leaky log barriers (as in
        :func:`refine`): from ``1 - barrier`` on a limit costs a straight
        line, and ``limit_weight`` weighs the barriers against the score
        relative to its size at the start.
    starts : int
        The descent finds the optimum nearest to where it starts.  With
        ``starts`` above 1 it is run again from that many points less one,
        spread evenly over the bounds (a Sobol sequence, the same on every
        call), and the best result is kept: for scores with several optima,
        such as the phase increment of RF spoiling.
    patience, tol
        With ``patience`` above 0 a descent ends once its best score has not
        risen by more than ``tol`` of the score's size in that many steps.
    whole : names
        The numbers in ``start`` that are whole: how many echoes, how many
        pulses before the first one that is read.  The score gets them as
        integer tensors (``int(p["echoes"])`` for one), their bounds are both
        allowed, and no gradient is asked of them.  They are searched by
        :func:`mrlang.compass`; at every setting it tries, the other numbers
        are tuned by a descent that starts from the best ones so far.
    tries : int
        The most settings of the whole numbers that are tried.  If their
        bounds hold no more than that, all are tried and the result is the
        best of them; otherwise the search ends where moving one whole
        number by one does not help.

    Returns
    -------
    Tuned
        The best numbers seen that hold every limit: never worse than a start
        that holds them.

    Examples
    --------
    The flip angle of a spoiled gradient echo in its steady state:

    >>> def score(p):
    ...     tr = mr.Train().pulse(p["flip"]).wait(2e-3).sample().wait(8e-3).spoil()
    ...     return mr.EPGSequence(tr, repetitions="auto")(T1, T2).abs().sum()
    >>> best = mr.design.tune(score, {"flip": 0.5}, {"flip": (0.0, 1.5)})
    >>> best.values["flip"]                    # the Ernst angle
    """
    from ._adam import adam
    from ._compass import compass
    from .design import _barrier
    from .priors import Box

    names = list(start)
    missing = [name for name in names if name not in bounds]
    if missing:
        raise ValueError(f"no bounds for {', '.join(missing)}")
    if not names:
        raise ValueError("nothing to tune")
    if not (iters >= 1 and 0.0 < step < 1.0 and 0.0 < barrier < 1.0):
        raise ValueError("iters is at least 1; step and barrier lie in (0, 1)")
    if starts < 1 or patience < 0:
        raise ValueError("starts is at least 1 and patience not negative")
    limits = dict(limits or {})
    whole = [whole] if isinstance(whole, str) else list(whole)
    unknown = [name for name in whole if name not in names]
    if unknown:
        raise ValueError(f"{', '.join(unknown)} is not among the numbers to tune")
    # The whole numbers, all in one flat list for the search.
    counted, counts, fewest, most = [], [], [], []
    for name in whole:
        value = torch.as_tensor(start[name], dtype=torch.float64)
        low, high = (
            torch.as_tensor(b, dtype=torch.float64).expand_as(value)
            for b in bounds[name]
        )
        if any(bool((v != v.round()).any()) for v in (value, low, high)):
            raise ValueError(f"{name} and its bounds are whole numbers")
        if not bool(((value >= low) & (value <= high)).all()):
            raise ValueError(f"{name} starts outside of its bounds")
        counted.append((name, value.shape, value.numel()))
        counts += [int(v) for v in value.reshape(-1)]
        fewest += [int(v) for v in low.reshape(-1)]
        most += [int(v) for v in high.reshape(-1)]
    names = [name for name in names if name not in whole]

    first, lows, spans = [], [], []
    for name in names:
        value = torch.as_tensor(start[name], dtype=torch.float64).detach().clone()
        low, high = (
            torch.as_tensor(b, dtype=torch.float64).expand_as(value).clone()
            for b in bounds[name]
        )
        if not bool((high > low).all()):
            raise ValueError(
                f"the bounds of {name} are (low, high) with high above low"
            )
        if not bool(((value >= low) & (value <= high)).all()):
            raise ValueError(f"{name} starts outside of its bounds")
        first.append((value - low) / (high - low))
        lows.append(low)
        spans.append(high - low)

    def numbers(fractions, setting=None) -> dict[str, torch.Tensor]:
        values = {
            name: low + span * u
            for name, low, span, u in zip(names, lows, spans, fractions, strict=True)
        }
        at = 0
        for name, shape, size in counted:
            piece = (counts if setting is None else setting)[at : at + size]
            values[name] = torch.tensor(piece, dtype=torch.int64).reshape(shape)
            at += size
        return {name: values[name] for name in start}

    def measured(values) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        reached = torch.as_tensor(score(values))
        if reached.dim() or reached.is_complex():
            raise ValueError("the score is one real number")
        held = {
            name: torch.as_tensor(limit(values), dtype=torch.float64).reshape(-1)
            for name, limit in limits.items()
        }
        return reached.to(torch.float64), held

    def within(held) -> bool:
        return all(float(h.detach().max()) <= 1.0 for h in held.values())

    with torch.no_grad():
        reached, held = measured(numbers(first))
    before, size = float(reached), max(abs(float(reached)), 1e-30)
    seen: dict = {"steps": 0}

    def descend(setting, points) -> dict:
        """The best of the descents from ``points`` at one setting of the
        whole numbers, and of the first point itself."""
        with torch.no_grad():
            reached, held = measured(numbers(points[0], setting))
        best = {
            "score": float(reached) if within(held) else -float("inf"),
            "fractions": [u.clone() for u in points[0]],
            "feasible": within(held),
            "start": 0,
            "setting": setting,
        }

        def loss(fractions):
            reached, held = measured(numbers(fractions, setting))
            seen["now"] = (float(reached.detach()), within(held))
            # The barriers weigh less from step to step, as on the path of an
            # interior-point method, so the iterates end against the limits
            # that bind instead of at a distance the weight decides.
            weight = limit_weight * loosen ** (seen["step"] / max(int(iters) - 1, 1))
            seen["step"] += 1
            value = -reached / size
            for h in held.values():
                value = value + weight * _barrier(h, barrier).mean()
            return value

        def keep_best(step_, fractions, __):
            reached, feasible = seen["now"]
            if feasible and reached > best["score"]:
                best["score"], best["feasible"] = reached, True
                best["fractions"] = [u.detach().clone() for u in fractions]
                best["start"] = seen["start"]
            if feasible and reached > seen["risen"] + tol * size:
                seen["risen"], seen["at"] = reached, step_
            return bool(patience) and step_ - seen["at"] >= patience

        for index, point in enumerate(points if names else []):
            seen.update(step=0, start=index, risen=-float("inf"), at=0)
            adam(
                loss,
                point,
                iters=int(iters),
                step=float(step),
                prior=[Box(0.0, 1.0)] * len(names),
                monitor=keep_best,
            )
            seen["steps"] += seen["step"]
        return best

    # The given start, then points spread evenly over the bounds.
    points = [first]
    if starts > 1 and names:
        sizes = [u.numel() for u in first]
        engine = torch.quasirandom.SobolEngine(sum(sizes), scramble=False)
        engine.fast_forward(1)  # its first point is the corner at zero
        for row in engine.draw(starts - 1, dtype=torch.float64):
            pieces = row.split(sizes)
            points.append(
                [p.reshape(u.shape) for p, u in zip(pieces, first, strict=True)]
            )
    best, tried = descend(counts, points), 1
    if counts:
        # Every other setting of the whole numbers starts its descent from
        # the best numbers found so far.
        runs = {tuple(counts): best}

        def cost(setting):
            leader = max(runs.values(), key=lambda run: run["score"])
            runs[setting] = descend(list(setting), [leader["fractions"]])
            return -runs[setting]["score"]

        found = compass(cost, counts, fewest, most, evaluations=int(tries))
        best, tried = runs[found.point], found.evaluations

    chosen = numbers(best["fractions"], best["setting"])
    values = {name: v.detach() for name, v in chosen.items()}
    with torch.no_grad():
        reached, held = measured(values)
    return Tuned(
        values,
        float(reached),
        before,
        bool(best["feasible"] and float(reached) > before),
        bool(best["feasible"]),
        {name: float(h.max()) for name, h in held.items()},
        int(seen["steps"]),
        int(best["start"]),
        int(tried),
    )
