"""Ready-made scores for :func:`mrlang.design.tune`.

A score is what ``tune`` raises: a function of the tuned numbers that
simulates the sequence and returns one number.  The common ones are written
here once, so that the caller only describes the sequence: the signal of some
tissues, and the contrast between two.  Both simulate with
``mr.EPGSequence``, the simulation the rest of mrlang uses; nothing of it is
repeated here.  A score written by hand is used by ``tune`` in the same way.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:  # the simulation imports mr.design: it is read when used
    from ._epg import Train
    from ._sequences import EPGSequence

_COMBINED = ("mean", "rss", "min")


def _simulated(made, states) -> EPGSequence:
    """What the caller's function made, as a sequence to simulate."""
    from ._epg import Train
    from ._sequences import EPGSequence

    if isinstance(made, EPGSequence):
        return made
    if isinstance(made, Train):
        return EPGSequence(made, states=states, repetitions="auto")
    raise TypeError(
        f"the sequence function returns a mr.Train or a mr.EPGSequence, "
        f"not {type(made).__name__}"
    )


def train_duration(train: Train) -> torch.Tensor:
    """How long one playing of a train lasts, in seconds, with a gradient by
    the waits that were given as tensors requiring one.  (``Train.duration``
    is the same number as a float.)"""
    total = torch.zeros((), dtype=torch.float64)
    for event in train.events:
        if event[0] == "wait":
            total = total + (event[1] if event[2] is None else train.leaves[event[2]])
    return total


def _combine(heights: torch.Tensor, how: str) -> torch.Tensor:
    """One number per tissue from ``(samples, tissues)``."""
    if how == "mean":
        return heights.mean(dim=0)
    if how == "rss":
        return heights.pow(2).sum(dim=0).sqrt()
    return heights.min(dim=0).values


def _tissue(value, name: str) -> torch.Tensor:
    value = torch.as_tensor(value)
    if value.ndim > 1:
        raise ValueError(f"{name} is one number or one per tissue")
    return value.reshape(-1)


def _score(sequence, T1, T2, per_time, combine, states, tissue, reduce) -> Callable:
    if not callable(sequence):
        raise TypeError("the sequence is a function of the tuned numbers")
    if combine not in _COMBINED:
        raise ValueError(f"combine is one of {_COMBINED}, not {combine!r}")
    T1, T2 = _tissue(T1, "T1"), _tissue(T2, "T2")
    T1, T2 = torch.broadcast_tensors(T1, T2)

    def score(numbers):
        simulated = _simulated(sequence(numbers), states)
        samples = simulated(T1, T2, **tissue)
        value = reduce(samples.reshape(samples.shape[0], -1))
        if per_time:
            value = value / train_duration(simulated.train()).sqrt()
        return value

    return score


def signal_score(
    sequence: Callable,
    T1,
    T2,
    *,
    per_time: bool = False,
    combine: str = "mean",
    states: int | str = 10,
    **tissue,
) -> Callable:
    """A score for :func:`tune`: the signal a sequence gives.

    Parameters
    ----------
    sequence : function of the tuned numbers
        It makes the sequence from them (the dict ``tune`` hands to a score):
        a ``mr.Train``, which is then played forever and read in its steady
        state (``mr.EPGSequence(train, repetitions="auto")``), or a
        ``mr.EPGSequence``, which is simulated as it was made.
    T1, T2 : ms
        The tissue, one number each or one per tissue.
    per_time : bool
        Divide by the square root of the time one playing of the train
        takes: the signal-to-noise ratio a given scan time buys.
    combine : "mean", "rss" or "min"
        How the samples of the train become one number: their mean
        magnitude, the root of the sum of their squares (what a matched
        combination of the echoes sees), or the weakest of them.  Tissues
        are averaged afterwards.
    states
        Of the ``mr.EPGSequence`` made from a train.
    tissue
        Other properties, as ``mr.EPGSequence`` takes them: ``B1``, ``M0``.

    Returns
    -------
    function
        ``score(numbers)``, to give to :func:`tune`.
    """

    def reduce(samples):
        return _combine(samples.abs(), combine).mean()

    return _score(sequence, T1, T2, per_time, combine, states, tissue, reduce)


def contrast_score(
    sequence: Callable,
    T1,
    T2,
    *,
    per_time: bool = False,
    combine: str = "rss",
    magnitude: bool = False,
    states: int | str = 10,
    **tissue,
) -> Callable:
    """A score for :func:`tune`: how far apart the signals of two tissues are.

    ``T1`` and ``T2`` name the two tissues, in ms (one of them may be a
    single number, shared by both).  The difference is taken sample by
    sample, between the complex signals, or between their magnitudes with
    ``magnitude=True`` (what a magnitude image shows: an inverted tissue then
    does not differ from one of the same height).  The other parameters are
    those of :func:`signal_score`; the samples are combined by the root of
    the sum of squares unless ``combine`` says otherwise.
    """
    if torch.broadcast_shapes(_tissue(T1, "T1").shape, _tissue(T2, "T2").shape) != (2,):
        raise ValueError("a contrast is between two tissues: give two T1 or two T2")

    def reduce(samples):
        if magnitude:
            apart = (samples[:, 0].abs() - samples[:, 1].abs()).abs()
        else:
            apart = (samples[:, 0] - samples[:, 1]).abs()
        return _combine(apart[:, None], combine)[0]

    return _score(sequence, T1, T2, per_time, combine, states, tissue, reduce)
