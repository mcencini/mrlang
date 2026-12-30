"""Opt-in timing of complete CPU least-squares solves on representative data."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from statistics import median, quantiles
from time import perf_counter_ns

import torch

from . import _layout, _stream
from ._least_squares import (
    LeastSquaresResult,
    _bindings,
    _check_bindings,
    _iterative,
    _reduction,
    _settings,
    _state_sizes,
    _validate,
    least_squares,
)
from ._linop import LinearOperator


@dataclass(frozen=True)
class Trial:
    method: str
    times_ns: tuple[int, ...]
    iterations: tuple[int, ...]
    relative_residuals: tuple[float, ...]
    rejection: str | None
    check: int = 5
    adjoint_iterations: tuple[int, ...] = ()
    adjoint_relative_residuals: tuple[float, ...] = ()

    @property
    def median_ns(self):
        return None if self.rejection else median(self.times_ns)


@dataclass(frozen=True)
class LeastSquaresPlan:
    """A pinned method for more data from the same fixed CPU encoding."""

    method: str
    reason: str
    trials: tuple[Trial, ...]
    tuning_ns: int
    baseline: Trial
    sample_indices: tuple[int, ...]
    damp: float
    tol: float
    iters: int
    check: int
    max_state_bytes: int | None
    implicit: bool
    threads: int
    budget: int | None
    _encoding: LinearOperator = field(repr=False)
    _versions: tuple = field(repr=False)
    _sources: tuple = field(repr=False, compare=False)

    @property
    def paired_savings_ns(self) -> tuple[int, ...]:
        """Baseline minus selected solve per round, empty on baseline failure."""
        if self.baseline.rejection is not None:
            return ()
        chosen = next(
            t for t in self.trials if (t.method, t.check) == (self.method, self.check)
        )
        return tuple(
            old - new
            for old, new in zip(self.baseline.times_ns, chosen.times_ns, strict=True)
        )

    def break_even(self, *, conservative: bool = False) -> int | None:
        """Estimated replays to recover tuning cost at median or lower-quartile savings.

        None means no positive estimate or no converged baseline. These are
        in-sample timing summaries, not bounds on future performance.
        """
        savings = self.paired_savings_ns
        if not savings:
            return None
        gain = (
            quantiles(savings, n=4, method="inclusive")[0]
            if conservative
            else median(savings)
        )
        return math.ceil(self.tuning_ns / gain) if gain > 0 else None

    def solve(self, b: torch.Tensor) -> LeastSquaresResult:
        """Use the selected method once. Refuse an unconverged result."""
        if (
            self.threads != torch.get_num_threads()
            or self.budget != _stream.given_budget()
        ):
            raise RuntimeError("retune after changing CPU threads or the memory budget")
        if _layout._written(self._encoding._factors()) != self._versions:
            raise RuntimeError("retune after changing the encoding weights")
        _check_bindings(self._encoding, self._sources)
        result = least_squares(
            self._encoding,
            b,
            method=self.method,
            implicit=self.implicit,
            damp=self.damp,
            tol=self.tol,
            iters=self.iters,
            check=self.check,
            max_state_bytes=self.max_state_bytes,
        )
        if not result.converged:
            raise RuntimeError(f"tuned {self.method} did not converge on new data")
        return result._replace(reason=self.reason)


def _exclude(a, b, damp, iters, cap, allow_normal, implicit):
    rejected = {}
    if not allow_normal or not damp:
        rejected["direct"] = rejected["cg"] = (
            "needs allow_normal=True and positive damping"
        )
    elif cap is not None:
        rejected["direct"] = "factor storage is not bounded by the state cap"
    elif _reduction(a, iters) is None:
        rejected["direct"] = "no eligible local reduction"
    image = math.prod(a.ishape) * b.element_size()
    sizes = _state_sizes(image, b.nbytes)
    if implicit:
        # The implicit VJP solves the adjoint problem with the same method.
        reverse = _state_sizes(b.nbytes, image)
        sizes = {k: max(size, reverse[k]) for k, size in sizes.items()}
    if cap is not None:
        for method, size in sizes.items():
            if size > cap:
                rejected.setdefault(method, f"needs {size} bytes of solver state")
        if len(rejected) == 4:
            raise MemoryError("no eligible solver fits max_state_bytes")
    baseline = "direct"
    if baseline in rejected:
        baseline, _ = _iterative(image, b.nbytes, sizes, allow_normal and damp > 0, cap)
    return rejected, baseline


def _pick(valid, baseline, baseline_check=5):
    base = next(
        (t for t in valid if t.method == baseline and t.check == baseline_check), None
    )
    if base is None:
        return (
            min(valid, key=lambda t: t.median_ns),
            "lowest median after structural choice failed",
        )

    # Isolated fast calls on a busy processor should not displace a sound plan.
    def wins(t):
        pairs = zip(t.times_ns, base.times_ns, strict=True)
        return 4 * sum(x < y for x, y in pairs) >= 3 * len(base.times_ns)

    faster = [t for t in valid if t.median_ns < base.median_ns and wins(t)]
    if not faster:
        return base, "kept structural choice after paired CPU trials"
    return (
        min(faster, key=lambda t: t.median_ns),
        "lower median and faster in at least 75% of paired CPU trials",
    )


def _sample(a, b, options):
    result = least_squares(a, b, **options)
    if not result.initial_normal_residual:
        raise ValueError("stationary data cannot calibrate a solve")
    relative = result.normal_residual / result.initial_normal_residual
    if not result.converged or not math.isfinite(relative) or relative > options["tol"]:
        raise FloatingPointError(f"relative normal residual {relative:g} failed")
    return result.iterations, relative


def tune_least_squares(
    a,
    b,
    *,
    damp=0.0,
    tol=1e-5,
    iters=100,
    check=5,
    allow_normal=False,
    max_state_bytes=None,
    rounds=5,
    cotangent=None,
):
    """Time complete solves once for repeated fixed-encoding CPU acquisitions.

    One warmup then 3 to 31 shuffled rounds. Every solve must converge
    on the representative data. Pass a list or tuple of up to rounds
    acquisitions to cycle through them in order, one per timed round.
    The first also supplies the warmup. Each method sees the same data
    in a round. Supply one cotangent for all or a matching sequence.
    With check="auto", also time alternative
    residual check intervals based on the warmup iteration count.
    Supply a representative image cotangent to measure both solves for
    implicit data gradients. This requires positive damping, a local,
    Cartesian or direct NUFFT encoding and allow_normal=False. Inputs must be
    untracked. Replay accepts tracked data only with this option. Keep A
    fixed and use plan.solve(new_data) under the same thread and memory
    settings. The cap covers solver vectors, excluding operator workspace.
    """
    if not isinstance(rounds, int) or isinstance(rounds, bool) or not 3 <= rounds <= 31:
        raise ValueError("need 3 to 31 timing rounds")
    start = perf_counter_ns()
    data = tuple(b) if isinstance(b, tuple | list) else (b,)
    if not 1 <= len(data) <= rounds:
        raise ValueError("need between one and rounds representative acquisitions")
    for sample in data:
        _validate(a, sample, False)
    b = data[0]
    indices = tuple(i % len(data) for i in range(rounds))
    adaptive = isinstance(check, str) and check == "auto"
    if adaptive:
        check = 5
    implicit = cotangent is not None
    _settings(damp, tol, iters, check, max_state_bytes, allow_normal, implicit)
    if implicit:
        if allow_normal:
            raise ValueError("cotangent requires allow_normal=False")
        _validate(a, b, True)
        if isinstance(cotangent, tuple | list):
            gradients = tuple(cotangent)
            if len(gradients) != len(data):
                raise ValueError("need one cotangent per representative acquisition")
        else:
            gradients = (cotangent,) * len(data)
        for gradient in gradients:
            _validate(a.H, gradient, False)
    bindings = _bindings(a)
    versions = _layout._written(a._factors())
    if versions is None:
        raise ValueError("tuning requires fixed weights with version counters")
    rejected, baseline = _exclude(
        a, b, damp, iters, max_state_bytes, allow_normal, implicit
    )
    methods = ("lsmr", "lsqr", "cg", "direct")
    samples = {(name, check): [] for name in methods}
    rejected = {(name, check): reason for name, reason in rejected.items()}
    rng = random.Random(259)
    for turn in range(rounds + 1):
        index = indices[turn - 1] if turn else 0
        pending = rng.sample(list(samples), len(samples))
        for key in pending:
            method, interval = key
            if key in rejected:
                continue
            options = dict(
                method=method,
                damp=damp,
                tol=tol,
                iters=iters,
                check=interval,
                max_state_bytes=max_state_bytes,
            )
            phase = "primal"
            before = perf_counter_ns()
            try:
                steps, relative = _sample(a, data[index], options)
                reverse = None
                if implicit:
                    phase = "adjoint"
                    reverse = _sample(a.H, gradients[index], options)
            except FloatingPointError as error:
                rejected[key] = f"{phase} on sample {index}: {error}"
                continue
            elapsed = perf_counter_ns() - before
            if turn:
                samples[key].append((elapsed, steps, relative, reverse))
            elif adaptive and interval == check and method != "direct":
                # CG checks its cheap recursive estimate. Each LSQR/LSMR
                # check costs another forward and adjoint, so try fewer
                # checks for long solves and earlier ones for short solves.
                if reverse is not None:
                    steps = max(steps, reverse[0])
                alternative = None
                if method == "cg" or steps <= check:
                    alternative = 1
                elif steps > 2 * check:
                    alternative = 2 * check
                if alternative is not None:
                    extra = (method, alternative)
                    samples[extra] = []
                    pending.append(extra)  # warm up before timed rounds
    trials = tuple(
        Trial(
            name,
            tuple(row[0] for row in rows),
            tuple(row[1] for row in rows),
            tuple(row[2] for row in rows),
            rejected.get((name, interval)),
            interval,
            tuple(adj[0] for *_, adj in rows if adj is not None),
            tuple(adj[1] for *_, adj in rows if adj is not None),
        )
        for (name, interval), rows in samples.items()
    )
    valid = [t for t in trials if t.rejection is None]
    if not valid:
        raise RuntimeError(f"no converged least-squares method: {rejected}")
    if _layout._written(a._factors()) != versions:
        raise RuntimeError("encoding weights changed during tuning")
    _check_bindings(a, bindings)
    best, reason = _pick(valid, baseline, check)
    structural = next(t for t in trials if t.method == baseline and t.check == check)
    return LeastSquaresPlan(
        best.method,
        reason,
        trials,
        perf_counter_ns() - start,
        structural,
        indices,
        damp,
        tol,
        iters,
        best.check,
        max_state_bytes,
        implicit,
        torch.get_num_threads(),
        _stream.given_budget(),
        a,
        versions,
        bindings,
    )
