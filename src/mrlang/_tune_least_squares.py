"""Opt-in timing of complete CPU least-squares solves on representative data."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from statistics import median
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
    damp: float
    tol: float
    iters: int
    check: int
    max_state_bytes: int | None
    threads: int
    budget: int | None
    _encoding: LinearOperator = field(repr=False)
    _versions: tuple = field(repr=False)
    _sources: tuple = field(repr=False, compare=False)

    def solve(self, b: torch.Tensor) -> LeastSquaresResult:
        """Use the selected method once. Refuse an unconverged result."""
        if (
            self.threads != torch.get_num_threads()
            or self.budget != _stream.given_budget()
        ):
            raise RuntimeError("retune after changing CPU threads or the memory budget")
        _check_bindings(self._encoding, self._sources)
        if _layout._written(self._encoding._factors()) != self._versions:
            raise RuntimeError("retune after changing the encoding weights")
        result = least_squares(
            self._encoding,
            b,
            method=self.method,
            damp=self.damp,
            tol=self.tol,
            iters=self.iters,
            check=self.check,
            max_state_bytes=self.max_state_bytes,
        )
        if not result.converged:
            raise RuntimeError(f"tuned {self.method} did not converge on new data")
        return result._replace(reason=self.reason)


def _exclude(a, b, damp, iters, cap, allow_normal):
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
):
    """Time complete solves once for repeated fixed-encoding CPU acquisitions.

    One warmup then 3 to 31 shuffled rounds. Every solve must converge
    on the representative data. With check="auto", also time alternative
    residual check intervals based on the warmup iteration count.
    Normal equations require allow_normal=True
    and positive damping. No gradients or automatic global cache. Keep A
    fixed and use plan.solve(new_data) under the same thread and memory
    settings. The cap covers solver vectors, excluding operator workspace.
    """
    if not isinstance(rounds, int) or isinstance(rounds, bool) or not 3 <= rounds <= 31:
        raise ValueError("need 3 to 31 timing rounds")
    start = perf_counter_ns()
    _validate(a, b, False)
    adaptive = isinstance(check, str) and check == "auto"
    if adaptive:
        check = 5
    _settings(damp, tol, iters, check, max_state_bytes, allow_normal, False)
    bindings = _bindings(a)
    versions = _layout._written(a._factors())
    if versions is None:
        raise ValueError("tuning requires fixed weights with version counters")
    rejected, baseline = _exclude(a, b, damp, iters, max_state_bytes, allow_normal)
    methods = ("lsmr", "lsqr", "cg", "direct")
    samples = {(name, check): [] for name in methods}
    rejected = {(name, check): reason for name, reason in rejected.items()}
    rng = random.Random(259)
    for turn in range(rounds + 1):
        pending = rng.sample(list(samples), len(samples))
        for key in pending:
            method, interval = key
            if key in rejected:
                continue
            before = perf_counter_ns()
            try:
                result = least_squares(
                    a,
                    b,
                    method=method,
                    damp=damp,
                    tol=tol,
                    iters=iters,
                    check=interval,
                    max_state_bytes=max_state_bytes,
                )
            except FloatingPointError as error:
                rejected[key] = str(error)
                continue
            elapsed = perf_counter_ns() - before
            if not result.initial_normal_residual:
                raise ValueError("stationary data cannot calibrate a solve")
            relative = result.normal_residual / result.initial_normal_residual
            if not result.converged or not math.isfinite(relative) or relative > tol:
                rejected[key] = f"relative normal residual {relative:g} exceeds {tol:g}"
            elif turn:
                samples[key].append((elapsed, result.iterations, relative))
            elif adaptive and interval == check and method != "direct":
                # CG checks its cheap recursive estimate. Each LSQR/LSMR
                # check costs another forward and adjoint, so try fewer
                # checks for long solves and earlier ones for short solves.
                alternative = None
                if method == "cg" or result.iterations <= check:
                    alternative = 1
                elif result.iterations > 2 * check:
                    alternative = 2 * check
                if alternative is not None:
                    extra = (method, alternative)
                    samples[extra] = []
                    pending.append(extra)  # warm up before timed rounds
            del result  # release the image before allocating the next candidate
    trials = tuple(
        Trial(
            name,
            tuple(t for t, _, _ in rows),
            tuple(i for _, i, _ in rows),
            tuple(r for _, _, r in rows),
            rejected.get((name, interval)),
            interval,
        )
        for (name, interval), rows in samples.items()
    )
    valid = [t for t in trials if t.rejection is None]
    if not valid:
        raise RuntimeError(f"no converged least-squares method: {rejected}")
    _check_bindings(a, bindings)
    if _layout._written(a._factors()) != versions:
        raise RuntimeError("encoding weights changed during tuning")
    best, reason = _pick(valid, baseline, check)
    return LeastSquaresPlan(
        best.method,
        reason,
        trials,
        perf_counter_ns() - start,
        damp,
        tol,
        iters,
        best.check,
        max_state_bytes,
        torch.get_num_threads(),
        _stream.given_budget(),
        a,
        versions,
        bindings,
    )
