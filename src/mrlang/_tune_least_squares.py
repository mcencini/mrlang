"""Opt-in timing of complete least-squares solves on representative data, on the machine
and the device that will run them."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from statistics import median, quantiles

import torch

from . import _call, _layout, _least_squares, _mix_solve, _shifted, _stream
from ._least_squares import (
    LeastSquaresResult,
    _bindings,
    _check_bindings,
    _reduction,
    _settings,
    _sources,
    _validate,
    least_squares,
)
from ._linop import FFT, LinearOperator, Mix, _Adjoint
from ._nufft import NUFFT, _digest


def _versions(a):
    # A broadcast mask may acquire an expanded weights tensor on first
    # use. Its initial version is zero. Retain the compact source version
    # and keep rejecting writes to either tensor, without expanding here.
    versions = []
    for factor in a._factors():
        counts = _layout._written((factor,))
        if counts is None:
            return None
        op = factor.op if type(factor) is _Adjoint else factor
        if "_spread" in vars(op) and "weights" not in vars(op):
            # _written puts the compact tensor last, after ordinary fields.
            counts = (*counts[:-1], 0, counts[-1])
        versions.append(counts)
    return tuple(versions)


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
    #: On a card, the most memory a solve took beside the encoding and the data.
    peak_bytes: int | None = None

    @property
    def median_ns(self):
        return None if self.rejection else median(self.times_ns)


@dataclass(frozen=True)
class LeastSquaresPolicy:
    """A pinned method for more data from the same fixed encoding."""

    method: str
    reason: str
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

    def _check(self):
        if (
            self.threads != torch.get_num_threads()
            or self.budget != _stream.given_budget()
        ):
            raise RuntimeError("retune after changing CPU threads or the memory budget")
        if _versions(self._encoding) != self._versions:
            raise RuntimeError("retune after changing the encoding weights")
        _check_bindings(self._encoding, self._sources)

    def export(self) -> dict:
        """JSON-safe numerical choices for the same fixed encoding and device."""
        self._check()
        signature = _signature(self._encoding)
        self._check()
        return dict(
            version=1,
            encoding=signature,
            **{name: getattr(self, name) for name in _OPTIONS},
        )

    def solve(self, b: torch.Tensor) -> LeastSquaresResult:
        """Use the selected method once. Refuse an unconverged result."""
        self._check()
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


@dataclass(frozen=True)
class LeastSquaresPlan(LeastSquaresPolicy):
    """A measured policy with the local calibration results."""

    trials: tuple[Trial, ...]
    tuning_ns: int
    baseline: Trial
    sample_indices: tuple[int, ...]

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

    def break_even_batches(self) -> int | None:
        """Whole repetitions of sample_indices to recover calibration cost.

        Charge every paired time, including slow acquisitions. Return None
        without a converged baseline or positive total savings.
        """
        gain = sum(self.paired_savings_ns)
        return (self.tuning_ns + gain - 1) // gain if gain > 0 else None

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


_OPTIONS = (
    "method",
    "damp",
    "tol",
    "iters",
    "check",
    "max_state_bytes",
    "implicit",
    "threads",
    "budget",
)


def _device(a):
    return next(iter(_shifted.devices(a)), torch.device("cpu"))


def _place(device):
    # Times of one card say little about another.
    if device.type == "cuda":
        return f"cuda {torch.cuda.get_device_name(device)}"
    return device.type


def _signature(a):
    # Use compact sources, never materialize a broadcast coil or sample map.
    factors = []
    for f in a._factors():
        adjoint = type(f) is _Adjoint
        op = f.op if adjoint else f
        item = [type(op).__name__, adjoint, f.ishape, f.oshape]
        if type(op) is FFT:
            item.extend([op.axes, op.centered])
        elif type(op) is Mix:
            item.append(op.axis)
            if op.packed:
                item.append("packed")
        elif type(op) is NUFFT:
            item.extend(
                [
                    op.adjoint,
                    op.spatial,
                    op.tolerance,
                    op.upsampling,
                    op.max_batch,
                    op.low_memory,
                    op.weights is not None,
                ]
            )
        factors.append(item)
    sources = []
    for w in _sources(a):
        shape, dtype, digest = _digest(w.resolve_neg())
        sources.append([shape, dtype, digest.hex()])
    return json.dumps(
        [_place(_device(a)), "complex64", factors, sources], allow_nan=False
    )


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def load_least_squares_plan(a, policy) -> LeastSquaresPolicy:
    """Bind an exported solver policy to an equivalent encoding without timing."""
    if not isinstance(a, LinearOperator):
        raise TypeError("expected a linear encoding")
    if (
        not isinstance(policy, dict)
        or set(policy) != {"version", "encoding", *_OPTIONS}
        or not _integer(policy["version"])
        or policy["version"] != 1
    ):
        raise ValueError("unknown least-squares policy version or fields")
    method, implicit = policy["method"], policy["implicit"]
    if method not in ("lsqr", "lsmr", "cg", "direct") or not isinstance(implicit, bool):
        raise ValueError("invalid pinned method or derivative mode")
    if not _integer(policy["threads"]) or (
        policy["budget"] is not None and not _integer(policy["budget"])
    ):
        raise ValueError("invalid CPU settings")
    damp, iters, cap = policy["damp"], policy["iters"], policy["max_state_bytes"]
    _settings(damp, policy["tol"], iters, policy["check"], cap, True, implicit)
    # Shape-only probe for the existing validation and admission rules.
    b = torch.empty((), device=_device(a), dtype=torch.complex64).expand(a.oshape)
    _validate(a, b, implicit, _shifted.KINDS)
    versions = _versions(a)
    if versions is None:
        raise ValueError("replay requires fixed weights with version counters")
    plan = LeastSquaresPolicy(
        **{name: policy[name] for name in _OPTIONS},
        reason="loaded pinned method",
        _encoding=a,
        _versions=versions,
        _sources=_bindings(a),
    )
    plan._check()
    if _signature(a) != policy["encoding"]:
        raise ValueError("encoding differs from exported policy")
    problem = _problem(a, b, damp, iters, cap, method in ("cg", "direct"), implicit)
    refused, _ = _call.extension().solver_admit(problem)
    refused = dict(zip(("lsmr", "lsqr", "cg", "direct"), refused, strict=True))
    if refused[method]:
        raise ValueError(f"ineligible {method}: {refused[method]}")
    plan._check()
    return plan


def _problem(a, b, damp, iters, cap, allow_normal, implicit):
    """What the choice in C++ (runtime/common/choice.h) sees of the problem."""
    normal = allow_normal and damp > 0
    direct = None
    if normal and cap is None and _reduction(a, iters) is None:
        direct = "no eligible local reduction"
    image = math.prod(a.ishape) * b.element_size()
    card = _mix_solve._on_card(b.device)
    return _least_squares._problem(image, b.nbytes, normal, cap, implicit, card, direct)


def _pick(trials, baseline, check=5):
    """The fastest that repeats, and why, against the choice of structure."""
    # Candidates of mr.tune_solve can share a method: the first is the choice.
    alike = (
        i for i, t in enumerate(trials) if (t.method, t.check) == (baseline, check)
    )
    times = tuple(t.times_ns for t in trials)
    index, reason = _call.extension().solver_pick(times, next(alike, -1))
    return trials[index], reason


def _sample(a, b, options):
    """Steps and relative residual of one solve, or why it does not count."""
    try:
        result = least_squares(a, b, **options)
    except FloatingPointError as error:
        return str(error)
    if not result.initial_normal_residual:
        raise ValueError("stationary data cannot calibrate a solve")
    relative = result.normal_residual / result.initial_normal_residual
    if not result.converged or not math.isfinite(relative) or relative > options["tol"]:
        return f"relative normal residual {relative:g} failed"
    return result.iterations, relative


def _memory(card):
    """Bytes in use, from when on their peak counts, or that peak."""

    def held(start):
        if not start:
            return torch.cuda.max_memory_allocated(card)
        torch.cuda.synchronize(card)
        torch.cuda.reset_peak_memory_stats(card)
        return torch.cuda.memory_allocated(card)

    return held


#: Nanoseconds, for tests; None: the machine's clock.
_clock = None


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
    """Time complete solves once for repeated fixed-encoding acquisitions, on the
    device of the data. Trials on a card also hold the peak memory of each method,
    from PyTorch's counter, which this resets.

    One warmup then 3 to 31 shuffled rounds. Every solve must converge
    on the representative data. Pass a list or tuple of up to rounds
    acquisitions to cycle through them in order, one per timed round.
    The first also supplies the warmup. Each method sees the same data
    in a round. Switching from a converged structural choice requires
    lower total time, lower median time and at least 75% paired wins.
    Supply one cotangent for all or a matching sequence.
    With check="auto", also time alternative
    residual check intervals based on the warmup iteration count.
    Supply a representative image cotangent to measure both solves for
    implicit data gradients. This requires positive damping, a local,
    Cartesian or direct NUFFT encoding. Set allow_normal=True to include CG
    and verified direct reductions.
    Inputs must be untracked. Replay accepts tracked data only with a cotangent plan.
    Keep A fixed and use plan.solve(new_data) under the same thread and memory
    settings. The cap covers solver vectors, excluding operator workspace.
    """
    if not isinstance(rounds, int) or isinstance(rounds, bool) or not 3 <= rounds <= 31:
        raise ValueError("need 3 to 31 timing rounds")
    data = tuple(b) if isinstance(b, tuple | list) else (b,)
    if not 1 <= len(data) <= rounds:
        raise ValueError("need between one and rounds representative acquisitions")
    for sample in data:
        _validate(a, sample, False, _shifted.KINDS)
    b = data[0]
    indices = tuple(i % len(data) for i in range(rounds))
    adaptive = isinstance(check, str) and check == "auto"
    if adaptive:
        check = 5
    implicit = cotangent is not None
    _settings(damp, tol, iters, check, max_state_bytes, allow_normal, implicit)
    if implicit:
        _validate(a, b, True, _shifted.KINDS)
        if isinstance(cotangent, tuple | list):
            gradients = tuple(cotangent)
            if len(gradients) != len(data):
                raise ValueError("need one cotangent per representative acquisition")
        else:
            gradients = (cotangent,) * len(data)
        for gradient in gradients:
            _validate(a.H, gradient, False, _shifted.KINDS)
    bindings = _bindings(a)
    versions = _versions(a)
    if versions is None:
        raise ValueError("tuning requires fixed weights with version counters")

    def solve(method, interval, index, back):
        options = dict(
            method=method,
            damp=damp,
            tol=tol,
            iters=iters,
            check=interval,
            max_state_bytes=max_state_bytes,
        )
        if back:
            return _sample(a.H, gradients[index], options)
        return _sample(a, data[index], options)

    problem = _problem(a, b, damp, iters, max_state_bytes, allow_normal, implicit)
    trials, structural, best, reason, elapsed = _call.extension().solver_tune(
        problem,
        check,
        adaptive,
        rounds,
        len(data),
        solve,
        _memory(b.device) if b.device.type == "cuda" else None,
        _clock,
    )
    trials = tuple(Trial(*t) for t in trials)
    if best < 0:
        refused = {(t.method, t.check): t.rejection for t in trials}
        raise RuntimeError(f"no converged least-squares method: {refused}")
    if _versions(a) != versions:
        raise RuntimeError("encoding weights changed during tuning")
    _check_bindings(a, bindings)
    best = trials[best]
    return LeastSquaresPlan(
        best.method,
        reason,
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
        trials,
        elapsed,
        trials[structural],
        indices,
    )
