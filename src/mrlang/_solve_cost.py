"""Price repeated deployment of calibrated CPU policies."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._tune_solve import SolveTrial


@dataclass(frozen=True)
class SolveCosts:
    """Deployment measurements outside the calibrated warm solve.

    peak_bytes is total resident peak including runtime, inputs, operator
    and library scratch and derivative work. setup_ns is the one-time
    startup premium above a warm execution. move_bytes is additional
    traffic per acquisition, including outputs. Exclude transfers already
    timed by tune_solve. bandwidth is measured bytes per second.
    """

    peak_bytes: int
    setup_ns: int = 0
    move_bytes: int = 0
    bandwidth: int | None = None

    def __post_init__(self):
        _count(self.peak_bytes)
        _count(self.setup_ns, 0)
        _count(self.move_bytes, 0)
        if self.move_bytes or self.bandwidth is not None:
            _count(self.bandwidth)


def _count(n, minimum=1):
    if not isinstance(n, int) or isinstance(n, bool) or n < minimum:
        raise ValueError(f"expected integer >= {minimum}")


@dataclass(frozen=True)
class Estimate:
    trial: SolveTrial
    costs: SolveCosts | None
    rejection: str | None
    transfer_ns: int = 0
    expected_ns: int | None = None
    worst_sample_ns: int | None = None
    iterations: tuple[int, int] | None = None


def price(plan, uses, budget, measure, *, risk):
    """Compare the same paired acquisition mix, including the worst observed mix."""
    from ._tune_solve import SolvePolicy

    _count(uses)
    _count(budget)
    if risk not in ("mean", "worst"):
        raise ValueError("risk must be mean or worst")
    plan._check()
    rows = []
    for trial in plan.trials:
        if trial.rejection:
            rows.append(Estimate(trial, None, trial.rejection))
            continue
        policy = SolvePolicy(
            trial,
            plan.settings,
            plan._encoding,
            plan._versions,
            plan._bindings,
            plan._threads,
            plan._outer_budget,
        )
        costs = measure(policy)
        plan._check()
        if costs is None:
            rows.append(Estimate(trial, None, "missing deployment measurements"))
            continue
        if not isinstance(costs, SolveCosts):
            raise TypeError("expected SolveCosts or None")
        if costs.peak_bytes > budget:
            rows.append(Estimate(trial, costs, "total peak exceeds budget"))
            continue
        ns = costs.move_bytes * 10**9
        speed = costs.bandwidth or 1
        transfer = (ns + speed - 1) // speed
        fixed = costs.setup_ns + uses * transfer
        times = trial.times_ns
        mean = Fraction(sum(times), len(times))
        steps = [s.iterations for s in trial.samples]
        rows.append(
            Estimate(
                trial,
                costs,
                None,
                transfer,
                fixed + round(uses * mean),
                fixed + uses * max(times),
                (min(steps), max(steps)),
            )
        )
    ok = [r for r in rows if not r.rejection]
    if not ok:
        raise MemoryError(
            "no calibrated policy with a measured peak inside the total budget"
        )
    best = min(ok, key=lambda r: r.expected_ns if risk == "mean" else r.worst_sample_ns)
    return best, tuple(rows)
