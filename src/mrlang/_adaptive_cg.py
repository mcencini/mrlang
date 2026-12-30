"""Checked mixed-precision corrections for damped Cartesian CPU reconstructions."""

import math
from typing import NamedTuple

import torch

from . import _least_squares as ls
from . import _runtime
from ._linop import Coils, _Compose
from ._operator_precision import plan_precision
from ._precision_solve import LeastSquares
from ._sense_storage import _inputs, _Maps, _projector
from ._solvers import cg


class Correction(NamedTuple):
    map_storage: torch.dtype
    arithmetic: torch.dtype
    operator_error: float
    tolerance: float
    relative_residual: float
    outcome: str
    retained_bytes: int
    workspace_bytes: int


class AdaptiveSolution(NamedTuple):
    x: torch.Tensor
    relative_residual: float
    corrections: tuple[Correction, ...]
    decisions: tuple[str, ...]
    image_bound: float


def _passes(encoding, budget, maps, peak):
    # Keep both occurrences of each original map, including with a full
    # mask. Folding C.H @ C would hide coefficient rounding from the planner.
    factors = list(encoding._factors())
    # One voxel lower-bounds the full-map rounding norm. If even that
    # exhausts the planner's normal-product budget, avoid a full BF16 trial.
    # This screen can only pin full storage, never approve a conversion.
    if not factors[-1]._asked:
        i, j = divmod(peak, maps.shape[2])
        coil = torch.view_as_real(maps[:, i, j].resolve_conj().resolve_neg())
        delta = float((coil.double() - coil.bfloat16().float()).norm())
        if delta * (2 * float(coil.double().norm()) + delta) > budget:
            factors[-1] = Coils(maps, maps.shape[1:], storage=torch.complex64)
    normal = _Compose([f.H for f in reversed(factors)] + factors, simple=True)
    return plan_precision(normal, max_error=budget)


def adaptive_cg(
    problem: LeastSquares,
    *,
    accuracy: float = 1e-5,
    image_accuracy: float | None = None,
    iters: int = 100,
    implicit: bool = False,
) -> AdaptiveSolution:
    """Solve positively damped Cartesian SENSE with reliable updates.

    Use generated CPU passes for single-precision corrections when safe.
    Permit BF16 storage only inside those corrections. Accumulate in
    complex128 and check the relative original normal residual using the
    supplied maps in double precision after every correction. Return a
    complex128 image or raise if the target was missed. image_accuracy
    additionally limits relative distance from the original damped
    solution, estimated numerically from the residual and shift.

    iters limits each CG invocation. At most two corrections per storage
    policy and one double-precision rescue. With implicit=True differentiate
    the original damped equation with respect to maps and data. Derivative
    accuracy depends on primal and response errors. Use a tight accuracy
    and image_accuracy for training.
    """
    if not isinstance(implicit, bool):
        raise TypeError("implicit must be a bool")
    if implicit:
        from ._adaptive_grad import bind, detach

        problem, trainable = detach(problem)
    maps, mask, data = _inputs(problem)
    ls._settings(problem.damp, accuracy, iters, 1, None, False, False)
    if image_accuracy is not None and (
        type(image_accuracy) not in (int, float) or not 0 < image_accuracy < 1
    ):
        raise ValueError("need image_accuracy between zero and one")
    shift = problem.damp**2
    if not shift:
        raise ValueError("need positive damping")
    out = _solve(
        problem.encoding, maps, mask, shift, accuracy, image_accuracy, iters, data=data
    )
    if implicit:
        return bind(out, trainable, mask, shift, accuracy, image_accuracy, iters)
    return out


def _solve(
    encoding, maps, mask, shift, accuracy, image_accuracy, iters, *, data=None, rhs=None
):
    """Solve the primal from data or a normal equation with an image RHS."""
    reference = _Maps(torch.view_as_real(maps.resolve_conj().resolve_neg()), None, mask)
    if data is not None:
        rhs, _ = reference.adjoint(data)
    project = None if data is not None else _projector(mask)
    initial = float(rhs.norm())
    if not math.isfinite(initial):
        raise FloatingPointError("nonfinite original right side")
    if initial == 0:
        return AdaptiveSolution(rhs, 0.0, (), ("zero original right side",), 0.0)

    # For H = A.H A + shift I, shift <= eigenvalues(H) <= upper.
    power = torch.zeros_like(rhs.real)
    for coil in maps:
        power += coil.cdouble().abs().square()
    magnitude, peak = power.flatten().max(0)
    upper = float(magnitude) + shift
    goal = accuracy
    if image_accuracy is not None:
        goal = min(goal, image_accuracy * shift / upper)
    x, residual, ratio = torch.zeros_like(rhs), rhs, 1.0
    bound = math.inf
    history, decisions = [], []

    def solution():
        return AdaptiveSolution(x, ratio, tuple(history), tuple(decisions), bound)

    def step(normal, tol, plan=None, scale=None):
        nonlocal x, residual, ratio, bound
        # The correction equation is homogeneous in its RHS. Normalize
        # before narrowing to keep small residuals representable.
        right = residual if scale is None else scale * residual
        size = float(right.norm())
        direction = right / size
        single = plan is not None
        update = cg(
            normal,
            direction.cfloat() if single else direction,
            lam=shift if scale is None else 0.0,
            iters=iters,
            tol=tol,
            check=1,
            device="cpu",
        )
        if scale is not None:
            update = scale * update
        candidate = x + size * update.cdouble()
        current = math.inf
        if torch.isfinite(candidate).all():
            if data is None:
                gradient = reference.normal(candidate, project) - rhs
            else:
                gradient, _ = reference.adjoint(data, candidate)
            fresh = -(gradient + shift * candidate)
            current = float(fresh.norm()) / initial
        if not math.isfinite(current):
            outcome = "nonfinite"
        elif current >= ratio:
            outcome = "stagnation"
        else:
            x, residual, ratio = candidate, fresh, current
            # ||x*|| >= ||b|| / upper and also >= ||x|| - ||r||/shift.
            lower = max(initial / upper, float(x.norm()) - current * initial / shift)
            bound = current * initial / (shift * lower)
            ok = ratio <= accuracy and (
                image_accuracy is None or bound <= image_accuracy
            )
            outcome = "verified" if ok else "improved"
        history.append(
            Correction(
                plan.weights[0].storage if single else maps.dtype,
                torch.float32 if single else torch.float64,
                plan.error_bound if single else 0.0,
                tol,
                current,
                outcome,
                plan.retained_bytes if single else 0,
                plan.workspace_bytes if single else 0,
            )
        )
        return outcome

    single = torch.finfo(torch.float32)
    if upper > single.max or (upper / shift) * single.eps >= 1:
        decisions.append("single precision unsafe for shifted condition bound")
    elif _runtime.solver_library("cpu") is None or _runtime.cpu_lines() is None:
        decisions.append("generated CPU solver unavailable")
    else:
        # With inner residual t and normal error e, contraction in exact
        # arithmetic is at most t + (1+t)e/shift. Reserve half the desired
        # two-step contraction for the coefficient error.
        target = math.sqrt(goal)
        budget = shift * target / 2
        while True:
            try:
                plan = _passes(encoding, budget, maps, int(peak))
            except RuntimeError as err:
                if not str(err).startswith("generated CPU"):
                    raise
                decisions.append(str(err))
                break
            approximate = plan.error_bound > 0
            for _ in range(2):
                previous = ratio
                tol = min(0.25, goal / (4 * ratio))
                if approximate:
                    tol = max(tol, min(target / 4, plan.error_bound / upper))
                tol = max(tol, 4 * single.eps)
                state = step(plan.operator, tol, plan)
                if state == "verified":
                    return solution()
                # Repeat only when the observed contraction predicts that
                # one more correction will reach the requested accuracy.
                if state != "improved" or ratio**2 > previous * goal:
                    break
            del plan
            if not approximate:
                decisions.append("single precision missed the original target")
                break
            decisions.append("switch to exact coefficients")
            budget = 0.0

    # Reuse the best checked iterate. Apply the original normal one coil
    # at a time in complex128, independently of generated pass availability.
    if project is None:
        project = _projector(mask)

    # For a binary Fourier mask every spatial diagonal of F.H M F
    # equals the sampled fraction. Symmetric Jacobi scaling must include
    # the shift inside the product, since the correction is S y.
    scale = power.mul_(float(mask.double().mean())).add_(shift).rsqrt_()
    decisions.append("double precision with symmetric Jacobi scaling")

    def full(p):
        z = scale * p
        return scale * (reference.normal(z, project) + shift * z)

    tol = min(0.25, goal / (4 * ratio)) * float(scale.min() / scale.max())
    if step(full, tol, scale=scale) != "verified":
        raise FloatingPointError(
            f"missed original target with relative residual {ratio:g} "
            f"and image bound {bound:g}"
        )
    return solution()
