"""Checked precision changes for stationary CPU proximal and echo solutions."""

import math
from typing import NamedTuple

import torch

from . import priors
from ._autograd import live, tracked
from ._gauss_newton_steps import _fit_penalty
from ._implicit_echo import implicit_echo_fit
from ._jacobian_precision import _bind, _first_plan, _linearization
from ._joint import LookLocker
from ._linop import Mix, as_given, refilled
from ._operator_precision import _traffic, plan_precision
from ._precision_solve import LeastSquares
from ._solvers import admm, cg, fista


class PrecisionStage(NamedTuple):
    storage: str
    operator_error: float
    residual: float
    decision: str
    products: int


class StagedSolution(NamedTuple):
    x: torch.Tensor
    residual: float
    stages: tuple[PrecisionStage, ...]


def _options(precision, tol, *counts):
    if precision not in ("auto", "full"):
        raise ValueError("precision must be auto or full")
    if type(tol) not in (int, float) or not 0 < tol <= 0.01:
        raise ValueError("need a positive tolerance at most 0.01")
    if any(
        not isinstance(n, int) or isinstance(n, bool) or not 0 < n < 2**31
        for n in counts
    ):
        raise ValueError("need positive iteration counts")
    if torch.is_inference_mode_enabled() or torch._C._are_functorch_transforms_active():
        raise ValueError("use ordinary autograd or no_grad")
    if torch.is_autocast_enabled("cpu"):
        raise ValueError("disable autocast for adaptive solves")


def _eligible(precision, uses):
    # A normal reads the matrix twice. The exact plan is retained either way.
    # Charge the compact conversion + verification scan as in _operator_precision.
    if precision == "full":
        return "full requested"
    if _traffic(1, True, 2 * uses) >= 4 * uses:
        return "insufficient coefficient reuse"
    return None


def _size(x):
    return float(x.detach().cdouble().norm())


def adaptive_proximal(
    problem: LeastSquares,
    *,
    method: str,
    weight: float,
    precision: str = "auto",
    tol: float = 1e-5,
    iters: int = 60,
    check: int = 10,
) -> StagedSolution:
    """Stationary complex L1 FISTA or ADMM with a fixed dense real voxelwise Mix.

    Minimize .5||Ax-y||² + .5*damp²||x||² + weight*||x||₁ on CPU.
    Check the original relative proximal-gradient norm every check compact
    iterations, restarting momentum or split state. Compact and reference
    phases together take at most iters outer iterations. Derivatives
    with respect to data are those of the original converged solution.
    """
    _options(precision, tol, iters, check)
    if method not in ("fista", "admm") or not isinstance(problem, LeastSquares):
        raise ValueError("need fista or admm and a LeastSquares problem")
    op, y, damp = problem.encoding, problem.data, problem.damp
    if (
        type(op) is not Mix
        or op.axis
        or op.packed
        or op.mirrored
        or op.places is not None
        or live(op)
        or refilled(op)
    ):
        raise ValueError("need a fixed dense axis-zero Mix")
    w = as_given(op)
    if (
        w.dtype != torch.float32
        or w.device.type != "cpu"
        or w.shape[2:] != op.ishape[1:]
        or not w.numel()
    ):
        raise ValueError("need real voxelwise CPU FP32 matrices")
    if (
        y.device.type != "cpu"
        or y.dtype != torch.complex64
        or y.layout != torch.strided
        or y.shape != op.oshape
        or not y.isfinite().all()
    ):
        raise ValueError("need finite complex64 CPU data matching the encoding")
    info = torch.finfo(torch.float32)
    if type(damp) not in (float, int) or not math.sqrt(info.tiny) <= damp <= math.sqrt(
        info.max
    ):
        raise ValueError("need positive representable damping")
    if type(weight) not in (float, int) or not info.tiny <= weight <= info.max:
        raise ValueError("need positive fixed L1 weight")
    shift = damp * damp
    full = plan_precision(op.N, expected_uses=1)
    b = plan_precision(op.H, expected_uses=1).operator(y)
    if not b.isfinite().all():
        raise ArithmeticError("nonfinite original right side")
    # Use the same safe step for the reference and any eligible compact normal.
    top = float(w.double().square().sum((0, 1)).max()) + 1.5 * shift
    if not top <= info.max:
        raise ValueError("normal upper bound exceeds FP32 range")
    step = 0.95 / top
    prior = priors.L1(weight)

    def run(plan, rhs, x, n):
        products = 0

        def normal(v):
            nonlocal products
            products += 1
            return plan.operator(v).add(v, alpha=shift)

        if method == "fista":
            return (
                fista(
                    normal, rhs, prior, step=step, x0=x, iters=n, pqr=(1.0, 1.0, 4.0)
                ),
                products,
            )
        return (
            admm(
                normal,
                rhs,
                prior,
                rho=math.sqrt(top * shift),
                precond=None,
                x0=x,
                iters=n,
                cg_iters=12,
                cg_tol=1e-7,
            ),
            products,
        )

    scale = max(_size(b), info.tiny)

    def measure(x):
        # Original gradient in all channels, including inactive ones.
        v = x.detach().cdouble()
        residual = (w * v).sum(1) - y.detach().cdouble()
        point = v - step * ((w * residual[:, None]).sum(0) + shift * v)
        radius = point.abs()
        prox = point * (
            1 - step * weight / radius.clamp_min(torch.finfo(torch.float64).tiny)
        ).clamp_min(0)
        error = float((prox - v).norm()) / step
        margin = float((radius - step * weight).abs().min())
        return error / scale, margin

    x = torch.zeros_like(b)
    baseline, _ = measure(x)
    stages = []
    remaining = iters
    reason = _eligible(precision, check if iters >= 2 * check else 0)
    if reason is None:
        trial = plan_precision(op.N, max_error=shift / 2, expected_uses=check)
        delta = trial.error_bound
        if not delta or trial.retained_bytes >= full.retained_bytes:
            reason = "no eligible gain under damping bound"
        else:
            reason = "reference correction"
            with torch.no_grad():
                while remaining >= 2 * check:
                    remaining -= check
                    z, products = run(trial, b.detach(), x, check)
                    err, _ = measure(z)
                    if not err < baseline:
                        stages.append(
                            PrecisionStage("bf16", delta, err, "no progress", products)
                        )
                        break
                    x, baseline = z, err
                    floor = delta * _size(x) / scale
                    stages.append(
                        PrecisionStage("bf16", delta, err, "original check", products)
                    )
                    if err <= tol and not tracked(y):
                        return StagedSolution(x, err, tuple(stages))
                    if err <= max(tol, floor):
                        reason = "precision floor"
                        break
        del trial
    x, products = run(full, b, x, remaining)
    err, margin = measure(x)
    if not err <= tol:
        raise ArithmeticError(f"original proximal residual {err:g} exceeds {tol:g}")
    # Prox is nonexpansive. A lower eigenvalue bound of shift limits the
    # distance to the true solution, hence the uncertainty in a threshold.
    if tracked(y) and margin <= err * scale / shift + info.eps * (
        step * weight + _size(x)
    ):
        raise ArithmeticError("unresolved L1 active set")
    stages.append(PrecisionStage("fp32", 0.0, err, reason, products))
    return StagedSolution(x, err, tuple(stages))


def adaptive_echo_fit(
    model: LookLocker,
    y: torch.Tensor,
    x0: torch.Tensor,
    *,
    lam: float | torch.Tensor,
    precision: str = "auto",
    tol: float = 1e-6,
    iters: int = 12,
    cg_iters: int = 12,
) -> StagedSolution:
    """Stationary Look-Locker fit with guarded BF16 Gauss-Newton proposals.

    For one CPU image without a basis or interpolation. Check the original
    regularized gradient at every point. Derivatives are the full-curvature
    stationary products of implicit_echo_fit, excluding the search itself.
    """
    _options(precision, tol, iters, cg_iters)
    if (
        type(model) is not LookLocker
        or model.basis is not None
        or model.interpolate is not None
    ):
        raise ValueError("need a direct LookLocker signal")
    penalty = _fit_penalty(model, y, x0, lam)
    damping = float(penalty.detach()) if torch.is_tensor(penalty) else penalty
    fixed = LookLocker(model.times.detach(), x0.shape[1:])
    data, prior = y.detach(), x0.detach()
    if not all(t.isfinite().all() for t in (data, prior, fixed.times)):
        raise ValueError("need finite signal inputs")

    def objective(x):
        r, b, m = x.cdouble()
        t = fixed.times.double().view(-1, *([1] * r.ndim))
        misfit = b - (b + m) * torch.exp(-t * r.real) - data
        return float(
            misfit.abs().square().sum()
            + damping * (x.cdouble() - prior).abs().square().sum()
        )

    x = prior
    value = objective(x)
    stages = []
    reason = _eligible(precision, cg_iters)
    initial = None
    for i in range(iters + 1):
        uses = 2 * cg_iters if reason is None else 1
        # Both candidate bindings come from the very same linearization.
        stage = _linearization(fixed, x, None, None)
        ref, layout, prepared = _first_plan(stage, 0, None, 0, uses)
        rhs = ref.vjp(data - fixed._evaluate(x)) - damping * (x - prior)
        residual = float(
            (rhs.cdouble().norm(dim=0) / x.cdouble().norm(dim=0).clamp_min(1)).max()
        )
        if not math.isfinite(residual):
            raise ArithmeticError("nonfinite original echo gradient")
        if residual <= tol:
            result = implicit_echo_fit(model, y, x0, solution=x, lam=lam, tol=tol)
            return StagedSolution(result, residual, tuple(stages))
        if i == iters:
            break
        if initial is None:
            initial = residual
        eta = min(0.25, residual / initial)
        short = None
        if reason is None:
            short = _bind(
                layout,
                math.sqrt(damping),
                None,
                eta * damping,
                uses,
                prepared,
                reference=ref,
            )
            if (
                not short.normal_error_bound
                or short.retained_bytes >= ref.retained_bytes
            ):
                short = None
                reason = "normal perturbation or precision floor"
        for p in (short, ref):
            if p is None:
                continue
            low = p is short
            products = 0

            def normal(v, plan=p):
                nonlocal products
                products += 1
                return plan.normal(v)

            step = cg(normal, rhs, lam=damping, iters=cg_iters, tol=1e-6, check=1)
            ratio = _size(rhs - ref.normal(step) - damping * step) / _size(rhs)
            z = x + step
            candidate = objective(z)
            if low and (not ratio <= eta or not candidate < value):
                reason = "failed original step check"
                stages.append(
                    PrecisionStage(
                        "bf16", p.normal_error_bound, residual, reason, products
                    )
                )
                continue
            if not ratio < 1 or not candidate < value:
                raise ArithmeticError("original echo objective did not decrease")
            stages.append(
                PrecisionStage(
                    "bf16" if low else "fp32",
                    p.normal_error_bound,
                    residual,
                    "original step check" if low else reason,
                    products,
                )
            )
            if low:
                reason = _eligible(precision, products)
            x, value = z, candidate
            break
    raise ArithmeticError(f"original echo gradient {residual:g} exceeds {tol:g}")
