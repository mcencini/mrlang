"""Numerical propagation and optional reference checks of one fixed CPU product."""

import math
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal, localcontext

import torch

from . import _runtime, uncertainty
from ._autograd import tracked
from ._composed import Composed
from ._jacobian_precision import JacobianPlan
from ._operator_precision import PrecisionPlan
from ._tiled_mix import TiledMix


def _linear(plan):
    return {
        "operands": [
            {
                "factors": list(w.factors),
                "storage": str(w.storage),
                "rounding_norm": w.rounding_norm,
                "reason": w.reason,
            }
            for w in plan.weights
        ],
        "expected_uses": plan.expected_uses,
        "refusals": list(plan.refusals),
    }


def _product(plan, action):
    from ._subspace_precision import TemporalProduct

    if isinstance(plan, TemporalProduct):
        if action != "forward":
            raise ValueError("temporal arithmetic supports forward checks only")
        return plan, plan.ishape, plan.oshape, plan.error_bound, plan.report
    if isinstance(plan, JacobianPlan | TiledMix):
        if action == "forward" and isinstance(plan, TiledMix):
            action = "jvp"
        if action not in ("jvp", "vjp", "normal"):
            raise ValueError("specify jvp, vjp or normal")
        incoming, outgoing = plan.ishape, plan.oshape
        error = plan.error_bound
        if action == "vjp":
            incoming, outgoing = outgoing, incoming
        elif action == "normal":
            outgoing = incoming
            error = plan.normal_error_bound
        if isinstance(plan, JacobianPlan):
            choice = {"matrix": _linear(plan.matrix), "fixed_linearization": True}
            if plan.encoding is not None:
                choice["encoding"] = _linear(plan.encoding)
        else:
            choice = dict(storage=plan.storage, scaling=plan.scaling, tile=plan.tile)
        return getattr(plan, action), incoming, outgoing, error, choice
    if action != "forward":
        raise ValueError("this plan supports forward checks only")
    if isinstance(plan, PrecisionPlan):
        choice = _linear(plan)
    elif isinstance(getattr(plan, "report", None), dict) and isinstance(
        getattr(plan, "operator", None), Composed | TiledMix
    ):
        # A tuned program preserves the selected schedule and refused trials.
        choice = plan.report
    else:
        raise TypeError("expected a fixed CPU precision plan")
    op = plan.operator
    return op, op.ishape, op.oshape, plan.error_bound, choice


def _check(t, shape, name):
    if (
        not isinstance(t, torch.Tensor)
        or t.layout != torch.strided
        or t.device.type != "cpu"
        or t.dtype != torch.complex64
        or tuple(t.shape) != tuple(shape)
        or tracked(t)
        or not t.isfinite().all()
    ):
        raise ValueError(
            f"{name} must be finite fixed complex64 CPU data of shape {shape}"
        )


def _upper(value):
    out = float(value)
    if Decimal(out) < value:
        out = math.nextafter(out, math.inf)
    if not math.isfinite(out):
        raise ValueError("propagated error exceeds reporting range")
    return out


def _propagate(error, norm, residual):
    # Avoid erasing a tiny positive bound or overflowing before cancellation
    # by a small number. The input norms and plan bounds remain numerical.
    with localcontext() as context:
        context.prec = 40
        context.rounding = ROUND_CEILING
        delta = Decimal(error) * Decimal(norm)
        bounds = {"output_l2": _upper(delta)}
        if residual is not None:
            bounds["objective_abs"] = _upper(delta * (Decimal(residual) + delta / 2))
    return bounds


def _noise_std(source, direction):
    # #230 real-inner-product convention. Apply L^H diag(std) directly
    # in complex128 using Noisy's broadcast layout and Cholesky factor.
    weighted = direction.reshape(source._lay) * source._by
    if source._scale is not None:
        weighted.mul_(source._scale.as_strided(source._lay, source._step))
    if source._factor is not None:
        factor = torch.view_as_complex(source._factor).cdouble()
        weighted = factor.mH @ weighted
    result = float(weighted.norm())
    if not math.isfinite(result):
        raise ValueError("nonfinite noise sensitivity")
    return result


@dataclass(frozen=True)
class PrecisionPolicy:
    """Check absolute drift of fixed CPU products on a specific input.

    Any finite nonnegative limit requires a trusted complex64 reference
    output. An objective limit also needs a target. If a limit fails or
    the product is nonfinite, return the supplied reference. Without limits,
    report the approximation without enforcing reference agreement.

    This is an evaluation policy. It neither differentiates the choice nor
    guarantees accuracy at another input. Rebuild plans after coefficient
    changes. Reference execution and diagnostic memory lie outside the plan.
    """

    max_output_error: float | None = None
    max_objective_error: float | None = None

    def __post_init__(self):
        for limit in (self.max_output_error, self.max_objective_error):
            if limit is not None and (
                type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0
            ):
                raise ValueError("expected finite nonnegative error limits")

    @torch.no_grad()
    def check(self, plan, x, *, target=None, reference=None, action="forward"):
        """Return (output, JSON-ready report) for a CPU precision plan.

        Use action='jvp', 'vjp' or 'normal' for a fixed Jacobian. A target
        defines half squared residual. A Noisy target additionally reports
        its deterministic noise sensitivity with both predictions fixed.
        """
        apply, incoming, outgoing, error, choice = _product(plan, action)
        _check(x, incoming, "input")
        if reference is None and (
            self.max_output_error is not None or self.max_objective_error is not None
        ):
            raise ValueError("measured limits require reference output")
        if reference is not None:
            _check(reference, outgoing, "reference")
        noise = target if isinstance(target, uncertainty.Noisy) else None
        if noise is not None:
            target = noise.data
        if target is not None:
            _check(target, outgoing, "target")
        elif self.max_objective_error is not None:
            raise ValueError("objective limit requires a target")
        report = dict(
            action=action,
            device="cpu",
            dtype="complex64",
            cpu=_runtime.cpu_level(),
            threads=torch.get_num_threads(),
            policy=dict(
                output_l2=self.max_output_error, objective_abs=self.max_objective_error
            ),
            plan=choice,
            retained_bytes=plan.retained_bytes,
            workspace_bytes=plan.workspace_bytes,
            coefficient_error_per_unit_input=error,
            approximate_coefficients=error != 0,
            scope="numerical coefficient bounds, excluding execution roundoff",
            comparison="measured on this input" if reference is not None else "none",
            unsupported=["nonlinear refit bias", "discrete label changes"],
            measured={},
            fallback=None,
        )
        try:
            y = apply(x)
            if not y.isfinite().all():
                raise FloatingPointError("nonfinite product")
        except FloatingPointError as exc:
            if reference is None:
                raise
            report["fallback"] = f"reference: {exc}"
            return reference, report
        measured = report["measured"]
        rejected = []
        anchor = y if reference is None else reference
        residual = None
        if target is not None:
            r = anchor.cdouble() - target
            residual = float(r.norm())
            report["objective_anchor"] = (
                "candidate" if reference is None else "reference"
            )
            report["anchor_residual_l2"] = residual
            if noise is not None:
                report["anchor_objective_linearized_std"] = _noise_std(noise, r)
        report["coefficient_bounds"] = _propagate(
            error, float(x.cdouble().norm()), residual
        )
        if reference is not None:
            d = y.cdouble() - reference
            measured["output_l2"] = float(d.norm())
            if target is not None:
                # The difference of two large, close losses can lose the
                # change completely. Expand about the reference residual.
                drift = uncertainty._total(d, r) + 0.5 * uncertainty._total(d, d)
                measured["objective_abs"] = abs(drift)
                if noise is not None:
                    measured["objective_drift_std"] = _noise_std(noise, d)
            for name, limit in report["policy"].items():
                if limit is not None and measured[name] > limit:
                    rejected.append(name)
        if rejected:
            report["fallback"] = "reference: exceeded " + ", ".join(rejected)
            return reference, report
        return y, report
