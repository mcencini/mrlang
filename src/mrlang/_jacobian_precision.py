"""Checked storage for generated products of a fixed voxelwise derivative."""

import math
from dataclasses import dataclass, replace

import torch

from . import _composed
from ._autograd import live, tracked
from ._linop import LinearOperator, Mix, RealPart, as_given, refilled
from ._nlop import NonlinearOperator
from ._operator_precision import PrecisionPlan, _bound, _retained, _stage_candidates


def _check(x, shape):
    if (
        not isinstance(x, torch.Tensor)
        or x.device.type != "cpu"
        or x.dtype != torch.complex64
        or x.layout != torch.strided
        or tuple(x.shape) != shape
        or not x.numel()
        or tracked(x)
        or torch._C._are_functorch_transforms_active()
    ):
        raise ValueError(f"need a fixed nonempty complex64 CPU tensor of shape {shape}")


@dataclass(frozen=True, eq=False)
class JacobianPlan:
    """Snapshot for first-order products, using the real inner product."""

    ishape: tuple[int, ...]
    oshape: tuple[int, ...]
    reals: int
    matrix: PrecisionPlan
    _back: _composed.Composed
    normal_error_bound: float
    workspace_bytes: int
    error_bound: float
    encoding: PrecisionPlan | None = None
    _encoding_back: _composed.Composed | None = None

    @property
    def retained_bytes(self):
        return self.matrix.retained_bytes + (
            self.encoding.retained_bytes if self.encoding else 0
        )

    def jvp(self, dx: torch.Tensor) -> torch.Tensor:
        """Apply the planned Jacobian at the fixed point."""
        _check(dx, self.ishape)
        y = self._signal(dx)
        return self.encoding.operator(y) if self.encoding else y

    def _signal(self, dx):
        v = dx.clone(memory_format=torch.contiguous_format)
        v[: self.reals].imag.zero_()
        a, b = self.matrix.operator(v).chunk(2)
        del v  # Release the projected input before materializing the result.
        return torch.add(a, b, alpha=1j)

    def vjp(self, dy: torch.Tensor) -> torch.Tensor:
        """Apply its adjoint for Re <x, y>."""
        _check(dy, self.oshape)
        if self._encoding_back is not None:
            dy = self._encoding_back(dy)
        u = dy.new_empty(self._back.ishape)
        a, b = u.chunk(2)
        a.copy_(dy)
        torch.mul(dy, -1j, out=b)
        v = self._back(u)
        v[: self.reals].imag.zero_()
        return v

    def normal(self, dx: torch.Tensor) -> torch.Tensor:
        """Apply the Gauss-Newton matrix of the planned derivative."""
        return self.vjp(self.jvp(dx))


def plan_jacobian(
    model: NonlinearOperator,
    x: torch.Tensor,
    *,
    encoding: LinearOperator | None = None,
    max_error: float = 0.0,
    max_bytes: int | None = None,
    max_normal_error: float | None = None,
    expected_products: tuple[int, int, int] | None = None,
) -> JacobianPlan:
    """Bind generated CPU products for a fixed voxelwise linearization.

    Requires a complex64 matrix after an unscaled leading real projection,
    as in LookLocker and unsmoothed MultiEcho. An optional fixed encoding
    follows the derivative and shares its precision and workspace budgets.
    Products then use the encoded output shape. max_error bounds absolute
    coefficient error for jvp and vjp per unit input norm. normal has a
    separate bound optionally limited by max_normal_error. Both exclude
    floating-point execution error. max_bytes covers retained tensors and
    the largest reported workspace of all three products, excluding setup,
    I/O and allocator overhead. To rank by estimated coefficient traffic
    instead of retained bytes, supply expected_products as the counts of
    (jvp, vjp, normal) calls before the next linearization. Each normal
    reads the shared matrix twice. No AD through planning or replay.
    Re-plan at each new point.
    """
    if not isinstance(model, NonlinearOperator):
        raise TypeError("expected a NonlinearOperator")
    if encoding is not None:
        if not isinstance(encoding, LinearOperator):
            raise TypeError("encoding must be a LinearOperator")
        if encoding.ishape != model.oshape:
            raise ValueError("encoding input must match model output")
    if max_normal_error is not None and (
        type(max_normal_error) not in (int, float)
        or not math.isfinite(max_normal_error)
        or max_normal_error < 0
    ):
        raise ValueError("need finite nonnegative max_normal_error")
    uses = None
    if expected_products is not None:
        if (
            not isinstance(expected_products, tuple)
            or len(expected_products) != 3
            or any(
                not isinstance(n, int) or isinstance(n, bool) or n < 0
                for n in expected_products
            )
            or not any(expected_products)
        ):
            raise ValueError(
                "expected_products needs three nonnegative counts with a positive total"
            )
        forward, reverse, normals = expected_products
        uses = forward + reverse + 2 * normals
    _check(x, model.ishape)
    if model._learned() or not torch.isfinite(x).all():
        raise ValueError("need a fixed model and finite linearization point")
    jac = model.linearize(x)
    factors = jac._factors()
    if (
        len(factors) != 2
        or type(factors[0]) is not Mix
        or type(factors[1]) is not RealPart
        or factors[1].scale is not None
        or live(jac)
        or refilled(factors[0])
    ):
        raise ValueError("need a fixed Mix after unscaled RealPart")
    m, projection = factors
    w = as_given(m)
    if (
        m.packed
        or m.places is not None
        or m.runs
        or m.mirrored
        or m.axis != 0
        or w.device.type != "cpu"
        or w.dtype != torch.complex64
        or tracked(w)
        or jac.ishape != model.ishape
        or jac.oshape != model.oshape
        or m.ishape != projection.ishape
        or m.ishape != jac.ishape
        or m.oshape != jac.oshape
        or w.shape[:2] != (jac.oshape[0], jac.ishape[0])
        or w.ndim > x.ndim + 1
        or w.shape[2:] != x.shape[x.ndim - (w.ndim - 2) :]
    ):
        raise ValueError("need direct complex64 matrices along axis zero")

    # M = A + iB. Stack [A; B] so a single generated pass can read BF16
    # components. At every voxel the stacked perturbation has exactly the
    # complex Frobenius norm. Projection cannot increase it.
    stacked = Mix(torch.cat((w.real, w.imag)), jac.ishape)
    y = 8 * math.prod(jac.oshape)
    refusals = []
    over = False
    stages = (stacked,) if encoding is None else (stacked, encoding)
    for plans, error, groups, flags in _stage_candidates(
        stages, max_error, max_bytes, uses
    ):
        plan = plans[0]
        if plan.operator.oshape != (2 * jac.oshape[0], *jac.oshape[1:]):
            raise ValueError("stacked output does not match model")
        # Stacking preserves the complex block Frobenius norm. Apply
        # the same scalar majorant twice for J* E* E J. The reverse
        # order does not affect the positive product bound.
        bound = _bound(groups * 2, flags * 2)
        storage = plan.weights[0].storage
        if max_normal_error is not None and bound > max_normal_error:
            refusals.append(
                f"{storage} normal bound {bound:g} exceeds {max_normal_error:g}"
            )
            # All-full storage always has zero coefficient error.
            z = 8 * math.prod(encoding.oshape) if encoding is not None else 0
            minimum = sum(g.w.nbytes for g in groups) + max(x.nbytes + 2 * y, 3 * y + z)
            over |= max_bytes is not None and minimum > max_bytes
            continue
        back = _composed.composed(plan.operator.op.H, torch.device("cpu"))
        if isinstance(back, str) or back.called is None:
            why = back if isinstance(back, str) else "no native CPU call"
            refusals.append(f"{storage} Jacobian adjoint unavailable: {why}")
            continue
        # Both directions share the same matrix. During normal(), the forward
        # result survives until the adjoint has consumed the doubled input.
        work = max(x.nbytes + 2 * y + plan.workspace_bytes, 3 * y + 8 * back.work)
        retained = plan.retained_bytes
        encoded = reverse = None
        shape = jac.oshape
        if encoding is not None:
            encoded = plans[1]
            if (
                encoded.operator.ishape != jac.oshape
                or encoded.operator.oshape != encoding.oshape
            ):
                raise ValueError("encoding snapshot shape mismatch")
            reverse = _composed.composed(encoded.operator.op.H, torch.device("cpu"))
            if isinstance(reverse, str) or reverse.called is None:
                why = reverse if isinstance(reverse, str) else "no native CPU call"
                refusals.append(f"encoding adjoint unavailable: {why}")
                continue
            encoded = replace(
                encoded, retained_bytes=_retained(encoded.operator, reverse)
            )
            retained += encoded.retained_bytes
            shape = encoded.operator.oshape
            # A normal keeps its encoded output z through the reverse.
            # The two stages run sequentially and release their scratch.
            z = 8 * math.prod(shape)
            work = max(
                work,
                z + 3 * y + 8 * back.work,
                y + z + max(encoded.workspace_bytes, 8 * reverse.work),
            )
        needed = retained + work
        if max_bytes is not None and needed > max_bytes:
            refusals.append(f"{storage} needs {needed} bytes with Jacobian workspace")
            over = True
            continue
        if refusals:
            weight = plan.weights[0]
            if storage == torch.float32:
                weight = replace(weight, reason=refusals[-1])
            plan = replace(
                plan, weights=(weight,), refusals=plan.refusals + tuple(refusals)
            )
        return JacobianPlan(
            jac.ishape,
            shape,
            projection.count,
            plan,
            back,
            bound,
            work,
            error,
            encoded,
            reverse,
        )
    if over:
        raise MemoryError("no qualifying Jacobian storage and workspace fit max_bytes")
    raise RuntimeError("no qualifying Jacobian plan: " + ", ".join(refusals))
