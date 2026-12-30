"""Checked storage for generated products of a fixed voxelwise derivative."""

import math
from dataclasses import dataclass

import torch

from . import _composed
from ._autograd import live, tracked
from ._linop import Mix, RealPart, as_given, refilled
from ._nlop import NonlinearOperator
from ._operator_precision import PrecisionPlan, plan_precision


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

    @property
    def error_bound(self):
        return self.matrix.error_bound

    @property
    def retained_bytes(self):
        return self.matrix.retained_bytes

    def jvp(self, dx: torch.Tensor) -> torch.Tensor:
        """Apply the planned Jacobian at the fixed point."""
        _check(dx, self.ishape)
        v = dx.clone(memory_format=torch.contiguous_format)
        v[: self.reals].imag.zero_()
        a, b = self.matrix.operator(v).chunk(2)
        del v  # Release the projected input before materializing the result.
        return torch.add(a, b, alpha=1j)

    def vjp(self, dy: torch.Tensor) -> torch.Tensor:
        """Apply its adjoint for Re <x, y>."""
        _check(dy, self.oshape)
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
    max_error: float = 0.0,
    max_bytes: int | None = None,
) -> JacobianPlan:
    """Bind generated CPU products for a fixed voxelwise linearization.

    Requires a complex64 matrix after an unscaled leading real projection,
    as in LookLocker and unsmoothed MultiEcho. max_error bounds absolute
    coefficient error for jvp and vjp per unit input norm. normal has a
    separate bound. Both exclude floating-point execution error. max_bytes
    covers retained tensors and the largest reported workspace of the three
    products, excluding setup, I/O and allocator overhead. No AD through
    planning or replay. Re-plan at each new point.
    """
    if not isinstance(model, NonlinearOperator):
        raise TypeError("expected a NonlinearOperator")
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
    plan = plan_precision(stacked, max_error=max_error, max_bytes=max_bytes)
    if plan.operator.oshape != (2 * jac.oshape[0], *jac.oshape[1:]):
        raise ValueError("stacked output does not match model")
    back = _composed.composed(plan.operator.op.H, torch.device("cpu"))
    if isinstance(back, str) or back.called is None:
        raise RuntimeError(f"generated Jacobian adjoint unavailable: {back}")
    # Both directions share the same matrix. During normal(), the forward
    # result survives until the adjoint has consumed the doubled input.
    y = 8 * math.prod(jac.oshape)
    work = max(x.nbytes + 2 * y + plan.workspace_bytes, 3 * y + 8 * back.work)
    if max_bytes is not None and plan.retained_bytes + work > max_bytes:
        raise MemoryError("Jacobian storage and workspace exceed max_bytes")
    norm = float(torch.linalg.vector_norm(w, dim=(0, 1), dtype=torch.complex128).max())
    d = plan.error_bound
    return JacobianPlan(
        jac.ishape, jac.oshape, projection.count, plan, back, d * (2 * norm + d), work
    )
