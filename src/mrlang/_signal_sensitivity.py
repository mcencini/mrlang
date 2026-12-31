"""Checked response of a stationary signal fit."""

import math

import torch

from ._autograd import live, tracked
from ._linop import LinearOperator
from ._solvers import cg


def _check(tensor, shape, dtype):
    if tensor.device.type != "cpu" or tensor.dtype != dtype:
        raise TypeError(f"expected a CPU tensor of dtype {dtype}")
    if tensor.shape != shape:
        raise ValueError(f"expected shape {tuple(shape)}")
    if tracked(tensor) or not torch.isfinite(tensor).all():
        raise ValueError("stationary sensitivities require finite detached inputs")


def _voxel_norm(v):
    return torch.linalg.vector_norm(v.double(), dim=-1, keepdim=True)


def _global_norm(v):
    return torch.linalg.vector_norm(v.double())


def _apply(op, v):
    if op is not None:
        v = op(v)
        # Native signal kernels expect exactly one complex image stack.
        if v.device.type != "cpu" or v.dtype != torch.complex64 or v.shape != op.oshape:
            raise ValueError(
                "encoding must return its declared shape on CPU in complex64"
            )
    return v.resolve_conj().resolve_neg()


def _lower_bound(hessian, x):
    # Every voxel owns its own real symmetric block. Stream columns of
    # every block together, keeping only the diagonal and absolute sums.
    diag, sums = torch.empty_like(x), torch.zeros_like(x, dtype=torch.float64)
    unit = torch.zeros_like(x)
    for k in range(x.shape[-1]):
        unit[..., k] = 1
        column = hessian(unit)
        unit[..., k] = 0
        diag[..., k] = column[..., k]
        sums += column.abs()
    margin = (2 * diag.double() - sums).amin(-1, keepdim=True)
    scale = sums.amax(-1, keepdim=True)
    if not (margin > 64 * torch.finfo(x.dtype).eps * scale).all():
        raise RuntimeError("could not establish positive diagonal dominance")
    return margin


def response(
    model,
    solution,
    y,
    x0,
    direction,
    lam,
    iters,
    *,
    encoding=None,
    adjoint=False,
    dx0=None,
    dlam=0.0,
):
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("iters must be a positive integer")
    if (
        not all(
            not isinstance(v, bool) and isinstance(v, int | float) and math.isfinite(v)
            for v in (lam, dlam)
        )
        or lam <= 0
    ):
        raise ValueError("expected finite real scalars with positive lam")
    mixed, bound, formula = model._second_order(solution, solution, None)
    x = mixed.x
    _check(x, x.shape, torch.float32)
    _check(x0, x.shape, x.dtype)
    if dx0 is not None:
        _check(dx0, x.shape, x.dtype)
    shape, back, norm = mixed.oshape, None, _voxel_norm
    if encoding is not None:
        if not isinstance(encoding, LinearOperator):
            raise TypeError("encoding must be a LinearOperator")
        encoding._renew()
        if encoding.ishape != mixed.oshape:
            raise ValueError("encoding input must match signal shape")
        if live(encoding):
            raise ValueError("stationary sensitivities require a fixed encoding")
        shape, back, norm = encoding.oshape, encoding.H, _global_norm
        if back.ishape != shape or back.oshape != mixed.oshape:
            raise ValueError("encoding adjoint shape mismatch")
    _check(y, shape, torch.complex64)
    target = x if adjoint else y
    _check(direction, target.shape, target.dtype)
    residual = _apply(back, _apply(encoding, formula.signal(x)) - y)
    gradient = formula.adjoint(x, residual) + lam * (x - x0)

    def curvature(v):
        # The map belongs to this solve alone. A synchronous CPU product
        # consumes it before the next CG callback can change the direction.
        bound.copy_(v)
        return mixed.formula.adjoint(x, residual) + lam * bound

    def product(v):
        return _apply(encoding, formula.product(x, v))

    def hessian(v):
        return curvature(v) + formula.adjoint(x, _apply(back, product(v)))

    if encoding is None:
        margin = _lower_bound(hessian, x)
    else:
        # Only the residual curvature and penalty remain voxel-local.
        # The coupled (EJ)* EJ is positive semidefinite, so dropping
        # it gives a conservative lower bound without probing all voxels.
        margin = _lower_bound(curvature, x).amin()
    tol = 2e-5
    if not (norm(gradient) <= tol * margin * (1 + norm(x))).all():
        raise RuntimeError("candidate failed the stationarity check")

    if adjoint:
        # H is symmetric under the real pairing, so the same checked
        # response solve supplies every cotangent.
        v = _solve(hessian, direction, iters, tol, norm)
        data = product(v)
        prior = lam * v
        penalty = float(((x0.double() - x.double()) * v.double()).sum())
        if not (
            torch.isfinite(data).all()
            and torch.isfinite(prior).all()
            and math.isfinite(penalty)
        ):
            raise RuntimeError("nonfinite stationary cotangent")
        return data, prior, penalty

    rhs = formula.adjoint(x, _apply(back, direction)) - dlam * (x - x0)
    if dx0 is not None:
        rhs += lam * dx0
    return _solve(hessian, rhs, iters, tol, norm)


def _solve(hessian, rhs, iters, tol, norm):
    # Balance independent blocks so that a large response cannot hide
    # a stalled voxel in CG's global residual. A coupled problem
    # requires a single scalar to preserve its equation.
    scale = norm(rhs)
    if not torch.isfinite(scale).all():
        raise RuntimeError("nonfinite sensitivity right hand side")
    if not scale.any():
        return torch.zeros_like(rhs)
    b = (rhs / scale.masked_fill(scale == 0, 1)).float()
    step = cg(hessian, b, iters=iters, check=1, tol=tol / 10)
    dx = (step * scale).float()
    if not (norm(hessian(dx) - rhs) <= tol * scale).all():
        raise RuntimeError("sensitivity solve failed the residual check")
    return dx
