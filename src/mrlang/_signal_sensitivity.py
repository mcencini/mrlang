"""Checked response of an unencoded stationary voxel fit."""

import math

import torch

from ._autograd import tracked
from ._solvers import cg


def _check(tensor, shape, dtype):
    if tensor.device.type != "cpu" or tensor.dtype != dtype:
        raise TypeError(f"expected a CPU tensor of dtype {dtype}")
    if tensor.shape != shape:
        raise ValueError(f"expected shape {tuple(shape)}")
    if tracked(tensor) or not torch.isfinite(tensor).all():
        raise ValueError("stationary sensitivities require finite detached inputs")


def _norm(v):
    return torch.linalg.vector_norm(v.double(), dim=-1, keepdim=True)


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


def response(formula, mixed, bound, y, x0, dy, lam, dx0, dlam, iters):
    if not isinstance(iters, int) or iters < 1:
        raise ValueError("iters must be positive")
    if (
        not all(isinstance(v, int | float) and math.isfinite(v) for v in (lam, dlam))
        or lam <= 0
    ):
        raise ValueError("expected finite real scalars with positive lam")
    x = mixed.x
    _check(x, x.shape, torch.float32)
    _check(x0, x.shape, x.dtype)
    if dx0 is not None:
        _check(dx0, x.shape, x.dtype)
    _check(y, mixed.oshape, torch.complex64)
    _check(dy, y.shape, y.dtype)
    residual = formula.signal(x) - y
    gradient = formula.adjoint(x, residual) + lam * (x - x0)

    def hessian(v):
        # The map belongs to this solve alone. A synchronous CPU product
        # consumes it before the next CG callback can change the direction.
        bound.copy_(v)
        jtj = formula.adjoint(x, formula.product(x, bound))
        return jtj + mixed.formula.adjoint(x, residual) + lam * bound

    margin = _lower_bound(hessian, x)
    tol = 2e-5
    if not (_norm(gradient) <= tol * margin * (1 + _norm(x))).all():
        raise RuntimeError("candidate failed the stationarity check")

    rhs = formula.adjoint(x, dy.resolve_conj().resolve_neg()) - dlam * (x - x0)
    if dx0 is not None:
        rhs += lam * dx0
    # Balance independent blocks so that a large response cannot hide
    # a stalled voxel in CG's global residual.
    scale = _norm(rhs)
    if not torch.isfinite(scale).all():
        raise RuntimeError("nonfinite sensitivity right hand side")
    if not scale.any():
        return torch.zeros_like(x)
    b = (rhs / scale.masked_fill(scale == 0, 1)).float()
    step = cg(hessian, b, iters=iters, check=1, tol=tol / 10)
    dx = (step * scale).float()
    if not (_norm(hessian(dx) - rhs) <= tol * scale).all():
        raise RuntimeError("sensitivity solve failed the residual check")
    return dx
