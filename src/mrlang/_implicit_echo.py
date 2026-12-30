"""Checked implicit sensitivities of voxelwise echo fits."""

from copy import copy

import torch

from ._echoes import MultiEcho
from ._gauss_newton_steps import _fit_penalty


def _pack(z):
    return torch.view_as_real(z.resolve_conj()).movedim(0, -2).flatten(-2)


def _unpack(v):
    return torch.view_as_complex(v.contiguous().unflatten(-1, (-1, 2))).movedim(-1, 0)


def _equation(model):
    # Keep model tensors as explicit arguments of the partial derivative.
    # Otherwise their contribution through the solution could be counted twice.
    fixed = copy(model)
    names = [
        name for name, value in vars(model).items() if isinstance(value, torch.Tensor)
    ]
    params = tuple(vars(fixed).pop(name) for name in names)
    if any(not (p.is_floating_point() or p.is_complex()) for p in params):
        raise TypeError("expected floating or complex model tensors")

    def gradient(x, y, x0, lam, *weights):
        f = copy(fixed)
        vars(f).update(zip(names, weights, strict=True))

        def data(z):
            residual = f(z) - y
            return 0.5 * torch.view_as_real(residual).square().sum()

        return torch.func.grad(data)(x) + lam * (x - x0)

    return gradient, params


def _blocks(point, pull):
    # Spatial sites are independent. One pullback per real map coordinate
    # supplies that column of every local transposed Hessian at once.
    columns = []
    for i in range(len(point)):
        for value in (1, 1j):
            direction = torch.zeros_like(point)
            direction[i] = value
            columns.append(_pack(pull(direction)[0]))
    return torch.stack(columns, -1).double()


def _solve(h, vector):
    answer = torch.linalg.solve(h, _pack(vector).double().unsqueeze(-1))
    if not bool(torch.isfinite(answer.float()).all()):
        raise ArithmeticError("nonfinite echo sensitivity solve")
    return _unpack(answer.squeeze(-1).float())


class _Stationary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, equation, tol, max_condition, solution, *args):
        x = solution.clone()
        gradient, pull = torch.func.vjp(lambda z: equation(z, *args), x)
        h = _blocks(x, pull)
        if not bool(torch.isfinite(h).all() and torch.isfinite(gradient).all()):
            raise ArithmeticError("nonfinite echo optimality system")
        eigen = torch.linalg.eigvalsh((h + h.mT) * 0.5)
        if bool((eigen[..., 0] <= 0).any()):
            raise ArithmeticError("echo Hessian must be positive definite")
        if bool((eigen[..., -1] > max_condition * eigen[..., 0]).any()):
            raise ArithmeticError("ill-conditioned echo Hessian")
        correction = _solve(h.mT, gradient)
        if bool(
            (
                _pack(correction).double().norm(dim=-1)
                > tol * _pack(x).double().norm(dim=-1).clamp_min(1)
            ).any()
        ):
            raise ArithmeticError("echo fit failed stationarity check")
        ctx.equation = equation
        # The saved output carries the implicit dependence of the Hessian
        # and the mixed partials on the solution for a second backward.
        ctx.save_for_backward(x, *args)
        ctx.save_for_forward(x, *args)
        return x

    @staticmethod
    def jvp(ctx, _equation, _tol, _limit, _candidate, *tangents):
        x, *args = ctx.saved_tensors
        _, pull = torch.func.vjp(ctx.equation, x, *args)
        # A forward AD level is active. Transpose the linear parameter
        # pullback to form G_p dp without opening a second forward level.
        _, push = torch.func.vjp(lambda v: pull(v)[1:], torch.zeros_like(x))
        (rhs,) = push(tangents)
        return _solve(_blocks(x, pull).mT, -rhs)

    @staticmethod
    def backward(ctx, cotangent):
        x, *args = ctx.saved_tensors
        _, pull = torch.func.vjp(ctx.equation, x, *args)
        adjoint = _solve(_blocks(x, pull), cotangent)
        products = pull(-adjoint)[1:]
        if not all(bool(torch.isfinite(p).all()) for p in products):
            raise ArithmeticError("nonfinite echo gradient")
        return None, None, None, None, *products


def implicit_echo_fit(
    model: MultiEcho,
    y: torch.Tensor,
    x0: torch.Tensor,
    *,
    solution: torch.Tensor,
    lam: float | torch.Tensor,
    tol: float = 1e-5,
    max_condition: float = 1e4,
) -> torch.Tensor:
    """Attach implicit derivatives to a detached CPU echo fit.

    Supply a stationary solution of ||model(x) - y||² + lam ||x - x0||²
    with a positive penalty, from the solver of your choice. The returned
    value is unchanged. For each voxel the full real Hessian must be
    positive definite with condition number at most max_condition and
    the Newton correction norm at most tol * max(1, ||x||).

    Supports unsmoothed MultiEcho and InversionMultiEcho, one complex64
    CPU fit, torch.autograd.forward_ad and mixed reverse products.
    Checks are local to the supplied branch. The candidate must carry
    neither a gradient history nor a forward tangent. For finite
    iterations use :func:`gauss_newton_steps`.
    """
    if torch._C._are_functorch_transforms_active():
        raise NotImplementedError(
            "implicit_echo_fit does not support torch.func transforms"
        )
    if (
        solution.requires_grad
        or torch.autograd.forward_ad.unpack_dual(solution).tangent is not None
    ):
        raise ValueError("supply a detached solution for implicit differentiation")
    lam = _fit_penalty(model, y, x0, lam)
    if (
        solution.shape != x0.shape
        or solution.dtype != x0.dtype
        or solution.device != x0.device
        or solution.layout != x0.layout
    ):
        raise ValueError("solution must match x0")
    if type(tol) not in (int, float) or not 0 < tol <= 1e-2:
        raise ValueError("tol must be positive and at most 0.01")
    if type(max_condition) not in (int, float) or not 1 <= max_condition <= 1e5:
        raise ValueError("max_condition must be between 1 and 100000")
    equation, params = _equation(model)
    return _Stationary.apply(
        equation,
        tol,
        max_condition,
        solution,
        y,
        x0,
        torch.as_tensor(lam, dtype=torch.float32),
        *params,
    )
