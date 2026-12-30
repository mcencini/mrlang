"""Checked implicit sensitivities of voxel and paired-site echo fits."""

from copy import copy

import torch

from ._echoes import MultiEcho
from ._gauss_newton_steps import _fit_penalty
from ._linop import LinearOperator, as_given


def _pack(z):
    return torch.view_as_real(z.resolve_conj()).movedim(0, -2).flatten(-2)


def _unpack(v):
    return torch.view_as_complex(v.contiguous().unflatten(-1, (-1, 2))).movedim(-1, 0)


def _fold(z, axis):
    # Treat a pair of aliased sites as one site with twice as many maps.
    return z if axis is None else torch.cat(z.chunk(2, dim=axis), dim=0)


def _unfold(z, axis):
    return z if axis is None else torch.cat(z.chunk(2, dim=0), dim=axis)


def _normal(encoding):
    *sampling, fourier, coils = encoding.factors
    # The weights prepared for kernels are detached for trainable maps.
    maps = coils._live_weights() if "_live" in vars(coils) else as_given(coils)
    maps = maps.expand(coils.oshape)
    power = (maps.real.square() + maps.imag.square()).sum(0)
    if not sampling:
        return None, (power,)

    mask = sampling[0]
    values = as_given(mask).expand(mask.oshape)
    if "_live" in vars(mask) or values.requires_grad:
        raise NotImplementedError("implicit echo fits require fixed sampling")

    # F* M F = (I + sign T)/2, T shifts by half a field of view.
    # In a centered FFT, index n//2 rather than zero is DC.
    for axis in fourier.axes:
        n = values.shape[axis]
        if n % 2:
            continue
        shape = [1] * values.ndim
        shape[axis] = n
        even = (torch.arange(n, device=values.device) % 2 == 0).view(shape)
        for offset, pattern in enumerate((even, ~even)):
            if torch.equal(values, pattern.expand_as(values)):
                dc = n // 2 if fourier.centered else 0
                sign = 1 if dc % 2 == offset else -1
                shifted = maps.roll(n // 2, dims=axis)
                cross = (maps.conj() * shifted).sum(0) * (sign * 0.5)
                return axis, (0.5 * power, cross)
    raise NotImplementedError(
        "implicit fits need unmasked or alternating binary Sense on one even axis"
    )


def _equation(model, axis):
    # Keep model tensors as explicit arguments of the partial derivative.
    # Otherwise their contribution through the solution could be counted twice.
    fixed = copy(model)
    names = [
        name for name, value in vars(model).items() if isinstance(value, torch.Tensor)
    ]
    params = tuple(vars(fixed).pop(name) for name in names)
    if any(not (p.is_floating_point() or p.is_complex()) for p in params):
        raise TypeError("expected floating or complex model tensors")

    def gradient(x, y, x0, lam, power, *weights):
        x = _unfold(x, axis)
        if axis is not None:
            cross, *weights = weights
        f = copy(fixed)
        vars(f).update(zip(names, weights, strict=True))

        prediction, pull = torch.func.vjp(f, x)
        normal = power * prediction
        if axis is not None:
            normal = normal + cross * prediction.roll(x.shape[axis] // 2, dims=axis)
        return _fold(pull(normal - y)[0] + lam * (x - x0), axis)

    return gradient, params


def _blocks(point, pull):
    # Blocks are independent. One pullback per real block coordinate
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
    encoding: LinearOperator | None = None,
) -> torch.Tensor:
    """Attach implicit derivatives to a detached CPU echo fit.

    Supply a stationary solution of ||model(x) - y||² + lam ||x - x0||²
    with a positive penalty, from the solver of your choice. The returned
    value is unchanged. For each site or alias pair the real Hessian must be
    positive definite with condition number at most max_condition and
    the Newton correction norm at most tol * max(1, ||x||).

    Supports unsmoothed MultiEcho and InversionMultiEcho, one complex64
    CPU fit, torch.autograd.forward_ad and mixed reverse products.
    For reverse derivatives with a shared Cartesian Sense encoding,
    pass encoding=mr.Sense(maps) and y of shape (echoes, coils, *spatial).
    The prediction then becomes encoding(model(x)). An optional fixed
    binary mask may select either parity on one even spatial axis.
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
    lam = _fit_penalty(model, y, x0, lam, encoding)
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
    if encoding is None:
        axis, normal = None, (y.real.new_ones(()),)
    else:
        axis, normal = _normal(encoding)
        y = encoding.H(y)
    equation, params = _equation(model, axis)
    result = _Stationary.apply(
        equation,
        tol,
        max_condition,
        _fold(solution, axis),
        y,
        x0,
        torch.as_tensor(lam, dtype=torch.float32),
        *normal,
        *params,
    )
    return _unfold(result, axis)
