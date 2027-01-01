"""Checked implicit sensitivities of voxel and Cartesian alias group echo fits."""

from copy import copy

import torch

from ._autograd import live
from ._echoes import InversionMultiEcho, MultiEcho
from ._gauss_newton_steps import _fit_penalty, _fit_signal
from ._joint import LookLocker
from ._least_squares import _aliases
from ._linop import LinearOperator, as_given


def _pack(z):
    return torch.view_as_real(z.resolve_conj()).movedim(0, -2).flatten(-2)


def _unpack(v):
    return torch.view_as_complex(v.contiguous().unflatten(-1, (-1, 2))).movedim(-1, 0)


def _fold(z, grid):
    return z if grid is None else grid.group(z).flatten(0, 1)


def _unfold(z, grid):
    if grid is None:
        return z
    blocks = z.unflatten(0, (-1, grid.count))
    return grid.interleave(blocks).reshape(-1, *grid.coils.ishape)


def _power(maps, gain_power):
    power = maps.real.square() + maps.imag.square()
    if gain_power is None:
        return power.sum(0)
    return torch.einsum("ec,c...->e...", gain_power, power)


def _normal(encoding, gain_power):
    encoding._renew()
    *sampling, _, coils = encoding.factors
    # The weights prepared for kernels are detached for trainable maps.
    maps = coils._live_weights() if "_live" in vars(coils) else as_given(coils)
    maps = maps.expand(coils.oshape)
    if not sampling:
        return None, _power(maps, gain_power)

    mask = sampling[0]
    if "_live" in vars(mask) or as_given(mask).requires_grad:
        raise NotImplementedError("implicit echo fits require fixed sampling")

    # A positive penalty can make the local Hessian definite even with
    # fewer coils than aliases. The spectral checks below decide this.
    grid = _aliases(encoding, 4, for_solve=False)
    if grid is None:
        raise NotImplementedError(
            "implicit fits need a regular grid of at most 4 aliases"
        )
    columns = grid.group(maps)
    phase = grid.phase(maps.device)
    if phase is not None:
        phase = phase.to(columns.dtype).view(-1, *([1] * (columns.ndim - 2)))
        columns = columns * phase
    if grid.gain is not None:
        gain = grid.gain.float().view(-1, *([1] * (columns.ndim - 1)))
        columns = columns * gain
    if grid.count == 1:
        return None, _power(columns[:, 0], gain_power)
    if gain_power is None:
        gram = torch.einsum("ci...,cj...->ij...", columns.conj(), columns)
    else:
        gram = torch.einsum(
            "ec,ci...,cj...->eij...",
            gain_power.to(columns.dtype),
            columns.conj(),
            columns,
        )
    return grid, gram / grid.count


def _equation(model, grid, per_echo):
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
        x = _unfold(x, grid)
        f = copy(fixed)
        vars(f).update(zip(names, weights, strict=True))

        prediction, pull = torch.func.vjp(_fit_signal(f), x)
        if grid is None:
            normal = power * prediction
        else:
            layout = "eij...,ej...->ei..." if per_echo else "ij...,ej...->ei..."
            local = torch.einsum(layout, power, grid.group(prediction))
            normal = _unfold(local.flatten(0, 1), grid)
        return _fold(pull(normal - y)[0] + lam * (x - x0), grid)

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
    model: MultiEcho | InversionMultiEcho | LookLocker,
    y: torch.Tensor,
    x0: torch.Tensor,
    *,
    solution: torch.Tensor,
    lam: float | torch.Tensor,
    tol: float = 1e-5,
    max_condition: float = 1e4,
    encoding: LinearOperator | None = None,
    gains: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attach implicit derivatives to a detached CPU or CUDA echo fit.

    Supply a stationary solution of ||model(x) - y||² + lam ||x - x0||²
    with a positive penalty, from the solver of your choice. The returned
    value is unchanged. For each site or alias group the real Hessian must be
    positive definite with condition number at most max_condition and
    the Newton correction norm at most tol * max(1, ||x||).

    Supports unsmoothed MultiEcho and InversionMultiEcho, and LookLocker
    and LookLockerT1 without interpolation. One complex64 CPU or CUDA fit,
    torch.autograd.forward_ad and mixed reverse products.
    For sensitivities with a shared Cartesian Sense encoding,
    pass encoding=mr.Sense(maps) and y of shape (echoes, coils, *spatial).
    The prediction then becomes encoding(model(x)). An optional fixed
    mask may select a regular product grid of at most four aliases,
    with constant nonzero acquired magnitude per coil. Optional gains
    of shape (echoes, coils) multiply the predicted samples, leaving y
    in measured coordinates. Use finite float32 or complex64 values on the same device.
    These gains can be learned and can vanish.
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
    gain_power = None
    if gains is not None:
        if encoding is None:
            raise ValueError("gains require a Cartesian Sense encoding")
        if (
            not isinstance(gains, torch.Tensor)
            or gains.dtype not in (torch.float32, torch.complex64)
            or gains.device != x0.device
            or gains.layout != torch.strided
        ):
            raise TypeError(
                "gains must be float32 or complex64 tensors on the start device"
            )
        if gains.shape != y.shape[:2]:
            raise ValueError("gains must have shape (echoes, coils)")
        if not bool(torch.isfinite(gains).all()):
            raise ValueError("gains must be finite")
        # Square components directly for the second derivative at zero.
        gain_power = gains.real.square()
        if gains.is_complex():
            gain_power = gain_power + gains.imag.square()
        y = y * gains.conj().reshape(*gains.shape, *([1] * (y.ndim - 2)))
    if encoding is None:
        grid, normal = None, y.real.new_ones(())
    else:
        grid, normal = _normal(encoding, gain_power)
        # Under no_grad a regular operator application only propagates
        # input tangents. Use the live adjoint for a tangent of the maps
        # too, then discard the temporary reverse graph.
        if (
            not torch.is_grad_enabled()
            and torch.autograd.forward_ad._current_level >= 0
            and live(encoding)
        ):
            with torch.enable_grad():
                adjoint = encoding.H(y)
            y = adjoint.clone()
        else:
            y = encoding.H(y)
    equation, params = _equation(model, grid, gains is not None)
    result = _Stationary.apply(
        equation,
        tol,
        max_condition,
        _fold(solution, grid),
        y,
        x0,
        torch.as_tensor(lam, dtype=torch.float32, device=x0.device),
        normal,
        *params,
    )
    return _unfold(result, grid)
