"""Matrix-free shifted solves under torch.func transformations."""

import math

import torch

from ._autograd import live, outside_transforms
from ._carried import WITHIN
from ._linop import LinearOperator


def transformed(normal, b, lam, *, iters, tol, check, precond):
    from ._solvers import _weighted_normal

    if (
        not isinstance(normal, LinearOperator)
        or b.device.type not in ("cpu", "cuda")
        or b.dtype not in (torch.float32, torch.complex64)
    ):
        raise NotImplementedError(
            "torch.func CG needs a linear operator and CPU or CUDA float32/complex64"
        )
    if isinstance(lam, torch.Tensor):
        if lam.ndim or not lam.is_floating_point() or lam.device != b.device:
            raise ValueError("need a scalar real shift on the image device")
    else:
        if not isinstance(lam, int | float):
            raise ValueError("need a scalar real shift on the image device")
        lam = b.real.new_tensor(lam, dtype=torch.float64)
    if precond is not None and (
        not isinstance(precond, LinearOperator) or live(precond)
    ):
        raise NotImplementedError(
            "torch.func CG requires a fixed linear preconditioner"
        )
    if not math.isfinite(tol) or tol < 0:
        raise ValueError("torch.func CG requires a finite nonnegative tolerance")
    evaluate, weights = _weighted_normal(normal)
    if live(normal) and not weights:
        raise NotImplementedError("unsupported trainable normal in torch.func CG")
    return _Solve.apply(
        b, lam, normal, evaluate, (iters, tol, check, precond), *weights
    )


def _check_residual(normal, b, x, shift, tol):
    """Check the original equation independently for each leading image."""
    limit = max(float(tol), 32 * torch.finfo(b.dtype).eps)
    size = math.prod(normal.ishape)
    for rhs, solution in zip(b.reshape(-1, size), x.reshape(-1, size), strict=True):
        applied = normal(solution.reshape(normal.ishape))
        # Keep one extra residual buffer and accumulate norms in double.
        residual = torch.add(applied.flatten(), solution, alpha=shift)
        residual.sub_(rhs)
        del applied
        error = torch.linalg.vector_norm(
            residual, dtype=torch.complex128 if residual.is_complex() else torch.float64
        )
        scale = torch.linalg.vector_norm(
            rhs, dtype=torch.complex128 if rhs.is_complex() else torch.float64
        )
        del residual
        if not (
            torch.isfinite(error) and torch.isfinite(scale) and error <= limit * scale
        ):
            raise RuntimeError(
                "torch.func CG failed the residual check for an implicit solve. "
                "Increase iters or use cg_steps for finite iterations."
            )


class _Solve(torch.autograd.Function):
    """Pass each learned weight explicitly so transforms can see it.

    The native primal uses the bound operator. Residual derivatives hold
    x fixed in the inner transform and keep it live for outer transforms.
    """

    @staticmethod
    def sensitivity(ctx, rhs, shift, weights):
        iters, tol, check, precond = ctx.settings
        settings = iters, max(tol, WITHIN.get()), check, precond
        return _Solve.apply(
            rhs.contiguous(), shift, ctx.normal, ctx.evaluate, settings, *weights
        )

    @staticmethod
    def forward(b, shift, normal, evaluate, settings, *weights):
        from ._solvers import cg

        iters, tol, check, precond = settings
        # A mapped scalar has no single value until vmap has selected a lane.
        # Only private, independently anchored systems omit the shift.
        # Public transformed CG always supplies a tensor, including for 0.
        value = 0.0 if shift is None else float(shift)
        if shift is not None and not 0 < value < math.inf:
            raise NotImplementedError("torch.func CG requires a positive shift")
        with outside_transforms():
            x = cg(
                normal,
                b,
                lam=value,
                iters=iters,
                tol=tol,
                check=check,
                precond=precond,
            )
            _check_residual(normal, b, x, value, tol)
            return x

    @staticmethod
    def vmap(info, in_dims, b, shift, normal, evaluate, settings, *weights):
        # Keep each shift paired with its own residual, including in the
        # adjoint and tangent solves. The bound operator remains shared.
        axis, shift_axis, _, _, _, *weight_axes = in_dims
        if any(d is not None for d in weight_axes):
            raise NotImplementedError("torch.func CG requires shared operator weights")
        if not info.batch_size:
            raise ValueError("torch.func CG requires a nonempty mapped batch")
        solutions = []
        for i in range(info.batch_size):
            rhs = b if axis is None else b.select(axis, i)
            lam = shift if shift_axis is None else shift.select(shift_axis, i)
            solutions.append(
                _Solve.apply(
                    rhs.contiguous(), lam, normal, evaluate, settings, *weights
                )
            )
        return torch.stack(solutions), 0

    @staticmethod
    def setup_context(ctx, inputs, output):
        b, shift, ctx.normal, ctx.evaluate, ctx.settings, *weights = inputs
        ctx.real_rhs = not b.is_complex()
        ctx.save_for_forward(output, shift, *weights)
        ctx.save_for_backward(output, shift, *weights)

    @staticmethod
    def backward(ctx, g):
        x, shift, *weights = ctx.saved_tensors
        w = _Solve.sensitivity(ctx, g, shift, weights)
        partials = ()
        if weights:
            _, pull = torch.func.vjp(lambda *v: ctx.evaluate(x, v), *weights)
            partials = pull(-w)
        return (
            w.real if ctx.real_rhs else w,
            None if shift is None else -(w.conj() * x).real.sum().to(shift),
            None,
            None,
            None,
            *partials,
        )

    @staticmethod
    def jvp(ctx, db, ds, _normal, _evaluate, _settings, *dw):
        x, shift, *weights = ctx.saved_tensors
        rhs = db if shift is None else db - ds * x
        if weights:
            _, change = torch.func.jvp(
                lambda *v: ctx.evaluate(x, v), tuple(weights), dw
            )
            rhs = rhs - change
        # A scalar complex loss can promote the tangent of an adjoint
        # right hand side to complex128. Its implicit solve uses the
        # same complex64 operator and spacing as the primal.
        if x.dtype == torch.complex64 and rhs.dtype == torch.complex128:
            rhs = rhs.to(x.dtype)
        return _Solve.sensitivity(ctx, rhs, shift, weights)
