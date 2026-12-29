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
        or b.device.type != "cpu"
        or b.dtype not in (torch.float32, torch.complex64)
    ):
        raise NotImplementedError(
            "torch.func CG needs a linear operator and float32 or complex64 CPU data"
        )
    if isinstance(lam, torch.Tensor):
        if lam.ndim or not lam.is_floating_point() or lam.device != b.device:
            raise ValueError("need a scalar real CPU shift")
    else:
        if not isinstance(lam, int | float):
            raise ValueError("need a scalar real CPU shift")
        lam = b.real.new_tensor(lam, dtype=torch.float64)
    if not 0 < float(lam.detach()) < math.inf:
        raise NotImplementedError("torch.func CG requires a positive shift")
    if precond is not None and (
        not isinstance(precond, LinearOperator) or live(precond)
    ):
        raise NotImplementedError(
            "torch.func CG requires a fixed linear preconditioner"
        )
    evaluate, weights = _weighted_normal(normal)
    if live(normal) and not weights:
        raise NotImplementedError("unsupported trainable normal in torch.func CG")
    return _Solve.apply(
        b, lam, normal, evaluate, (iters, tol, check, precond), *weights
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
        with outside_transforms():
            return cg(
                normal,
                b,
                lam=float(shift),
                iters=iters,
                tol=tol,
                check=check,
                precond=precond,
            )

    @staticmethod
    def vmap(info, in_dims, b, shift, normal, evaluate, settings, *weights):
        # The bound operator and scalar shift are shared. Map independent
        # right hand sides, including those from batched tangent products.
        axis, shift_axis, _, _, _, *weight_axes = in_dims
        if (
            axis is None
            or shift_axis is not None
            or any(d is not None for d in weight_axes)
        ):
            raise NotImplementedError("torch.func CG only maps right hand sides")
        return (
            torch.stack(
                [
                    _Solve.apply(
                        r.contiguous(), shift, normal, evaluate, settings, *weights
                    )
                    for r in b.unbind(axis)
                ]
            ),
            0,
        )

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
            -(w.conj() * x).real.sum().to(shift),
            None,
            None,
            None,
            *partials,
        )

    @staticmethod
    def jvp(ctx, db, ds, _normal, _evaluate, _settings, *dw):
        x, shift, *weights = ctx.saved_tensors
        rhs = db - ds * x
        if weights:
            _, change = torch.func.jvp(
                lambda *v: ctx.evaluate(x, v), tuple(weights), dw
            )
            rhs = rhs - change
        return _Solve.sensitivity(ctx, rhs, shift, weights)
