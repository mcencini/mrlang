"""Matrix-free implicit differentiation of a stable shifted StVK equilibrium."""

import math
from typing import NamedTuple

import torch

from ._cg_steps import _check_steps
from ._differences import _spacing
from ._elasticity import _check_eigenstrain, _dominant
from ._finite_strain import (
    _anisotropic_material,
    _green,
    _supports,
    _with_reaction,
    anisotropic_stvk,
)
from ._grid_equilibrium import _solve, check
from ._vector_differences import GridDifferences


class _Problem(NamedTuple):
    axes: tuple
    boundary: tuple
    scheme: str
    iters: int
    cg_iters: int
    tol: float

    def grid(self, h):
        return GridDifferences(
            self.axes, spacing=h, boundary=self.boundary, scheme=self.scheme
        )

    def check_stress(self, stress, h, shift):
        # The material part of the Hessian is nonnegative. Bound the
        # negative geometric term using ||D_i|| <= 2/h_i for each axis.
        if not bool(torch.isfinite(stress).all()):
            raise ArithmeticError("nonfinite StVK stress")
        eig = torch.linalg.eigvalsh(stress.double())
        margin = 32 * torch.finfo(stress.dtype).eps * eig.abs().amax()
        negative = (margin - eig.amin()).clamp_min(0)
        bound = negative * sum(4 / h[a].double().square() for a in self.axes)
        if not bool(shift > bound):
            raise ArithmeticError("cannot establish stable shifted StVK tangent")

    def rhs(self, point, free, load, c, shift, h, rest, lift, *springs, checked=False):
        # Differentiating this mixed output at fixed free coordinates
        # includes both the lift's force and direct prescribed motion.
        grid = self.grid(h)
        u = torch.where(free, point, lift)
        _, force, _ = _green(
            grid,
            u,
            _anisotropic_material(grid, c),
            None,
            rest,
            check=(
                (lambda stress: self.check_stress(stress, h, shift))
                if checked
                else None
            ),
        )
        residual = load - force - shift * u
        if springs:
            rate, anchor = springs
            residual = residual + rate * (anchor - u)
        return torch.where(free, residual, lift)

    def solve(self, rhs, point, free, _load, c, shift, h, rest, _lift, *springs):
        """Apply the inverse of the shifted tangent on the free subspace."""

        def tangent(grid, p, projection, u, stiffness, eigenstrain, *rates):
            _, _, out = anisotropic_stvk(
                grid, u, stiffness, direction=p * projection, eigenstrain=eigenstrain
            )
            if rates:
                out = out + rates[0] * p
            return projection * out

        rhs = torch.where(free, rhs, 0)
        # Grid CG checks Euclidean norms in FP64. Reject a nonzero
        # tolerance target whose square can underflow in that check.
        if rhs.dtype == torch.float64:
            peak = rhs.detach().abs().amax()
            if 0 < peak < math.sqrt(torch.finfo(rhs.dtype).tiny) / self.tol:
                raise ArithmeticError("CG residual below checkable range")
        return _solve(
            self.grid(h),
            rhs,
            (free.to(point.dtype), point, c, rest, *springs[:1]),
            tangent,
            shift,
            self.cg_iters,
            self.tol,
        )


def _norm(x):
    # Avoid accepting a nonzero residual whose squared norm underflows.
    magnitude = x.abs().amax().double()
    return magnitude if not magnitude else magnitude * (x.double() / magnitude).norm()


class _Root(torch.autograd.Function):
    @staticmethod
    def forward(problem, free, start, *params):
        load, _, _, _, _, lift, *_ = params
        point = torch.where(free, start, lift)
        scale = _norm(torch.where(free, load, 0))
        # A nonzero lift or eigenstrain can drive the system with zero load.
        base = torch.where(free, problem.rhs(lift, free, *params), 0)
        scale = torch.maximum(scale, _norm(base))
        for step in range(problem.iters + 1):
            residual = problem.rhs(point, free, *params, checked=True)
            error = _norm(torch.where(free, residual, 0))
            if not (math.isfinite(error) and math.isfinite(scale)):
                raise ArithmeticError("nonfinite StVK residual")
            if error <= problem.tol * scale:
                return point
            if step == problem.iters:
                raise RuntimeError("Newton equilibrium failed the free residual check")
            point = torch.where(
                free, point + problem.solve(residual, point, free, *params), lift
            )

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.problem, free, _, *params = inputs
        ctx.save_for_forward(output, free, *params)
        ctx.save_for_backward(output, free, *params)

    @staticmethod
    def backward(ctx, g):
        point, free, *params = ctx.saved_tensors
        z = ctx.problem.solve(g, point, free, *params)
        _, pull = torch.func.vjp(
            lambda *args: ctx.problem.rhs(point, free, *args), *params
        )
        return None, None, None, *pull(torch.where(free, z, g))

    @staticmethod
    def jvp(ctx, _problem, _free, _start, *changes):
        point, free, *params = ctx.saved_tensors
        _, rhs = torch.func.jvp(
            lambda *args: ctx.problem.rhs(point, free, *args), tuple(params), changes
        )
        return torch.where(free, ctx.problem.solve(rhs, point, free, *params), rhs)


def anisotropic_stvk_equilibrium(
    grid,
    load,
    stiffness,
    *,
    shift,
    iters,
    cg_iters,
    tol,
    x0=None,
    eigenstrain=None,
    prescribed=None,
    values=None,
    springs=None,
    return_reaction=False,
):
    """Solve a stable shifted finite-strain equilibrium on a real CPU grid.

    Newton and linear solve counts are caps. Check the free residual,
    including at the final point, and the shifted tangent at every iterate.
    Derivatives describe the local solution branch. The starting field
    selects a branch but receives no derivative. Optional springs=(rate,
    anchor) add componentwise restoring forces. With return_reaction, also
    return support forces at prescribed components.
    """
    check(load, shift, iters, tol, real=True)
    _check_steps(cg_iters, None)
    _dominant(grid, load, stiffness)
    h = _spacing(grid.spacing, len(grid.boundary), load.dtype)
    if x0 is None:
        x0 = torch.zeros_like(load)
    elif (
        x0.shape != load.shape
        or x0.dtype != load.dtype
        or x0.device != load.device
        or x0.layout != load.layout
    ):
        raise ValueError("x0 must match the load")
    if eigenstrain is None:
        eigenstrain = load.new_zeros((len(grid.pairs), *load.shape[1:]))
    _check_eigenstrain(grid, load, eigenstrain)
    free, lift, support = _supports(load, prescribed, values, springs, return_reaction)
    problem = _Problem(grid.axes, grid.boundary, grid.scheme, iters, cg_iters, tol)
    u = _Root.apply(
        problem, free, x0, load, stiffness, shift, h, eigenstrain, lift, *support
    )
    if return_reaction:
        return _with_reaction(
            grid, u, load, stiffness, shift, eigenstrain, prescribed, values, springs
        )
    return u
