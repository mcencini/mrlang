"""Implicit positive definite CPU grid systems."""

import torch

from ._autograd import outside_transforms, plain_tensor
from ._differences import _AllValid, _spacing
from ._func_cg import _Solve
from ._vector_differences import GridDifferences


def check_load(load, iters, tol, *, real=False):
    """Check the common controls before building the grid action."""
    allowed = (torch.float32, torch.float64) if real else (torch.complex64,)
    if (
        load.device.type != "cpu"
        or load.dtype not in allowed
        or load.layout != torch.strided
        or not load.numel()
    ):
        kind = "real f32 or f64" if real else "complex64"
        raise TypeError(f"expected a nonempty {kind} CPU load")
    bounds = torch.finfo(load.real.dtype)
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("need a positive iteration cap")
    if not isinstance(tol, float) or not 32 * bounds.eps <= tol < 1:
        raise ValueError("need a tolerance in [32 eps, 1)")
    ft = torch._C._functorch
    if (
        sum(t.key() == ft.TransformType.Jvp for t in ft.get_interpreter_stack() or ())
        > 1
    ):
        raise NotImplementedError("equilibrium supports one forward level")


def check(load, shift, iters, tol, *, real=False):
    check_load(load, iters, tol, real=real)
    bounds = torch.finfo(load.real.dtype)
    if (
        not isinstance(shift, torch.Tensor)
        or shift.ndim
        or shift.dtype != load.real.dtype
        or shift.layout != torch.strided
        or shift.device.type != "cpu"
    ):
        raise TypeError("need a scalar CPU shift matching the load precision")
    if not bool(_AllValid.apply(torch.isfinite(shift) & (shift >= bounds.tiny))):
        raise ValueError("need a positive normal-range shift")


def check_mask(load, prescribed):
    if (
        not isinstance(prescribed, torch.Tensor)
        or prescribed.dtype != torch.bool
        or prescribed.device != load.device
        or prescribed.layout != torch.strided
        or prescribed.shape != load.shape
    ):
        raise ValueError("prescribed must be a boolean mask matching the load")


def constraints(load, prescribed, values, active=None):
    """Validate Dirichlet data and separate prescribed and free components."""
    check_mask(load, prescribed)
    if active is not None and not bool(_AllValid.apply(~prescribed | active)):
        raise ValueError("prescribed must be a subset of active sites")
    if (
        not isinstance(values, torch.Tensor)
        or values.dtype != load.dtype
        or values.device != load.device
        or values.layout != torch.strided
        or values.shape != load.shape
    ):
        raise TypeError("Dirichlet values must match the load")
    lift = torch.where(prescribed, values, 0)
    if not bool(_AllValid.apply(torch.isfinite(lift))):
        raise ValueError("need finite values at prescribed sites")
    free = ~prescribed if active is None else active & ~prescribed
    return free, lift


def solve(
    grid,
    load,
    material,
    action,
    shift,
    iters,
    tol,
    *,
    prescribed=None,
    values=None,
    active=None,
    lift_force=None,
):
    """Lift prescribed degrees of freedom before implicit differentiation.

    An affine law can supply the force at the lift directly. Its constant
    part then belongs in lift_force only, never in the linear CG action.
    """
    if prescribed is not None or values is not None:
        free, lift = constraints(load, prescribed, values, active)
        force = (
            action(grid, lift, *material) if lift_force is None else lift_force(lift)
        )
        rhs = torch.where(free, load - force, 0)

        anchored = shift is None

        def restricted(geometry, x, projection, *coefficients):
            # Both projections are necessary for the symmetric CG rule.
            result = projection * action(geometry, projection * x, *coefficients)
            if anchored:
                # The Dirichlet interior is independently anchored. Give the
                # eliminated coordinates identity rows to keep full rank.
                return result + (1 - projection) * x
            return result

        correction = _solve(
            grid, rhs, (free.float(), *material), restricted, shift, iters, tol
        )
        return torch.where(free, correction, lift)

    rhs = load if active is None else torch.where(active, load, 0)
    return _solve(grid, rhs, material, action, shift, iters, tol)


def _solve(grid, load, material, action, shift, iters, tol):
    """Bind coefficients and spacing to the implicit CG rule."""
    h = _spacing(grid.spacing, len(grid.boundary), load.real.dtype)
    axes, boundary, scheme = grid.axes, grid.boundary, grid.scheme

    def evaluate(x, weights):
        *coefficients, spacing = weights
        geometry = GridDifferences(
            axes, spacing=spacing, boundary=boundary, scheme=scheme
        )
        return action(geometry, x, *coefficients)

    with outside_transforms():
        fixed = tuple(plain_tensor(v).detach() for v in (*material, h))

    def normal(x):
        return evaluate(x, fixed)

    normal.ishape = tuple(load.shape)
    return _Solve.apply(
        load, shift, normal, evaluate, (iters, tol, 1, None), *material, h
    )
