"""Implicit shifted CPU systems for positive semidefinite grid actions."""

import torch

from ._autograd import outside_transforms, plain_tensor
from ._differences import _AllValid, _spacing
from ._func_cg import _Solve
from ._vector_differences import GridDifferences


def check(load, shift, iters, tol):
    """Check the common controls before building the grid action."""
    if (
        load.device.type != "cpu"
        or load.dtype != torch.complex64
        or load.layout != torch.strided
        or not load.numel()
    ):
        raise TypeError("expected a nonempty complex64 CPU load")
    bounds = torch.finfo(torch.float32)
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError("need a positive iteration cap")
    if not isinstance(tol, float) or not 32 * bounds.eps <= tol < 1:
        raise ValueError("need a tolerance in [32 float32 eps, 1)")
    if (
        not isinstance(shift, torch.Tensor)
        or shift.ndim
        or shift.dtype != torch.float32
        or shift.device.type != "cpu"
    ):
        raise TypeError("need a scalar float32 CPU shift")
    ft = torch._C._functorch
    if (
        sum(t.key() == ft.TransformType.Jvp for t in ft.get_interpreter_stack() or ())
        > 1
    ):
        raise NotImplementedError("equilibrium supports one forward level")
    if not bool(_AllValid.apply(torch.isfinite(shift) & (shift >= bounds.tiny))):
        raise ValueError("need a positive normal-range shift")


def solve(grid, load, material, action, shift, iters, tol):
    """After check(), bind coefficients and spacing to the implicit CG rule."""
    h = _spacing(grid.spacing, len(grid.boundary), torch.float32)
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
