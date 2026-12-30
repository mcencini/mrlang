"""Public CPU interface for stable finite-strain equilibrium."""

from collections.abc import Sequence
from typing import Literal

import torch

from ._stvk_equilibrium import anisotropic_stvk_equilibrium, neo_hookean_equilibrium
from ._vector_differences import GridDifferences


def elastic_equilibrium(
    load: torch.Tensor,
    *,
    material: Literal["stvk", "neo_hookean"],
    axes: Sequence[int],
    spacing: Sequence[float] | torch.Tensor,
    boundary: Sequence[str],
    scheme: Literal["forward", "backward", "central"],
    shift: torch.Tensor,
    iters: int,
    cg_iters: int,
    tol: float,
    stiffness: torch.Tensor | None = None,
    lam: torch.Tensor | None = None,
    mu: torch.Tensor | None = None,
    eigenstrain: torch.Tensor | None = None,
    x0: torch.Tensor | None = None,
    prescribed: torch.Tensor | None = None,
    values: torch.Tensor | None = None,
    springs: tuple[torch.Tensor, torch.Tensor] | None = None,
    return_reaction: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Solve a shifted nonlinear elastic equilibrium on a real CPU grid.

    Requires generated CPU stencils from a prebuilt bundle or a built
    compiler with MRLANG_JIT=1.
    load has shape (len(axes), *grid) and dtype float32 or float64.
    Components follow axes, numbered within the grid. Give spacing and
    boundary ("zero", "clamp" or "periodic") for every grid dimension.

    "stvk" takes stiffness, a strictly diagonally dominant positive
    material in packed upper row order, shared or sitewise. Strain
    channels are diagonal then strict upper in row order, shear scaled
    by sqrt(2). Optional eigenstrain uses these channels at every site.
    "neo_hookean" takes nonnegative Lamé tensors lam and mu, scalar or
    grid-shaped. All real fields and the positive scalar shift tensor
    must match the load precision.

    Fix displacement components with a boolean prescribed mask and
    matching values. Optional springs=(rate, anchor) and all support
    fields have the load shape. Return displacement, or displacement
    and the force of the supports on the body with return_reaction=True.

    iters and cg_iters cap Newton steps and inner CG iterations. tol is
    relative, at least 32 machine epsilons and less than one. Stability
    or residual check failures raise. Derivatives describe the selected
    local root. x0 selects a branch and has no implicit derivative.
    """
    if torch.is_autocast_enabled("cpu"):
        raise NotImplementedError("elastic equilibrium requires CPU autocast off")
    ft = torch._C._functorch
    stack = [t.key() for t in ft.get_interpreter_stack() or ()]
    if ft.TransformType.Vmap in stack:
        raise NotImplementedError("elastic equilibrium does not support vmap")
    if (
        torch.autograd.forward_ad._current_level >= 0
        and ft.TransformType.Jvp not in stack
    ):
        raise NotImplementedError("use torch.func.jvp for elastic equilibrium")

    if not isinstance(load, torch.Tensor):
        raise TypeError("expected a load tensor")
    if not isinstance(return_reaction, bool):
        raise TypeError("return_reaction must be a boolean")
    if x0 is not None and not isinstance(x0, torch.Tensor):
        raise TypeError("x0 must be a displacement tensor")
    if material == "stvk":
        if not isinstance(stiffness, torch.Tensor) or lam is not None or mu is not None:
            raise ValueError("stvk requires a stiffness tensor and no Lamé parameters")
        solve = anisotropic_stvk_equilibrium
        parameters = dict(stiffness=stiffness, eigenstrain=eigenstrain)
    elif material == "neo_hookean":
        if stiffness is not None or eigenstrain is not None:
            raise ValueError("neo_hookean does not accept stiffness or eigenstrain")
        if not isinstance(lam, torch.Tensor) or not isinstance(mu, torch.Tensor):
            raise ValueError("neo_hookean requires lam and mu tensors")
        solve = neo_hookean_equilibrium
        parameters = dict(lam=lam, mu=mu)
    else:
        raise ValueError("material must be 'stvk' or 'neo_hookean'")

    grid = GridDifferences(axes, spacing=spacing, boundary=boundary, scheme=scheme)
    return solve(
        grid,
        load,
        shift=shift,
        iters=iters,
        cg_iters=cg_iters,
        tol=tol,
        x0=x0,
        prescribed=prescribed,
        values=values,
        springs=springs,
        return_reaction=return_reaction,
        **parameters,
    )
