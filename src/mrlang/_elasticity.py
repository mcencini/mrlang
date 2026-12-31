"""Small-strain elasticity on the internal CPU grid."""

from __future__ import annotations

import torch

from ._cg_steps import cg_steps
from ._linop import LinearOperator
from ._stencil import _REAL
from ._vector_differences import GridDifferences


def elasticity(
    grid: GridDifferences,
    u: torch.Tensor,
    lam: torch.Tensor,
    mu: torch.Tensor,
    *,
    eigenstrain: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return summed strain energy and its displacement gradient.

    Displacement channels follow grid.axes. Each real Lamé parameter is
    scalar or grid-shaped. The discrete inner product gives each site unit
    weight. Material stability is up to the caller. Optional stress-free
    eigenstrain has the packed strain shape and displacement dtype.
    """
    _lame(u, lam, mu)
    strain = _elastic_strain(grid, u, eigenstrain)
    stress = _isotropic_law(grid, strain, lam, mu)
    energy = 0.5 * (strain.conj() * stress).real.sum()
    return energy, grid.symmetric_gradient(stress, adjoint=True)


def _lame(u, lam, mu):
    for c in (lam, mu):
        if (
            c.device != u.device
            or c.layout != torch.strided
            or c.dtype != _REAL.get(u.dtype, u.dtype)
        ):
            raise TypeError(
                "Lamé parameters must match the field's real dtype and device"
            )
        if c.ndim and c.shape != u.shape[1:]:
            raise ValueError("Lamé parameters must be scalar or grid-shaped")


def _check_eigenstrain(grid, field, eigenstrain):
    from ._differences import _AllValid

    if (
        not isinstance(eigenstrain, torch.Tensor)
        or eigenstrain.device != field.device
        or eigenstrain.dtype != field.dtype
        or eigenstrain.layout != torch.strided
        or eigenstrain.shape != (len(grid.pairs), *field.shape[1:])
    ):
        raise TypeError(
            "expected a packed eigenstrain matching the field dtype and device"
        )
    if not bool(_AllValid.apply(torch.isfinite(eigenstrain))):
        raise ValueError("need finite eigenstrain")


def _elastic_strain(grid, u, eigenstrain):
    if eigenstrain is None:
        return grid.symmetric_gradient(u)
    _check_eigenstrain(grid, u, eigenstrain)
    return grid.symmetric_gradient(u) - eigenstrain


def _isotropic_law(grid, strain, lam, mu):
    n = len(grid.axes)
    # The first n entries are the diagonal. The packed shear components
    # already include sqrt(2), so their product counts both off-diagonals.
    pressure = lam * strain[:n].sum(0)
    shear = 2 * mu * strain
    return torch.cat((shear[:n] + pressure, shear[n:]))


def anisotropic(
    grid: GridDifferences,
    u: torch.Tensor,
    stiffness: torch.Tensor,
    *,
    eigenstrain: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed strain energy and displacement gradient for a symmetric material.

    Supply the real upper triangle of the stiffness matrix in row order,
    shared or per grid site. Both matrix axes follow the symmetric gradient
    channels, including sqrt(2) shear scaling. No positivity is assumed.
    The optional stress-free strain uses the same convention as elasticity.
    """
    strain, sigma = _stress(grid, u, stiffness, eigenstrain)
    energy = 0.5 * (strain.conj() * sigma).real.sum()
    return energy, grid.symmetric_gradient(sigma, adjoint=True)


def _material(grid, u, stiffness):
    grid._check(u, len(grid.axes))
    n = len(grid.pairs)
    count = n * (n + 1) // 2
    if stiffness.shape not in ((count,), (count, *u.shape[1:])):
        raise ValueError(f"expected {count} stiffness entries, shared or per site")
    if (
        stiffness.device != u.device
        or stiffness.layout != torch.strided
        or stiffness.dtype != _REAL.get(u.dtype, u.dtype)
    ):
        raise TypeError("stiffness must match the field's real dtype and device")
    return n


def _stress(grid, u, stiffness, eigenstrain=None):
    _material(grid, u, stiffness)
    strain = _elastic_strain(grid, u, eigenstrain)
    return strain, _anisotropic_law(grid, strain, stiffness)


def _anisotropic_law(grid, strain, stiffness):
    n = len(grid.pairs)
    # Each off-diagonal entry contributes to both rows. Keep only the
    # stress channels, without expanding a spatial matrix or global Hessian.
    stress = [torch.zeros_like(s) for s in strain]
    k = 0
    for i in range(n):
        for j in range(i, n):
            c = stiffness[k]
            stress[i] = stress[i] + c * strain[j]
            if i != j:
                stress[j] = stress[j] + c * strain[i]
            k += 1
    return torch.stack(stress)


class _Stiffness(LinearOperator):
    """Private adapter for cg_steps, which calls the action directly."""

    def __init__(self, grid, shape, law, material):
        self.ishape = self.oshape = tuple(shape)
        self.grid = grid
        self.law = law
        self.material = material
        self.free = None
        self.rate = None

    def internal(self, strain):
        sigma = self.law(self.grid, strain, *self.material)
        return self.grid.symmetric_gradient(sigma, adjoint=True)

    def __call__(self, u):
        if self.free is not None:
            u = torch.where(self.free, u, 0)
        force = self.internal(self.grid.symmetric_gradient(u))
        if self.rate is not None:
            force = force + self.rate * u
        return force if self.free is None else torch.where(self.free, force, 0)


def anisotropic_steps(
    grid: GridDifferences,
    load: torch.Tensor,
    stiffness: torch.Tensor,
    *,
    shift: float | torch.Tensor,
    iters: int,
    x0: torch.Tensor | None = None,
    checkpoint_every: int | None = None,
    eigenstrain: torch.Tensor | None = None,
    prescribed: torch.Tensor | None = None,
    values: torch.Tensor | None = None,
    springs: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Differentiate exactly iters CG steps with anisotropic stiffness.

    Optional packed stress-free strain adds E.H C eigenstrain to the load.
    With prescribed components, only free entries of load and x0 participate.
    Prescribed entries take the specified values throughout.
    Optional springs=(rate, anchor) exert rate * (anchor - u) per component.

    Supply a positive definite shifted system and one complex64 CPU load.
    The finite iterate includes dependence on the start and shift. The grid
    and coefficients must stay unchanged through checkpoint recomputation.
    """
    _material(grid, load, stiffness)
    op = _Stiffness(grid, load.shape, _anisotropic_law, (stiffness,))
    return _steps(
        op,
        load,
        eigenstrain,
        shift,
        iters,
        x0,
        checkpoint_every,
        prescribed,
        values,
        springs,
    )


def isotropic_steps(
    grid: GridDifferences,
    load: torch.Tensor,
    lam: torch.Tensor,
    mu: torch.Tensor,
    *,
    shift: float | torch.Tensor,
    iters: int,
    x0: torch.Tensor | None = None,
    checkpoint_every: int | None = None,
    eigenstrain: torch.Tensor | None = None,
    prescribed: torch.Tensor | None = None,
    values: torch.Tensor | None = None,
    springs: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Take exactly iters CG steps using scalar or spatial Lamé parameters.

    Supply a positive definite shifted system. Load, eigenstrain, initial
    guess, prescribed displacement, springs and checkpoints follow
    anisotropic_steps.
    """
    grid._check(load, len(grid.axes))
    _lame(load, lam, mu)
    op = _Stiffness(grid, load.shape, _isotropic_law, (lam, mu))
    return _steps(
        op,
        load,
        eigenstrain,
        shift,
        iters,
        x0,
        checkpoint_every,
        prescribed,
        values,
        springs,
    )


def _steps(
    op,
    load,
    eigenstrain,
    shift,
    iters,
    x0,
    checkpoint_every,
    prescribed,
    values,
    springs,
):
    if prescribed is not None or values is not None:
        from ._grid_equilibrium import constraints

        free, lift = constraints(load, prescribed, values)
        # Form the initial elastic strain before computing forces so a
        # large compatible eigenstrain cannot erase the external load.
        strain = _elastic_strain(op.grid, lift, eigenstrain)
        load = torch.where(free, load - op.internal(strain), 0)
        op.free = free
        if x0 is not None:
            if (
                x0.shape != load.shape
                or x0.dtype != load.dtype
                or x0.device != load.device
                or x0.layout != load.layout
            ):
                raise ValueError("x0 must match the right side")
            x0 = torch.where(free, x0, 0)
    elif eigenstrain is not None:
        _check_eigenstrain(op.grid, load, eigenstrain)
        # Keep the affine source outside every linear CG application.
        load = load + op.internal(eigenstrain)
    if springs is not None:
        rate, anchor = _spring_fields(load, springs)
        # Exclude prescribed springs before multiplying by anchor motion.
        op.rate = rate if op.free is None else torch.where(op.free, rate, 0)
        load = load + op.rate * anchor
    result = cg_steps(
        op,
        load,
        lam=shift,
        iters=iters,
        x0=x0,
        checkpoint_every=checkpoint_every,
    )
    return result if op.free is None else torch.where(free, result, lift)


def anisotropic_equilibrium(
    grid: GridDifferences,
    load: torch.Tensor,
    stiffness: torch.Tensor,
    *,
    shift: torch.Tensor,
    iters: int,
    tol: float,
    prescribed: torch.Tensor | None = None,
    values: torch.Tensor | None = None,
    return_reaction: bool = False,
    springs: tuple[torch.Tensor, torch.Tensor] | None = None,
    eigenstrain: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Implicit shifted equilibrium for one complex64 CPU load.

    Require positive, strictly dominant material diagonals and a
    positive shift. Check the free-system residual on every implicit solve.
    Prescribe individual displacement components via a fixed boolean mask
    and a trainable values tensor, both matching the load shape.
    With return_reaction, also return the support forces on the body,
    including the shift and subtracting applied and spring forces.
    Optional springs=(rate, anchor) exert rate * (anchor - u) componentwise.
    Both fields match the load shape and rates are real and nonnegative.
    Optional stress-free eigenstrain uses the packed strain channels.
    """
    return _equilibrium(
        grid,
        load,
        (stiffness,),
        _anisotropic_law,
        shift,
        iters,
        tol,
        prescribed,
        values,
        return_reaction,
        springs,
        eigenstrain,
    )


def isotropic_equilibrium(
    grid: GridDifferences,
    load: torch.Tensor,
    lam: torch.Tensor,
    mu: torch.Tensor,
    *,
    shift: torch.Tensor,
    iters: int,
    tol: float,
    prescribed: torch.Tensor | None = None,
    values: torch.Tensor | None = None,
    return_reaction: bool = False,
    springs: tuple[torch.Tensor, torch.Tensor] | None = None,
    eigenstrain: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Implicit shifted solve with scalar or spatial isotropic Lamé moduli.

    Check shear and volumetric eigenvalues directly in the material basis.
    This includes semidefinite materials because the shift is positive.
    Prescribed components, springs, eigenstrain and support reactions follow the
    same convention as anisotropic_equilibrium.
    """
    return _equilibrium(
        grid,
        load,
        (lam, mu),
        _isotropic_law,
        shift,
        iters,
        tol,
        prescribed,
        values,
        return_reaction,
        springs,
        eigenstrain,
    )


def _dominant(grid, load, stiffness):
    from ._differences import _AllValid

    n = _material(grid, load, stiffness)
    # Gershgorin test on each packed symmetric material matrix. Accumulate
    # one off-diagonal row at a time and leave room for rounding the sum.
    c = stiffness.detach()
    for i in range(n):
        diag = i * (2 * n - i + 1) // 2
        radius = torch.zeros_like(c[0], dtype=torch.float64)
        for j in range(n):
            if i != j:
                row, col = sorted((i, j))
                index = row * (2 * n - row + 1) // 2 + col - row
                radius = radius + c[index].abs()
        bound = radius * (1 + 2 * n * torch.finfo(torch.float64).eps)
        if not bool(_AllValid.apply(torch.isfinite(c[diag]) & (c[diag] > bound))):
            raise ValueError("need positive, strictly dominant stiffness diagonals")


def _spring_fields(load, springs):
    from ._differences import _AllValid

    if not isinstance(springs, tuple) or len(springs) != 2:
        raise TypeError("expected springs=(rate, anchor)")
    for field, dtype in zip(springs, (load.real.dtype, load.dtype), strict=True):
        if (
            not isinstance(field, torch.Tensor)
            or field.shape != load.shape
            or field.dtype != dtype
            or field.layout != torch.strided
            or field.device != load.device
        ):
            raise TypeError("need real rates and matching anchors with the load shape")
    rate, anchor = springs
    if not bool(
        _AllValid.apply(torch.isfinite(rate) & (rate >= 0) & torch.isfinite(anchor))
    ):
        raise ValueError("need finite spring fields with nonnegative rates")
    return rate, anchor


def _equilibrium(
    grid,
    load,
    material,
    law,
    shift,
    iters,
    tol,
    prescribed,
    values,
    return_reaction,
    springs,
    eigenstrain,
):
    from . import _grid_equilibrium
    from ._differences import _AllValid

    _grid_equilibrium.check(load, shift, iters, tol)
    grid._check(load, len(grid.axes))
    if law is _isotropic_law:
        _lame(load, *material)
        lam, mu = (v.detach().double() for v in material)
        bulk = len(grid.axes) * lam + 2 * mu
        valid = torch.isfinite(bulk) & (bulk >= 0) & (mu >= 0)
        if not bool(_AllValid.apply(valid)):
            raise ValueError("need finite nonnegative shear and bulk moduli")
    else:
        _dominant(grid, load, *material)

    def internal(geometry, strain, *coefficients):
        sigma = law(geometry, strain, *coefficients)
        return geometry.symmetric_gradient(sigma, adjoint=True)

    def elastic(geometry, x, *coefficients):
        return internal(geometry, geometry.symmetric_gradient(x), *coefficients)

    rhs, coefficients, action = load, material, elastic
    lift_force = None
    if eigenstrain is not None:
        _check_eigenstrain(grid, load, eigenstrain)
        if prescribed is None:
            rhs = rhs + internal(grid, eigenstrain, *material)
        else:
            # Combine compatible strains before computing stress. Building
            # two large opposing forces can erase the applied load.
            def lift_force(lift):
                return internal(
                    grid, grid.symmetric_gradient(lift) - eigenstrain, *material
                )

    if springs is not None:
        rate, anchor = _spring_fields(load, springs)
        # A diagonal spring on a prescribed component cannot drive
        # any free equation. Exclude it before multiplying by positions.
        free_rate = rate
        if prescribed is not None:
            _grid_equilibrium.check_mask(load, prescribed)
            free_rate = torch.where(prescribed, 0, rate)
        rhs = rhs + free_rate * anchor
        coefficients = (free_rate, *material)

        def action(geometry, x, diagonal, *coefficients):
            return diagonal * x + elastic(geometry, x, *coefficients)

    if return_reaction:
        if prescribed is None:
            raise ValueError("support reactions require prescribed components")
        if not bool(_AllValid.apply(torch.isfinite(load))):
            raise ValueError("support reactions require a finite load everywhere")
    u = _grid_equilibrium.solve(
        grid,
        rhs,
        coefficients,
        action,
        shift,
        iters,
        tol,
        prescribed=prescribed,
        values=values,
        lift_force=lift_force,
    )
    if not return_reaction:
        return u
    # The free residual is numerical error, not a support force.
    if eigenstrain is None:
        balance = elastic(grid, u, *material) + shift * u - load
    else:
        # Keep the small free strain separate until the prescribed
        # component and stress-free strain have been combined.
        strain = grid.symmetric_gradient(torch.where(prescribed, u, 0)) - eigenstrain
        strain = strain + grid.symmetric_gradient(torch.where(prescribed, 0, u))
        balance = internal(grid, strain, *material) + (shift * u - load)
    return u, _reaction(balance, prescribed, values, springs)


def _reaction(balance, prescribed, values, springs):
    """Support force on the body, excluding the free-equation residual."""
    from ._differences import _AllValid

    reaction = torch.where(prescribed, balance, 0)
    # If both arguments are the very same variable, extension is
    # identically zero here. Avoid two opposite, possibly overflowing
    # cotangents. Equal data or shared storage alone do not imply this.
    if springs is not None and values is not springs[1]:
        rate, anchor = springs
        # Form extension first. Two large position terms can each
        # overflow or round away the entire nonspring force.
        extension = torch.where(prescribed, values - anchor, 0)
        reaction = reaction + rate * extension
    if not bool(_AllValid.apply(torch.isfinite(reaction))):
        raise RuntimeError("nonfinite support reaction")
    return reaction
